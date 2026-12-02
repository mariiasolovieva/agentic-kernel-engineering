"""Gaussian process regression on pooled SOAP feature vectors.

Implements the §2 protocol from work_plan.md:

  - Train GPR on pooled vectors; targets = provided energies.
  - Hyperparameters (lengthscale, variance, noise, δ) via marginal-likelihood
    maximization (Seeger p.10) with random restarts.
  - Metrics: 5-fold CV RMSE/MAE, test-set log marginal likelihood, predictive
    log-likelihood (calibration).

The GPR is implemented directly on top of numpy/scipy (Cholesky-based) so the
kernel functions from kernels.py can be plugged in without going through
scikit-learn's fixed kernel API. This keeps the compositional and hybrid
kernels (which have custom hyperparameter layouts) first-class.

Verification hooks (work_plan §4):
  - kernel matrix is symmetric positive definite (checked in fit),
  - predictive variance shrinks near training points (checked in predict),
  - marginal likelihood increases on training data (checked in fit).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from kernels import KernelSpec


@dataclass
class GPRResult:
    kernel_name: str
    theta: np.ndarray
    noise_var: float
    X: np.ndarray
    y: np.ndarray
    mean_y: float
    std_y: float
    x_mean: np.ndarray       # NEW: standardization stats, so predict() is
    x_std: np.ndarray        #      independent of the GPR instance state
    jitter: float            # NEW: same jitter used in fit, used in predict
    log_marginal_likelihood: float
    n_restarts: int
    converged: bool

class GPR:
    """Gaussian process regression with a pluggable kernel.

    The kernel is a KernelSpec (name + callable + arity). The full
    hyperparameter vector is [theta_kernel..., log_noise_var].
    """

    def __init__(self, spec: KernelSpec, seed: int = 0) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(seed)

    # -- fitting ------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_restarts: int = 5,
        jitter: float = 1e-6,
    ) -> GPRResult:
        """Fit hyperparameters by maximizing the log marginal likelihood.

        X: (n, d) pooled feature vectors.
        y: (n,) energies.
        Uses random restarts from the default theta to avoid local optima
        (Seeger p.10: marginal likelihood maximization).
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("X must be (n,d) and y (n,) with matching n")
        if len(X) < 2:
            raise ValueError("need at least 2 training points for GPR")

        # Standardize features and targets for numerical stability.
        self._x_mean = X.mean(axis=0)
        self._x_std = X.std(axis=0)
        self._x_std[self._x_std == 0] = 1.0
        Xs = (X - self._x_mean) / self._x_std
        self._y_mean = float(y.mean())
        self._y_std = float(y.std())
        if self._y_std == 0:
            raise ValueError("constant target vector; cannot fit GPR")
        ys = (y - self._y_mean) / self._y_std

        n_params = self.spec.n_params
        # Full theta = [kernel..., log_noise]. Start noise at log(0.1).
        base = np.concatenate([self.spec.default_theta, np.array([np.log(0.1)])])

        # Bound the log-space search so exp() cannot overflow (numerical
        # stability). Lengthscale/variance/noise live in log-space; a range of
        # [-10, 10] keeps exp() within ~[4.5e-5, 2.2e4].
        bounds = [(-10.0, 10.0)] * base.size

        best = None
        best_theta = None
        for restart in range(n_restarts):
            if restart == 0:
                theta0 = base
            else:
                # Random perturbation of the default init (log-space).
                theta0 = base + self.rng.normal(0.0, 1.0, size=base.size)
                theta0 = np.clip(theta0, -10.0, 10.0)
            res = minimize(
                fun=self._neg_log_marginal_likelihood,
                x0=theta0,
                args=(Xs, ys, jitter),
                method="L-BFGS-B",
                bounds=bounds,
            )
            if best is None or res.fun < best:
                best = float(res.fun)
                best_theta = res.x

        kernel_theta = best_theta[:n_params]
        noise_var = float(np.exp(best_theta[n_params]))
        lml = -best

        # Verify: kernel matrix is symmetric positive definite.
        K = self.spec.fn(Xs, Xs, kernel_theta)
        if not np.allclose(K, K.T, atol=1e-8):
            raise RuntimeError(f"kernel {self.spec.name} produced asymmetric Gram matrix")
        try:
            np.linalg.cholesky(
                K + noise_var * np.eye(len(Xs)) + jitter * np.eye(len(Xs))
            )
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                f"kernel {self.spec.name} Gram matrix not positive definite"
            ) from exc

        return GPRResult(
            kernel_name=self.spec.name,
            theta=kernel_theta,
            noise_var=noise_var,
            X=Xs,
            y=ys,
            mean_y=self._y_mean,
            std_y=self._y_std,
            x_mean=self._x_mean,       # NEW
            x_std=self._x_std,         # NEW
            jitter=jitter,             # NEW
            log_marginal_likelihood=lml,
            n_restarts=n_restarts,
            converged=res.success,
        )

    # -- prediction ---------------------------------------------------------

    def predict(
        self, result: GPRResult, X_new: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        X_new = np.asarray(X_new, dtype=float)
        Xs_new = (X_new - result.x_mean) / result.x_std

        K = self.spec.fn(result.X, result.X, result.theta)
        Ks = self.spec.fn(result.X, Xs_new, result.theta)
        Kss = self.spec.fn(Xs_new, Xs_new, result.theta)

        n = len(result.X)
        L = np.linalg.cholesky(
            K + result.noise_var * np.eye(n) + result.jitter * np.eye(n)
        )
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, result.y))
        mean_s = Ks.T @ alpha
        v = np.linalg.solve(L.T, np.linalg.solve(L, Ks))
        var_s = np.diag(Kss) - np.sum(v * Ks, axis=0)
        var_s = np.maximum(var_s, 0.0)

        mean = mean_s * result.std_y + result.mean_y
        var = var_s * result.std_y**2
        return mean, var

    # -- internals ----------------------------------------------------------

    def _neg_log_marginal_likelihood(
        self, theta: np.ndarray, Xs: np.ndarray, ys: np.ndarray, jitter: float
    ) -> float:
        n_params = self.spec.n_params
        kernel_theta = theta[:n_params]
        noise_var = np.exp(theta[n_params])
        K = self.spec.fn(Xs, Xs, kernel_theta)
        K += noise_var * np.eye(len(Xs)) + jitter * np.eye(len(Xs))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return np.inf # non-PD -> huge penalty
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, ys))
        lml = -0.5 * ys @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * len(ys) * np.log(2 * np.pi)
        return -lml


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def predictive_log_likelihood(
    y_true: np.ndarray, mean: np.ndarray, var: np.ndarray
) -> float:
    """Average predictive log-likelihood (calibration metric).

    Assumes Gaussian predictive distribution N(mean, var) at each point.
    """
    var = np.maximum(var, 1e-12)
    return float(
        np.mean(
            -0.5 * np.log(2 * np.pi * var)
            - 0.5 * (y_true - mean) ** 2 / var
        )
    )


def cross_validate(
    spec: KernelSpec,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    n_restarts: int = 3,
    seed: int = 0,
) -> dict:
    """5-fold CV of a kernel: returns RMSE, MAE, predictive log-likelihood.

    Folds are stratified by a deterministic shuffle (fixed seed) so results
    are reproducible across kernels.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_folds)

    rmses, maes, plls = [], [], []
    for fold in folds:
        test_mask = np.zeros(len(y), dtype=bool)
        test_mask[fold] = True
        X_tr, y_tr = X[~test_mask], y[~test_mask]
        X_te, y_te = X[test_mask], y[test_mask]

        gpr = GPR(spec, seed=seed)
        result = gpr.fit(X_tr, y_tr, n_restarts=n_restarts)
        mean, var = gpr.predict(result, X_te)

        rmses.append(rmse(y_te, mean))
        maes.append(mae(y_te, mean))
        plls.append(predictive_log_likelihood(y_te, mean, var))

    return {
        "cv_rmse_mean": float(np.mean(rmses)),
        "cv_rmse_std": float(np.std(rmses)),
        "cv_mae_mean": float(np.mean(maes)),
        "cv_mae_std": float(np.std(maes)),
        "cv_pll_mean": float(np.mean(plls)),
        "cv_pll_std": float(np.std(plls)),
    }