"""Bayesian optimization loop on top of the GPR surrogate (work_plan §2.5).

Implements the standard sequential BO procedure (Shahriari et al., Proc. IEEE
2016, p.3, Algorithm 1):

    select x_{n+1} = arg max_x alpha(x; D_n)
    query objective to obtain y_{n+1}
    augment D_{n+1} = {D_n, (x_{n+1}, y_{n+1})}
    update statistical model (refit GPR)

Acquisition functions (Shahriari p.13-14):
  - PI  (Eq. 42): alpha_PI(x) = Φ((μ(x) - τ)/sigma(x))
  - EI  (Eq. 44): alpha_EI(x) = (μ(x) - τ)Φ(z) + sigma(x)φ(z),  z = (μ(x) - τ)/sigma(x)
  - UCB (Eq. 45): alpha_UCB(x) = μ(x) + β_n sigma(x)

EI is the primary acquisition (works well with adaptive target τ = best
observed value, Shahriari p.14); UCB is run for comparison (§2.5.2).

Candidate pool: because AGENTS.md forbids generating synthetic structures,
the acquisition is maximized over the *provided* dataset's pooled feature
vectors (the held-out configurations). "Querying" a candidate means looking up
its true energy from the provided data.

Stopping: a fixed evaluation budget (§2.5.4). Outputs: a table of queried
configurations (mean, variance, acquisition value), a convergence trace
(best-found energy vs iteration), and the best-configuration artifact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import norm

from gpr import GPR, GPRResult
from kernels import KernelSpec


# ---------------------------------------------------------------------------
# Acquisition functions
# ---------------------------------------------------------------------------

def probability_of_improvement(
    mean: np.ndarray, std: np.ndarray, best_so_far: float,
    minimize: bool = True,
) -> np.ndarray:
    """PI, Shahriari Eq. 42.

    Maximization (minimize=False): alpha = Φ((μ - τ)/sigma)
    Minimization (minimize=True):  alpha = Φ((τ - μ)/sigma)
    """
    std = np.maximum(std, 1e-12)
    diff = best_so_far - mean if minimize else mean - best_so_far
    return norm.cdf(diff / std)


def expected_improvement(
    mean: np.ndarray, std: np.ndarray, best_so_far: float,
    minimize: bool = True,
) -> np.ndarray:
    """EI, Shahriari Eq. 44.

    Maximization: alpha = (μ−τ)Φ(z) + σφ(z),  z = (μ−τ)/sigma
    Minimization: alpha = (τ−μ)Φ(z) + σφ(z),  z = (τ−μ)/sigma
    """
    std = np.maximum(std, 1e-12)
    diff = best_so_far - mean if minimize else mean - best_so_far
    z = diff / std
    return diff * norm.cdf(z) + std * norm.pdf(z)


def upper_confidence_bound(
    mean: np.ndarray, std: np.ndarray, beta: float,
    minimize: bool = True,
) -> np.ndarray:
    """UCB, Shahriari Eq. 45.

    Maximization: alpha = μ + βσ
    Minimization:  alpha = −μ + βσ  (upper bound on -f, so argmax picks low μ)
    """
    if minimize:
        return -mean + beta * std
    return mean + beta * std


ACQUISITIONS = frozenset({"EI", "PI", "UCB"})


# ---------------------------------------------------------------------------
# BO loop
# ---------------------------------------------------------------------------

@dataclass
class BOQuery:
    """One BO iteration: the queried candidate and its surrogate statistics."""
    iteration: int
    candidate_idx: int          # index into the candidate pool
    predicted_mean: float       # μ_n(x) from the GPR
    predicted_var: float        # σ_n²(x) from the GPR
    acquisition_value: float    # α(x) being maximized
    true_energy: float          # y_{n+1} from the objective (provided data)
    best_so_far: float          # best true energy seen so far


@dataclass
class BOResult:
    """Full BO run: queries, convergence trace, and best configuration."""
    acquisition_name: str
    queries: list[BOQuery] = field(default_factory=list)
    initial_best: float | None = None          # NEW: best after initial design
    best_candidate_idx: int | None = None
    best_predicted_mean: float | None = None
    best_predicted_var: float | None = None
    final_train_idx: list[int] = field(default_factory=list)

    def convergence_trace(self) -> tuple[np.ndarray, np.ndarray]:
        """(iterations, best-found energy) including iteration 0."""
        iters = np.array([q.iteration for q in self.queries])
        best = np.array([q.best_so_far for q in self.queries])
        if self.initial_best is not None:
            iters = np.concatenate([[0], iters])
            best = np.concatenate([[self.initial_best], best])
        return iters, best


class BayesianOptimizer:
    """Sequential BO over a fixed candidate pool of pooled feature vectors.

    Parameters
    ----------
    spec : KernelSpec
        The GPR kernel to use (from §2 kernel selection).
    acquisition : str
        One of "EI", "PI", "UCB".
    seed : int
        Random seed for the initial space-filling design.
    """

    def __init__(
        self,
        spec: KernelSpec,
        acquisition: str = "EI",
        seed: int = 0,
        n_restarts: int = 3,
        minimize: bool = True,
    ) -> None:
        if acquisition not in ACQUISITIONS:
            raise ValueError(f"unknown acquisition '{acquisition}'; "
                             f"choose from {sorted(ACQUISITIONS)}")
        self.spec = spec
        self.acquisition = acquisition
        self.seed = seed
        self.n_restarts = n_restarts
        self.minimize = minimize
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_initial: int = 5,
        n_iterations: int = 10,
        ucb_beta: float = 2.0,
    ) -> BOResult:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("X must be (n,d) and y (n,) with matching n")
        if n_initial < 2:
            raise ValueError("need at least 2 initial points to fit GPR")
        if n_initial + n_iterations > len(y):
            raise ValueError(
                f"budget {n_initial}+{n_iterations} exceeds {len(y)} candidates"
            )

        # Space-filling initial design; pool = ALL remaining candidates.
        idx = self.rng.permutation(len(y))
        train_idx = idx[:n_initial].tolist()
        pool_idx = idx[n_initial:].tolist()           # CHANGED: full pool

        # best_so_far tracks the minimum energy seen so far.
        best_so_far = float(np.min(y[train_idx]))
        result = BOResult(
            acquisition_name=self.acquisition,
            initial_best=best_so_far,                 # NEW
        )

        for it in range(n_iterations):
            model = GPR(self.spec, seed=self.seed)
            gpr_result = model.fit(
                X[train_idx], y[train_idx], n_restarts=self.n_restarts,
            )

            pool = X[pool_idx]
            mean, var = model.predict(gpr_result, pool)
            std = np.sqrt(var)

            if self.acquisition == "UCB":
                acq = upper_confidence_bound(mean, std, ucb_beta, self.minimize)
            elif self.acquisition == "PI":
                acq = probability_of_improvement(mean, std, best_so_far, self.minimize)
            else:  # EI
                acq = expected_improvement(mean, std, best_so_far, self.minimize)

            j = int(np.argmax(acq))
            cand_idx = pool_idx.pop(j)               # CHANGED: pop from full pool
            true_energy = float(y[cand_idx])
            best_so_far = min(best_so_far, true_energy)

            result.queries.append(BOQuery(
                iteration=it + 1,
                candidate_idx=cand_idx,
                predicted_mean=float(mean[j]),
                predicted_var=float(var[j]),
                acquisition_value=float(acq[j]),
                true_energy=true_energy,
                best_so_far=best_so_far,
            ))

            train_idx.append(cand_idx)

        # Final recommendation: lowest predicted mean over the full data.
        model = GPR(self.spec, seed=self.seed)
        gpr_result = model.fit(
            X[train_idx], y[train_idx], n_restarts=self.n_restarts,
        )
        mean, var = model.predict(gpr_result, X)
        best_j = int(np.argmin(mean) if self.minimize else np.argmax(mean))
        result.best_candidate_idx = best_j
        result.best_predicted_mean = float(mean[best_j])
        result.best_predicted_var = float(var[best_j])
        result.final_train_idx = list(train_idx)

        return result



# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def queries_to_dataframe(result: BOResult):
    """Table of queried configurations (work_plan §2.5.5, output 1)."""
    import pandas as pd
    rows = [
        {
            "iteration": q.iteration,
            "candidate_idx": q.candidate_idx,
            "predicted_mean": q.predicted_mean,
            "predicted_var": q.predicted_var,
            "acquisition_value": q.acquisition_value,
            "true_energy": q.true_energy,
            "best_so_far": q.best_so_far,
        }
        for q in result.queries
    ]
    return pd.DataFrame(rows)


def plot_convergence(results: list[BOResult], out_path: Path) -> None:
    """Convergence plot: best-found energy vs #BO iterations (§2.5.5, output 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for res in results:
        iters, best = res.convergence_trace()
        ax.plot(iters, best, marker="o", label=res.acquisition_name)
    ax.set_xlabel("BO iteration")
    ax.set_ylabel("best-found energy")
    ax.set_title("BO convergence: best-found energy vs iterations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    