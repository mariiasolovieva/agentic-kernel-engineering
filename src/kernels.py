"""Kernel definitions for GPR on pooled SOAP feature vectors.

Implements the candidate kernels from work_plan.md §2:

  - RBF / squared-exponential (SE)          — baseline (Bartók p.3, Eq. 4)
  - Matérn 5/2, Matérn 3/2                  — smoother/rougher alternatives
  - Linear / dot-product                    — Bartók p.2-3, Eq. 2
  - Rational quadratic (RQ)                 — multi-scale (Duvenaud p.2)
  - Compositional: sum / product of base kernels
    (Duvenaud p.2: "Positive semidefinite kernels are closed under addition
    and multiplication")
  - Hybrid SOAP+Coulomb average kernel
    K_hybrid = (1-δ)·K_SOAP + δ·K_Coulomb   — Shuaib p.6, Eq. 11

All kernels operate on the fixed-length pooled vector x (mean SOAP
fingerprint). Kernels are implemented as callables returning the Gram matrix
K(X1, X2) given the hyperparameter vector theta, so they can be plugged into
the GPR marginal-likelihood optimizer in gpr.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# A kernel is a callable K(X1, X2, theta) -> Gram matrix of shape (n1, n2).
# theta is a 1-D float array of kernel hyperparameters (lengthscale, variance,
# noise, ...). The noise variance is handled separately by the GPR, so kernels
# here are noise-free covariance functions.
KernelFn = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _pairwise_sqdist(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance matrix between rows of X1 and X2."""
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b, computed stably.
    a2 = np.einsum("ij,ij->i", X1, X1)[:, None]
    b2 = np.einsum("ij,ij->i", X2, X2)[None, :]
    ab = X1 @ X2.T
    d2 = a2 + b2 - 2.0 * ab
    # Guard against tiny negative values from floating-point error.
    return np.maximum(d2, 0.0)


# ---------------------------------------------------------------------------
# Base kernels
# ---------------------------------------------------------------------------

def rbf_kernel(X1: np.ndarray, X2: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Squared-exponential / RBF kernel.

    theta = [log_lengthscale, log_variance]
    K = variance * exp(-||x1-x2||^2 / (2 * lengthscale^2))
    """
    log_ls, log_var = theta
    ls = np.exp(log_ls)
    var = np.exp(log_var)
    d2 = _pairwise_sqdist(X1, X2)
    return var * np.exp(-d2 / (2.0 * ls**2))


def matern_kernel(nu: float) -> KernelFn:
    """Factory for Matérn kernels with a fixed smoothness nu.

    theta = [log_lengthscale, log_variance]
    Uses the standard closed form for nu = 3/2 and 5/2.
    """
    if nu not in (0.5, 1.5, 2.5):
        raise ValueError(f"Matérn closed form only for nu in {{0.5, 1.5, 2.5}}, got {nu}")

    def kernel(X1: np.ndarray, X2: np.ndarray, theta: np.ndarray) -> np.ndarray:
        log_ls, log_var = theta
        ls = np.exp(log_ls)
        var = np.exp(log_var)
        d = np.sqrt(_pairwise_sqdist(X1, X2))
        if nu == 0.5:
            return var * np.exp(-d / ls)
        if nu == 1.5:
            s = np.sqrt(3.0) * d / ls
            return var * (1.0 + s) * np.exp(-s)
        # nu == 2.5
        s = np.sqrt(5.0) * d / ls
        return var * (1.0 + s + s**2 / 3.0) * np.exp(-s)

    return kernel


def linear_kernel(X1: np.ndarray, X2: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Linear / dot-product kernel.

    theta = [log_variance]
    K = variance * (x1 · x2)
    """
    (log_var,) = theta
    return np.exp(log_var) * (X1 @ X2.T)


def rational_quadratic_kernel(X1: np.ndarray, X2: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Rational quadratic kernel (multi-scale).

    theta = [log_lengthscale, log_variance, log_alpha]
    K = variance * (1 + ||x1-x2||^2 / (2*alpha*lengthscale^2))^(-alpha)
    """
    log_ls, log_var, log_alpha = theta
    ls = np.exp(log_ls)
    var = np.exp(log_var)
    alpha = np.exp(log_alpha)
    d2 = _pairwise_sqdist(X1, X2)
    return var * (1.0 + d2 / (2.0 * alpha * ls**2)) ** (-alpha)


# ---------------------------------------------------------------------------
# Compositional kernels
# ---------------------------------------------------------------------------

def sum_kernel(k1: KernelFn, n1: int, k2: KernelFn, n2: int) -> KernelFn:
    """Sum of two kernels; theta is the concatenation of both thetas."""
    def kernel(X1: np.ndarray, X2: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return k1(X1, X2, theta[:n1]) + k2(X1, X2, theta[n1 : n1 + n2])
    return kernel


def product_kernel(k1: KernelFn, n1: int, k2: KernelFn, n2: int) -> KernelFn:
    """Product of two kernels; theta is the concatenation of both thetas."""
    def kernel(X1: np.ndarray, X2: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return k1(X1, X2, theta[:n1]) * k2(X1, X2, theta[n1 : n1 + n2])
    return kernel


def hybrid_soap_coulomb_kernel(
    k_soap: KernelFn, n_soap_params: int,
    k_coulomb: KernelFn, n_coulomb_params: int,
    n_soap_features: int,
) -> KernelFn:
    """Hybrid SOAP+Coulomb average kernel, Shuaib p.6 Eq. 11.

    K_hybrid = (1-δ)·K_SOAP + δ·K_Coulomb, with δ in [0,1].

    The input X must contain SOAP features in columns [0:n_soap_features] and
    Coulomb features in columns [n_soap_features:]. This split is fixed at
    kernel-construction time; it is NOT inferred from theta.

    theta = [logit_delta, theta_soap..., theta_coulomb...]
    """
    def kernel(X1: np.ndarray, X2: np.ndarray, theta: np.ndarray) -> np.ndarray:
        X1_s = X1[:, :n_soap_features]
        X1_c = X1[:, n_soap_features:]
        X2_s = X2[:, :n_soap_features]
        X2_c = X2[:, n_soap_features:]
        logit_delta = theta[0]
        delta = 1.0 / (1.0 + np.exp(-logit_delta))  # sigmoid -> (0,1)
        k_s = k_soap(X1_s, X2_s, theta[1 : 1 + n_soap_params])
        k_c = k_coulomb(
            X1_c, X2_c,
            theta[1 + n_soap_params : 1 + n_soap_params + n_coulomb_params],
        )
        return (1.0 - delta) * k_s + delta * k_c
    return kernel


# ---------------------------------------------------------------------------
# Kernel registry
# ---------------------------------------------------------------------------

@dataclass
class KernelSpec:
    """A named kernel with its parameter count and a default theta init."""
    name: str
    fn: KernelFn
    n_params: int
    default_theta: np.ndarray = field(default_factory=lambda: np.array([]))


def build_kernels(n_soap_features: int | None = None) -> list[KernelSpec]:
    """Return candidate kernels.

    n_soap_features: required for the hybrid SOAP+Coulomb kernel; the hybrid
    is omitted when None (callers that only handle single-block data).
    """
    specs: list[KernelSpec] = []

    # RBF baseline
    specs.append(KernelSpec(
        name="RBF", fn=rbf_kernel, n_params=2,
        default_theta=np.array([0.0, 0.0]),
    ))

    for nu, label in ((2.5, "Matern52"), (1.5, "Matern32")):
        specs.append(KernelSpec(
            name=label, fn=matern_kernel(nu), n_params=2,
            default_theta=np.array([0.0, 0.0]),
        ))

    specs.append(KernelSpec(
        name="Linear", fn=linear_kernel, n_params=1,
        default_theta=np.array([0.0]),
    ))

    specs.append(KernelSpec(
        name="RQ", fn=rational_quadratic_kernel, n_params=3,
        default_theta=np.array([0.0, 0.0, 0.0]),
    ))

    specs.append(KernelSpec(
        name="RBF+Linear",
        fn=sum_kernel(rbf_kernel, 2, linear_kernel, 1),
        n_params=3, default_theta=np.array([0.0, 0.0, 0.0]),
    ))
    specs.append(KernelSpec(
        name="RBF*Linear",
        fn=product_kernel(rbf_kernel, 2, linear_kernel, 1),
        n_params=3, default_theta=np.array([0.0, 0.0, 0.0]),
    ))

    if n_soap_features is not None:
        specs.append(KernelSpec(
            name="Hybrid_SOAP+Coulomb",
            fn=hybrid_soap_coulomb_kernel(
                rbf_kernel, 2, rbf_kernel, 2, n_soap_features,
            ),
            n_params=5, default_theta=np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        ))

    return specs
