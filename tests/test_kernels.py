"""Tests for src/kernels.py — kernel correctness (work_plan §4.2).

Why these tests exist:
  A GPR surrogate is only as good as its covariance kernel. If a kernel
  returns a Gram matrix that is not symmetric positive definite, the Cholesky
  factorization in gpr.py fails and the whole pipeline breaks. These tests
  pin down the mathematical properties every kernel must satisfy, so a
  regression in any kernel (or a new kernel added later) is caught early.

What each test checks and how:
  - test_kernel_matrix_symmetric: K(X,X) must equal K(X,X)^T. A covariance
    function is symmetric by definition (cov(x1,x2)=cov(x2,x1)); we verify
    numerically for every registered kernel.
  - test_kernel_matrix_positive_definite: for distinct points, K must be
    positive definite (all eigenvalues > 0). We check via Cholesky (with a
    tiny jitter to absorb floating-point noise), which is exactly the
    operation gpr.py relies on.
  - test_rbf_self_similarity: for RBF, K(x,x) = variance (diagonal = 1 with
    default theta). This is the "self-similarity = 1" check from Shuaib Eq. 7
    after normalization.
  - test_rbf_decays_with_distance: RBF similarity must decrease as points get
    farther apart — the defining property of a stationary kernel.
  - test_sum_product_composition: sum/product kernels must equal the
    elementwise sum/product of their parts. This verifies the compositional
    construction (Duvenaud p.2: PSD kernels closed under + and ×).
  - test_hybrid_delta_limits: the hybrid kernel must reduce to pure SOAP when
    δ→0 and pure Coulomb when δ→1 (Shuaib Eq. 11). We check the two limits.
"""

from __future__ import annotations

import numpy as np
import pytest

import kernels


@pytest.fixture
def X() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(size=(6, 4))


def _all_specs() -> list[kernels.KernelSpec]:
    # n_soap_features=2: the X fixture has 4 columns, so the hybrid kernel
    # treats columns [0:2] as SOAP and [2:4] as Coulomb.
    return kernels.build_kernels(n_soap_features=2)


def test_kernel_matrix_symmetric(X: np.ndarray) -> None:
    for spec in _all_specs():
        K = spec.fn(X, X, spec.default_theta)
        assert np.allclose(K, K.T, atol=1e-8), f"{spec.name} not symmetric"


def test_kernel_matrix_positive_definite(X: np.ndarray) -> None:
    for spec in _all_specs():
        K = spec.fn(X, X, spec.default_theta)
        # Cholesky is the exact operation gpr.py uses; jitter absorbs FP noise.
        try:
            np.linalg.cholesky(K + 1e-6 * np.eye(len(X)))
        except np.linalg.LinAlgError as exc:
            pytest.fail(f"{spec.name} Gram matrix not positive definite: {exc}")


def test_rbf_self_similarity(X: np.ndarray) -> None:
    spec = next(s for s in _all_specs() if s.name == "RBF")
    K = spec.fn(X, X, spec.default_theta)
    # default theta: log_var=0 -> variance=1, so diagonal must be 1.
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-8)


def test_rbf_decays_with_distance() -> None:
    spec = next(s for s in _all_specs() if s.name == "RBF")
    x = np.array([[0.0]])
    near = np.array([[0.1]])
    far = np.array([[5.0]])
    k_near = spec.fn(x, near, spec.default_theta)[0, 0]
    k_far = spec.fn(x, far, spec.default_theta)[0, 0]
    assert k_near > k_far, "RBF similarity must decrease with distance"


def test_sum_product_composition(X: np.ndarray) -> None:
    rbf = kernels.rbf_kernel
    lin = kernels.linear_kernel
    theta_rbf = np.array([0.0, 0.0])
    theta_lin = np.array([0.0])

    K_sum = kernels.sum_kernel(rbf, 2, lin, 1)(X, X, np.array([0.0, 0.0, 0.0]))
    K_prod = kernels.product_kernel(rbf, 2, lin, 1)(X, X, np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(K_sum, rbf(X, X, theta_rbf) + lin(X, X, theta_lin))
    np.testing.assert_allclose(K_prod, rbf(X, X, theta_rbf) * lin(X, X, theta_lin))


def test_hybrid_delta_limits(X: np.ndarray) -> None:
    """Hybrid kernel must reduce to pure SOAP (δ→0) and pure Coulomb (δ→1)."""
    n_soap = 2  # X has 4 cols: [0:2] SOAP, [2:4] Coulomb
    hybrid = kernels.hybrid_soap_coulomb_kernel(
        kernels.rbf_kernel, 2, kernels.rbf_kernel, 2, n_soap,
    )
    theta_soap = np.array([0.0, 0.0])
    theta_coul = np.array([0.5, 0.5])

    # δ→0: logit_delta very negative -> sigmoid≈0 -> K ≈ K_SOAP.
    theta_d0 = np.array([-20.0, 0.0, 0.0, 0.5, 0.5])
    K0 = hybrid(X, X, theta_d0)
    np.testing.assert_allclose(
        K0, kernels.rbf_kernel(X[:, :n_soap], X[:, :n_soap], theta_soap), atol=1e-6
    )

    # δ→1: logit_delta very positive -> sigmoid≈1 -> K ≈ K_Coulomb.
    theta_d1 = np.array([20.0, 0.0, 0.0, 0.5, 0.5])
    K1 = hybrid(X, X, theta_d1)
    np.testing.assert_allclose(
        K1, kernels.rbf_kernel(X[:, n_soap:], X[:, n_soap:], theta_coul), atol=1e-6
    )


def test_registry_arity_consistency() -> None:
    """Each KernelSpec.n_params must match the length of its default theta."""
    for spec in _all_specs():
        assert spec.n_params == len(spec.default_theta), (
            f"{spec.name}: n_params={spec.n_params} != len(default_theta)"
        )