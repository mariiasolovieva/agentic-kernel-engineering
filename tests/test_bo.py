"""Tests for src/bo.py — acquisition functions and the BO loop (work_plan §4.4).

Why these tests exist:
  The BO loop is the final deliverable that turns the GPR surrogate into a
  sequential optimizer. If the acquisition functions are misimplemented, or
  the loop does not actually augment/refit the surrogate, the whole §2.5
  pipeline silently produces wrong recommendations. These tests pin down the
  analytic acquisition formulas (Shahriari Eq. 42/44/45) and the loop's
  convergence behavior.

What each test checks and how:
  - test_acquisition_functions_exact: EI/PI/UCB must match hand-computed
    values on a tiny known example, so a formula regression is caught.
  - test_ei_finds_known_minimum: the §4.4 sanity check — on a synthetic 2-D
    function with a known global minimum, BO with EI must find it within a
    fixed budget. This validates the whole acquisition loop end-to-end.
  - test_loop_augments_data: each iteration must move one candidate from the
    pool to the training set (Shahriari Algorithm 1: augment D_{n+1}).
  - test_best_found_is_monotone: best-found energy must be non-increasing
    across iterations (it is a running min by construction).
  - test_best_config_is_argmin: the final recommendation must be the
    candidate with the lowest predicted mean (Shahriari p.2: "final
    recommendation x̂_N").
  - test_budget_validation: n_initial + n_iterations > n must raise
    ValueError (guard clause).
  - test_unknown_acquisition: an invalid acquisition name must raise
    ValueError.
"""

from __future__ import annotations

import numpy as np
import pytest

import bo
import kernels


def _rbf_spec() -> kernels.KernelSpec:
    return next(s for s in kernels.build_kernels() if s.name == "RBF")


def test_acquisition_functions_exact() -> None:
    """EI/PI/UCB must match hand-computed values (Shahriari Eq. 42/44/45)."""
    from scipy.stats import norm

    mean = np.array([0.0, 1.0])
    std = np.array([1.0, 2.0])
    best = 0.5

    # Minimization (default): PI = Φ((τ-μ)/σ), EI = (τ-μ)Φ(z) + σφ(z).
    z = (best - mean) / std
    np.testing.assert_allclose(
        bo.probability_of_improvement(mean, std, best), norm.cdf(z)
    )
    np.testing.assert_allclose(
        bo.expected_improvement(mean, std, best),
        (best - mean) * norm.cdf(z) + std * norm.pdf(z),
    )
    # Maximization: PI = Φ((μ-τ)/σ), EI = (μ-τ)Φ(z) + σφ(z).
    z_max = (mean - best) / std
    np.testing.assert_allclose(
        bo.probability_of_improvement(mean, std, best, minimize=False),
        norm.cdf(z_max),
    )
    np.testing.assert_allclose(
        bo.expected_improvement(mean, std, best, minimize=False),
        (mean - best) * norm.cdf(z_max) + std * norm.pdf(z_max),
    )
    # UCB minimization (default): α = −μ + βσ
    np.testing.assert_allclose(
        bo.upper_confidence_bound(mean, std, 2.0), -mean + 2.0 * std
    )
    # UCB maximization: α = μ + βσ
    np.testing.assert_allclose(
        bo.upper_confidence_bound(mean, std, 2.0, minimize=False),
        mean + 2.0 * std,
    )


def test_ei_finds_known_minimum() -> None:
    """§4.4: BO with EI finds a known global minimum within a fixed budget."""
    rng = np.random.default_rng(0)
    # Synthetic 2-D function with a known global minimum at (0, 0).
    X = rng.uniform(-3, 3, size=(60, 2))
    y = X[:, 0] ** 2 + X[:, 1] ** 2  # min = 0 at origin

    spec = _rbf_spec()
    opt = bo.BayesianOptimizer(spec, acquisition="EI", seed=0, n_restarts=2)
    res = opt.run(X, y, n_initial=5, n_iterations=15)

    best_found = res.queries[-1].best_so_far
    assert best_found < 0.5, (
        f"BO(EI) failed to approach the minimum: best_found={best_found:.3f}"
    )


def test_loop_augments_data() -> None:
    """Each iteration moves one candidate from pool to training set."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(20, 2))
    y = X[:, 0] ** 2 + X[:, 1] ** 2

    spec = _rbf_spec()
    opt = bo.BayesianOptimizer(spec, acquisition="EI", seed=0, n_restarts=1)
    res = opt.run(X, y, n_initial=4, n_iterations=6)

    assert len(res.queries) == 6
    # Candidate indices must be unique (no candidate queried twice).
    cands = [q.candidate_idx for q in res.queries]
    assert len(set(cands)) == len(cands), "a candidate was queried twice"


def test_best_found_is_monotone() -> None:
    """Best-found energy must be non-increasing across iterations."""
    rng = np.random.default_rng(2)
    X = rng.uniform(-2, 2, size=(20, 2))
    y = X[:, 0] ** 2 + X[:, 1] ** 2

    spec = _rbf_spec()
    opt = bo.BayesianOptimizer(spec, acquisition="EI", seed=0, n_restarts=1)
    res = opt.run(X, y, n_initial=4, n_iterations=6)

    bests = [q.best_so_far for q in res.queries]
    assert all(bests[i] <= bests[i - 1] for i in range(1, len(bests)))


def test_best_config_is_argmin() -> None:
    """Final recommendation = candidate with lowest predicted mean."""
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, size=(20, 2))
    y = X[:, 0] ** 2 + X[:, 1] ** 2

    spec = _rbf_spec()
    opt = bo.BayesianOptimizer(spec, acquisition="EI", seed=0, n_restarts=1)
    res = opt.run(X, y, n_initial=4, n_iterations=6)

    # Re-fit on the full data and check the argmin of the predicted mean.
    from gpr import GPR
    model = GPR(spec, seed=0)
    gpr_result = model.fit(
        X[res.final_train_idx], y[res.final_train_idx], n_restarts=1,
    )
    mean, _ = model.predict(gpr_result, X)
    assert res.best_candidate_idx == int(np.argmin(mean))


def test_budget_validation() -> None:
    rng = np.random.default_rng(4)
    X = rng.uniform(-2, 2, size=(10, 2))
    y = X[:, 0] ** 2 + X[:, 1] ** 2

    spec = _rbf_spec()
    opt = bo.BayesianOptimizer(spec, acquisition="EI", seed=0)
    with pytest.raises(ValueError):
        opt.run(X, y, n_initial=5, n_iterations=10)  # 5+10 > 10


def test_unknown_acquisition() -> None:
    spec = _rbf_spec()
    with pytest.raises(ValueError):
        bo.BayesianOptimizer(spec, acquisition="NOT_A_REAL_ACQ")