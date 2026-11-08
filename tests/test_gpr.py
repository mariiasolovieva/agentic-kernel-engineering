"""Tests for src/gpr.py — GPR training, prediction, metrics (work_plan §4.3).

Why these tests exist:
  The GPR is the surrogate model that drives both kernel comparison (§2) and
  the BO loop (§2.5). If it silently returns wrong predictions or a broken
  covariance, every downstream result is invalid. These tests pin down the
  core mathematical guarantees of Gaussian process regression.

What each test checks and how:
  - test_rbf_recovers_synthetic_function: the sanity regression from
    work_plan §4.2 — on a smooth 1-D function, an RBF GPR must fit the
    training points well (low RMSE). This validates the whole fit/predict
    path end-to-end.
  - test_predictive_variance_shrinks_near_data: the posterior variance must
    be smallest at the training points and grow away from them (Seeger p.10).
    We compare var at a training point vs var at a far-away point.
  - test_marginal_likelihood_improves: the optimizer must find a theta with
    higher log marginal likelihood than the default init (Seeger p.10: fit
    hyperparameters by maximizing the marginal likelihood). This confirms the
    optimization actually does something.
  - test_cross_validate_returns_metrics: cross_validate must return all five
    CV keys with finite values, and CV-RMSE must be positive.
  - test_metrics_exact: rmse/mae/pll must match hand-computed values on a
    tiny known example, so a silent formula regression is caught.
  - test_fit_requires_enough_data: GPR needs >= 2 points; a single point must
    raise ValueError (guard clause).
"""

from __future__ import annotations

import numpy as np
import pytest

import gpr
import kernels


def _rbf_spec() -> kernels.KernelSpec:
    return next(s for s in kernels.build_kernels() if s.name == "RBF")


def test_rbf_recovers_synthetic_function() -> None:
    """Sanity regression: RBF GPR fits a smooth 1-D function well."""
    rng = np.random.default_rng(0)
    X = np.linspace(-3, 3, 30)[:, None]
    y = np.sin(X[:, 0]) + 0.05 * rng.normal(size=len(X))

    spec = _rbf_spec()
    model = gpr.GPR(spec, seed=0)
    result = model.fit(X, y, n_restarts=3)
    mean, _ = model.predict(result, X)

    assert gpr.rmse(y, mean) < 0.2, f"RBF failed to fit sin(x): RMSE={gpr.rmse(y, mean):.3f}"


def test_predictive_variance_shrinks_near_data() -> None:
    """Posterior variance must be smallest at training points (Seeger p.10)."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(10, 2))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=len(X))

    spec = _rbf_spec()
    model = gpr.GPR(spec, seed=0)
    result = model.fit(X, y, n_restarts=2)

    _, var_at_train = model.predict(result, X)
    far = np.array([[10.0, 10.0]])
    _, var_far = model.predict(result, far)

    assert var_far[0] > var_at_train.max(), (
        "variance at a far point must exceed variance at training points"
    )


def test_marginal_likelihood_improves() -> None:
    """Optimizer must beat the default-init marginal likelihood (Seeger p.10)."""
    rng = np.random.default_rng(2)
    X = rng.uniform(-2, 2, size=(15, 3))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=len(X))

    spec = _rbf_spec()
    model = gpr.GPR(spec, seed=0)

    # LML at the default init (no optimization).
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    ys = (y - y.mean()) / y.std()
    default_theta = np.concatenate([spec.default_theta, np.array([np.log(0.1)])])
    lml_default = -model._neg_log_marginal_likelihood(default_theta, Xs, ys, 1e-6)

    result = model.fit(X, y, n_restarts=3)
    assert result.log_marginal_likelihood > lml_default, (
        "optimized LML must exceed default-init LML"
    )


def test_cross_validate_returns_metrics() -> None:
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, size=(20, 3))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=len(X))

    spec = _rbf_spec()
    cv = gpr.cross_validate(spec, X, y, n_folds=5, n_restarts=2, seed=0)

    expected_keys = {
        "cv_rmse_mean", "cv_rmse_std", "cv_mae_mean",
        "cv_mae_std", "cv_pll_mean", "cv_pll_std",
    }
    assert set(cv) == expected_keys
    for v in cv.values():
        assert np.isfinite(v), f"non-finite CV metric: {v}"
    assert cv["cv_rmse_mean"] > 0


def test_metrics_exact() -> None:
    """rmse/mae/pll must match hand-computed values on a tiny example."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.5, 2.0, 2.5])
    var = np.array([1.0, 1.0, 1.0])

    # RMSE = sqrt(mean((0.5,0,0.5)^2)) = sqrt(0.5/3)
    np.testing.assert_allclose(gpr.rmse(y_true, y_pred), np.sqrt(0.5 / 3.0))
    # MAE = mean(|0.5,0,0.5|) = 1/3
    np.testing.assert_allclose(gpr.mae(y_true, y_pred), 1.0 / 3.0)
    # PLL = mean(-0.5*log(2π) - 0.5*(y-mu)^2) with var=1
    expected = np.mean(-0.5 * np.log(2 * np.pi) - 0.5 * (y_true - y_pred) ** 2)
    np.testing.assert_allclose(gpr.predictive_log_likelihood(y_true, y_pred, var), expected)


def test_fit_requires_enough_data() -> None:
    spec = _rbf_spec()
    model = gpr.GPR(spec, seed=0)
    with pytest.raises(ValueError):
        model.fit(np.array([[0.0, 0.0]]), np.array([1.0]))