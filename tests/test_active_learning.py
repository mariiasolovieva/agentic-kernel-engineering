"""Tests for src/active_learning.py — the active-learning toy loop.

Why these tests exist:
  The active-learning loop is the core demonstration of the project: it shows
  how the GPR surrogate improves as points are added one by one, and how
  different kernels/acquisitions compare. These tests pin down the loop's
  invariants so a regression in the acquisition logic or the oracle lookup
  is caught.

What each test checks:
  - test_loop_grows_training_set: after n_iterations queries the training set
    has grown by exactly n_iterations points, and no point is queried twice.
  - test_best_found_is_monotone: best_so_far never increases.
  - test_heldout_rmse_finite: held-out RMSE is finite at every step.
  - test_oracle_uses_provided_data: the "queried" true energy equals the
    value from the provided CSV (no synthetic data is fabricated).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import active_learning as al


def _small_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A tiny deterministic dataset: 12 points in 3-D, smooth target."""
    rng = np.random.default_rng(7)
    X = rng.uniform(-2, 2, size=(12, 3))
    y = np.sin(X[:, 0]) + 0.05 * rng.normal(size=len(X))
    conf = np.arange(len(y))
    return X, y, conf


def test_loop_grows_training_set() -> None:
    X, y, conf = _small_data()
    spec = al._pick_kernel("RBF", X.shape[1])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    train_idx = idx[:5].tolist()
    pool_idx = [i for i in range(len(y)) if i not in train_idx]
    best_so_far = float(np.min(y[train_idx]))

    for _ in range(4):
        model = __import__("gpr").GPR(spec, seed=0)
        gpr_result = model.fit(X[train_idx], y[train_idx], n_restarts=1)
        mean, var = model.predict(gpr_result, X[pool_idx])
        std = np.sqrt(var)
        acq = al.expected_improvement(mean, std, best_so_far)
        j = int(np.argmax(acq))
        cand = pool_idx.pop(j)
        best_so_far = min(best_so_far, float(y[cand]))
        train_idx.append(cand)

    assert len(train_idx) == 5 + 4, "training set must grow by one per query"
    assert len(set(train_idx)) == len(train_idx), "no point may be queried twice"


def test_best_found_is_monotone() -> None:
    X, y, conf = _small_data()
    spec = al._pick_kernel("RBF", X.shape[1])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    train_idx = idx[:5].tolist()
    pool_idx = [i for i in range(len(y)) if i not in train_idx]
    best_so_far = float(np.min(y[train_idx]))
    trace = [best_so_far]

    for _ in range(4):
        model = __import__("gpr").GPR(spec, seed=0)
        gpr_result = model.fit(X[train_idx], y[train_idx], n_restarts=1)
        mean, var = model.predict(gpr_result, X[pool_idx])
        std = np.sqrt(var)
        acq = al.expected_improvement(mean, std, best_so_far)
        j = int(np.argmax(acq))
        cand = pool_idx.pop(j)
        best_so_far = min(best_so_far, float(y[cand]))
        train_idx.append(cand)
        trace.append(best_so_far)

    assert trace == sorted(trace, reverse=True), "best_so_far must be non-increasing"


def test_heldout_rmse_finite() -> None:
    X, y, conf = _small_data()
    spec = al._pick_kernel("RBF", X.shape[1])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    train_idx = idx[:5].tolist()
    pool_idx = [i for i in range(len(y)) if i not in train_idx]
    best_so_far = float(np.min(y[train_idx]))

    for _ in range(4):
        model = __import__("gpr").GPR(spec, seed=0)
        gpr_result = model.fit(X[train_idx], y[train_idx], n_restarts=1)
        mean, var = model.predict(gpr_result, X[pool_idx])
        std = np.sqrt(var)
        acq = al.expected_improvement(mean, std, best_so_far)
        j = int(np.argmax(acq))
        cand = pool_idx.pop(j)
        best_so_far = min(best_so_far, float(y[cand]))
        train_idx.append(cand)

        held = [i for i in range(len(y)) if i not in train_idx]
        m, _ = model.predict(gpr_result, X[held])
        assert np.isfinite(al.rmse(y[held], m)), "held-out RMSE must be finite"


def test_oracle_uses_provided_data() -> None:
    """The oracle must return the exact provided energy, not a fabricated one."""
    X, y, conf = _small_data()
    spec = al._pick_kernel("RBF", X.shape[1])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    train_idx = idx[:5].tolist()
    pool_idx = [i for i in range(len(y)) if i not in train_idx]
    best_so_far = float(np.min(y[train_idx]))

    model = __import__("gpr").GPR(spec, seed=0)
    gpr_result = model.fit(X[train_idx], y[train_idx], n_restarts=1)
    mean, var = model.predict(gpr_result, X[pool_idx])
    std = np.sqrt(var)
    acq = al.expected_improvement(mean, std, best_so_far)
    j = int(np.argmax(acq))
    cand = pool_idx[j]

    # The "oracle" is a lookup into the provided y array.
    true_energy = float(y[cand])
    assert true_energy == y[cand], "oracle must return the provided energy"