"""Tests for src/kernel_experiments.py — Coulomb fingerprint and data loading.

Why these tests exist:
  The hybrid SOAP+Coulomb kernel (§2) needs a fixed-length, permutation-
  invariant Coulomb fingerprint per structure. If the fingerprint is not
  permutation-invariant, the same physical structure with a different atom
  ordering would get a different feature vector — breaking the fundamental
  requirement that the descriptor reflect the structure, not the file layout.
  These tests pin down that property (work_plan §4.1: permutation invariance).

What each test checks and how:
  - test_coulomb_fingerprint_fixed_length: the fingerprint must always have
    exactly COULOMB_DIM entries regardless of the number of atoms, so it can
    be concatenated with the fixed-length SOAP vector.
  - test_coulomb_fingerprint_permutation_invariant: reordering the atoms in a
    structure must leave the fingerprint unchanged (up to float tolerance).
    We build a small synthetic structure, permute its atom order, and compare
    the sorted-eigenvalue fingerprints.
  - test_coulomb_fingerprint_permutation_invariant_real: same check on a real
    POSCAR file from data/structures/ (the actual data the pipeline uses).
  - test_load_training_set_shape: the training CSV must yield X of shape
    (n, n_soap) and y of shape (n,), with conf indices matching the rows.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

import kernel_experiments as ke

PROJECT_ROOT = ke.PROJECT_ROOT


def _make_structure() -> Atoms:
    """A small synthetic 4-atom structure (2 C + 2 Li) with distinct positions."""
    symbols = ["C", "C", "Li", "Li"]
    positions = [
        [0.0, 0.0, 0.0],
        [1.4, 0.0, 0.0],
        [2.8, 0.0, 0.0],
        [4.2, 0.0, 0.0],
    ]
    return Atoms(symbols=symbols, positions=positions)


def test_coulomb_fingerprint_fixed_length() -> None:
    atoms = _make_structure()
    fp = ke.coulomb_fingerprint(atoms, dim=ke.COULOMB_DIM)
    assert fp.shape == (ke.COULOMB_DIM,), (
        f"fingerprint must be fixed length {ke.COULOMB_DIM}, got {fp.shape}"
    )


def test_coulomb_fingerprint_permutation_invariant() -> None:
    atoms = _make_structure()
    fp1 = ke.coulomb_fingerprint(atoms, dim=ke.COULOMB_DIM)

    # Permute the atom order (same physical structure, different file layout).
    perm = [3, 1, 0, 2]
    permuted = Atoms(
        symbols=[atoms.get_chemical_symbols()[i] for i in perm],
        positions=[atoms.get_positions()[i] for i in perm],
    )
    fp2 = ke.coulomb_fingerprint(permuted, dim=ke.COULOMB_DIM)

    np.testing.assert_allclose(fp1, fp2, atol=1e-10)


def test_coulomb_fingerprint_permutation_invariant_real() -> None:
    """Permutation invariance on a real POSCAR from data/structures/."""
    from ase.io import read

    path = PROJECT_ROOT / "data" / "structures" / "CONTCAR_conf0"
    if not path.exists():
        pytest.skip("data/structures/CONTCAR_conf0 not present")

    atoms = read(path, format="vasp")
    fp1 = ke.coulomb_fingerprint(atoms, dim=ke.COULOMB_DIM)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(atoms))
    permuted = Atoms(
        symbols=[atoms.get_chemical_symbols()[i] for i in perm],
        positions=[atoms.get_positions()[i] for i in perm],
    )
    fp2 = ke.coulomb_fingerprint(permuted, dim=ke.COULOMB_DIM)

    np.testing.assert_allclose(fp1, fp2, atol=1e-8)


def test_load_training_set_shape() -> None:
    path = PROJECT_ROOT / "results" / "training_set.csv"
    if not path.exists():
        pytest.skip("results/training_set.csv not present")

    X, y, conf = ke.load_training_set(path)
    assert X.ndim == 2 and y.ndim == 1
    assert len(X) == len(y) == len(conf)
    assert X.shape[0] > 0
    # conf indices must be unique (one row per structure).
    assert len(np.unique(conf)) == len(conf)