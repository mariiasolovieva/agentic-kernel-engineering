"""Generate candidate Li configurations and encode them with average SOAP.

Adapts the config-generation logic from the old pipeline
(bo._generate_candidates + _filter_candidates_by_all + generate_configs.py)
to the new SOAP-based pipeline.

The old pipeline worked directly on cartesian Li coordinates: it sampled
random fractional coordinates in the cell, filtered them by minimum distance
to the host atoms (rmin) and between inserted atoms (rmin_insrt), and scored
the resulting coordinate vectors with the acquisition function.

The new pipeline encodes each structure with an average-SOAP vector (see
soap_features.average_soap_vector). To bridge the two, this module:

  1. samples candidate Li positions in the cell (same as the old code),
  2. filters them by the same distance constraints,
  3. builds an ASE Atoms (host C sublattice + the Li positions),
  4. encodes each candidate with the average-SOAP vector over its Li atoms.

The returned (coordinates, soap_vectors) pair lets the active-learning loop
score candidates in SOAP space (via the GPR surrogate) and, once a candidate
is chosen, write its actual coordinates to a POSCAR for VASP evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atom, Atoms
from ase.geometry import find_mic
from dscribe.descriptors import SOAP

from soap_features import average_soap_vector, SPECIES


@dataclass
class Candidate:
    """One candidate configuration: Li positions and their SOAP encoding."""
    positions: np.ndarray      # (k, 3) cartesian Li positions
    soap: np.ndarray           # (n_soap,) average-SOAP vector over the Li atoms


def min_image_distance(a: np.ndarray, b: np.ndarray, cell: np.ndarray) -> float:
    """Minimum-image distance between two points under periodic boundary
    conditions (adapts BayesianOptimization.min_image_distance)."""
    delta = np.asarray(b) - np.asarray(a)
    delta, _ = find_mic(delta, cell)
    return float(np.linalg.norm(delta))


def _min_distance_to_host(point: np.ndarray, host_positions: np.ndarray,
                          cell: np.ndarray) -> float:
    """Minimum distance from a point to any host atom (PBC-aware)."""
    dists = [min_image_distance(atom, point, cell) for atom in host_positions]
    return float(np.min(dists))


def _min_distance_within_set(points: list[np.ndarray], new_point: np.ndarray,
                             cell: np.ndarray) -> float:
    """Minimum distance from new_point to any point already in `points`."""
    if not points:
        return float("inf")
    dists = [min_image_distance(p, new_point, cell) for p in points]
    return float(np.min(dists))


def generate_candidate_positions(
    host_positions: np.ndarray,
    cell: np.ndarray,
    k: int,
    n_candidates: int = 500,
    rmin: float = 1.45,
    rmin_insrt: float = 1.34,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample k-atom Li configurations in the cell, filtered by distances.

    Adapts bo._generate_candidates + _filter_candidates_by_all and
    generate_configs.generate_n_configs. Returns an array of shape
    (n_valid, k, 3) of cartesian Li positions that satisfy:
      - every Li atom is farther than rmin from every host atom,
      - every pair of Li atoms in a configuration is farther than rmin_insrt.

    Parameters
    ----------
    host_positions : (n_host, 3) cartesian host (C) positions.
    cell : (3, 3) cell vectors (rprimd).
    k : number of Li atoms per configuration.
    n_candidates : number of random k-atom configurations to sample before
        filtering (the old code's n_candidates).
    rmin : minimum Li-host distance (sum of C atomic radius + Li ionic radius).
    rmin_insrt : minimum Li-Li distance (doubled Li ionic radius).
    rng : numpy Generator for reproducibility.

    Returns
    -------
    (n_valid, k, 3) array of valid Li positions.
    """
    if rng is None:
        rng = np.random.default_rng()
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    # Sample a pool of candidate single-atom positions (fractional -> cartesian),
    # filtered by the Li-host distance. This mirrors the old _generate_candidates
    # + _filter_candidates_by_host.
    frac = rng.uniform(0.0, 1.0, size=(n_candidates, 3))
    pool = frac @ cell  # (n_candidates, 3)
    pool = np.asarray([
        p for p in pool
        if _min_distance_to_host(p, host_positions, cell) > rmin
    ])
    if len(pool) == 0:
        raise RuntimeError(
            "no candidate Li positions after host-distance filtering; increase "
            "n_candidates or loosen rmin"
        )

    # Greedily build k-atom configurations from the pool, adding a point only
    # if it is farther than rmin_insrt from every already-selected point. This
    # adapts generate_configs.generate_n_configs, which is far more effective
    # for multi-atom configs than sampling k independent atoms and rejecting
    # the whole config when any pair is too close.
    valid: list[np.ndarray] = []
    max_attempts_per_config = 50
    for _ in range(n_candidates):
        found = False
        for _attempt in range(max_attempts_per_config):
            rng.shuffle(pool)
            selected: list[np.ndarray] = []
            for point in pool:
                if _min_distance_within_set(selected, point, cell) > rmin_insrt:
                    selected.append(point)
                    if len(selected) == k:
                        break
            if len(selected) == k:
                valid.append(np.asarray(selected))
                found = True
                break
        if not found:
            break  # pool exhausted; stop building configs

    if not valid:
        raise RuntimeError(
            "no valid candidate configurations after filtering; increase "
            "n_candidates or loosen rmin / rmin_insrt"
        )
    return np.asarray(valid)


def encode_candidates(
    positions: np.ndarray,
    host_atoms: Atoms,
    soap: SOAP,
) -> list[Candidate]:
    """Encode candidate Li positions with the average-SOAP vector.

    For each (k, 3) block of Li positions, builds an Atoms = host + Li and
    computes the average-SOAP vector over the Li atoms (same encoding as the
    training set, see soap_features.average_soap_vector).

    Parameters
    ----------
    positions : (n_valid, k, 3) cartesian Li positions.
    host_atoms : ASE Atoms of the host (C) sublattice.
    soap : configured SOAP descriptor (must match the training-set encoding).

    Returns
    -------
    list of Candidate, one per valid configuration.
    """
    candidates: list[Candidate] = []
    for config in positions:
        atoms = host_atoms.copy()
        for pos in config:
            atoms.append(Atom("Li", position=pos))
        atoms.wrap()
        vec = average_soap_vector(atoms, soap)
        candidates.append(Candidate(positions=config, soap=vec))
    return candidates


def build_soap_descriptor(rcut: float = 5.0, nmax: int = 4, lmax: int = 3) -> SOAP:
    """SOAP descriptor matching the training-set encoding (soap_features.py)."""
    return SOAP(
        species=SPECIES,
        periodic=True,
        r_cut=rcut,
        n_max=nmax,
        l_max=lmax,
        average="off",  # per-atom vectors; pooled manually over Li only
        sparse=False,
    )