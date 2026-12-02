"""Active-learning loop for the "battle" (production) setting.

Adapts the old pipeline's al_run_example.py to the new SOAP-based pipeline.

The old pipeline encoded each configuration by the cartesian coordinates of
its Li atoms and scored candidate configurations directly in that coordinate
space. The new pipeline encodes each structure with an average-SOAP vector
(soap_features.average_soap_vector) and trains the GPR surrogate on those
vectors.

The key adaptation: to propose a NEW configuration for VASP evaluation, we
cannot just pick a row from the provided dataset (as the toy active_learning.py
does). Instead we must:

  1. generate candidate Li configurations in the cell (config_generator),
  2. encode each candidate with the average-SOAP vector,
  3. score the candidates with the acquisition function using the GPR
     surrogate in SOAP space,
  4. pick the best candidate, build an ASE Atoms (host C + Li), and write it
     to a POSCAR for VASP,
  5. run VASP to get the total energy, compute the intercalation energy
     y_new = (E_total - E_host - k*E_int) / k,
  6. append the candidate's SOAP vector + y_new to the training set, refit
     the GPR, and repeat.

This is the "battle" version: it actually generates new configurations and
evaluates them with VASP, rather than looking up energies from the provided
dataset.

NOTE: this script requires VASP (via ASE's Vasp calculator) and is meant to be
run on a cluster (see active_learning_battle.run). It will not run on a local
laptop without VASP.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atom, Atoms
from ase.io import read

from bo import expected_improvement
from config_generator import (
    build_soap_descriptor, encode_candidates, generate_candidate_positions,
)
from gpr import GPR
from kernel_experiments import load_training_set
from kernels import build_kernels

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRUCTURES_DIR = PROJECT_ROOT / "data" / "structures"
TRAINING_CSV = PROJECT_ROOT / "results" / "training_set.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
BATTLE_DIR = RESULTS_DIR / "active_learning_battle"

# Number of Li atoms per configuration (from the CONTCAR species line "C Li",
# counts "48 8"). All provided structures share this.
N_LI = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-csv", type=Path, default=TRAINING_CSV,
        help="training set CSV (SOAP vectors + energies) from soap_features.py",
    )
    parser.add_argument(
        "--host-file", type=Path, default=None,
        help="POSCAR of the host (C) sublattice. Default: extract the C atoms "
             "from CONTCAR_conf0.",
    )
    parser.add_argument(
        "--kernel", type=str, default="RBF",
        help="kernel name from kernels.build_kernels()",
    )
    parser.add_argument(
        "--n-iterations", type=int, default=10,
        help="number of active-learning (VASP) iterations",
    )
    parser.add_argument(
        "--n-candidates", type=int, default=500,
        help="number of random candidate configurations to sample per iteration",
    )
    parser.add_argument(
        "--rmin", type=float, default=1.45,
        help="minimum Li-host distance (Angstrom)",
    )
    parser.add_argument(
        "--rmin-insrt", type=float, default=1.34,
        help="minimum Li-Li distance (Angstrom)",
    )
    parser.add_argument(
        "--host-energy", type=float, required=True,
        help="energy of the bare host (eV), for y_new computation",
    )
    parser.add_argument(
        "--int-atom-energy", type=float, required=True,
        help="reference energy of one isolated Li atom (eV), for y_new",
    )
    parser.add_argument(
        "--n-restarts", type=int, default=3,
        help="random restarts for GPR hyperparameter optimization",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
    )
    parser.add_argument(
        "--out-dir", type=Path, default=BATTLE_DIR,
    )
    return parser.parse_args()


def _pick_kernel(name: str, n_soap_features: int):
    for spec in build_kernels(n_soap_features=n_soap_features):
        if spec.name == name:
            return spec
    raise ValueError(f"unknown kernel '{name}'")


def _load_host(host_file: Path | None) -> Atoms:
    """Load the host (C) sublattice.

    If host_file is given, read it as a POSCAR. Otherwise extract the C atoms
    from CONTCAR_conf0 (all provided structures share the same C sublattice).
    """
    if host_file is not None:
        host = read(host_file, format="vasp")
        if not np.any(host.pbc):
            host.pbc = True
        return host
    ref = read(STRUCTURES_DIR / "CONTCAR_conf0", format="vasp")
    syms = ref.get_chemical_symbols()
    c_idx = [i for i, s in enumerate(syms) if s == "C"]
    host = ref[c_idx]
    host.pbc = True
    return host


def _compute_y(total_energy: float, host_energy: float,
               int_atom_energy: float, k: int) -> float:
    """Intercalation energy per inserted atom (adapts old compute_y)."""
    return (total_energy - host_energy - k * int_atom_energy) / k


def _write_poscar(atoms: Atoms, out_path: Path) -> None:
    """Write the candidate structure to a POSCAR for VASP."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atoms.write(out_path, format="vasp")
    logging.info(f"wrote POSCAR for VASP: {out_path}")


def run_battle(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    X, y, conf = load_training_set(args.training_csv)
    n_soap = X.shape[1]
    logging.info(f"loaded {len(y)} training structures x {n_soap} SOAP dims")

    host = _load_host(args.host_file)
    host_positions = host.get_positions()
    rprimd = host.get_cell()
    logging.info(f"host: {len(host_positions)} C atoms, cell=\n{rprimd}")

    spec = _pick_kernel(args.kernel, n_soap)
    soap = build_soap_descriptor()
    rng = np.random.default_rng(args.seed)

    # Initial GPR fit on the provided training set.
    model = GPR(spec, seed=args.seed)
    gpr_result = model.fit(X, y, n_restarts=args.n_restarts)
    logging.info(f"initial GPR fit: LML={gpr_result.log_marginal_likelihood:.2f}")

    X_train = X.copy()
    y_train = y.copy()
    best_energy = float(np.min(y_train))
    records: list[dict] = []

    for iteration in range(args.n_iterations):
        logging.info(f"Iteration {iteration + 1}/{args.n_iterations}")

        # 1. Generate candidate Li configurations and encode them with SOAP.
        positions = generate_candidate_positions(
            host_positions, rprimd, k=N_LI,
            n_candidates=args.n_candidates,
            rmin=args.rmin, rmin_insrt=args.rmin_insrt, rng=rng,
        )
        candidates = encode_candidates(positions, host, soap)
        logging.info(f"generated {len(candidates)} valid candidate configurations")

        # 2. Score candidates with EI using the GPR surrogate in SOAP space.
        X_cand = np.vstack([c.soap for c in candidates])
        mean, var = model.predict(gpr_result, X_cand)
        std = np.sqrt(var)
        acq = expected_improvement(mean, std, best_energy)
        j = int(np.argmax(acq))
        chosen = candidates[j]
        logging.info(
            f"chosen candidate {j}: EI={acq[j]:.4f}, "
            f"predicted mean={mean[j]:.4f}, std={std[j]:.4f}"
        )

        # 3. Build the structure and write a POSCAR for VASP.
        atoms = host.copy()
        for pos in chosen.positions:
            atoms.append(Atom("Li", position=pos))
        atoms.wrap()
        calc_dir = args.out_dir / f"calc_iter{iteration + 1:03d}"
        calc_dir.mkdir(parents=True, exist_ok=True)
        poscar_path = calc_dir / "POSCAR"
        _write_poscar(atoms, poscar_path)

        # 4. Run VASP to get the total energy.
        from ase.calculators.vasp import Vasp
        vasp_params = {
            "xc": "PBE", "algo": "Normal", "ediff": 1e-5, "ediffg": -0.025,
            "enaug": 700.0, "encut": 400, "ibrion": 2, "isif": 2,
            "ismear": 0, "ispin": 1, "istart": 0, "isym": 0, "ivdw": 12,
            "kgamma": True, "lplane": True, "lreal": "Auto", "nbands": 148,
            "nelm": 50, "npar": 1, "nsw": 1, "potim": 0.25, "prec": "Normal",
            "sigma": 0.1,
        }
        atoms.calc = Vasp(directory=str(calc_dir), **vasp_params, kpts=(4, 6, 5))
        try:
            total_energy = atoms.get_potential_energy()
        except Exception as exc:  # VASP failure: skip this candidate
            logging.error(f"VASP calculation for {calc_dir} failed: {exc}")
            continue

        # 5. Compute intercalation energy and append to the training set.
        y_new = _compute_y(total_energy, args.host_energy,
                           args.int_atom_energy, N_LI)
        X_train = np.vstack([X_train, chosen.soap.reshape(1, -1)])
        y_train = np.append(y_train, y_new)
        best_energy = min(best_energy, y_new)

        records.append({
            "iteration": iteration + 1,
            "calc_dir": str(calc_dir),
            "predicted_mean": float(mean[j]),
            "predicted_var": float(var[j]),
            "acquisition_value": float(acq[j]),
            "total_energy": total_energy,
            "intercalation_energy": y_new,
            "best_so_far": best_energy,
        })
        logging.info(
            f"iteration {iteration + 1}: y_new={y_new:.6f} eV, "
            f"best={best_energy:.6f} eV"
        )

        # 6. Refit the GPR on the augmented training set.
        model = GPR(spec, seed=args.seed)
        gpr_result = model.fit(X_train, y_train, n_restarts=args.n_restarts)

    # Write the query log.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out_dir / "battle_queries.csv", index=False)
    logging.info(f"wrote {args.out_dir / 'battle_queries.csv'}")
    logging.info(f"active learning done. best energy = {best_energy:.6f} eV")


if __name__ == "__main__":
    run_battle(parse_args())