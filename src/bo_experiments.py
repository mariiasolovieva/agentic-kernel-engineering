"""BO loop runner (work_plan §2.5.5).

Loads the pooled SOAP features + energies from results/training_set.csv, runs
the BO loop with EI and UCB acquisitions on the top kernel from §2, and writes
the outputs:

  - results/bo_queries.csv        — table of queried configurations
                                    (mean, variance, acquisition value).
  - results/bo_convergence.png    — best-found energy vs #BO iterations
                                    for EI and UCB.
  - results/best_config/          — best configuration artifact: the POSCAR
                                    of the lowest-predicted-mean candidate,
                                    plus a metadata CSV with its predicted
                                    mean/variance.

The candidate pool is the provided dataset (AGENTS.md: no synthetic
structures). "Querying" a candidate looks up its true energy from the data.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from bo import BayesianOptimizer, queries_to_dataframe, plot_convergence
from kernel_experiments import load_training_set
from kernels import build_kernels

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRUCTURES_DIR = PROJECT_ROOT / "data" / "structures"
RESULTS_DIR = PROJECT_ROOT / "results"
BEST_CONFIG_DIR = RESULTS_DIR / "best_config"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-csv", type=Path,
        default=RESULTS_DIR / "training_set.csv",
    )
    parser.add_argument(
        "--kernel", type=str, default="RBF",
        help="kernel name from kernels.build_kernels() to use as surrogate",
    )
    parser.add_argument(
        "--n-initial", type=int, default=5,
        help="space-filling initial design size",
    )
    parser.add_argument(
        "--n-iterations", type=int, default=10,
        help="evaluation budget (acquisition-driven queries)",
    )
    parser.add_argument(
        "--n-restarts", type=int, default=3,
        help="random restarts for GPR hyperparameter optimization",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
    )
    parser.add_argument(
        "--out-dir", type=Path, default=RESULTS_DIR,
    )
    return parser.parse_args()


def _pick_kernel(name: str, n_soap_features: int | None = None):
    specs = build_kernels(n_soap_features=n_soap_features)
    for spec in specs:
        if spec.name == name:
            return spec
    raise ValueError(f"unknown kernel '{name}'; available: {[s.name for s in specs]}")


def run_bo(args: argparse.Namespace) -> None:
    X, y, conf = load_training_set(args.training_csv)
    n_soap_features = X.shape[1]
    print(f"loaded {len(y)} structures x {n_soap_features} SOAP dims")

    if args.kernel == "Hybrid_SOAP+Coulomb":
        from kernel_experiments import load_coulomb_features, COULOMB_DIM
        X_coulomb = load_coulomb_features(conf, COULOMB_DIM)
        X = np.hstack([X, X_coulomb])
        print(f"  appended {X_coulomb.shape[1]} Coulomb features")

    spec = _pick_kernel(args.kernel, n_soap_features=n_soap_features)

    results = []
    for acq in ["EI", "UCB"]:
        opt = BayesianOptimizer(
            spec, acquisition=acq, seed=args.seed, n_restarts=args.n_restarts,
        )
        res = opt.run(
            X, y, n_initial=args.n_initial, n_iterations=args.n_iterations,
        )
        results.append(res)
        print(f"  {acq}: best-found={res.queries[-1].best_so_far:.4f} "
              f"best_candidate_idx={res.best_candidate_idx}")

    # Output 1: table of queried configurations.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = [queries_to_dataframe(res) for res in results]
    for res, df in zip(results, frames):
        df.insert(0, "acquisition", res.acquisition_name)
    pd.concat(frames, ignore_index=True).to_csv(
        args.out_dir / "bo_queries.csv", index=False
    )
    print(f"wrote {args.out_dir / 'bo_queries.csv'}")

    # Output 2: convergence plot.
    plot_convergence(results, args.out_dir / "bo_convergence.png")
    print(f"wrote {args.out_dir / 'bo_convergence.png'}")

    # Output 3: best configuration artifact (from the EI run).
    _write_best_config(results[0], conf, args.out_dir)


def _write_best_config(res, conf: np.ndarray, out_dir: Path) -> None:
    """Copy the best candidate's POSCAR and record its predicted stats."""
    best_dir = out_dir / "best_config"
    best_dir.mkdir(parents=True, exist_ok=True)

    cand_idx = res.best_candidate_idx
    conf_id = int(conf[cand_idx])
    src = STRUCTURES_DIR / f"CONTCAR_conf{conf_id}"
    if src.exists():
        shutil.copy(src, best_dir / f"best_config_conf{conf_id}.POSCAR")
    else:
        print(f"  warning: {src} not found; skipping POSCAR copy")

    pd.DataFrame([{
        "candidate_idx": cand_idx,
        "conf": conf_id,
        "predicted_mean": res.best_predicted_mean,
        "predicted_var": res.best_predicted_var,
    }]).to_csv(best_dir / "best_config_metadata.csv", index=False)
    print(f"wrote {best_dir / 'best_config_metadata.csv'}")


if __name__ == "__main__":
    run_bo(parse_args())