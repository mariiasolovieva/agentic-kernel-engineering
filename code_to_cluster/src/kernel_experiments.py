"""Kernel selection experiments (work_plan.md §2).

Compares candidate kernels on the pooled SOAP feature vectors from
results/training_set.csv (produced by soap_features.py) against the provided
intercalation energies.

Protocol (work_plan §2):
  - Train GPR on pooled vectors; targets = provided energies.
  - Compare via: (a) 5-fold CV RMSE/MAE; (b) test-set log marginal likelihood;
    (c) predictive log-likelihood (calibration).
  - Hyperparameters via marginal-likelihood maximization with random restarts.

Outputs (results/):
  - kernels_comparison.csv  — per kernel: CV-RMSE, CV-MAE, test log-marginal
                              likelihood, #hyperparams, fit time.
  - hyperparams.csv         — optimized lengthscale/variance/noise/δ per kernel.
  - kernel_cv_rmse.png      — bar chart of CV-RMSE per kernel (with error bars).
  - kernel_matrix.png       — heatmap of the average-SOAP similarity matrix.

The hybrid SOAP+Coulomb kernel additionally needs Coulomb fingerprints per
structure, computed from the POSCAR files in data/structures/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

from kernels import build_kernels
from gpr import GPR, cross_validate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRUCTURES_DIR = PROJECT_ROOT / "data" / "structures"
TRAINING_CSV = PROJECT_ROOT / "results" / "training_set.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

# Fixed Coulomb fingerprint dimension (sorted eigenvalues of the Coulomb
# matrix, padded/truncated). All provided structures share the same atom
# count, but we keep a fixed dim for robustness to variable N.
COULOMB_DIM = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-csv", type=Path, default=TRAINING_CSV,
        help="training set CSV from soap_features.py",
    )
    parser.add_argument(
        "--n-folds", type=int, default=5, help="CV folds",
    )
    parser.add_argument(
        "--n-restarts", type=int, default=3,
        help="random restarts for marginal-likelihood optimization",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="random seed",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=RESULTS_DIR,
        help="directory for output tables and plots",
    )
    return parser.parse_args()


def load_training_set(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load pooled SOAP features and energies from the training CSV.

    Returns (X_soap, y, conf_indices).
    """
    df = pd.read_csv(path)
    conf = df["conf"].to_numpy()
    y = df["int_ens"].to_numpy()
    soap_cols = [c for c in df.columns if c.startswith("soap_")]
    X = df[soap_cols].to_numpy(dtype=float)
    return X, y, conf


def coulomb_fingerprint(atoms, dim: int = COULOMB_DIM) -> np.ndarray:
    """Fixed-length Coulomb fingerprint of a structure.

    Builds the Coulomb matrix C_ij = 1/|r_i - r_j| (off-diagonal) and returns
    its sorted eigenvalues, padded/truncated to `dim`. Sorted eigenvalues give
    a permutation-invariant, fixed-length descriptor (Coulomb-matrix style).
    """
    pos = atoms.get_positions()
    n = len(pos)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pos[i] - pos[j])
            if d > 1e-8:
                C[i, j] = 1.0 / d
                C[j, i] = 1.0 / d
    eig = np.sort(np.linalg.eigvalsh(C))[::-1]  # descending
    out = np.zeros(dim)
    k = min(dim, len(eig))
    out[:k] = eig[:k]
    return out


def load_coulomb_features(conf_indices: np.ndarray, dim: int) -> np.ndarray:
    """Coulomb fingerprints for the given conf indices, from POSCAR files."""
    feats = []
    for conf in conf_indices:
        path = STRUCTURES_DIR / f"CONTCAR_conf{conf}"
        if not path.exists():
            raise FileNotFoundError(f"missing structure for conf {conf}: {path}")
        atoms = read(path, format="vasp")
        feats.append(coulomb_fingerprint(atoms, dim))
    return np.asarray(feats)


def run_experiments(args: argparse.Namespace) -> None:
    X_soap, y, conf = load_training_set(args.training_csv)
    print(f"loaded {len(y)} structures x {X_soap.shape[1]} SOAP dims")

    # Coulomb features only needed for the hybrid kernel.
    X_coulomb = load_coulomb_features(conf, COULOMB_DIM)
    print(f"computed Coulomb fingerprints: {X_coulomb.shape}")

    specs = build_kernels(n_soap_features=X_soap.shape[1])
    rows: list[dict] = []
    hyper_rows: list[dict] = []

    for spec in specs:
        # The hybrid kernel consumes both SOAP and Coulomb features.
        if spec.name == "Hybrid_SOAP+Coulomb":
            X = np.hstack([X_soap, X_coulomb])
        else:
            X = X_soap

        t0 = time.time()
        cv = cross_validate(
            spec, X, y, n_folds=args.n_folds,
            n_restarts=args.n_restarts, seed=args.seed,
        )
        fit_time = time.time() - t0

        # Full-data fit for the log marginal likelihood and hyperparams table.
        gpr = GPR(spec, seed=args.seed)
        result = gpr.fit(X, y, n_restarts=args.n_restarts)

        rows.append({
            "kernel": spec.name,
            "cv_rmse_mean": cv["cv_rmse_mean"],
            "cv_rmse_std": cv["cv_rmse_std"],
            "cv_mae_mean": cv["cv_mae_mean"],
            "cv_mae_std": cv["cv_mae_std"],
            "cv_pll_mean": cv["cv_pll_mean"],
            "cv_pll_std": cv["cv_pll_std"],
            "log_marginal_likelihood": result.log_marginal_likelihood,
            "n_hyperparams": spec.n_params + 1,  # + noise
            "fit_time_s": fit_time,
        })
        hyper_rows.append({
            "kernel": spec.name,
            "theta": "[" + ", ".join(f"{v:.4f}" for v in result.theta) + "]",
            "noise_var": result.noise_var,
            "log_marginal_likelihood": result.log_marginal_likelihood,
        })
        print(f"  {spec.name}: CV-RMSE={cv['cv_rmse_mean']:.4f} "
              f"(+/-{cv['cv_rmse_std']:.4f}), LML={result.log_marginal_likelihood:.2f}")

    # Write tables.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comp = pd.DataFrame(rows).sort_values("cv_rmse_mean")
    comp.to_csv(args.out_dir / "kernels_comparison.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(args.out_dir / "hyperparams.csv", index=False)
    print(f"wrote {args.out_dir / 'kernels_comparison.csv'} and "
          f"{args.out_dir / 'hyperparams.csv'}")

    # Plots.
    _plot_kernel_cv_rmse(comp, args.out_dir)
    _plot_kernel_matrix(X_soap, args.out_dir)


def _plot_kernel_cv_rmse(comp: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = comp["kernel"].tolist()
    means = comp["cv_rmse_mean"].tolist()
    stds = comp["cv_rmse_std"].tolist()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(names, means, yerr=stds, capsize=4)
    ax.set_ylabel("5-fold CV RMSE")
    ax.set_title("Kernel comparison: CV-RMSE (lower is better)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / "kernel_cv_rmse.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out_dir / 'kernel_cv_rmse.png'}")


def _plot_kernel_matrix(X_soap: np.ndarray, out_dir: Path) -> None:
    """Heatmap of the average-SOAP similarity matrix (Shuaib p.5-6)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Normalized RBF similarity (self-similarity = 1).
    d2 = np.sum((X_soap[:, None, :] - X_soap[None, :, :]) ** 2, axis=2)
    scale = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    K = np.exp(-d2 / (2.0 * scale))

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(K, cmap="viridis")
    ax.set_title("Average-SOAP similarity matrix")
    ax.set_xlabel("structure")
    ax.set_ylabel("structure")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "kernel_matrix.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out_dir / 'kernel_matrix.png'}")


if __name__ == "__main__":
    run_experiments(parse_args())