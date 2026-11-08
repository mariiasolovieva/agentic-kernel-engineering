"""Active learning toy example on the pooled SOAP features.

Demonstrates the active-learning loop on the provided graphite-Li dataset:

    start with n_initial=5 training points
    for each iteration:
        fit GPR on the current training set
        score the candidate pool with an acquisition function
        pick the best candidate, "query" it (oracle = look up its true
        energy from the provided CSV), add it to the training set

The "energy calculator"/oracle is deliberately trivial: it just extracts the
true energy of the chosen candidate from the provided data. This is a toy
example to study how the GPR surrogate and the acquisition function behave as
the training set grows, and to compare kernels and acquisitions.

Outputs (results/active_learning/):
  - al_queries.csv            — every query across kernels/acquisitions.
  - al_summary.csv            — per (kernel, acquisition): final RMSE on the
                                held-out pool, best-found energy, #queries.
  - al_fit_1d.png             — GPR fit along the first PCA axis of the SOAP
                                features, shown as the training set grows.
  - al_pred_vs_true.png       — predicted vs true energy on the full pool,
                                with 2-sigma bands, as training grows.
  - al_convergence_kernels.png— best-found energy vs iterations, per kernel
                                (EI acquisition).
  - al_convergence_acq.png    — best-found energy vs iterations, per
                                acquisition (best kernel).
  - al_rmse_growth.png        — held-out RMSE vs training-set size, per kernel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bo import (
    BayesianOptimizer, expected_improvement, probability_of_improvement,
    upper_confidence_bound,
)
from gpr import GPR, rmse
from kernel_experiments import load_training_set
from kernels import build_kernels

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = RESULTS_DIR / "active_learning"

ACQUISITIONS = ["EI", "PI", "UCB"]
# Kernels that operate on the single SOAP block (exclude the hybrid, which
# needs Coulomb features appended).
KERNEL_NAMES = ["RBF", "Matern52", "Matern32", "Linear", "RQ", "RBF+Linear", "RBF*Linear"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-csv", type=Path, default=RESULTS_DIR / "training_set.csv",
    )
    parser.add_argument(
        "--n-initial", type=int, default=5,
        help="initial training-set size",
    )
    parser.add_argument(
        "--n-iterations", type=int, default=10,
        help="number of active-learning queries",
    )
    parser.add_argument(
        "--n-restarts", type=int, default=3,
    )
    parser.add_argument(
        "--seed", type=int, default=0,
    )
    parser.add_argument(
        "--out-dir", type=Path, default=OUT_DIR,
    )
    return parser.parse_args()


def _pick_kernel(name: str, n_soap_features: int):
    for spec in build_kernels(n_soap_features=n_soap_features):
        if spec.name == name:
            return spec
    raise ValueError(f"unknown kernel '{name}'")


def _acquisition_fn(name: str):
    """Return (fn, kwargs) for an acquisition over a candidate pool.

    UCB has signature (mean, std, beta) and does not use best_so_far, so it
    is handled separately in the loop.
    """
    if name == "EI":
        return expected_improvement, {}
    if name == "PI":
        return probability_of_improvement, {}
    if name == "UCB":
        return upper_confidence_bound, {"beta": 2.0}
    raise ValueError(f"unknown acquisition '{name}'")


def run_active_learning(args: argparse.Namespace) -> None:
    X, y, conf = load_training_set(args.training_csv)
    n_soap = X.shape[1]
    print(f"loaded {len(y)} structures x {n_soap} SOAP dims")

    rng = np.random.default_rng(args.seed)
    # Space-filling initial design (same convention as BayesianOptimizer).
    idx = rng.permutation(len(y))
    initial_idx = idx[: args.n_initial].tolist()

    records: list[dict] = []
    summaries: list[dict] = []
    # Per (kernel, acquisition): list of (train_size, heldout_rmse).
    rmse_growth: dict[tuple[str, str], list[tuple[int, float]]] = {}

    for kname in KERNEL_NAMES:
        spec = _pick_kernel(kname, n_soap)
        for acq in ACQUISITIONS:
            train_idx = list(initial_idx)
            pool_idx = [i for i in range(len(y)) if i not in train_idx]
            best_so_far = float(np.min(y[train_idx]))
            acq_fn, acq_kw = _acquisition_fn(acq)

            growth = []
            for it in range(args.n_iterations):
                model = GPR(spec, seed=args.seed)
                gpr_result = model.fit(
                    X[train_idx], y[train_idx], n_restarts=args.n_restarts,
                )

                pool = X[pool_idx]
                mean, var = model.predict(gpr_result, pool)
                std = np.sqrt(var)
                if acq == "UCB":
                    acq_vals = acq_fn(mean, std, **acq_kw)
                else:
                    acq_vals = acq_fn(mean, std, best_so_far, **acq_kw)
                j = int(np.argmax(acq_vals))
                cand = pool_idx.pop(j)
                true_energy = float(y[cand])
                best_so_far = min(best_so_far, true_energy)
                train_idx.append(cand)

                # Held-out RMSE: all points not yet in the training set.
                held_idx = [i for i in range(len(y)) if i not in train_idx]
                if held_idx:
                    m, _ = model.predict(gpr_result, X[held_idx])
                    held_rmse = rmse(y[held_idx], m)
                else:
                    held_rmse = float("nan")
                growth.append((len(train_idx), held_rmse))

                records.append({
                    "kernel": kname,
                    "acquisition": acq,
                    "iteration": it + 1,
                    "candidate_idx": cand,
                    "conf": int(conf[cand]),
                    "predicted_mean": float(mean[j]),
                    "predicted_var": float(var[j]),
                    "acquisition_value": float(acq_vals[j]),
                    "true_energy": true_energy,
                    "best_so_far": best_so_far,
                    "train_size": len(train_idx),
                    "heldout_rmse": held_rmse,
                })

            rmse_growth[(kname, acq)] = growth
            summaries.append({
                "kernel": kname,
                "acquisition": acq,
                "final_heldout_rmse": growth[-1][1],
                "best_found": best_so_far,
                "best_candidate_idx": train_idx[int(np.argmin(y[train_idx]))],
                "n_queries": args.n_iterations,
            })
            print(f"  {kname:12s} {acq:3s}: final heldout-RMSE={growth[-1][1]:.4f} "
                  f"best-found={best_so_far:.4f}")

    # ---- write tables ----
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out_dir / "al_queries.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.out_dir / "al_summary.csv", index=False)
    print(f"wrote {args.out_dir / 'al_queries.csv'} and {args.out_dir / 'al_summary.csv'}")

    # ---- plots ----
    _plot_fit_1d(X, y, initial_idx, args)
    _plot_pred_vs_true(X, y, initial_idx, args)
    _plot_convergence_kernels(rmse_growth, args)
    _plot_convergence_acq(rmse_growth, args)
    _plot_rmse_growth(rmse_growth, args)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _fit_1d(X: np.ndarray, y: np.ndarray, train_idx: list[int],
            spec, n_restarts: int, seed: int):
    """Fit GPR and return (x_1d, mean, std) along the first PCA axis."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=1).fit(X)
    x1 = pca.transform(X)[:, 0]
    order = np.argsort(x1)
    model = GPR(spec, seed=seed)
    result = model.fit(X[train_idx], y[train_idx], n_restarts=n_restarts)
    mean, var = model.predict(result, X)
    std = np.sqrt(var)
    return x1[order], mean[order], std[order], x1[train_idx], y[train_idx]


def _plot_fit_1d(X: np.ndarray, y: np.ndarray, initial_idx: list[int],
                 args: argparse.Namespace) -> None:
    """GPR fit along the first PCA axis, shown as the training set grows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = _pick_kernel("RBF", X.shape[1])
    # Reconstruct the training-set growth for the RBF/EI run.
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(y))
    train_idx = idx[: args.n_initial].tolist()
    pool_idx = [i for i in range(len(y)) if i not in train_idx]
    best_so_far = float(np.min(y[train_idx]))

    snapshots = [list(train_idx)]
    for _ in range(args.n_iterations):
        model = GPR(spec, seed=args.seed)
        gpr_result = model.fit(X[train_idx], y[train_idx], n_restarts=args.n_restarts)
        mean, var = model.predict(gpr_result, X[pool_idx])
        std = np.sqrt(var)
        acq = expected_improvement(mean, std, best_so_far)
        j = int(np.argmax(acq))
        cand = pool_idx.pop(j)
        best_so_far = min(best_so_far, float(y[cand]))
        train_idx.append(cand)
        snapshots.append(list(train_idx))

    from sklearn.decomposition import PCA
    pca = PCA(n_components=1).fit(X)
    x1 = pca.transform(X)[:, 0]
    order = np.argsort(x1)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    show = [0, 1, 2, 4, 7, len(snapshots) - 1]
    for ax, k in zip(axes, show):
        tr = snapshots[k]
        model = GPR(spec, seed=args.seed)
        result = model.fit(X[tr], y[tr], n_restarts=args.n_restarts)
        mean, var = model.predict(result, X)
        std = np.sqrt(var)
        ax.plot(x1[order], mean[order], "b-", label="GPR mean")
        ax.fill_between(x1[order], mean[order] - 2 * std[order],
                        mean[order] + 2 * std[order], color="b", alpha=0.15,
                        label="±2σ")
        ax.scatter(x1[tr], y[tr], c="red", s=40, zorder=5, label="train")
        ax.scatter(x1, y, c="gray", s=15, alpha=0.5, label="all data")
        ax.set_title(f"train size = {len(tr)}")
        ax.set_xlabel("PCA-1")
        ax.set_ylabel("energy")
        ax.legend(fontsize=7)
    fig.suptitle("GPR fit along first PCA axis as training set grows (RBF, EI)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "al_fit_1d.png", dpi=150)
    plt.close(fig)
    print(f"wrote {args.out_dir / 'al_fit_1d.png'}")


def _plot_pred_vs_true(X: np.ndarray, y: np.ndarray, initial_idx: list[int],
                       args: argparse.Namespace) -> None:
    """Predicted vs true energy on the full pool, with 2-sigma bands."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = _pick_kernel("RBF", X.shape[1])
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(y))
    train_idx = idx[: args.n_initial].tolist()
    pool_idx = [i for i in range(len(y)) if i not in train_idx]
    best_so_far = float(np.min(y[train_idx]))

    snapshots = [list(train_idx)]
    for _ in range(args.n_iterations):
        model = GPR(spec, seed=args.seed)
        gpr_result = model.fit(X[train_idx], y[train_idx], n_restarts=args.n_restarts)
        mean, var = model.predict(gpr_result, X[pool_idx])
        std = np.sqrt(var)
        acq = expected_improvement(mean, std, best_so_far)
        j = int(np.argmax(acq))
        cand = pool_idx.pop(j)
        best_so_far = min(best_so_far, float(y[cand]))
        train_idx.append(cand)
        snapshots.append(list(train_idx))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    show = [0, 1, 2, 4, 7, len(snapshots) - 1]
    lims = (y.min() - 0.01, y.max() + 0.01)
    for ax, k in zip(axes, show):
        tr = snapshots[k]
        model = GPR(spec, seed=args.seed)
        result = model.fit(X[tr], y[tr], n_restarts=args.n_restarts)
        mean, var = model.predict(result, X)
        std = np.sqrt(var)
        ax.errorbar(y, mean, yerr=2 * std, fmt="o", ms=4, capsize=2,
                    alpha=0.7, label="pred ±2σ")
        ax.plot(lims, lims, "k--", lw=1, label="y = x̂")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(f"train size = {len(tr)}")
        ax.set_xlabel("true energy")
        ax.set_ylabel("predicted energy")
        ax.legend(fontsize=7)
    fig.suptitle("Predicted vs true energy as training set grows (RBF, EI)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "al_pred_vs_true.png", dpi=150)
    plt.close(fig)
    print(f"wrote {args.out_dir / 'al_pred_vs_true.png'}")


def _plot_convergence_kernels(rmse_growth: dict, args: argparse.Namespace) -> None:
    """Best-found energy vs iterations, per kernel (EI acquisition)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reconstruct best-found traces from al_queries.csv.
    df = pd.read_csv(args.out_dir / "al_queries.csv")
    ei = df[df["acquisition"] == "EI"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for kname in KERNEL_NAMES:
        sub = ei[ei["kernel"] == kname]
        ax.plot(sub["iteration"], sub["best_so_far"], marker="o",
                label=kname)
    ax.set_xlabel("active-learning iteration")
    ax.set_ylabel("best-found energy")
    ax.set_title("Best-found energy vs iterations, per kernel (EI)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "al_convergence_kernels.png", dpi=150)
    plt.close(fig)
    print(f"wrote {args.out_dir / 'al_convergence_kernels.png'}")


def _plot_convergence_acq(rmse_growth: dict, args: argparse.Namespace) -> None:
    """Best-found energy vs iterations, per acquisition (best kernel)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(args.out_dir / "al_queries.csv")
    # Best kernel = lowest final held-out RMSE averaged over acquisitions.
    summ = pd.read_csv(args.out_dir / "al_summary.csv")
    best_kernel = summ.groupby("kernel")["final_heldout_rmse"].mean().idxmin()

    fig, ax = plt.subplots(figsize=(9, 5))
    for acq in ACQUISITIONS:
        sub = df[(df["kernel"] == best_kernel) & (df["acquisition"] == acq)]
        ax.plot(sub["iteration"], sub["best_so_far"], marker="o", label=acq)
    ax.set_xlabel("active-learning iteration")
    ax.set_ylabel("best-found energy")
    ax.set_title(f"Best-found energy vs iterations, per acquisition ({best_kernel})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "al_convergence_acq.png", dpi=150)
    plt.close(fig)
    print(f"wrote {args.out_dir / 'al_convergence_acq.png'}")


def _plot_rmse_growth(rmse_growth: dict, args: argparse.Namespace) -> None:
    """Held-out RMSE vs training-set size, per kernel (EI)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    for kname in KERNEL_NAMES:
        growth = rmse_growth[(kname, "EI")]
        sizes = [g[0] for g in growth]
        rmses = [g[1] for g in growth]
        ax.plot(sizes, rmses, marker="o", label=kname)
    ax.set_xlabel("training-set size")
    ax.set_ylabel("held-out RMSE")
    ax.set_title("Held-out RMSE vs training-set size, per kernel (EI)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "al_rmse_growth.png", dpi=150)
    plt.close(fig)
    print(f"wrote {args.out_dir / 'al_rmse_growth.png'}")


if __name__ == "__main__":
    run_active_learning(parse_args())