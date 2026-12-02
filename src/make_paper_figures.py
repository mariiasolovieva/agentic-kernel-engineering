"""Generate the figures used in paper/template.tex.

All figures are built from the provided data only:
  - results_paper/training_set.csv          (25 x 144 pooled SOAP vectors + energies)
  - data/structures/CONTCAR_conf0           (per-atom SOAP of the 8 Li atoms)
  - results_paper/best_config/best_config_conf0.POSCAR  (best configuration)

Output: results_paper/figures/*.pdf (vector, for LaTeX).

Usage:
    python src/make_paper_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read
from dscribe.descriptors import SOAP
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = PROJECT_ROOT / "results_paper" / "training_set.csv"
CONF0 = PROJECT_ROOT / "data" / "structures" / "CONTCAR_conf0"
BEST = PROJECT_ROOT / "results_paper" / "best_config" / "best_config_conf0.POSCAR"
OUT = PROJECT_ROOT / "results_paper" / "figures"

SPECIES = ["C", "Li"]
RCUT, NMAX, LMAX = 5.0, 4, 3

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C_COLOR = "#8c8c8c"
LI_COLOR = "#2a9d5c"


def load_training() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(TRAIN_CSV)
    X = df.filter(like="soap_").to_numpy()
    y = df["int_ens"].to_numpy()
    conf = df["conf"].to_numpy()
    return X, y, conf


def per_atom_soap_conf0() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-atom SOAP vectors of the 8 Li atoms in CONTCAR_conf0."""
    atoms = read(CONF0, format="vasp")
    soap = SOAP(species=SPECIES, periodic=True, r_cut=RCUT,
                n_max=NMAX, l_max=LMAX, average="off", sparse=False)
    li = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "Li"]
    return atoms, np.array(li), soap.create(atoms, centers=li)


def fig_soap() -> None:
    atoms, li, per_atom = per_atom_soap_conf0()
    X, y, conf = load_training()

    fig = plt.figure(figsize=(7.0, 2.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15], wspace=0.45)

    # (a) local environment of one Li atom, projected on the plane of largest variance
    ax = fig.add_subplot(gs[0, 0])
    center = li[0]
    d = atoms.get_distances(center, range(len(atoms)), mic=True)
    vec = atoms.get_distances(center, range(len(atoms)), mic=True, vector=True)
    mask = (d > 1e-6) & (d < RCUT)
    nb, nbv = d[mask], vec[mask]
    sym = np.array(atoms.get_chemical_symbols())[mask]
    p2 = PCA(n_components=2).fit(nbv)
    proj = p2.transform(nbv)
    for s, c in (("C", C_COLOR), ("Li", LI_COLOR)):
        sel = sym == s
        ax.scatter(proj[sel, 0], proj[sel, 1], s=18 if s == "C" else 26,
                   c=c, edgecolors="k", linewidths=0.3, label=s, zorder=3)
    ax.scatter([0], [0], s=60, c=LI_COLOR, edgecolors="k", linewidths=0.6,
               marker="*", zorder=4)
    ax.add_patch(plt.Circle((0, 0), RCUT, fill=False, ls="--", lw=0.7, color="k"))
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x'$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$y'$ ($\mathrm{\AA}$)")
    ax.set_title(r"(a) Li environment, $r_{\rm cut}=5\,\mathrm{\AA}$")
    ax.legend(loc="upper right", frameon=False, handletextpad=0.2)

    # (b) per-atom SOAP vectors of the 8 Li atoms
    ax = fig.add_subplot(gs[0, 1])
    vmax = np.percentile(np.abs(per_atom), 99)
    im = ax.imshow(per_atom, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    ax.set_xlabel("SOAP component")
    ax.set_ylabel("Li atom")
    ax.set_title(r"(b) per-atom $\mathbf{p}_i$ (8$\times$144)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # (c) pooled vectors for all structures, rows sorted by energy
    ax = fig.add_subplot(gs[0, 2])
    order = np.argsort(y)
    vmax = np.percentile(np.abs(X), 99)
    im = ax.imshow(X[order], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    ax.set_xlabel("SOAP component")
    ax.set_ylabel("structure (sorted by $y$)")
    ax.set_title(r"(c) pooled $\mathbf{x}(A)$ (25$\times$144)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.savefig(OUT / "fig_soap.pdf")
    plt.close(fig)


def fig_dataset() -> None:
    X, y, conf = load_training()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6),
                             gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.35})

    # (a) PCA of the pooled SOAP vectors, coloured by intercalation energy
    ax = axes[0]
    Z = PCA(n_components=2).fit_transform(X)
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="viridis", s=34,
                    edgecolors="k", linewidths=0.4, zorder=3)
    dup = [1, 8, 14]
    sel = np.isin(conf, dup)
    ax.scatter(Z[sel, 0], Z[sel, 1], s=150, facecolors="none",
               edgecolors="#d62728", linewidths=0.9, zorder=2,
               label="identical structures (1, 8, 14)")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("(a) pooled SOAP space (PCA)")
    ax.legend(loc="best", frameon=False)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label=r"$y$ (eV)")

    # (b) pairwise Euclidean distances between pooled vectors
    ax = axes[1]
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    im = ax.imshow(D, cmap="magma", interpolation="nearest")
    ax.set_xlabel("structure")
    ax.set_ylabel("structure")
    ax.set_title(r"(b) $\|\mathbf{x}(A)-\mathbf{x}(B)\|$")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.savefig(OUT / "fig_dataset.pdf")
    plt.close(fig)


def fig_best_config() -> None:
    atoms = read(BEST, format="vasp")
    pos = atoms.get_positions()
    sym = np.array(atoms.get_chemical_symbols())
    cell = atoms.get_cell()

    fig = plt.figure(figsize=(3.4, 3.0))
    for k, (elev, azim) in enumerate([(18, -60), (18, 30)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for s, c, sz in (("C", C_COLOR, 14), ("Li", LI_COLOR, 60)):
            sel = sym == s
            ax.scatter(pos[sel, 0], pos[sel, 1], pos[sel, 2], s=sz, c=c,
                       edgecolors="k", linewidths=0.25, depthshade=False, label=s)
        # cell edges
        o = np.zeros(3)
        a, b, c = cell[0], cell[1], cell[2]
        corners = [o, a, b, c, a + b, a + c, b + c, a + b + c]
        edges = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4),
                 (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)]
        for i, j in edges:
            ax.plot(*zip(corners[i], corners[j]), color="k", lw=0.4, alpha=0.6)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(cell.lengths())
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_title(f"({'ab'[k]})", pad=-4)
        if k == 0:
            ax.legend(loc="upper left", frameon=False, handletextpad=0.1)

    fig.savefig(OUT / "fig_best_config.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_soap()
    fig_dataset()
    fig_best_config()
    for f in sorted(OUT.glob("*.pdf")):
        print(f"wrote {f.relative_to(PROJECT_ROOT)} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
