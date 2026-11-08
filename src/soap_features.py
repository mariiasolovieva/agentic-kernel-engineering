"""Extract average SOAP feature vectors for Li intercalation structures.

For each structure in data/structures/CONTCAR_confN:
  - parse the POSCAR with ASE,
  - compute a per-atom SOAP power-spectrum for every Li atom,
  - average over Li atoms -> one fixed-length vector per structure.

The vector is then merged with the intercalation energy from
data/training_energies.csv (matched by the conf index N) and written to a
training-set CSV suitable for BO & GPR training.

Usage:
    python results/soap_features.py [--rcut 5.0] [--nmax 4] [--lmax 3]
                                    [--out results/training_set.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read
from dscribe.descriptors import SOAP

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRUCTURES_DIR = PROJECT_ROOT / "data" / "structures"
ENERGIES_CSV = PROJECT_ROOT / "data" / "training_energies.csv"
DEFAULT_OUT = PROJECT_ROOT / "results" / "training_set.csv"

# Both species sit within the cutoff of a Li atom, so both enter the descriptor.
SPECIES = ["C", "Li"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rcut", type=float, default=5.0, help="SOAP radial cutoff, Angstrom")
    parser.add_argument("--nmax", type=int, default=4, help="max radial basis order")
    parser.add_argument("--lmax", type=int, default=3, help="max spherical harmonic degree")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output training-set CSV")
    return parser.parse_args()


def load_energies() -> pd.DataFrame:
    """Read intercalation energies, keyed by conf index."""
    df = pd.read_csv(ENERGIES_CSV, index_col=0)
    df.index.name = "conf"
    return df


def structure_paths() -> list[tuple[int, Path]]:
    """Return (conf_index, path) pairs for every CONTCAR_confN file."""
    pairs: list[tuple[int, Path]] = []
    for path in sorted(STRUCTURES_DIR.glob("CONTCAR_conf*")):
        idx = int(path.name.removeprefix("CONTCAR_conf"))
        pairs.append((idx, path))
    return pairs


def average_soap_vector(atoms, soap: SOAP) -> np.ndarray:
    """Average per-atom SOAP vectors over the Li atoms only.

    The Li atoms are the trailing block of the POSCAR (species line "C Li",
    counts "48 8"). We restrict the average to the intercalant species so the
    fingerprint reflects the local environment of the Li atoms, as in the
    average-SOAP fingerprint of Shuaib et al. (Eq. 9).
    """
    li_indices = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "Li"]
    if not li_indices:
        raise ValueError(f"no Li atoms found in structure {atoms}")
    per_atom = soap.create(atoms, centers=li_indices)
    return per_atom.mean(axis=0)


def main() -> None:
    args = parse_args()

    energies = load_energies()
    paths = structure_paths()
    if not paths:
        raise FileNotFoundError(f"no CONTCAR_conf* files in {STRUCTURES_DIR}")

    soap = SOAP(
        species=SPECIES,
        periodic=True,
        r_cut=args.rcut,
        n_max=args.nmax,
        l_max=args.lmax,
        average="off",  # per-atom vectors; we pool manually over Li only
        sparse=False,
    )

    rows: list[dict] = []
    for conf, path in paths:
        if conf not in energies.index:
            raise KeyError(f"conf {conf} has a structure but no energy in {ENERGIES_CSV}")
        atoms = read(path, format="vasp")
        vec = average_soap_vector(atoms, soap)
        row = {"conf": conf, "int_ens": energies.loc[conf, "int_ens"]}
        row.update({f"soap_{i}": float(v) for i, v in enumerate(vec)})
        rows.append(row)

    train = pd.DataFrame(rows).sort_values("conf").reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.out, index=False)

    n_soap = train.shape[1] - 2
    print(f"wrote {len(train)} structures x {n_soap} SOAP dims -> {args.out}")
    print(f"SOAP params: rcut={args.rcut}, nmax={args.nmax}, lmax={args.lmax}, species={SPECIES}")


if __name__ == "__main__":
    main()