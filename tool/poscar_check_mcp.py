"""POSCAR check tool for intercalated graphite–Li structures. 

MCP server `poscar-tools` with a single tool `check_poscar`. Reads a POSCAR,
extracts chemical composition, computes minimum and mean distances between
intercalant atoms (rmin_insrt) and from intercalant to host atoms (rmin_host)
with periodic boundary conditions. Warns if either minimum ≤ warn_threshold.

Usage
-----
Run as MCP stdio server:  python tool/poscar_check_mcp.py
Behavioral selftest:      python tool/poscar_check_mcp.py --selftest   (exit 0)
Ad-hoc check (CLI):       python tool/poscar_check_mcp.py --check path/to/POSCAR
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from ase.io import read as ase_read

from mcp.server.fastmcp import FastMCP

# [источник] Windows UTF-8 fix — скопировано из ai4science_mcp.py курса
# (MCP протокол — UTF-8, а stdout/stderr на Windows по умолчанию cp1251).
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stdin.reconfigure(encoding="utf-8")   # type: ignore[attr-defined]
    except Exception:
        pass

mcp = FastMCP("poscar-tools")


# ---------------- geometry helpers ----------------

def _pbc_min_self(atoms, mask: np.ndarray) -> np.ndarray:
    """For each atom in `mask`: min distance to a different atom in `mask`, PBC."""
    idx = np.where(mask)[0]
    if idx.size < 2:
        return np.array([])
    d = atoms.get_all_distances(mic=True)[np.ix_(idx, idx)].copy()
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def _pbc_min_to(atoms, mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """For each atom in `mask_a`: min distance to any atom in `mask_b`, PBC."""
    ia, ib = np.where(mask_a)[0], np.where(mask_b)[0]
    if ia.size == 0 or ib.size == 0:
        return np.array([])
    d = atoms.get_all_distances(mic=True)[np.ix_(ia, ib)]
    return d.min(axis=1)


def _composition_str(counts: dict[str, int], intercalant: str) -> str:
    """Build a Hill-like string: host species first (sorted), intercalant last."""
    parts = []
    for k in sorted(c for c in counts if c != intercalant):
        n = counts[k]
        parts.append(f"{k}{n}" if n > 1 else k)
    if intercalant in counts:
        n = counts[intercalant]
        parts.append(f"{intercalant}{n}" if n > 1 else intercalant)
    return "".join(parts)


# ---------------- core analysis ----------------

def _analyze(path: str, intercalant: str = "Li",
             warn_threshold: float = 1.0) -> dict:
    """Read POSCAR and compute all metrics. Shared by MCP tool, --check, --selftest."""
    findings: list[dict] = []
    out = {
        "ok": True,
        "composition": None,
        "counts": {},
        "volume_A3": None,
        "rmin_insrt": None,
        "rmin_host": None,
        "mean_min_d_insrt": None,
        "mean_min_d_host": None,
        "findings": findings,
    }

    try:
        atoms = ase_read(path, format="vasp")
    except Exception as e:  # noqa: BLE001
        findings.append({"code": "PARSE",
                         "note": f"не удалось прочитать POSCAR: {e}"})
        out["ok"] = False
        return out

    symbols = atoms.get_chemical_symbols()
    counts = dict(Counter(symbols))
    out["counts"] = counts
    out["composition"] = _composition_str(counts, intercalant)

    vol = float(atoms.get_volume())
    out["volume_A3"] = vol
    if vol <= 0:
        findings.append({"code": "VOLUME",
                         "note": f"объём ячейки ≤ 0: {vol:.3f} Å³"})
        out["ok"] = False

    mask_int = np.array([s == intercalant for s in symbols])
    mask_host = ~mask_int

    if not mask_int.any():
        findings.append({"code": "NO_INTERCALANT",
                         "note": f"в структуре нет атомов {intercalant}"})
        out["ok"] = False
    if not mask_host.any():
        findings.append({"code": "NO_HOST",
                         "note": "в структуре нет host-атомов"})
        out["ok"] = False

    # rmin_insrt — intercalant–intercalant
    d_self = _pbc_min_self(atoms, mask_int)
    if d_self.size:
        out["rmin_insrt"] = float(d_self.min())
        out["mean_min_d_insrt"] = float(d_self.mean())
        if d_self.min() <= warn_threshold:
            findings.append({
                "code": "DIST_LI_LI",
                "note": (f"rmin_insrt={d_self.min():.2f} Å ≤ "
                         f"{warn_threshold} Å: атомы {intercalant} слишком "
                         f"близко, перепроверьте структуру"),
            })
            out["ok"] = False

    # rmin_host — intercalant–host
    d_to_host = _pbc_min_to(atoms, mask_int, mask_host)
    if d_to_host.size:
        out["rmin_host"] = float(d_to_host.min())
        out["mean_min_d_host"] = float(d_to_host.mean())
        if d_to_host.min() <= warn_threshold:
            findings.append({
                "code": "DIST_LI_C",
                "note": (f"rmin_host={d_to_host.min():.2f} Å ≤ "
                         f"{warn_threshold} Å: {intercalant} слишком близко "
                         f"к host-атому, перепроверьте структуру"),
            })
            out["ok"] = False

    return out


# ---------------- MCP tool ----------------

@mcp.tool()
def check_poscar(
    path: str,
    intercalant: str = "Li",
    warn_threshold: float = 1.0,
) -> dict:
    """Проверяет POSCAR интеркалированного соединения: извлекает химический
    состав, считает минимальные и средние расстояния между атомами
    интеркалянта (rmin_insrt) и от интеркалянта до host-атомов (rmin_host)
    с учётом периодических границ. Если минимум любого из них
    ≤ warn_threshold — выдаёт предупреждение.
    Вызывай перед постановкой конфигурации в очередь VASP и при проверке
    черновика статьи — убедиться, что интеркаляционное соединение
    сгенерировано приблизительно корректно.
    Возвращает {"ok": bool, "composition": str, "counts": {sym: int},
                "volume_A3": float, "rmin_insrt": float|None,
                "rmin_host": float|None, "mean_min_d_insrt": float|None,
                "mean_min_d_host": float|None,
                "findings": [{"code": str, "note": str}]}."""
    return _analyze(path, intercalant=intercalant,
                    warn_threshold=warn_threshold)


# ---------------- selftest ----------------

def _write_poscar(path: Path, lattice, species, coords_frac) -> None:
    """Minimal POSCAR writer used only by selftest (no external deps)."""
    assert len(species) == len(coords_frac)
    uniq: list[str] = []
    for s in species:
        if s not in uniq:
            uniq.append(s)
    counts = [species.count(s) for s in uniq]
    lines = ["generated by selftest", "1.0"]
    for v in lattice:
        lines.append(" ".join(f"{x:.10f}" for x in v))
    lines.append(" ".join(uniq))
    lines.append(" ".join(str(c) for c in counts))
    lines.append("Direct")
    for s in uniq:
        for sp, c in zip(species, coords_frac):
            if sp == s:
                lines.append(" ".join(f"{x:.10f}" for x in c))
    path.write_text("\n".join(lines) + "\n")


def _selftest() -> int:
    """Behavioral selftest: checks the *verdicts*, not just 'doesn't crash'."""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            a = 5.0
            lattice = [[a, 0, 0], [0, a, 0], [0, 0, a]]
            corners = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                       [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]

            # 1. valid: 2 Li inside, 2.5 Å apart, far from C → 0 findings
            p = tmp / "valid.vasp"
            _write_poscar(p, lattice, ["C"] * 8 + ["Li"] * 2,
                          corners + [[0.5, 0.5, 0.3], [0.5, 0.5, 0.8]])
            r = _analyze(str(p))
            assert r["ok"], r
            assert r["composition"] == "C8Li2", r["composition"]
            assert r["rmin_insrt"] > 1.0 and r["rmin_host"] > 1.0, r
            assert not r["findings"], r["findings"]

            # 2. Li–Li too close (0.5 Å apart) → DIST_LI_LI
            p = tmp / "close_li.vasp"
            _write_poscar(p, lattice, ["C"] * 8 + ["Li"] * 2,
                          corners + [[0.5, 0.5, 0.5], [0.5, 0.5, 0.6]])
            r = _analyze(str(p))
            assert not r["ok"], r
            assert any(f["code"] == "DIST_LI_LI" for f in r["findings"]), r

            # 3. Li too close to a corner C (~0.17 Å) → DIST_LI_C
            p = tmp / "close_c.vasp"
            _write_poscar(p, lattice, ["C"] * 8 + ["Li"] * 2,
                          corners + [[0.02, 0.02, 0.02], [0.5, 0.5, 0.8]])
            r = _analyze(str(p))
            assert not r["ok"], r
            assert any(f["code"] == "DIST_LI_C" for f in r["findings"]), r

            # 4. no intercalant → NO_INTERCALANT
            p = tmp / "no_li.vasp"
            _write_poscar(p, lattice, ["C"] * 8, corners)
            r = _analyze(str(p))
            assert not r["ok"], r
            assert any(f["code"] == "NO_INTERCALANT" for f in r["findings"]), r

        print("poscar_check_mcp: все проверки пройдены")
        return 0
    except AssertionError as e:
        print(f"poscar_check_mcp: SELFTEST FAILED: {e}", file=sys.stderr)
        return 1


# ---------------- entry point ----------------

def _main() -> None:
    # No CLI flags → run as MCP stdio server. This is the normal path when
    # the recipe launches bin/poscar-tools-mcp with args: [].
    if len(sys.argv) == 1:
        mcp.run()
        return

    ap = argparse.ArgumentParser(description="POSCAR check tool (CLI mode)")
    ap.add_argument("--selftest", action="store_true",
                    help="прогнать поведенческие тесты, код 0 при успехе")
    ap.add_argument("--check", type=str, default=None,
                    help="путь к POSCAR для проверки (JSON в stdout, "
                         "код 0 если ok, иначе 1)")
    ap.add_argument("--intercalant", type=str, default="Li")
    ap.add_argument("--warn-threshold", type=float, default=1.0)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(_selftest())
    if args.check:
        r = _analyze(args.check, args.intercalant, args.warn_threshold)
        print(json.dumps(r, indent=2, ensure_ascii=False))
        sys.exit(0 if r["ok"] else 1)
    ap.print_help()
    sys.exit(2)


if __name__ == "__main__":
    _main()
    