"""Reproducibility orchestrator (work_plan.md §4.5).

Regenerates all results tables and plots from a single command:

    python src/run_all.py

Pipeline:
  1. soap_features.py      — pooled SOAP vectors -> results/training_set.csv
  2. kernel_experiments.py — kernel comparison -> kernels_comparison.csv,
                             hyperparams.csv, kernel_cv_rmse.png,
                             kernel_matrix.png
  3. bo_experiments.py     — BO loop -> bo_queries.csv, bo_convergence.png,
                             best_config/

Fixed random seeds are used throughout so all numbers in results/ are
traceable to this script.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(SRC / script), *args]
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    run("soap_features.py")
    run("kernel_experiments.py")
    run("bo_experiments.py")


if __name__ == "__main__":
    main()