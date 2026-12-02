#!/usr/bin/env bash
# Verifier entry point (HW2, вычислительное направление).
# The actual checks are property-based pytest tests in tests/.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest tests/ -q

