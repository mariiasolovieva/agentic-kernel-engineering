"""Shared pytest fixtures and path setup for the src/ test suite.

Adds the project src/ directory to sys.path so tests can `import kernels`,
`import gpr`, `import kernel_experiments` regardless of the CWD pytest is
launched from.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))