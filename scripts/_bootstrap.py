"""
Bootstrap project imports for direct script execution.

This allows commands like:

    python scripts/test_mt5_connection.py
    python scripts/download_mt5_history.py

to work on Windows, WSL2, or Linux without manually setting PYTHONPATH.
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_TEXT = str(PROJECT_ROOT)

if PROJECT_ROOT_TEXT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_TEXT)
