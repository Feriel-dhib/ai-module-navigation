"""Pytest configuration for import path setup."""

import sys
from pathlib import Path


# Ensure "import ai_module" works when pytest is run from repo root.
PROJECT_PARENT = Path(__file__).resolve().parents[2]
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))
