"""Registered RL-Lab v3 validation experiments."""

import sys
from pathlib import Path

_RESEARCH_ROOT = str(Path(__file__).resolve().parent.parent)
if _RESEARCH_ROOT not in sys.path or sys.path[0] != _RESEARCH_ROOT:
    sys.path.insert(0, _RESEARCH_ROOT)
