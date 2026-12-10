"""Compatibility entry for the original flat-import modules.

Run entry points as ``python -m src.<module>`` from the repository root.
Keeping the original module names and bytes preserves historical hash checks.
"""
from pathlib import Path
import sys

_SOURCE = str(Path(__file__).resolve().parent)
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)
