"""Serving-independent clients for the existing fixed-weight endpoint protocol."""
from pathlib import Path
import sys

__version__ = "0.1.0"
LAB = Path(__file__).resolve().parents[2] / "mutual-understanding"
if LAB.is_dir():
    sys.path.insert(0, str(LAB))
