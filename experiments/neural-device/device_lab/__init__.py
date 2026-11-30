"""Device adapter for the frozen scratch GRU protocol; no pretrained models."""
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[2] / "mutual-understanding"
if LAB.is_dir():
    sys.path.insert(0, str(LAB))
