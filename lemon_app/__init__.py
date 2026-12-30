"""Lemon local Explore, Lens, Closet, and Studio Mannequin web application."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DISC = _ROOT / 'discovery_lab'
if str(_DISC) not in sys.path:
    sys.path.insert(0, str(_DISC))
