"""Shared test setup: idea A's scripts import each other by file name, so their folder goes on the path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDEA_A = ROOT / "ideas" / "A_runs_behind"
sys.path.insert(0, str(IDEA_A))
