import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# natupy (the reference) and motion.py come from the repository; naturust must be the installed wheel.
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
