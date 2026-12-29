import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# natupy (the reference) and motion.py come from the repository; naturust must be the installed wheel.
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "tests"))
