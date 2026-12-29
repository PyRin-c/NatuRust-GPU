"""tools/check_tuning.py recomputes validation/tuning.csv with naturust in one process (SPEC 8.1 N4)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "check_tuning.py"
TABLE = ROOT / "validation" / "tuning.csv"


def check(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, cwd=ROOT)


def edited(tmp_path, change):
    lines = TABLE.read_text(encoding="utf-8").splitlines(keepends=True)
    path = tmp_path / "tuning.csv"
    path.write_text("".join(change(lines)), encoding="utf-8")
    return path


def test_all_288_rows_match_tuning_csv():
    done = check()
    assert done.returncode == 0, done.stderr
    assert "288 rows of tuning.csv within 0.011" in done.stdout


@pytest.mark.parametrize("column", [4, 6])
def test_one_changed_expected_value_fails(tmp_path, column):
    def change(lines):
        cells = lines[100].rstrip("\n").split(",")
        cells[column] = f"{float(cells[column]) + 0.02:.2f}"
        return lines[:100] + [",".join(cells) + "\n"] + lines[101:]

    key = ",".join(TABLE.read_text(encoding="utf-8").splitlines()[100].split(",")[:4])
    done = check(edited(tmp_path, change))
    assert done.returncode != 0
    assert key in done.stderr


def test_a_missing_row_fails(tmp_path):
    done = check(edited(tmp_path, lambda lines: lines[:-1]))
    assert done.returncode != 0
    assert "287 rows" in done.stderr


def test_a_nan_expected_value_fails(tmp_path):
    done = check(edited(tmp_path, lambda lines: [lines[0], lines[1].replace(",14.30,", ",nan,"), *lines[2:]]))
    assert done.returncode != 0
    assert "100,none,1,1" in done.stderr
