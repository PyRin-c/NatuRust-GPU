"""Recompute validation/tuning.csv with naturust and fail if a value differs by more than 0.011 (SPEC 8.1 N4).

python tools/check_tuning.py [TUNING_CSV]

validation/tuning.py must not be run under tools/with_naturust.py: its multiprocessing children would compute with natupy.
This script repeats its computation with naturust in one process.
"""
import csv
import sys
from pathlib import Path

from naturust import AT_REST, CONDITIONS, VOLUMES_ML, SwayModel

HERE = Path(__file__).resolve().parent.parent / "validation"
SETTINGS = [(1, 1), (1.25, 1), (1.5, 1), (2, 1), (1, 0.75), (1, 0.5), (1, 0.25), (1.5, 0.5)]
CASES = [(v, c, *s) for v in VOLUMES_ML for c in CONDITIONS for s in SETTINGS]
PERIOD = 2 / 3
TOLERANCE = 0.011


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def one(lap, volume, condition, softness, damping):
    """The tip range over the fourth lap of run_unseen and the seconds until the ring-down stays below 1 mm."""
    model = SwayModel(volume, condition, adult=True, softness=softness, damping=damping)
    n, rest, y = len(lap), list(AT_REST) + [0.0], []
    h = PERIOD / n
    for i in range(4 * n):
        u = min(1.0, 2 * i / n)
        u = u * u * (3 - 2 * u)
        *drive, p = [a + (b - a) * u for a, b in zip(rest, lap[i % n])]
        y.append(1000 * model.step(h, drive, p)["N3"][1])
    ring = [1000 * model.step(h, AT_REST)["N3"][1] for _ in range(int(4 / h))]
    settled = max((i for i, x in enumerate(ring) if abs(x) > 1.0), default=-1) + 1
    return max(y[-n:]) - min(y[-n:]), settled * h


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tuning.csv"
    rows = read(path)[1:]
    if len(rows) != len(CASES):
        sys.exit(f"check_tuning: {path.name} has {len(rows)} rows, expected {len(CASES)}")
    lap = [[float(x) for x in row[1:]] for row in read(HERE / "run_unseen.csv")[1:]]
    errors, worst = [], 0.0
    for case, row in zip(CASES, rows):
        key = ",".join(row[:4])
        if key != f"{case[0]:g},{case[1]},{case[2]:g},{case[3]:g}":
            errors.append(f"{key}: expected the case {case}")
            continue
        got = one(lap, *case)
        for name, value, expected in zip(("tip_range_mm", "seconds_until_below_1mm"), got, (row[4], row[6])):
            diff = abs(value - float(expected))
            worst = max(worst, diff)
            if not diff <= TOLERANCE:
                errors.append(f"{key}: {name} {value:.4f}, expected {expected}")
    if errors:
        sys.exit("check_tuning: differs from tuning.csv\n" + "\n".join(errors))
    print(f"{len(rows)} rows of tuning.csv within {TOLERANCE} (largest difference {worst:.4f})")


if __name__ == "__main__":
    main()
