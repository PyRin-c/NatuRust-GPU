"""Compare the model with the stored finite element displacements and write results.csv.

python validation/validate.py           print and rewrite results.csv
python validation/validate.py --check   fail if the numbers differ from results.csv
"""
import csv
import math
import struct
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from natupy import AT_REST, CONDITIONS, POINTS, SwayModel

PERIOD = {"run_fitted": 0.74, "run_unseen": 2 / 3}
LAPS = 4
# The finite element run itself is doubtful here: crushed elements or cloth passing through itself.
DOUBTFUL = {(743.54, "none", "run_unseen"), (743.54, "bikini", "run_unseen"),
            (743.54, "sports", "run_unseen"), (743.54, "sports", "run_fitted"),
            (400.0, "sports", "run_unseen"), (400.0, "sports", "run_fitted")}
TIP = 3 * POINTS.index("N3") + 1
RESULT_HEADER = ["volume_ml", "condition", "motion", "role", "fem_tip_range_mm", "model_tip_range_mm",
                 "rmse_19_points_mm", "fem_quality"]


def table(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [[float(x) for x in row] for row in list(csv.reader(f))[1:]]


def last_lap(volume, condition, run):
    """Start from standing, blend into the run during half a lap, and return the last lap in mm."""
    lap = [row[1:] for row in table(HERE / f"{run}.csv")]
    n, rest = len(lap), list(AT_REST) + [0.0]
    model, out = SwayModel(volume, condition, adult=True), []
    for i in range(LAPS * n):
        u = min(1.0, 2 * i / n)
        u = u * u * (3 - 2 * u)
        *drive, p = [a + (b - a) * u for a, b in zip(rest, lap[i % n])]
        moved = model.step(PERIOD[run] / n, drive, p)
        out.append([1000 * x for k in POINTS for x in moved[k]])
    return out[-n:]


def scores(got, fem, case):
    if not got or len(got) != len(fem):
        raise ValueError(f"{case}: got {len(got)} model and {len(fem)} FEM frames")
    components = 3 * len(POINTS)
    error = []
    for frame, (model_row, fem_row) in enumerate(zip(got, fem), 1):
        if len(model_row) != components or len(fem_row) != components:
            raise ValueError(f"{case}, frame {frame}: expected {components} model and FEM components, "
                             f"got {len(model_row)} and {len(fem_row)}")
        for component, (model_value, fem_value) in enumerate(zip(model_row, fem_row), 1):
            if not math.isfinite(model_value) or not math.isfinite(fem_value):
                raise ValueError(f"{case}, frame {frame}, component {component}: "
                                 f"non-finite displacement ({model_value} model, {fem_value} FEM)")
            error.append((model_value - fem_value) ** 2)
    width = [max(r[TIP] for r in x) - min(r[TIP] for r in x) for x in (fem, got)]
    return [f"{width[0]:.3f}", f"{width[1]:.3f}", f"{math.sqrt(sum(error) / len(error)):.3f}"]


def running():
    for volume in (400.0, 743.54):
        for condition in CONDITIONS:
            for run in PERIOD:
                fem = table(HERE / "fem" / f"{volume:g}_{condition}_{run}.csv")
                case = [f"{volume:g}", condition, "run", run[4:]]
                yield [*case, *scores(last_lap(volume, condition, run), fem, " ".join(case)),
                       "doubtful" if (volume, condition, run) in DOUBTFUL else "ok"]


def dance():
    """A gentle dance of about 2 s, started from standing. The first 0.12 s are not scored."""
    frames = table(HERE / "dance.csv")
    with open(HERE / "dance_roles.csv", encoding="utf-8", newline="") as f:
        roles = list(csv.reader(f))[1:]
    with zipfile.ZipFile(HERE / "fem" / "dance.zip") as archive:
        for volume, condition, role in roles:
            model, got = SwayModel(float(volume), condition, adult=True), []
            for t, *drive, p in frames:
                moved = model.step(0.74 / 123, drive, p)
                if t >= 0.12:
                    got.append([1000 * x for k in POINTS for x in moved[k]])
            fem = list(struct.iter_unpack("<57f", archive.read(f"{volume}_{condition}.f32")))
            case = [volume, condition, "dance", role]
            yield [*case, *scores(got, fem, " ".join(case)), "ok"]


def check_results(rows, saved):
    if len(rows) != len(saved):
        sys.exit("results.csv has a different number of rows")
    if saved[0] != RESULT_HEADER:
        sys.exit("results.csv has a different header")
    for row, recorded in zip(rows[1:], saved[1:]):
        case = " ".join(row[:4])
        if len(row) != len(RESULT_HEADER) or len(recorded) != len(RESULT_HEADER):
            sys.exit(f"{case}: expected {len(RESULT_HEADER)} columns in each result, got {len(row)} and {len(recorded)}")
        if row[:4] != recorded[:4]:
            sys.exit(f"{case}: differs from results.csv case {' '.join(recorded[:4])}")
        for metric, actual, expected in zip(RESULT_HEADER[4:7], row[4:7], recorded[4:7]):
            try:
                actual_value, expected_value = float(actual), float(expected)
            except ValueError:
                sys.exit(f"{case}: {metric} is not numeric ({actual!r} vs {expected!r})")
            if not math.isfinite(actual_value) or not math.isfinite(expected_value):
                sys.exit(f"{case}: {metric} is not finite ({actual} vs {expected})")
            if abs(actual_value - expected_value) > 0.0011:
                sys.exit(f"{case}: {metric} differs from results.csv ({actual} vs {expected})")


def main():
    rows = [RESULT_HEADER] + list(running()) + list(dance())
    check = "--check" in sys.argv
    if check:
        with open(HERE / "results.csv", encoding="utf-8", newline="") as f:
            check_results(rows, list(csv.reader(f)))
    for r in rows:
        print("  ".join(f"{x:>18}" for x in r))
    new = [r for r in rows if r[2] == "dance" and r[3] == "unseen"]
    print(f"dance, {len(new)} unseen pairs: mean RMSE {sum(float(r[6]) for r in new) / len(new):.2f} mm, "
          f"mean error of the tip range {sum(abs(float(r[4]) - float(r[5])) for r in new) / len(new):.2f} mm")
    if check:
        print("same as results.csv")
    else:
        with open(HERE / "results.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
