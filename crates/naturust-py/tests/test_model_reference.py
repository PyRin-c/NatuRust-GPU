"""N2: naturust.SwayModel against natupy.SwayModel in the same process, all 36 cases."""
import csv
import math
from pathlib import Path

import pytest

import natupy
import naturust
from motion import DT, STEPS, synthetic
from numeric_comparison import assert_numeric_rows

ROOT = Path(__file__).resolve().parents[3]
CASES = [(v, c) for v in natupy.VOLUMES_ML for c in natupy.CONDITIONS]
TOLERANCE_MM = 1e-9


def standard():
    return {}, [("step", DT, *synthetic(i * DT)) for i in range(STEPS)]


def violent():
    ops = []
    for i in range(120):
        s = 1 if i // 6 % 2 else -1
        ops.append(("step", 1 / 60, [60 * s, -9.8 + 80 * s, 60 * s, 12 * s, 12, -12 * s, 300 * s, 300, 300 * s], s))
    return {"softness": 2, "damping": 0.25}, ops


def run_unseen_right():
    with open(ROOT / "validation" / "run_unseen.csv", encoding="utf-8", newline="") as f:
        lap = [[float(x) for x in row[1:]] for row in list(csv.reader(f))[1:]]
    ops = [("step", (2 / 3) / len(lap), row[:9], row[9]) for row in lap]
    return {"softness": 1.5, "damping": 0.5, "side": "R"}, ops


def irregular():
    """dt from t = i / 100 needs the 1e-9 in the sub-step count; tune and reset happen mid-motion."""
    dts = [(i + 1) / 100 - i / 100 for i in range(1000, 1200)]
    dts += [1e-4, 0.0021, 0.004, 0.0333, 1 / 7, 0.002, 0.00200000001] * 6
    ops, t = [], 0.0
    for i, dt in enumerate(dts):
        if i == 120:
            ops.append(("tune", {"softness": 1.7, "damping": 0.4}))
        if i == 210:
            ops.append(("reset",))
        if i == 215:
            ops.append(("tune", {"damping": 0.6}))
        t += dt
        ops.append(("step", dt, *synthetic(t)))
    return {}, ops


INPUTS = {"standard": standard, "violent": violent, "run_unseen_right": run_unseen_right, "irregular": irregular}


def play(module, volume, condition, knobs, ops):
    model, out = module.SwayModel(volume, condition, adult=True, **knobs), []
    for op in ops:
        if op[0] == "step":
            moved = model.step(*op[1:])
            out.append([[1000 * x for x in moved[k]] for k in natupy.POINTS])
        elif op[0] == "tune":
            model.tune(**op[1])
        else:
            model.reset()
    return model, out


@pytest.mark.parametrize("name", INPUTS)
@pytest.mark.parametrize("volume,condition", CASES)
def test_matches_natupy(volume, condition, name):
    knobs, ops = INPUTS[name]()
    reference, expected = play(natupy, volume, condition, knobs, ops)
    model, got = play(naturust, volume, condition, knobs, ops)
    context = f"{volume:g} mL {condition}, {name}"
    frames = sum(op[0] == "step" for op in ops)
    assert len(got) == len(expected) == frames, f"{context}: expected {frames} frames"
    for frame, (moved, reference_moved) in enumerate(zip(got, expected), 1):
        assert_numeric_rows(moved, reference_moved, shape=(len(natupy.POINTS), 3), atol=TOLERANCE_MM,
                            context=f"{context}, frame {frame}", item="point")
    assert model.rest == reference.rest
    assert (model.softness, model.damping) == (reference.softness, reference.damping)


def test_the_irregular_input_needs_the_epsilon_in_the_substep_count():
    _, ops = irregular()
    dts = [op[1] for op in ops if op[0] == "step"]
    assert any(math.ceil(dt / 0.002 - 1e-9) != math.ceil(dt / 0.002) for dt in dts)
