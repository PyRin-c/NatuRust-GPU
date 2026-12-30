"""N5 and the drive_from_poses rows of SPEC 9: naturust against natupy in the same process."""
import math

import pytest

import natupy
import naturust
from numeric_comparison import assert_numeric_rows

TOLERANCE = 1e-9


def rotation(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]
    rz = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]
    mul = lambda a, b: [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(mul(ry, rx), rz)


def poses(n):
    w = 2 * math.pi / n
    positions = [(0.03 * math.sin(w * i), 1.2 + 0.05 * math.cos(2 * w * i), 0.4 * i / n) for i in range(n)]
    rotations = [rotation(0.4 * math.sin(w * i), 0.2 * math.cos(w * i + 0.3), 0.1 * math.sin(2 * w * i))
                 for i in range(n)]
    return positions, rotations


@pytest.mark.parametrize("n,loop", [(3, False), (40, False), (40, True), (5, True), (11, True), (12, True), (13, True)])
@pytest.mark.parametrize("fps", [24, 60.0, 120])
def test_drive_from_poses_matches_natupy(n, loop, fps):
    positions, rotations = poses(n)
    expected = natupy.drive_from_poses(positions, rotations, fps, loop=loop)
    got = naturust.drive_from_poses(positions, rotations, fps, loop=loop)
    assert type(got) is list and all(type(row) is list for row in got)
    assert_numeric_rows(got, expected, shape=(n, 9), atol=TOLERANCE,
                        context=f"{n} frames at {fps} fps, loop={loop}", item="frame")


def test_drive_from_poses_takes_loop_by_position_and_any_truthy_value():
    positions, rotations = poses(20)
    assert naturust.drive_from_poses(positions, rotations, 60, 1) == naturust.drive_from_poses(positions, rotations, 60, loop=True)


@pytest.mark.parametrize("left,right", [(31, -31), (-31, 31), (90, -90), (5, 5), (10.5, 3), (-200, 0), (0.0, 61.9),
                                        (math.nan, 0), (math.inf, 0), (-math.inf, 0)])
def test_arm_swing_matches_natupy(left, right):
    got, expected = naturust.arm_swing(left, right), natupy.arm_swing(left, right)
    assert type(got) is float and abs(got - expected) < TOLERANCE


def outcome(call):
    try:
        return "ok", call()
    except Exception as e:  # noqa: BLE001 - the type and text are what is compared
        return type(e).__name__, str(e)


@pytest.mark.parametrize("positions,rotations,fps", [
    (poses(2)[0], poses(2)[1], 60),
    (poses(5)[0], poses(4)[1], 60),
    (poses(5)[0], poses(5)[1], 0),
    (poses(5)[0], poses(5)[1], -60),
    (poses(5)[0], poses(5)[1], math.nan),
    (poses(5)[0], poses(5)[1], "60"),
])
def test_checks_shared_with_natupy_raise_the_same_error(positions, rotations, fps):
    expected, got = outcome(lambda: natupy.drive_from_poses(positions, rotations, fps)), outcome(
        lambda: naturust.drive_from_poses(positions, rotations, fps))
    assert expected[0] != "ok"
    assert got == expected


HALF_TURN = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
ZERO = [[0.0] * 3] * 3


@pytest.mark.parametrize("positions,rotations,fps", [
    (poses(5)[0], poses(5)[1], math.inf),
    (poses(5)[0], poses(5)[1], 1e-200),
    (poses(5)[0], poses(5)[1], 1e300),
    (poses(5)[0], [IDENTITY, HALF_TURN, IDENTITY, HALF_TURN, IDENTITY], 60),
    (poses(5)[0], [ZERO] * 5, 60),
    ([(0, 1, 0), (0, math.nan, 0), (0, 1, 0)], [IDENTITY] * 3, 60),
    ([(0, 1, 0)] * 3, [IDENTITY, [[1, 0, 0], [0, math.inf, 0], [0, 0, 1]], IDENTITY], 60),
    ([(0, 1, 0, 5)] * 3, [IDENTITY] * 3, 60),
    ([(0, 1)] * 3, [IDENTITY] * 3, 60),
    ([(0, 1, 0)] * 3, [IDENTITY + [[0, 0, 0]]] * 3, 60),
    ([(0, 1, 0)] * 3, [[[1, 0, 0, 0], [0, 1, 0], [0, 0, 1]]] * 3, 60),
])
def test_inputs_natupy_lets_through_or_crashes_on_are_value_errors(positions, rotations, fps):
    with pytest.raises(ValueError):
        naturust.drive_from_poses(positions, rotations, fps)


def test_an_exception_from_a_position_iterator_is_not_hidden():
    def broken():
        yield from (0.0, 1.0, 0.0)
        raise KeyError("from the iterator")

    class Position:
        def __iter__(self):
            return broken()

    with pytest.raises(KeyError):
        naturust.drive_from_poses([Position()] * 3, [IDENTITY] * 3, 60)
