"""SPEC 6.2: SwayModel.run against repeated step(), and C6 for a model in the middle of run()."""
import copy
import threading

import numpy as np
import pytest

import naturust
from motion import DT, STEPS, synthetic


def model(**kwargs):
    return naturust.SwayModel(400, "bra", adult=True, **kwargs)


def frames(n=STEPS, start=0):
    drives, arms = zip(*(synthetic((start + i) * DT) for i in range(n)))
    return [list(d) for d in drives], list(arms)


def stepped(m, drives, arms):
    rows = [m.step(DT, d, a) for d, a in zip(drives, arms)]
    return np.array([[r[p] for p in naturust.POINTS] for r in rows], dtype=np.float64).reshape(len(rows), 19, 3)


def same_state(a, b):
    """The next step from each model gives the same result."""
    drive, arm = synthetic(STEPS * DT)
    return a.step(DT, drive, arm) == b.step(DT, drive, arm)


@pytest.mark.parametrize("side", ["L", "R"])
def test_run_equals_repeated_step(side):
    drives, arms = frames()
    ours, theirs = model(side=side), model(side=side)
    out = ours.run(DT, drives, arms)
    assert out.shape == (STEPS, 19, 3) and out.dtype == np.float64
    np.testing.assert_array_equal(out, stepped(theirs, drives, arms))
    assert same_state(ours, theirs)


def test_run_continues_from_the_previous_call():
    drives, arms = frames()
    ours, theirs = model(), model()
    first = ours.run(DT, drives[:70], arms[:70])
    second = ours.run(DT, drives[70:], arms[70:])
    np.testing.assert_array_equal(np.concatenate([first, second]), stepped(theirs, drives, arms))


def test_run_without_arms_uses_zero():
    drives, _ = frames()
    ours, theirs = model(), model()
    np.testing.assert_array_equal(ours.run(DT, drives), stepped(theirs, drives, [0.0] * STEPS))


@pytest.mark.parametrize("convert", [
    pytest.param(lambda d, a: (np.array(d, dtype=np.float32), np.array(a, dtype=np.float32)), id="float32"),
    pytest.param(lambda d, a: (np.asfortranarray(d), np.array(a)), id="fortran"),
    pytest.param(lambda d, a: (np.array(d)[::-1][::-1], np.repeat(a, 2)[::2]), id="strided"),
    pytest.param(lambda d, a: (np.hstack([d, d])[:, :9], np.array(a)), id="column-slice"),
    pytest.param(lambda d, a: (tuple(map(tuple, d)), tuple(a)), id="tuples"),
])
def test_run_converts_like_asarray(convert):
    drives, arms = frames()
    given_drives, given_arms = convert(drives, arms)
    expected_drives = np.asarray(given_drives, dtype=np.float64).tolist()
    expected_arms = np.asarray(given_arms, dtype=np.float64).tolist()
    ours, theirs = model(), model()
    np.testing.assert_array_equal(ours.run(DT, given_drives, given_arms), stepped(theirs, expected_drives, expected_arms))


@pytest.mark.parametrize("drives", [[], np.empty((0, 9)), np.empty((0,))])
def test_run_of_zero_frames_returns_an_empty_array_and_keeps_the_state(drives):
    ours, theirs = model(), model()
    out = ours.run(DT, drives)
    assert out.shape == (0, 19, 3) and out.dtype == np.float64
    assert same_state(ours, theirs)


def test_run_does_not_share_memory_with_the_input():
    drives, arms = frames()
    given = np.array(drives)
    out = model().run(DT, given, arms)
    given[:] = 0
    np.testing.assert_array_equal(out, model().run(DT, drives, arms))


BAD_SHAPES = [
    ({"drives": np.zeros((4, 8))}, "drives"),
    ({"drives": np.zeros((4, 10))}, "drives"),
    ({"drives": np.zeros((4,))}, "drives"),
    ({"drives": np.zeros((4, 9, 1))}, "drives"),
    ({"drives": 1.0}, "drives"),
    ({"arms": np.zeros((3,))}, "arms"),
    ({"arms": np.zeros((4, 1))}, "arms"),
    ({"arms": 0.0}, "arms"),
]


@pytest.mark.parametrize("change,word", BAD_SHAPES)
def test_a_wrong_shape_is_a_value_error_and_keeps_the_state(change, word):
    args = {"drives": frames(4)[0], "arms": [0.0] * 4, **change}
    ours, theirs = model(), model()
    ours.run(DT, *frames(5, start=10))
    theirs.run(DT, *frames(5, start=10))
    with pytest.raises(ValueError, match=word):
        ours.run(DT, args["drives"], args["arms"])
    assert same_state(ours, theirs)


@pytest.mark.parametrize("dt,drive,arm,word", [
    (DT, float("nan"), 0.0, "frame 2"),
    (DT, float("inf"), 0.0, "frame 2"),
    (DT, 0.0, 1.5, "frame 2"),
    (DT, 0.0, float("nan"), "frame 2"),
    (0.0, 0.0, 0.0, "dt"),
    (-DT, 0.0, 0.0, "dt"),
    (float("nan"), 0.0, 0.0, "dt"),
    (3601.0, 0.0, 0.0, "dt"),
])
def test_an_invalid_value_is_a_value_error_and_keeps_the_state(dt, drive, arm, word):
    drives, arms = frames(5)
    drives[2][4], arms[2] = drive, arm
    ours, theirs = model(), model()
    ours.run(DT, *frames(5, start=10))
    theirs.run(DT, *frames(5, start=10))
    with pytest.raises(ValueError, match=word):
        ours.run(dt, drives, arms)
    assert same_state(ours, theirs)


def test_a_value_numpy_cannot_convert_is_a_value_error():
    drives, _ = frames(3)
    drives[1][0] = "fast"
    with pytest.raises(ValueError):
        model().run(DT, drives)


def test_copy_of_a_model_after_run_is_independent():
    drives, arms = frames()
    m = model()
    m.run(DT, drives[:80], arms[:80])
    twin = copy.deepcopy(m)
    np.testing.assert_array_equal(m.run(DT, drives[80:], arms[80:]), twin.run(DT, drives[80:], arms[80:]))


USES = {
    "softness": lambda m: m.softness,
    "rest": lambda m: m.rest,
    "step": lambda m: m.step(DT, naturust.AT_REST),
    "run": lambda m: m.run(DT, [naturust.AT_REST]),
    "tune": lambda m: m.tune(softness=1.0),
    "reset": lambda m: m.reset(),
    "copy": lambda m: copy.copy(m),
}


@pytest.mark.parametrize("use", USES.values(), ids=USES.keys())
def test_a_model_in_the_middle_of_run_is_a_runtime_error_from_another_thread(use):
    m = model()
    drives = np.tile(np.array(naturust.AT_REST), (300_000, 1))
    worker = threading.Thread(target=m.run, args=(DT, drives))
    errors = []
    worker.start()
    while worker.is_alive() and not errors:
        try:
            use(m)
        except RuntimeError as e:
            errors.append(e)
    worker.join()
    assert errors, "the use never overlapped the run"
    assert m.softness == 1.0


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_an_unaligned_view_converts_like_its_aligned_copy():
    drives, arms = frames(8)
    packed = np.zeros(8, dtype=[("tag", "u1"), ("d", "f8", (9,))])
    packed["d"] = drives
    unaligned = packed["d"]
    assert not unaligned.flags.aligned
    np.testing.assert_array_equal(model().run(DT, unaligned, arms), model().run(DT, np.array(unaligned), arms))


@pytest.mark.parametrize("dt,drives", [(10**400, [naturust.AT_REST]), (DT, [[10**400] * 9])], ids=["dt", "drives"])
def test_a_number_too_large_for_a_float_is_a_value_error(dt, drives):
    with pytest.raises(ValueError):
        model().run(dt, drives)


def test_run_started_while_another_run_computes_is_a_runtime_error():
    m = model()
    worker = threading.Thread(target=m.run, args=(DT, np.tile(np.array(naturust.AT_REST), (300_000, 1))))

    class WaitsForTheOtherRun:
        def __array__(self, dtype=None, copy=None):
            worker.join()
            return np.zeros((1, 9))

    worker.start()
    while True:
        try:
            m.softness
        except RuntimeError:
            break
    with pytest.raises(RuntimeError):
        m.run(DT, WaitsForTheOtherRun())


@pytest.mark.parametrize("drives,arms", [
    (np.broadcast_to(np.float32(0), (1 << 50, 8)), None),
    ([naturust.AT_REST], np.broadcast_to(0.0, (1 << 50,))),
], ids=["drives", "arms"])
def test_a_huge_input_of_the_wrong_shape_is_a_value_error_before_any_copy(drives, arms):
    with pytest.raises(ValueError):
        model().run(DT, drives, arms)


def test_step_started_while_a_run_computes_is_a_runtime_error():
    m = model()
    worker = threading.Thread(target=m.run, args=(DT, np.tile(np.array(naturust.AT_REST), (300_000, 1))))

    def drive_after_the_run():
        worker.join()
        yield from naturust.AT_REST

    worker.start()
    while True:
        try:
            m.softness
        except RuntimeError:
            break
    with pytest.raises(RuntimeError):
        m.step(DT, drive_after_the_run())
