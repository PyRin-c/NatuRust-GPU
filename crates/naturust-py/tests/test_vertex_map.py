"""SPEC 6.3: VertexMap against examples/character.py (V1, V2), and its Python rules."""
import importlib.util
import math
import random
import threading
from pathlib import Path

import numpy as np
import pytest

import naturust
from motion import DT, STEPS, synthetic
from numeric_comparison import assert_numeric_rows

ROOT = Path(__file__).resolve().parents[3]
TIPS = {"L": (0.095, 1.13, 0.12), "R": (-0.095, 1.13, 0.12)}
WEIGHT_TOLERANCE = 1e-12
APPLY_TOLERANCE_M = 1e-12  # 1e-9 mm


def load_character():
    spec = importlib.util.spec_from_file_location("character", ROOT / "examples" / "character.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


character = load_character()


def model(side="L"):
    return naturust.SwayModel(400, "bra", adult=True, side=side, softness=1.3)


def mesh(rest, tip, size, seed=7, count=600):
    """A vertex on each of the 19 points, then vertices scattered around them, some out of reach."""
    rng = random.Random(seed)
    n3 = rest["N3"]
    on_points = [tuple(t + size * (p - n) for t, p, n in zip(tip, rest[k], n3)) for k in naturust.POINTS]
    scattered = []
    for i in range(count):
        p = rest[naturust.POINTS[i % 19]]
        sd = 0.012 if i % 3 else 0.06
        scattered.append(tuple(t + size * (c - n + rng.gauss(0, sd)) for t, c, n in zip(tip, p, n3)))
    return on_points + scattered


CASES = [("L", 1.0, {}), ("R", 1.0, {}), ("L", 1.6 / 1.7, {}), ("R", 1.85 / 1.7, {"spread": 0.03, "reach": 0.07})]


@pytest.mark.parametrize("side,size,options", CASES)
def test_weights_equal_vertex_weights(side, size, options):
    rest, tip = model(side).rest, TIPS[side]
    vertices = mesh(rest, tip, size)
    vmap = naturust.VertexMap(vertices, tip, rest, size=size, **options)
    assert len(vmap) == len(vertices)
    outside = 0
    for i, v in enumerate(vertices):
        expected = character.vertex_weights(v, tip, rest, size, **options)
        ours = vmap.weights(i)
        assert list(ours) == [k for k in naturust.POINTS if k in expected]
        assert all(abs(ours[k] - w) < WEIGHT_TOLERANCE for k, w in expected.items())
        outside += not expected
    assert 0 < outside < len(vertices)


def turn(i):
    a, b = 0.3 * math.sin(i / 9), 0.2 * math.cos(i / 7)
    yaw = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    pitch = [[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]
    return [[sum(yaw[r][k] * pitch[k][c] for k in range(3)) for c in range(3)] for r in range(3)]


def expected_apply(weights, moved, size, rotation):
    out = []
    for w in weights:
        local = [size * sum(x * moved[p][a] for p, x in w.items()) for a in range(3)]
        out.append(character.mul(rotation, local) if rotation is not None else local)
    return np.array(out).reshape(len(weights), 3)


@pytest.mark.parametrize("side,size,options", CASES)
@pytest.mark.parametrize("rotate", [False, True])
def test_apply_equals_the_character_formula(side, size, options, rotate):
    m = model(side)
    rest, tip = m.rest, TIPS[side]
    vertices = mesh(rest, tip, size)
    vmap = naturust.VertexMap(vertices, tip, rest, size=size, **options)
    weights = [character.vertex_weights(v, tip, rest, size, **options) for v in vertices]
    for i in range(0, STEPS, 8):
        moved = m.step(DT, *synthetic(i * DT))
        rotation = turn(i) if rotate else None
        ours = vmap.apply(moved, rotation)
        expected = expected_apply(weights, moved, size, rotation)
        shape = (len(vertices), 3)
        context = f"side={side}, size={size}, rotate={rotate}, frame {i + 1}"
        assert ours.shape == expected.shape == shape, context
        assert ours.dtype == np.float64, context
        assert_numeric_rows(ours, expected, shape=shape, atol=APPLY_TOLERANCE_M, context=context, item="vertex")
    assert np.any(ours != 0)


def test_apply_takes_one_frame_of_run():
    m, twin = model(), model()
    rest, tip = m.rest, TIPS["L"]
    vmap = naturust.VertexMap(mesh(rest, tip, 1.0), tip, rest)
    drives, arms = zip(*(synthetic(i * DT) for i in range(20)))
    frames = m.run(DT, drives, arms)
    for frame, d, a in zip(frames, drives, arms):
        moved = twin.step(DT, d, a)
        np.testing.assert_array_equal(vmap.apply(frame), vmap.apply(moved))
        np.testing.assert_array_equal(vmap.apply(frame, turn(3)), vmap.apply(moved, turn(3)))


def test_inputs_convert_like_asarray():
    rest, tip = model().rest, TIPS["L"]
    vertices = mesh(rest, tip, 1.0)
    as_rows = np.array(vertices)
    expected = naturust.VertexMap(vertices, tip, rest)
    for given in [as_rows.astype(np.float32), np.asfortranarray(as_rows), np.hstack([as_rows, as_rows])[:, 3:],
                  tuple(vertices)]:
        ours = naturust.VertexMap(given, np.array(tip), rest)
        exact = naturust.VertexMap(np.asarray(given, dtype=np.float64).tolist(), tip, rest)
        assert len(ours) == len(expected)
        assert all(ours.weights(i) == exact.weights(i) for i in range(len(ours)))
    rest_rows = np.array([rest[k] for k in naturust.POINTS])
    by_rows = naturust.VertexMap(vertices, tip, rest_rows)
    assert all(by_rows.weights(i) == expected.weights(i) for i in range(len(vertices)))


@pytest.mark.parametrize("vertices", [[], np.empty((0, 3)), np.empty((0,))])
def test_zero_vertices(vertices):
    vmap = naturust.VertexMap(vertices, TIPS["L"], model().rest)
    assert len(vmap) == 0
    out = vmap.apply(model().rest)
    assert out.shape == (0, 3) and out.dtype == np.float64


@pytest.mark.parametrize("change", [
    {"vertices": np.zeros((4, 2))},
    {"vertices": np.zeros((4,))},
    {"vertices": np.zeros((4, 3, 1))},
    {"tip": (0.0, 1.0)},
    {"tip": np.zeros((1, 3))},
    {"rest": np.zeros((18, 3))},
    {"vertices": [[0.0, float("nan"), 0.0]]},
    {"tip": (0.0, float("inf"), 0.0)},
    {"size": 0.0},
    {"spread": -1.0},
    {"reach": float("nan")},
])
def test_wrong_input_to_the_constructor_is_a_value_error(change):
    args = {"vertices": [TIPS["L"]], "tip": TIPS["L"], "rest": model().rest, **change}
    options = {k: args.pop(k) for k in ("size", "spread", "reach") if k in args}
    with pytest.raises(ValueError):
        naturust.VertexMap(args["vertices"], args["tip"], args["rest"], **options)


def test_rest_without_a_point_is_a_value_error_and_extra_names_are_ignored():
    rest = model().rest
    vmap = naturust.VertexMap([TIPS["L"]], TIPS["L"], {**rest, "extra": (9.0, 9.0, 9.0)})
    displacement = {k: (0.0, 0.001, 0.0) for k in naturust.POINTS}
    assert vmap.apply({**displacement, "extra": "ignored"})[0, 1] > 0
    del displacement["B3"]
    with pytest.raises(ValueError, match="B3"):
        vmap.apply(displacement)
    del rest["N3"]
    with pytest.raises(ValueError, match="N3"):
        naturust.VertexMap([TIPS["L"]], TIPS["L"], rest)


@pytest.mark.parametrize("displacement,rotation", [
    (np.zeros((18, 3)), None),
    (np.zeros((19, 2)), None),
    (np.zeros((2, 19, 3)), None),
    (np.zeros((19, 3)), np.eye(2)),
    (np.zeros((19, 3)), np.zeros(9)),
])
def test_a_wrong_shape_to_apply_is_a_value_error(displacement, rotation):
    vmap = naturust.VertexMap([TIPS["L"]], TIPS["L"], model().rest)
    with pytest.raises(ValueError):
        vmap.apply(displacement, rotation)


def test_apply_passes_nan_through():
    vmap = naturust.VertexMap([TIPS["L"]], TIPS["L"], model().rest)
    out = vmap.apply(np.full((19, 3), np.nan))
    assert np.isnan(out).all()


def test_weights_out_of_range_or_negative_is_an_index_error():
    vmap = naturust.VertexMap([TIPS["L"], TIPS["L"]], TIPS["L"], model().rest)
    assert vmap.weights(1) == vmap.weights(0)
    for i in (2, -1, 10**30):
        with pytest.raises(IndexError):
            vmap.weights(i)


def test_one_map_serves_several_threads_at_once():
    m = model()
    rest, tip = m.rest, TIPS["L"]
    vmap = naturust.VertexMap(mesh(rest, tip, 1.0, count=20_000), tip, rest)
    frame = m.run(DT, *zip(*(synthetic(i * DT) for i in range(30))))[-1]
    expected = vmap.apply(frame, turn(5))
    results = []

    def work():
        results.append(all(np.array_equal(vmap.apply(frame, turn(5)), expected) for _ in range(20)))

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [True] * 4


def test_a_defaultdict_without_points_is_a_value_error_and_is_not_filled():
    from collections import defaultdict

    vmap = naturust.VertexMap([TIPS["L"]], TIPS["L"], model().rest)
    displacement = defaultdict(lambda: (0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        vmap.apply(displacement)
    assert len(displacement) == 0


@pytest.mark.parametrize("value", [np.zeros((1, 3)), (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)])
def test_a_point_of_the_wrong_shape_is_a_value_error(value):
    m = model()
    vmap = naturust.VertexMap([TIPS["L"]], TIPS["L"], m.rest)
    with pytest.raises(ValueError):
        vmap.apply({**m.rest, "T1": value})


def test_a_huge_index_is_an_index_error():
    vmap = naturust.VertexMap([TIPS["L"]], TIPS["L"], model().rest)
    with pytest.raises(IndexError):
        vmap.weights(10**5000)


@pytest.mark.parametrize("option", ["size", "spread", "reach"])
def test_an_option_too_large_for_a_float_is_a_value_error(option):
    with pytest.raises(ValueError):
        naturust.VertexMap([TIPS["L"]], TIPS["L"], model().rest, **{option: 10**400})
