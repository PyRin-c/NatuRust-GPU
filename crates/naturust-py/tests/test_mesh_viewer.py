"""tools/mesh_viewer.py: the surface mesh page for one person and for a crowd (SPEC 12)."""
import base64
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import naturust

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "mesh_viewer.py"
POINT_TOLERANCE_M = 1e-12
MIRRORED_DRIVE = np.array([-1, 1, 1, 1, -1, -1, 1, -1, -1], dtype=float)


def load_tool():
    spec = importlib.util.spec_from_file_location("mesh_viewer", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


viewer = load_tool()


def run(tmp_path, *args):
    out = tmp_path / "mesh.html"
    done = subprocess.run([sys.executable, str(TOOL), *args, "-o", str(out)], capture_output=True, text=True, cwd=ROOT)
    return done, out


def page_data(html):
    found = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(found.group(1))


def rest_array(model):
    return np.array([model.rest[p] for p in naturust.POINTS])


@pytest.mark.parametrize("args", [[], ["--people", "0"], ["--people", "-3"], ["--people", "x"],
                                  ["--people", str(viewer.MAX_PEOPLE + 1)]])
def test_missing_adult_or_bad_people_exits_2_without_a_page(tmp_path, args):
    adult = [] if not args else ["--adult"]
    done, out = run(tmp_path, *adult, *args)
    assert done.returncode == 2
    assert not out.exists()


@pytest.mark.parametrize("people", [1, 36])
def test_page_is_self_contained_and_labels_everyone(tmp_path, people):
    done, out = run(tmp_path, "--adult", "--people", str(people))
    assert done.returncode == 0, done.stderr
    html = out.read_text(encoding="utf-8")
    markup = re.sub(r'<script id="data" type="application/json">.*?</script>', "", html, flags=re.S)
    assert re.search(r"https?:|//[a-z]|<link|<img|<iframe|@import|url\(|\bsrc=", markup, re.I) is None
    assert re.search(r"https?:", html, re.I) is None
    assert re.search(r"<button[^>]*>\s*Play", html) and re.search(r"<button[^>]*>\s*Stop", html)
    assert "not an FEM mesh" in html and "interpolat" in html
    data = page_data(html)
    assert len(data["people"]) == people
    for i, person in enumerate(data["people"]):
        volume, condition, _ = viewer.person(i)
        assert person["label"] == f"{volume:g} mL, {condition}"
    assert data["legend_mm"] > 0


def test_default_crowd_is_50_to_100_people_and_100_fit_in_a_small_page(tmp_path):
    assert 50 <= viewer.DEFAULT_PEOPLE <= 100 and viewer.MAX_PEOPLE >= 100
    done, out = run(tmp_path, "--adult")
    assert done.returncode == 0, done.stderr
    assert len(page_data(out.read_text(encoding="utf-8"))["people"]) == viewer.DEFAULT_PEOPLE
    done, out = run(tmp_path, "--adult", "--people", "100")
    assert done.returncode == 0, done.stderr
    assert out.stat().st_size < 6e6


def test_neighbours_differ_in_size_condition_and_phase():
    crowd = [viewer.person(i) for i in range(viewer.MAX_PEOPLE)]
    assert len({(v, c) for v, c, _ in crowd[:36]}) == 36
    for n in (6, 9):
        assert len({v for v, _, _ in crowd[:n]}) == n
        assert len({c for _, c, _ in crowd[:n]}) >= 3
    phases = [p for _, _, p in crowd]
    assert len(set(phases)) == len(phases)
    steps = np.diff(phases)
    assert np.all(steps > 0) and np.all(steps <= 0.5)
    assert phases[-1] - phases[0] < viewer.LOOP_FRAMES


@pytest.mark.parametrize("steps", [viewer.FINE, viewer.COARSE])
def test_rest_surface_passes_through_the_19_points_without_folding(steps):
    for volume in naturust.VOLUMES_ML:
        for condition in naturust.CONDITIONS:
            model = naturust.SwayModel(volume, condition, adult=True)
            surface = viewer.surface(model.rest, steps)
            assert np.array_equal(surface.vertices[surface.points], rest_array(model))
            assert viewer.fold_count(surface, surface.vertices) == 0, (volume, condition)


def step_displacements(model, drives, arms):
    return np.array([[d[p] for p in naturust.POINTS]
                     for d in (model.step(viewer.DT, list(drive), float(arm)) for drive, arm in zip(drives, arms))])


@pytest.mark.parametrize("index", [0, 13, 35])
def test_point_vertices_match_step_for_the_same_input(index):
    volume, condition, phase = viewer.person(index)
    drives, arms = viewer.person_input(phase)
    for side in "LR":
        surface, frames = viewer.side_frames(naturust.SwayModel(volume, condition, adult=True, side=side), drives, arms)
        expected = step_displacements(naturust.SwayModel(volume, condition, adult=True, side=side), drives, arms)
        assert frames.shape == (len(drives), len(surface.vertices), 3)
        assert np.max(np.abs(frames[:, surface.points] - expected)) < POINT_TOLERANCE_M
        assert max(viewer.fold_count(surface, surface.vertices + f) for f in frames) == 0


def test_right_is_the_mirror_of_left_for_the_same_input():
    drives, arms = viewer.person_input(0.75)
    left_surface, left = viewer.side_frames(naturust.SwayModel(635.07, "bikini", adult=True, side="L"),
                                            drives * MIRRORED_DRIVE, -arms)
    right_surface, right = viewer.side_frames(naturust.SwayModel(635.07, "bikini", adult=True, side="R"), drives, arms)
    mirror = np.array([-1.0, 1.0, 1.0])
    assert np.array_equal(right_surface.vertices, left_surface.vertices * mirror)
    assert np.array_equal(right_surface.quads, left_surface.quads)
    assert np.max(np.abs(right - left * mirror)) < 1e-15


def test_page_frames_decode_to_step_within_the_stored_resolution(tmp_path):
    done, out = run(tmp_path, "--adult", "--people", "2")
    assert done.returncode == 0, done.stderr
    data = page_data(out.read_text(encoding="utf-8"))
    person = data["people"][1]
    volume, condition, phase = viewer.person(1)
    drives, arms = viewer.person_input(phase)
    points = np.array(data["points"])
    for side, key in (("L", "left"), ("R", "right")):
        stored = np.frombuffer(base64.b64decode(person[key]["frames"]), dtype="<i2").astype(float)
        frames = stored.reshape(data["frames"], -1, 3) * data["scale_m"]
        expected = step_displacements(naturust.SwayModel(volume, condition, adult=True, side=side), drives, arms)
        recorded = expected[-data["frames"]:]
        assert np.max(np.abs(frames[:, points] - recorded)) <= data["scale_m"] / 2 + 1e-12


@pytest.mark.parametrize("steps", [viewer.FINE, viewer.COARSE])
def test_no_quad_folds_or_crosses_in_any_frame_of_36_people(steps):
    folded = [(label, key, k) for label, sides in viewer.simulate(36, steps=steps)
              for key, (surf, frames) in sides.items()
              for k, f in enumerate(frames) if viewer.fold_count(surf, surf.vertices + f)]
    assert folded == []


def test_neighbours_across_and_down_differ_for_every_column_count_the_page_may_use(tmp_path):
    crowd = [viewer.person(i)[:2] for i in range(viewer.MAX_PEOPLE)]
    usable = [c for c in range(1, viewer.MAX_PEOPLE + 1) if all(c % m for m in viewer.AVOID_COLUMN_MULTIPLES)]
    assert set(range(1, 4)) <= set(usable) and len(usable) > viewer.MAX_PEOPLE / 2
    for columns in usable:
        for i in range(viewer.MAX_PEOPLE):
            for j in ([i + 1] if (i + 1) % columns else []) + [i + columns]:
                if j < viewer.MAX_PEOPLE:
                    assert crowd[i][0] != crowd[j][0] and crowd[i][1] != crowd[j][1], (columns, i, j)
    done, out = run(tmp_path, "--adult", "--people", "3")
    assert done.returncode == 0, done.stderr
    assert page_data(out.read_text(encoding="utf-8"))["avoid_column_multiples"] == list(viewer.AVOID_COLUMN_MULTIPLES)


def test_small_crowds_get_the_fine_mesh_and_large_ones_the_coarse_mesh(tmp_path):
    assert viewer.mesh_steps(1) == viewer.FINE and viewer.mesh_steps(viewer.DEFAULT_PEOPLE) == viewer.COARSE
    for people in ("1", "20"):
        done, out = run(tmp_path, "--adult", "--people", people)
        assert done.returncode == 0, done.stderr
        rows, columns = page_data(out.read_text(encoding="utf-8"))["shape"]
        assert (rows - 1, (columns - 1) // 4) == viewer.mesh_steps(int(people))


def test_output_cannot_overwrite_the_page_template(tmp_path):
    template = TOOL.with_name("mesh_viewer.html")
    before = template.read_bytes()
    done = subprocess.run([sys.executable, str(TOOL), "--adult", "-o", "mesh_viewer.html"], capture_output=True,
                          text=True, cwd=TOOL.parent)
    assert done.returncode == 2
    assert template.read_bytes() == before


def test_output_cannot_overwrite_the_template_through_a_hard_link(tmp_path):
    template = TOOL.with_name("mesh_viewer.html")
    before = template.read_bytes()
    alias = tmp_path / "mesh.html"
    try:
        os.link(template, alias)
    except OSError:
        pytest.skip("hard links are not available here")
    done, _ = run(tmp_path, "--adult")
    assert done.returncode == 2
    assert template.read_bytes() == before
