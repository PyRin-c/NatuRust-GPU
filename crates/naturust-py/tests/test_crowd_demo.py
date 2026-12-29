"""tools/crowd_demo.py: the crowd computed by natupy and naturust, played side by side (SPEC 11.2, 11.4)."""
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import natupy
import naturust
import pytest

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "crowd_demo.py"


def run(tmp_path, *args):
    out = tmp_path / "crowd.html"
    done = subprocess.run([sys.executable, str(TOOL), *args, "-o", str(out)], capture_output=True, text=True, cwd=ROOT)
    return done, out


def load_tool():
    spec = importlib.util.spec_from_file_location("crowd_demo", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def page_data(html):
    found = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(found.group(1))


def stdout_median(stdout, side):
    return re.search(rf"^{side}: median (\S+ ms)", stdout, re.M).group(1)


def test_small_crowd_writes_a_self_contained_page(tmp_path):
    done, out = run(tmp_path, "--adult", "--people", "8", "--frames", "10")
    assert done.returncode == 0, done.stderr
    html = out.read_text(encoding="utf-8")
    assert re.search(r"https?:|//[a-z]|<link|<img|<iframe|@import|url\(|\bsrc=", html, re.I) is None
    assert re.search(r"<button[^>]*>\s*Play", html) and re.search(r"<button[^>]*>\s*Stop", html)
    assert "autoplay" not in html


def test_page_shows_the_medians_printed_on_stdout(tmp_path):
    done, out = run(tmp_path, "--adult", "--people", "8", "--frames", "10")
    assert done.returncode == 0, done.stderr
    data = page_data(out.read_text(encoding="utf-8"))
    assert data["python"]["median"] == stdout_median(done.stdout, "natupy")
    assert data["rust"]["median"] == stdout_median(done.stdout, "naturust")
    assert re.search(r"^Rust is \S+x faster", done.stdout, re.M)


def test_page_states_what_was_measured(tmp_path):
    done, out = run(tmp_path, "--adult", "--people", "8", "--frames", "10")
    html = out.read_text(encoding="utf-8")
    assert "60 fps" in html
    assert "1 thread" in html
    assert "8 people" in html
    assert f"Python {sys.version_info.major}.{sys.version_info.minor}" in html
    assert "mm" in html


def bounce_inputs():
    fps, hz, frames = 60, 2.5, 24
    positions, rotations, arms = [], [], []
    for i in range(frames):
        a = 2 * math.pi * hz * i / fps
        yaw = 0.10 * math.sin(a)
        positions.append((0.0, 1.19 + 0.04 * math.cos(a), 0.0))
        rotations.append([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        arms.append(natupy.arm_swing(20 * math.sin(a), -20 * math.sin(a)))
    return natupy.drive_from_poses(positions, rotations, fps, loop=True), arms


def test_people_follow_the_cases_and_the_shifted_bounce_loop(tmp_path):
    people, frames = 38, 4
    done, out = run(tmp_path, "--adult", "--people", str(people), "--frames", str(frames))
    assert done.returncode == 0, done.stderr
    data = page_data(out.read_text(encoding="utf-8"))
    drives, arms = bounce_inputs()
    cases = [(v, c) for v in natupy.VOLUMES_ML for c in natupy.CONDITIONS]
    for i in (0, 1, 35, 36, 37):
        left = natupy.SwayModel(*cases[i % 36], adult=True, side="L")
        for f in range(frames):
            k = (i + f) % 24
            expected = 1000 * left.step(1 / 60, drives[k], arms[k])["N3"][1]
            assert data["python"]["tip"][f][i] == pytest.approx(expected, abs=1e-3)
            assert data["rust"]["tip"][f][i] == pytest.approx(expected, abs=1e-3)


def test_both_sides_share_one_colour_range_over_everyone_and_every_frame(tmp_path):
    done, out = run(tmp_path, "--adult", "--people", "8", "--frames", "10")
    data = page_data(out.read_text(encoding="utf-8"))
    values = [v for side in ("python", "rust") for frame in data[side]["tip"] for v in frame]
    low, high = data["range"]
    assert low <= min(values) and high >= max(values)
    assert low < 0 < high


def test_mismatch_of_one_millionth_mm_fails_without_writing_html(tmp_path, monkeypatch, capsys):
    real = naturust.SwayModel

    class Shifted:
        def __init__(self, *args, **kwargs):
            self.model = real(*args, **kwargs)

        def step(self, *args):
            return {name: (x + 1e-9, y + 1e-9, z + 1e-9) for name, (x, y, z) in self.model.step(*args).items()}

    monkeypatch.setattr(naturust, "SwayModel", Shifted)
    out = tmp_path / "crowd.html"
    code = load_tool().main(["--adult", "--people", "8", "--frames", "10", "-o", str(out)])
    assert code == 1
    assert not out.exists()
    assert "differ" in capsys.readouterr().err


def test_nan_in_a_later_point_fails_without_writing_html(tmp_path, monkeypatch):
    real = naturust.SwayModel

    class LateNan:
        def __init__(self, *args, **kwargs):
            self.model = real(*args, **kwargs)

        def step(self, *args):
            points = self.model.step(*args)
            x, _, z = points["B3"]
            return {**points, "B3": (x, math.nan, z)}

    monkeypatch.setattr(naturust, "SwayModel", LateNan)
    out = tmp_path / "crowd.html"
    assert load_tool().main(["--adult", "--people", "2", "--frames", "3", "-o", str(out)]) == 1
    assert not out.exists()


def test_first_frame_is_left_out_of_the_time_statistics(tmp_path, monkeypatch, capsys):
    real = naturust.SwayModel
    calls = []

    class SlowStart:
        def __init__(self, *args, **kwargs):
            self.model = real(*args, **kwargs)

        def step(self, *args):
            if not calls:
                time.sleep(0.5)
            calls.append(None)
            return self.model.step(*args)

    monkeypatch.setattr(naturust, "SwayModel", SlowStart)
    code = load_tool().main(["--adult", "--people", "2", "--frames", "10", "-o", str(tmp_path / "crowd.html")])
    assert code == 0
    p95 = re.search(r"^naturust: median \S+ ms, p95 (\S+) ms", capsys.readouterr().out, re.M).group(1)
    assert float(p95) < 100


@pytest.mark.parametrize("args", [
    ["--people", "8", "--frames", "10"],
    ["--adu", "--people", "8", "--frames", "10"],
    ["--adult", "--people", "0"],
    ["--adult", "--people", "-3"],
    ["--adult", "--people", "2.5"],
    ["--adult", "--frames", "1"],
    ["--adult", "--frames", "x"],
])
def test_bad_arguments_exit_2_without_writing_html(tmp_path, args):
    done, out = run(tmp_path, *args)
    assert done.returncode == 2, done.stdout + done.stderr
    assert not out.exists()
