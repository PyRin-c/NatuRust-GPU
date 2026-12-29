"""Compute one crowd with natupy and with naturust, check they agree, and write a page that plays both side by side.

python tools/crowd_demo.py --adult [--people 200] [--frames 60] [-o crowd.html]

Each person is a left and a right SwayModel (SPEC 11.1). Only the step() calls are timed, one thread each.
"""
import argparse
import html
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import natupy  # noqa: E402
import naturust  # noqa: E402

FPS, HZ, LOOP_FRAMES = 60, 2.5, 24
DT = 1 / FPS
FRAME_BUDGET_MS = 1000 / FPS
TOLERANCE_MM = 1e-9
CASES = [(v, c) for v in natupy.VOLUMES_ML for c in natupy.CONDITIONS]


def count(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value
    return parse


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="crowd_demo.py", description="Play one crowd computed by natupy and naturust.",
                                     allow_abbrev=False)
    parser.add_argument("--adult", action="store_true", help="state that every body is an adult (required)")
    parser.add_argument("--people", type=count(1), default=200)
    parser.add_argument("--frames", type=count(2), default=60)
    parser.add_argument("-o", "--output", type=Path, default=Path("crowd.html"))
    args = parser.parse_args(argv)
    if not args.adult:
        parser.error("--adult is required: the model is only for adult bodies")
    return args


def bounce_loop():
    """The 24-frame loop of examples/bounce.py: drives and arm swings."""
    positions, rotations, arms = [], [], []
    for i in range(LOOP_FRAMES):
        a = 2 * math.pi * HZ * i / FPS
        yaw = 0.10 * math.sin(a)
        positions.append((0.0, 1.19 + 0.04 * math.cos(a), 0.0))
        rotations.append([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
        arms.append(natupy.arm_swing(20 * math.sin(a), -20 * math.sin(a)))
    return natupy.drive_from_poses(positions, rotations, FPS, loop=True), arms


def simulate(model_class, people, frames, loop):
    """Per-frame times in ms and, per frame, each person's (left, right) displacement."""
    drives, arms = loop
    crowd = [(model_class(*CASES[i % len(CASES)], adult=True, side="L"),
              model_class(*CASES[i % len(CASES)], adult=True, side="R")) for i in range(people)]
    times_ms, results = [], []
    for f in range(frames):
        work = [(left, right, drives[(i + f) % LOOP_FRAMES], arms[(i + f) % LOOP_FRAMES])
                for i, (left, right) in enumerate(crowd)]
        frame, elapsed_ns = [], 0
        for left, right, d, a in work:
            start = time.perf_counter_ns()
            left_result = left.step(DT, d, a)
            right_result = right.step(DT, d, a)
            elapsed_ns += time.perf_counter_ns() - start
            frame.append((left_result, right_result))
        times_ms.append(elapsed_ns / 1e6)
        results.append(frame)
    return times_ms, results


def largest_difference_mm(a, b):
    """A NaN counts as an infinite difference; max() alone would skip it."""
    differences = (abs(p - q)
                   for frame_a, frame_b in zip(a, b)
                   for person_a, person_b in zip(frame_a, frame_b)
                   for side_a, side_b in zip(person_a, person_b)
                   for name in natupy.POINTS
                   for p, q in zip(side_a[name], side_b[name]))
    return 1000 * max(math.inf if math.isnan(d) else d for d in differences)


def timing(times_ms):
    """Median and nearest-rank 95th percentile, without the first frame, which does not advance the dynamics."""
    measured = sorted(times_ms[1:])
    return statistics.median(measured), measured[math.ceil(0.95 * len(measured)) - 1]


def ms(value):
    return f"{value:.3f} ms"


def report(name, times_ms, people):
    median, p95 = timing(times_ms)
    fit = int(people * FRAME_BUDGET_MS / median)
    print(f"{name}: median {ms(median)}, p95 {p95:.3f} ms, {1000 / median:.1f} frames/s, "
          f"about {fit} people fit in {FRAME_BUDGET_MS:.1f} ms")
    return median


def tips_mm(results):
    return [[round(1000 * left["N3"][1], 4) for left, _ in frame] for frame in results]


def machine():
    name = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True).stdout.strip() or name
        except (OSError, subprocess.CalledProcessError):
            pass
    return f"{name}, {platform.platform()}"


def page(people, frames, python, rust):
    reach = max(abs(v) for side in (python, rust) for frame in side["tip"] for v in frame) or 1e-9
    data = {"people": people, "range": [-reach, reach], "python": python, "rust": rust,
            "ratio": f"{python['median_value'] / rust['median_value']:.1f}x"}
    version = ".".join(map(str, sys.version_info[:3]))
    notes = (f"Playback of precomputed results. Measured on {machine()}, Python {version}, {people} people, "
             f"{frames} frames, both on 1 thread. Each side shows every frame for its recorded compute time or "
             f"1/60 s, whichever is longer, so playback is capped at 60 fps and the visible gap is smaller than "
             f"the gap in compute time.")
    return (TEMPLATE.replace("__NOTES__", html.escape(notes))
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))


def main(argv=None):
    args = parse_args(argv)
    loop = bounce_loop()
    python_ms, python_results = simulate(natupy.SwayModel, args.people, args.frames, loop)
    rust_ms, rust_results = simulate(naturust.SwayModel, args.people, args.frames, loop)
    difference = largest_difference_mm(python_results, rust_results)
    if not difference < TOLERANCE_MM:
        print(f"crowd_demo: natupy and naturust differ by {difference:.3g} mm (limit {TOLERANCE_MM:g} mm); "
              "no page written", file=sys.stderr)
        return 1
    python_median = report("natupy", python_ms, args.people)
    rust_median = report("naturust", rust_ms, args.people)
    print(f"Rust is {python_median / rust_median:.1f}x faster per frame (median)")
    sides = [{"ms": times, "median": ms(median), "median_value": median, "tip": tips_mm(results)}
             for times, median, results in ((python_ms, python_median, python_results),
                                            (rust_ms, rust_median, rust_results))]
    args.output.write_text(page(args.people, args.frames, *sides), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NatuPy vs NatuRust crowd</title>
<style>
body { font: 14px/1.4 system-ui, sans-serif; margin: 24px; color: #222; background: #fafafa; }
main { display: flex; gap: 32px; flex-wrap: wrap; }
section { flex: 1 1 420px; }
h2 { margin: 0 0 8px; font-size: 18px; }
canvas.crowd { width: 100%; max-width: 480px; aspect-ratio: 1; background: #ddd; display: block; }
.stats { font-variant-numeric: tabular-nums; margin: 8px 0; }
.legend { display: flex; align-items: center; gap: 8px; margin: 16px 0; }
.legend > span:not(:last-child) { white-space: nowrap; }
.bar { width: 240px; height: 14px; background: linear-gradient(to right, #2166ac, #f7f7f7, #b2182b); }
button { font-size: 15px; padding: 6px 18px; margin-right: 8px; }
p.notes { max-width: 980px; color: #444; }
</style>
</head>
<body>
<h1>Same crowd, Python and Rust</h1>
<p><button id="play">Play</button><button id="stop">Stop</button>
<span>Rust computes a frame <strong id="ratio"></strong> faster (median).</span></p>
<main>
<section><h2>Python (natupy)</h2><canvas class="crowd" id="python" width="480" height="480"></canvas>
<div class="stats">Median compute per frame: <strong id="python-median"></strong><br>
Frame <span id="python-frame"></span> &middot; playback <span id="python-time"></span></div></section>
<section><h2>Rust (naturust)</h2><canvas class="crowd" id="rust" width="480" height="480"></canvas>
<div class="stats">Median compute per frame: <strong id="rust-median"></strong><br>
Frame <span id="rust-frame"></span> &middot; playback <span id="rust-time"></span></div></section>
</main>
<div class="legend"><span id="low"></span><div class="bar"></div><span id="high"></span>
<span>Each square is one person. Colour: vertical displacement of the left tip (N3) in mm,
blue down, red up; one scale for both sides, everyone and every frame.</span></div>
<p class="notes">__NOTES__</p>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const [low, high] = data.range;
const STOPS = [[33, 102, 172], [247, 247, 247], [178, 24, 43]];
function colour(v) {
  const t = Math.min(1, Math.max(0, (v - low) / (high - low))) * 2;
  const i = Math.min(1, Math.floor(t)), f = t - i, a = STOPS[i], b = STOPS[i + 1];
  return "rgb(" + a.map((c, k) => Math.round(c + (b[k] - c) * f)).join(",") + ")";
}
const cols = Math.ceil(Math.sqrt(data.people));
// At most 60 frames per second; the slack absorbs jitter in the paint timestamps.
const SHORTEST_MS = 1000 / 60 - 2;
function makeSide(name) {
  const side = data[name], canvas = document.getElementById(name), ctx = canvas.getContext("2d");
  const durations = side.ms.map(m => Math.max(m, 1000 / 60));
  const starts = [];
  let total = 0;
  for (const d of durations) { starts.push(total); total += d; }
  const cell = canvas.width / cols, gap = cell > 4 ? 1 : 0;
  document.getElementById(name + "-median").textContent = side.median;
  let shown = -1, drawnAt = -Infinity;
  function draw(frame, now) {
    shown = frame;
    drawnAt = now;
    side.tip[frame].forEach((v, i) => {
      ctx.fillStyle = colour(v);
      ctx.fillRect((i % cols) * cell, Math.floor(i / cols) * cell, cell - gap, cell - gap);
    });
    document.getElementById(name + "-frame").textContent = (frame + 1) + " / " + side.tip.length;
  }
  function show(elapsed, now) {
    const due = shown + 1 < starts.length && starts[shown + 1] <= elapsed;
    if (due && now - drawnAt >= SHORTEST_MS) draw(shown + 1, now);
    document.getElementById(name + "-time").textContent = (Math.min(elapsed, total) / 1000).toFixed(2) + " s";
    return shown === starts.length - 1 && elapsed >= total;
  }
  return { show, reset(now) { shown = -1; drawnAt = -Infinity; show(0, now); } };
}
const sides = [makeSide("python"), makeSide("rust")];
document.getElementById("ratio").textContent = data.ratio;
document.getElementById("low").textContent = low.toFixed(1) + " mm";
document.getElementById("high").textContent = "+" + high.toFixed(1) + " mm";
sides.forEach(s => s.reset(performance.now()));
let request = 0;
function stop() { cancelAnimationFrame(request); request = 0; }
document.getElementById("play").addEventListener("click", () => {
  stop();
  const start = performance.now();
  sides.forEach(s => s.reset(start));
  const tick = now => {
    const done = sides.map(s => s.show(now - start, now));
    request = done.every(Boolean) ? 0 : requestAnimationFrame(tick);
  };
  request = requestAnimationFrame(tick);
});
document.getElementById("stop").addEventListener("click", stop);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    sys.exit(main())
