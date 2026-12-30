"""Check the speed targets of docs/SPEC.md 8.3.

cargo bench -p naturust-bench --bench perf
python tools/bench_ratio.py [--reference] [--criterion target/criterion]

Times the reference implementation (src/natupy), naturust's step() and run() in this Python, and reads the
Rust step, VertexMap::apply and crowd times from criterion's medians. Without --reference the limits are the
CI ones, which catch only large regressions; with it, the Apple M2 targets. Exits 1 if any target is missed.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DT = 1 / 60
INPUTS = 160
RUN_FRAMES = 10_000
REPEATS = 7
TARGETS = ("step", "vertex_map_apply", "crowd_1000")
REFERENCE_PYTHON = (3, 11)


class Times(NamedTuple):
    reference_us: float
    py_step_us: float
    py_run_us: float
    rust_step_us: float
    apply_us: float
    crowd_ms: float


class Result(NamedTuple):
    id: str
    what: str
    value: str
    limit: str
    ok: bool


class MissingResult(Exception):
    pass


def ratio(x: float) -> str:
    """Rounded down, so that a ratio short of its limit never prints as the limit."""
    return f"{math.floor(x * 10) / 10:.1f}x"


def duration(x: float, unit: str) -> str:
    """Rounded up, so that a time over its limit never prints as the limit."""
    return f"{math.ceil(x * 100) / 100:.2f} {unit}"


def judge(t: Times, reference: bool) -> List[Result]:
    p1, p2, p3 = (t.reference_us / x for x in (t.rust_step_us, t.py_step_us, t.py_run_us))
    if reference:
        rows = [
            ("P1", "Rust step", f"{duration(t.rust_step_us, 'us')}, {ratio(p1)}", "<= 4 us and >= 150x",
             t.rust_step_us <= 4.0 and p1 >= 150.0),
            ("P2", "Python step()", ratio(p2), ">= 80x", p2 >= 80.0),
            ("P3", "Python run() per frame", duration(t.py_run_us, "us"), f"<= 1.2 x P1 = {1.2 * t.rust_step_us:.3f} us",
             t.py_run_us <= 1.2 * t.rust_step_us),
            ("P5", "VertexMap::apply", duration(t.apply_us, "us"), "<= 500 us", t.apply_us <= 500.0),
            ("P6", "crowd, 1,000 people", duration(t.crowd_ms, "ms"), "<= 10 ms", t.crowd_ms <= 10.0),
        ]
    else:
        rows = [
            ("P1", "Rust step", ratio(p1), ">= 50x", p1 >= 50.0),
            ("P2", "Python step()", ratio(p2), ">= 25x", p2 >= 25.0),
            ("P3", "Python run() per frame", ratio(p3), ">= 50x", p3 >= 50.0),
            ("P5", "VertexMap::apply", duration(t.apply_us, "us"), "<= 2000 us", t.apply_us <= 2000.0),
            ("P6", "crowd, 1,000 people", duration(t.crowd_ms, "ms"), "<= 50 ms", t.crowd_ms <= 50.0),
        ]
    return [Result(*row) for row in rows]


def read_criterion(root: Path) -> Tuple[float, float, float]:
    """Medians of step and apply in us, and of the crowd in ms."""
    ns = []
    for name in TARGETS:
        path = root / name / "new" / "estimates.json"
        try:
            ns.append(json.loads(path.read_text())["median"]["point_estimate"])
        except FileNotFoundError:
            raise MissingResult(f"{path} not found: run `cargo bench -p naturust-bench --bench perf` first") from None
    return ns[0] / 1e3, ns[1] / 1e3, ns[2] / 1e6


def inputs() -> Tuple[List[List[float]], List[float]]:
    sys.path.insert(0, str(ROOT / "tests"))
    from motion import synthetic

    drives, arms = zip(*(synthetic(i / 120) for i in range(INPUTS)))
    return [list(d) for d in drives], list(arms)


def per_step_us(model, drives, arms, cycles: int) -> float:
    """Median over REPEATS runs of the time of one step() call."""
    runs = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for _ in range(cycles):
            for d, a in zip(drives, arms):
                model.step(DT, d, a)
        runs.append((time.perf_counter() - start) / (cycles * INPUTS) * 1e6)
    return statistics.median(runs)


def measure_python() -> Tuple[float, float, float]:
    """Per-step time in us of the reference, of naturust's step() and of naturust's run() for 10,000 frames."""
    sys.path.insert(0, str(ROOT / "src"))
    import natupy
    import naturust

    if not Path(natupy.__file__).resolve().is_relative_to(ROOT / "src"):
        raise RuntimeError(f"natupy must be the reference in src/, not {natupy.__file__}")
    drives, arms = inputs()
    reference = per_step_us(natupy.SwayModel(400, "none", adult=True), drives, arms, cycles=1)
    step = per_step_us(naturust.SwayModel(400, "none", adult=True), drives, arms, cycles=50)
    n = RUN_FRAMES // INPUTS + 1
    run_drives, run_arms = (drives * n)[:RUN_FRAMES], (arms * n)[:RUN_FRAMES]
    runs = []
    for _ in range(REPEATS):
        model = naturust.SwayModel(400, "none", adult=True)
        start = time.perf_counter()
        model.run(DT, run_drives, run_arms)
        runs.append((time.perf_counter() - start) / RUN_FRAMES * 1e6)
    return reference, step, statistics.median(runs)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", action="store_true", help="compare with the Apple M2 targets")
    parser.add_argument("--criterion", type=Path, default=ROOT / "target" / "criterion",
                        help="criterion's output directory")
    args = parser.parse_args(argv)
    if sys.version_info[:2] != REFERENCE_PYTHON:
        print("SPEC 8.3 compares with the reference on Python %d.%d; this is Python %s"
              % (*REFERENCE_PYTHON, sys.version.split()[0]), file=sys.stderr)
        return 1
    try:
        rust_step, apply, crowd = read_criterion(args.criterion)
    except MissingResult as e:
        print(e, file=sys.stderr)
        return 1
    times = Times(*measure_python(), rust_step, apply, crowd)
    print(f"Python {sys.version.split()[0]}: reference {times.reference_us:.0f} us, step() "
          f"{times.py_step_us:.2f} us, run() {times.py_run_us:.2f} us per frame")
    results = judge(times, args.reference)
    for r in results:
        print(f"{r.id}  {'ok  ' if r.ok else 'FAIL'}  {r.what:<24} {r.value:<18} {r.limit}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
