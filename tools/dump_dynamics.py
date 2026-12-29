"""Write the reference z and v of natupy's dynamics for crates/naturust/src/dynamics/tests.rs.

Runs N2 inputs 1, 2 and 4 of docs/SPEC.md 8.1 through natupy.SwayModel and records what its dynamics
sees and ends in. Run it with Python 3.11 or older: from 3.12 on, sum() adds floats with compensation.

Each output line is one event, numbers in repr():
  reset S D          a new model (or reset()) with softness S and damping D
  tune S D           tune() in the middle of a motion
  first D0..D8 A     the first step() after a reset: it only sets the starting input
  step DT D0..D8 A N Z0..Z4 V0..V4
                     a later step(): N substeps, then the state z and v
"""
import argparse
import math
import sys
from pathlib import Path
from typing import Iterator, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from motion import DT, STEPS, synthetic  # noqa: E402
from natupy import CONDITIONS, VOLUMES_ML, SwayModel  # noqa: E402
from natupy import model as natupy_model  # noqa: E402

OUTPUT = ROOT / "crates" / "naturust" / "tests" / "data" / "dynamics"
REQUIRED = ((100.0, "none"), (400.0, "bra"), (743.54, "sports"), (984.55, "bra"))
Event = Tuple[str, ...]


def violent() -> Iterator[Tuple[float, List[float], float]]:
    """N2 input 2: test_violent_input_stays_bounded."""
    for i in range(120):
        s = 1 if i // 6 % 2 else -1
        yield 1 / 60, [60 * s, -9.8 + 80 * s, 60 * s, 12 * s, 12, -12 * s, 300 * s, 300, 300 * s], s


def irregular_times() -> List[float]:
    """N2 input 4: irregular steps, then t = i / 100 for i = 1000 to 1200."""
    times, t = [0.0], 0.0
    for dt in (1 / 120, 1 / 30, 0.0021, 0.002, 0.004, 1 / 7, 0.0005, 0.006, 1 / 60, 0.05) * 3:
        t += dt
        times.append(t)
    return times + [i / 100 for i in range(1000, 1201)]


def record(volume: float, condition: str) -> List[Event]:
    events: List[Event] = []
    model = None

    def start(softness: float, damping: float) -> SwayModel:
        events.append(("reset", repr(softness), repr(damping)))
        return SwayModel(volume, condition, adult=True, softness=softness, damping=damping)

    def step(dt: float, drive: List[float], arm: float) -> None:
        first = model._last is None
        model.step(dt, drive, arm)
        d = [repr(float(x)) for x in drive]
        if first:
            events.append(("first", *d, repr(float(arm))))
            return
        dyn = model._dynamics
        n = max(1, math.ceil(dt / natupy_model._MAX_STEP - 1e-9))
        events.append(("step", repr(dt), *d, repr(float(arm)), str(n), *map(repr, dyn.z), *map(repr, dyn.v)))

    model = start(1.0, 1.0)
    for i in range(STEPS):
        step(DT, *synthetic(i * DT))

    model = start(2.0, 0.25)
    for dt, drive, arm in violent():
        step(dt, drive, arm)

    model = start(1.0, 1.0)
    times = irregular_times()
    middle = len(times) // 2
    for i, t in enumerate(times):
        if i == 15:
            model.tune(softness=1.7, damping=0.4)
            events.append(("tune", "1.7", "0.4"))
        if i == middle:
            model.reset()
            events.append(("reset", repr(model.softness), repr(model.damping)))
        if i == 0:
            step(DT, *synthetic(t))
        else:
            step(t - times[i - 1], *synthetic(t))
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="all 36 cases instead of the 4 required ones")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if sys.version_info >= (3, 12):
        sys.exit("use Python 3.11 or older: sum() compensates from 3.12 on")
    cases = [(v, c) for v in VOLUMES_ML for c in CONDITIONS] if args.all else REQUIRED
    args.out.mkdir(parents=True, exist_ok=True)
    for volume, condition in cases:
        lines = [" ".join(e) for e in record(volume, condition)]
        (args.out / f"{volume:g}_{condition}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
