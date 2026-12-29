"""Write one self-contained page that plays the surface mesh of one person or a crowd."""
import argparse
from pathlib import Path

import naturust

FPS, LOOP_FRAMES = 60, 24
DT = 1 / FPS
MAX_PEOPLE = 96
CASES = [(v, c) for v in naturust.VOLUMES_ML for c in naturust.CONDITIONS]


def person(i):
    volume, condition = CASES[i % len(CASES)]
    return volume, condition, float(i % LOOP_FRAMES)


def person_input(phase):
    raise NotImplementedError


def surface(rest):
    raise NotImplementedError


def fold_count(surf, vertices):
    raise NotImplementedError


def side_frames(model, drives, arms):
    raise NotImplementedError


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mesh_viewer.py")
    parser.add_argument("--adult", action="store_true")
    parser.add_argument("--people", type=int, default=1)
    parser.add_argument("-o", "--output", type=Path, default=Path("mesh.html"))
    args = parser.parse_args(argv)
    args.output.write_text("", encoding="utf-8")


if __name__ == "__main__":
    main()
