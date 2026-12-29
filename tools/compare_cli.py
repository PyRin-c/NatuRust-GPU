"""Compare the Rust `naturust` command with `python -m natupy` (SPEC 7, C3).

Usage: python tools/compare_cli.py <path to naturust>

`natupy` must be importable by this Python. Exits 1 if any output differs.
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = [ROOT / "validation" / "run_unseen.csv", ROOT / "validation" / "dance.csv"]
SETTINGS = [
    ["--volume", "400"],
    ["--volume", "400", "--condition", "bra", "--side", "R", "--softness", "1.5", "--damping", "0.5"],
    ["--volume", "100", "--condition", "sports"],
    ["--volume", "743.54", "--condition", "bikini", "--side", "R"],
    ["--volume", "984.55", "--softness", "2", "--damping", "0.25"],
]
TOLERANCE_MM = 1.5e-6
SIX_DECIMALS = re.compile(r"-?[0-9]+\.[0-9]{6}")


def compare(python_text, rust_text):
    """Return the ways `rust_text` breaks SPEC 7's match with `python_text`; empty if none."""
    problems = []
    if "\r" in rust_text:
        problems.append("the Rust output has a CR; lines must end in LF only")
    if not rust_text.endswith("\n"):
        problems.append("the Rust output is missing its final LF")
    want = python_text.removesuffix("\n").split("\n")
    got = rust_text.replace("\r", "").removesuffix("\n").split("\n")
    if want[0] != got[0]:
        problems.append(f"header differs: {got[0][:80]!r} vs {want[0][:80]!r}")
    if len(want) != len(got):
        problems.append(f"{len(got) - 1} rows vs {len(want) - 1} rows")
    for row, (w, g) in enumerate(zip(want[1:], got[1:]), start=1):
        w, g = w.split(","), g.split(",")
        if w[0] != g[0]:
            problems.append(f"row {row}: t is {g[0]!r}, Python wrote {w[0]!r}")
        if len(w) != len(g):
            problems.append(f"row {row}: {len(g)} cells vs {len(w)}")
            continue
        bad = [c for c in w[1:] + g[1:] if not SIX_DECIMALS.fullmatch(c)]
        if bad:
            problems.append(f"row {row}: not a displacement with six decimals: {bad[0]!r}")
            continue
        diff = max(abs(float(a) - float(b)) for a, b in zip(w[1:], g[1:]))
        if diff > TOLERANCE_MM:
            problems.append(f"row {row}: a displacement differs by {diff:.3g} mm")
    return problems


def output_of(command, path):
    subprocess.run(command + ["-o", str(path)], check=True)
    return path.read_bytes().decode("utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("naturust", help="path to the naturust binary")
    a = ap.parse_args()
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        for csv_path in INPUTS:
            for settings in SETTINGS:
                args = [str(csv_path), *settings, "--adult"]
                python = output_of([sys.executable, "-m", "natupy", *args], Path(tmp, "python.csv"))
                rust = output_of([a.naturust, *args], Path(tmp, "rust.csv"))
                problems = compare(python, rust)
                print(f"{'FAIL' if problems else 'ok  '} {csv_path.name} {' '.join(settings)}")
                for p in problems[:10]:
                    print("    " + p)
                failed |= bool(problems)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
