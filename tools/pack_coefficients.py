"""Pack src/natupy/data/*.json into crates/naturust/data/coefficients.bin, as docs/SPEC.md 3.1 describes.

Only the Python standard library is used. --check exits with 1 unless the committed file matches.
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "src" / "natupy" / "data"
OUTPUT = ROOT / "crates" / "naturust" / "data" / "coefficients.bin"

MAGIC = b"NATR"
FORMAT = 1
VOLUMES_ML = (100.0, 200.0, 300.0, 400.0, 534.21, 635.07, 743.54, 859.93, 984.55)
CONDITIONS = ("none", "bra", "sports", "bikini")
POINTS = ("T1", "T2", "U1", "U2", "U3", "U4", "U5", "M1", "M2", "M3", "M4", "M5",
          "N1", "N2", "N3", "N4", "N5", "B2", "B3")
OUTPUTS = 3 * len(POINTS)
DOF = 5
STRAPS = 12
HISTORY_FEATURES = 196
REFERENCE_ML = 743.54


def field(obj: Any, path: str) -> Any:
    for key in path.split("."):
        if not isinstance(obj, dict) or key not in obj:
            raise ValueError(f"{path}: missing")
        obj = obj[key]
    return obj


def check_finite(obj: Any, where: str = "") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            check_finite(value, f"{where}.{key}" if where else key)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            check_finite(value, f"{where}[{i}]")
    elif type(obj) is float and not math.isfinite(obj):
        raise ValueError(f"{where}: expected a finite number, got {obj!r}")


def number(x: Any, where: str) -> float:
    if type(x) is not float:
        raise ValueError(f"{where}: expected a number, got {x!r}")
    return x


def vector(x: Any, n: int, where: str) -> List[float]:
    if not isinstance(x, list) or len(x) != n:
        got = len(x) if isinstance(x, list) else type(x).__name__
        raise ValueError(f"{where}: expected {n} values, got {got}")
    return [number(t, f"{where}[{i}]") for i, t in enumerate(x)]


def matrix(x: Any, rows: int, cols: int, where: str) -> List[List[float]]:
    if not isinstance(x, list) or len(x) != rows:
        got = len(x) if isinstance(x, list) else type(x).__name__
        raise ValueError(f"{where}: expected {rows} rows, got {got}")
    return [vector(row, cols, f"{where}[{i}]") for i, row in enumerate(x)]


def by_rows(m: List[List[float]]) -> List[float]:
    return [t for row in m for t in row]


def by_columns(m: List[List[float]]) -> List[float]:
    return [row[j] for j in range(len(m[0])) for row in m]


def output_weights(case: dict, path: str, cols: int) -> List[float]:
    return by_columns(matrix(field(case, path), OUTPUTS, cols, path))


def scalar(case: dict, path: str) -> float:
    return number(field(case, path), path)


def case_values(case: dict, volume_ml: float, condition: str) -> List[float]:
    if case.get("volume_ml") != volume_ml or case.get("condition") != condition:
        raise ValueError(f"volume_ml and condition must be {volume_ml:g} and {condition}")
    values = vector(field(case, "dynamics.center"), 3, "dynamics.center")
    for name, cols in (("force", 3), ("spin", 3), ("spin_squared", 6)):
        values += by_rows(matrix(field(case, f"dynamics.{name}"), DOF, cols, f"dynamics.{name}"))
    values += vector(field(case, "dynamics.arm"), DOF, "dynamics.arm")
    for name in ("stiffness", "damping"):
        values += by_rows(matrix(field(case, f"dynamics.{name}"), DOF, DOF, f"dynamics.{name}"))
    straps = field(case, "dynamics.straps")
    if not isinstance(straps, list) or len(straps) != STRAPS:
        raise ValueError(f"dynamics.straps: expected {STRAPS} straps")
    for i, strap in enumerate(straps):
        where = f"dynamics.straps[{i}]"
        values += vector(field(strap, "direction"), DOF, f"{where}.direction")
        values += [number(field(strap, "slack"), f"{where}.slack"), number(field(strap, "damping"), f"{where}.damping")]
    values += [scalar(case, p) for p in ("dynamics.corner", "dynamics.stop.radius", "dynamics.stop.stiffness",
                                         "readout.bend_limit")]

    features = 21 if volume_ml == REFERENCE_ML else 31
    point_data = field(case, "readout.points")
    if not isinstance(point_data, dict) or set(point_data) != set(POINTS):
        raise ValueError(f"readout.points: expected exactly {', '.join(POINTS)}")
    points = [f"readout.points.{k}" for k in POINTS]
    for p in points:
        values += vector(field(case, f"{p}.rest"), 3, f"{p}.rest")
    values += [scalar(case, f"{p}.limit") for p in points]
    weights = [row for p in points for row in matrix(field(case, f"{p}.weights"), 3, features, f"{p}.weights")]
    values += by_columns(weights)

    values += [scalar(case, "history.cap_mm")] + output_weights(case, "history.weights", HISTORY_FEATURES)

    if (volume_ml, condition) != (400.0, "bra"):
        if "readout400" in case:
            raise ValueError("readout400: only 400 mL bra has it")
        return values
    values += vector(field(case, "readout400.memory.tau"), 3, "readout400.memory.tau")
    values += [scalar(case, "readout400.memory.level"), scalar(case, "readout400.memory.arm_weight")]
    values += output_weights(case, "readout400.memory_weights", 26)
    values += vector(field(case, "readout400.vertical"), len(POINTS), "readout400.vertical")
    values += [scalar(case, "readout400.vertical_level")]
    values += output_weights(case, "readout400.state_weights", 28)
    values += [scalar(case, "readout400.vertical_soften")]
    return values


def pack(data_dir: Path) -> bytes:
    cases = [(ml, c) for ml in VOLUMES_ML for c in CONDITIONS]
    parts = [MAGIC, struct.pack("<II", FORMAT, len(cases))]
    for ml, condition in cases:
        name = f"{ml:g}_{condition}.json"
        try:
            case = json.loads((Path(data_dir) / name).read_text(encoding="ascii"), parse_int=float)
            check_finite(case)
            values = case_values(case, ml, condition)
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from None
        parts.append(struct.pack(f"<{len(values)}d", *values))
    return b"".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit with 1 unless the output file is up to date")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    blob = pack(DATA)
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != blob:
            print(f"{args.output} is out of date; run tools/pack_coefficients.py", file=sys.stderr)
            return 1
        print(f"{args.output} is up to date")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(blob)
    print(f"wrote {args.output} ({len(blob)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
