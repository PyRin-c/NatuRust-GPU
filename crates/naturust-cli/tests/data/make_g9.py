"""Write g9.txt: the bits of an f64 and Python's f"{x:.9g}" for it, one pair per line.

Usage: python make_g9.py [--check]
"""
import random
import struct
import sys
from pathlib import Path

OUT = Path(__file__).with_name("g9.txt")


def from_bits(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def values():
    rng = random.Random(9)
    yield from (0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1.7976931348623157e308)
    yield from (float("inf"), float("-inf"), float("nan"))
    for e in range(-30, 31):
        p = float(f"1e{e}")
        for x in (p, 9.99999999 * p, 9.999999995 * p, 9.9999999949 * p, 1.00000000049 * p, 123456789.5 * p / 1e8):
            yield x
            yield -x
            yield from_bits(struct.unpack("<Q", struct.pack("<d", x))[0] + 1)
            yield from_bits(struct.unpack("<Q", struct.pack("<d", x))[0] - 1)
    for _ in range(1500):
        # A decimal with nine significant digits and a trailing 5: a tie when it is exact in binary.
        yield (rng.randrange(10**8, 10**9) * 10 + 5) / 2 ** rng.randrange(1, 12)
        yield rng.randrange(1, 2**53) / 2 ** rng.randrange(0, 60)
    for i in range(1000):
        yield i / 100
        yield i / 120
        yield i * 0.006006006006006006
    for _ in range(4000):
        bits = rng.getrandbits(64)
        if (bits >> 52) & 0x7FF != 0x7FF:
            yield from_bits(bits)
    for _ in range(2000):
        yield rng.uniform(-1e4, 1e4)


def render():
    lines = []
    for x in values():
        bits = struct.unpack("<Q", struct.pack("<d", x))[0]
        lines.append(f"{bits:016x} {x:.9g}\n")
    return "".join(lines)


if __name__ == "__main__":
    text = render()
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if OUT.read_text() == text else f"{OUT} is stale; rerun {__file__}")
    OUT.write_text(text)
