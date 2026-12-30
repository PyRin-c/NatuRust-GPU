import math


def assert_numeric_rows(actual, expected, *, shape, atol, context, item):
    rows, width = shape
    assert len(actual) == len(expected) == rows, (
        f"{context}: expected {rows} {item}s, got {len(actual)} actual and {len(expected)} reference"
    )
    for index, (values, reference) in enumerate(zip(actual, expected), 1):
        location = f"{context}, {item} {index}"
        assert len(values) == len(reference) == width, (
            f"{location}: expected {width} components, got {len(values)} actual and {len(reference)} reference"
        )
        for component, (a, b) in enumerate(zip(values, reference), 1):
            assert math.isfinite(a) and math.isfinite(b), f"{location}, component {component}: {a} vs {b} is not finite"
            assert abs(a - b) < atol, f"{location}, component {component}: {a} vs {b} exceeds tolerance {atol}"
