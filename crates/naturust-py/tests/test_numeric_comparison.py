import math

import pytest

from numeric_comparison import assert_numeric_rows


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rejects_nonfinite_values_even_after_finite_values(value):
    expected = [[0.0, 0.0], [0.0, 0.0]]
    malformed = [[0.0, 0.0], [0.0, value]]
    for actual, reference in ((malformed, expected), (expected, malformed)):
        with pytest.raises(AssertionError, match=r"test case.*frame 2.*component 2"):
            assert_numeric_rows(actual, reference, shape=(2, 2), atol=1e-9, context="test case", item="frame")


@pytest.mark.parametrize("malformed,location", [([[0.0, 0.0]], "frames"), ([[0.0, 0.0], [0.0]], "frame 2")])
def test_rejects_missing_frames_and_components(malformed, location):
    expected = [[0.0, 0.0], [0.0, 0.0]]
    for actual, reference in ((malformed, expected), (expected, malformed)):
        with pytest.raises(AssertionError, match=location):
            assert_numeric_rows(actual, reference, shape=(2, 2), atol=1e-9, context="test case", item="frame")
