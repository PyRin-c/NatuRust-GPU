"""The FEM verifier rejects corrupt displacement frames and reference metrics."""
import contextlib
import csv
import importlib.util
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("validate", Path(__file__).resolve().parents[1] / "validation/validate.py")
validate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validate)

HEAD = ["volume_ml", "condition", "motion", "role", "fem_tip_range_mm", "model_tip_range_mm",
        "rmse_19_points_mm", "fem_quality"]
ROW = ["400", "none", "dance", "unseen", "57.366", "61.083", "2.891", "ok"]


class ValidationTests(unittest.TestCase):
    def test_check_rejects_bad_metrics_on_either_side(self):
        for field, cell in (("rmse_19_points_mm", "nan"), ("model_tip_range_mm", "inf"),
                            ("model_tip_range_mm", "-inf")):
            bad = [cell if name == field else value for name, value in zip(HEAD, ROW)]
            for computed, saved in ((bad, ROW), (ROW, bad)):
                with self.subTest(field=field, cell=cell, bad_is_computed=computed is bad):
                    self.assert_check_fails(computed, saved, rf"400.*none.*unseen.*{field}")

    def test_check_rejects_a_truncated_results_row(self):
        self.assert_check_fails(ROW, ROW[:5], r"400.*none.*unseen.*columns")

    def assert_check_fails(self, computed, saved, message):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with (folder / "results.csv").open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerows([HEAD, saved])
            with (patch.object(validate, "HERE", folder),
                  patch.object(validate, "running", return_value=[]),
                  patch.object(validate, "dance", return_value=[computed]),
                  patch("sys.argv", ["validate.py", "--check"]),
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertRaisesRegex(SystemExit, message, validate.main)

    def test_scores_reject_nonfinite_or_incomplete_frames(self):
        zero = [0.0] * 57
        expected = [zero, zero]
        for value in (math.nan, math.inf, -math.inf):
            corrupt = [zero, [*zero[:-1], value]]
            for got, fem in ((corrupt, expected), (expected, corrupt)):
                with self.subTest(value=value, bad_is_got=got is corrupt):
                    with self.assertRaisesRegex(ValueError, r"frame 2.*component 57"):
                        validate.scores(got, fem, "test case")
        for corrupt, message in (([zero], "frames"), ([zero, zero[:-1]], r"frame 2.*57")):
            for got, fem in ((corrupt, expected), (expected, corrupt)):
                with self.subTest(message=message, bad_is_got=got is corrupt):
                    with self.assertRaisesRegex(ValueError, message):
                        validate.scores(got, fem, "test case")
