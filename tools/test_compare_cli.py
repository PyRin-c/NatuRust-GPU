import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import compare_cli as cc  # noqa: E402

PYTHON = "t,T1_x_mm,T1_y_mm\n0,0.000000,1.000000\n0.0166666667,-0.000001,2.500000\n"


class CompareTest(unittest.TestCase):
    def test_identical_outputs_match(self):
        self.assertEqual(cc.compare(PYTHON, PYTHON), [])

    def test_displacement_within_the_tolerance_matches(self):
        rust = PYTHON.replace("2.500000", "2.500001").replace("-0.000001", "-0.000000")
        self.assertEqual(cc.compare(PYTHON, rust), [])

    def test_displacement_over_the_tolerance_fails(self):
        rust = PYTHON.replace("2.500000", "2.500002")
        self.assertIn("row 2", " ".join(cc.compare(PYTHON, rust)))

    def test_t_must_match_as_a_string(self):
        rust = PYTHON.replace("0.0166666667", "1.66666667e-02")
        self.assertIn("t", " ".join(cc.compare(PYTHON, rust)))

    def test_header_must_match(self):
        rust = PYTHON.replace("T1_y_mm", "T1_Y_mm")
        self.assertIn("header", " ".join(cc.compare(PYTHON, rust)))

    def test_row_count_must_match(self):
        rust = PYTHON.rsplit("\n", 2)[0] + "\n"
        self.assertIn("rows", " ".join(cc.compare(PYTHON, rust)))

    def test_rust_must_use_lf(self):
        rust = PYTHON.replace("\n", "\r\n")
        self.assertIn("CR", " ".join(cc.compare(PYTHON, rust)))

    def test_a_missing_final_lf_is_named(self):
        problems = cc.compare(PYTHON, PYTHON[:-1])
        self.assertEqual(problems, ["the Rust output is missing its final LF"])

    def test_nan_and_other_formats_fail(self):
        for cell in ("nan", "2.5", "2.5e0", "inf"):
            with self.subTest(cell=cell):
                rust = PYTHON.replace("2.500000", cell)
                self.assertIn("row 2", " ".join(cc.compare(PYTHON, rust)))
        rust = PYTHON.replace("0.000000", "nan").replace("2.500000", "9.000000")
        self.assertIn("row 2", " ".join(cc.compare(PYTHON, rust)))


if __name__ == "__main__":
    unittest.main()
