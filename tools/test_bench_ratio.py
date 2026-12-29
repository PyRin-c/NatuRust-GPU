import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import bench_ratio as br  # noqa: E402

# Python 3.11 reference 660 us per step on the M2 (SPEC 2), and a port that meets every M2 target.
FAST = br.Times(reference_us=660.0, py_step_us=6.0, py_run_us=3.0, rust_step_us=2.8, apply_us=130.0,
                crowd_ms=6.5)


def failed(times, reference):
    return [r.id for r in br.judge(times, reference) if not r.ok]


class JudgeTest(unittest.TestCase):
    def test_a_port_at_the_prototype_speed_meets_the_m2_targets(self):
        self.assertEqual(failed(FAST, reference=True), [])
        self.assertEqual(failed(FAST, reference=False), [])

    def test_each_m2_target_fails_on_its_own(self):
        cases = {
            "P1": FAST._replace(rust_step_us=4.1),
            "P2": FAST._replace(py_step_us=660.0 / 79.0),
            "P3": FAST._replace(py_run_us=1.21 * FAST.rust_step_us),
            "P5": FAST._replace(apply_us=501.0),
            "P6": FAST._replace(crowd_ms=10.1),
        }
        for want, times in cases.items():
            self.assertEqual(failed(times, reference=True), [want], want)

    def test_p1_needs_150_times_the_reference_as_well_as_4_us(self):
        self.assertEqual(failed(FAST._replace(reference_us=3.9 * 149.0, rust_step_us=3.9), True), ["P1"])

    def test_ci_detects_only_large_regressions(self):
        slower = FAST._replace(rust_step_us=10.4, py_step_us=8.0, py_run_us=13.0, apply_us=1900.0, crowd_ms=49.0)
        self.assertEqual(failed(slower, reference=False), [])
        self.assertEqual(failed(slower, reference=True), ["P1", "P3", "P5", "P6"])

    def test_ci_limits(self):
        cases = {
            "P1": FAST._replace(rust_step_us=660.0 / 49.0),
            "P2": FAST._replace(py_step_us=660.0 / 24.0),
            "P3": FAST._replace(py_run_us=660.0 / 49.0),
            "P5": FAST._replace(apply_us=2001.0),
            "P6": FAST._replace(crowd_ms=50.1),
        }
        for want, times in cases.items():
            self.assertEqual(failed(times, reference=False), [want], want)


class CriterionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)

    def write(self, name, median_ns):
        path = self.root / name / "new" / "estimates.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"median": {"point_estimate": median_ns}, "mean": {"point_estimate": 1.0}}))

    def write_all(self, step_ns=2800.0):
        self.write("step", step_ns)
        self.write("vertex_map_apply", 130e3)
        self.write("crowd_1000", 6.5e6)

    def test_reads_the_median_of_each_target(self):
        self.write_all()
        self.assertEqual(br.read_criterion(self.root), (2.8, 130.0, 6.5))

    def test_a_missing_target_is_an_error_not_a_pass(self):
        self.write("step", 2800.0)
        with self.assertRaises(br.MissingResult):
            br.read_criterion(self.root)

    def run_main(self, *args, python=(660.0, 6.0, 3.0)):
        out = io.StringIO()
        with mock.patch.object(br, "measure_python", return_value=python), \
                mock.patch.object(br, "REFERENCE_PYTHON", sys.version_info[:2]), contextlib.redirect_stdout(out):
            code = br.main(["--criterion", str(self.root), *args])
        return code, out.getvalue()

    def test_main_exits_0_when_every_target_is_met(self):
        self.write_all()
        code, out = self.run_main("--reference")
        self.assertEqual(code, 0, out)
        self.assertIn("P1", out)

    def test_main_exits_1_when_step_is_slow(self):
        # A step slowed to 20 us is 33 times the reference: below the CI limit of 50 times.
        self.write_all(step_ns=20e3)
        code, out = self.run_main()
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL", out)

    def test_main_refuses_a_python_other_than_the_reference_one(self):
        self.write_all()
        err = io.StringIO()
        with mock.patch.object(br, "measure_python") as measure, mock.patch.object(br, "REFERENCE_PYTHON", (2, 7)), \
                contextlib.redirect_stderr(err):
            code = br.main(["--criterion", str(self.root)])
        self.assertEqual(code, 1)
        measure.assert_not_called()
        self.assertIn("Python 2.7", err.getvalue())

    def test_a_failed_ratio_never_prints_as_the_limit(self):
        result = br.judge(FAST._replace(rust_step_us=660.0 / 49.96), reference=False)[0]
        self.assertFalse(result.ok)
        self.assertLess(float(result.value.rstrip("x")), 50.0)

    def test_main_exits_1_without_criterion_results(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code, _ = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("cargo bench", err.getvalue())


if __name__ == "__main__":
    unittest.main()
