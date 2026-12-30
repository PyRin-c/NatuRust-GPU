import io
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import check_wheel as cw  # noqa: E402

DIST_INFO = "naturust-0.1.0.dist-info"
GOOD = {
    "naturust/__init__.py": "",
    "naturust/__main__.py": "",
    "naturust/_naturust.abi3.so": "",
    "naturust/_naturust.pyi": "",
    "naturust/py.typed": "",
    f"{DIST_INFO}/METADATA": "",
    f"{DIST_INFO}/WHEEL": "",
    f"{DIST_INFO}/RECORD": "",
    f"{DIST_INFO}/licenses/LICENSE": "",
    f"{DIST_INFO}/licenses/THIRD_PARTY_NOTICES.md": "",
}


def wheel(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    buf.seek(0)
    return zipfile.ZipFile(buf)


def without(name):
    return {k: v for k, v in GOOD.items() if k != name}


class ProblemsTest(unittest.TestCase):
    def test_the_wheel_maturin_builds_passes(self):
        self.assertEqual(cw.problems(wheel(GOOD)), [])

    def test_a_windows_extension_counts(self):
        files = without("naturust/_naturust.abi3.so")
        files["naturust/_naturust.pyd"] = ""
        self.assertEqual(cw.problems(wheel(files)), [])

    def test_each_required_file_is_reported_when_missing(self):
        for name in ["naturust/py.typed", "naturust/_naturust.pyi", f"{DIST_INFO}/licenses/LICENSE",
                     f"{DIST_INFO}/licenses/THIRD_PARTY_NOTICES.md", "naturust/_naturust.abi3.so"]:
            with self.subTest(name=name):
                found = cw.problems(wheel(without(name)))
                self.assertEqual(len(found), 1, found)
                self.assertIn(Path(name).name.split(".")[0], found[0])

    def test_a_console_script_is_reported(self):
        files = dict(GOOD)
        files[f"{DIST_INFO}/entry_points.txt"] = "[console_scripts]\nnaturust = naturust.__main__:main\n"
        self.assertEqual(len(cw.problems(wheel(files))), 1)

    def test_a_script_in_the_data_directory_is_reported(self):
        files = dict(GOOD)
        files["naturust-0.1.0.data/scripts/naturust"] = ""
        self.assertEqual(len(cw.problems(wheel(files))), 1)

    def test_entry_points_without_scripts_pass(self):
        files = dict(GOOD)
        files[f"{DIST_INFO}/entry_points.txt"] = "[naturust.plugins]\nx = y:z\n"
        self.assertEqual(cw.problems(wheel(files)), [])


if __name__ == "__main__":
    unittest.main()
