import contextlib
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pack_coefficients as pc  # noqa: E402

DATA = Path(__file__).parent.parent / "src" / "natupy" / "data"


class PackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def copy_data(self):
        data = self.tmp / "data"
        shutil.copytree(DATA, data)
        return data

    def edit(self, data, name, change):
        path = data / name
        case = json.loads(path.read_text())
        change(case)
        path.write_text(json.dumps(case))

    def test_header_and_size(self):
        blob = pc.pack(DATA)
        self.assertEqual(blob[:12], b"NATR" + struct.pack("<II", 1, 36))
        values = 32 * 13222 + 4 * 12652 + 3104
        self.assertEqual(len(blob), 12 + 8 * values)

    def test_first_case_starts_with_center_bits(self):
        center = json.loads((DATA / "100_none.json").read_text())["dynamics"]["center"]
        self.assertEqual(pc.pack(DATA)[12:36], struct.pack("<3d", *center))

    def test_output_weights_are_column_order(self):
        case = json.loads((DATA / "100_none.json").read_text())
        offset = 12 + 8 * (206 + 57 + 19)
        t1, t2 = case["readout"]["points"]["T1"]["weights"], case["readout"]["points"]["T2"]["weights"]
        first_column = [t1[0][0], t1[1][0], t1[2][0], t2[0][0]]
        self.assertEqual(pc.pack(DATA)[offset:offset + 32], struct.pack("<4d", *first_column))

    def test_rejects_wrong_shape(self):
        data = self.copy_data()
        self.edit(data, "300_bikini.json", lambda c: c["dynamics"]["stiffness"][2].pop())
        with self.assertRaisesRegex(ValueError, r"300_bikini\.json.*dynamics\.stiffness"):
            pc.pack(data)

    def test_rejects_wrong_feature_count(self):
        data = self.copy_data()
        self.edit(data, "743.54_none.json", lambda c: c["readout"]["points"]["B3"]["weights"][0].append(0.0))
        with self.assertRaisesRegex(ValueError, r"743\.54_none\.json.*B3"):
            pc.pack(data)

    def test_rejects_readout400_outside_400_bra(self):
        data = self.copy_data()
        extra = json.loads((DATA / "400_bra.json").read_text())["readout400"]
        self.edit(data, "400_none.json", lambda c: c.update(readout400=extra))
        with self.assertRaisesRegex(ValueError, r"400_none\.json.*readout400"):
            pc.pack(data)

    def test_rejects_non_finite(self):
        data = self.copy_data()
        for name, bad in (("100_bra.json", "NaN"), ("200_bra.json", "Infinity"), ("300_bra.json", "1e400")):
            with self.subTest(bad=bad):
                path = data / name
                text = path.read_text()
                path.write_text(text.replace('"corner":', f'"corner":{bad},"unused":', 1))
                with self.assertRaisesRegex(ValueError, r"dynamics\.corner"):
                    pc.pack(data)
                path.write_text(text)

    def test_keeps_the_sign_of_integer_zero(self):
        data = self.copy_data()
        path = data / "100_none.json"
        path.write_text(path.read_text().replace('"center":[0.0898787067631715,', '"center":[-0,', 1))
        self.assertEqual(pc.pack(data)[12:20], struct.pack("<d", -0.0))

    def test_rejects_extra_point(self):
        data = self.copy_data()
        self.edit(data, "200_none.json", lambda c: c["readout"]["points"].update(B4=c["readout"]["points"]["B3"]))
        with self.assertRaisesRegex(ValueError, r"200_none\.json.*readout\.points"):
            pc.pack(data)

    def test_rejects_non_finite_in_a_field_that_is_not_stored(self):
        data = self.copy_data()
        path = data / "400_bra.json"
        path.write_text(path.read_text().replace('"kind":1', '"kind":1e400', 1))
        with self.assertRaisesRegex(ValueError, r"400_bra\.json.*readout400\.kind"):
            pc.pack(data)

    def test_rejects_non_number(self):
        data = self.copy_data()
        self.edit(data, "100_bra.json", lambda c: c["history"].update(cap_mm=True))
        with self.assertRaisesRegex(ValueError, r"history\.cap_mm"):
            pc.pack(data)

    def run_main(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return pc.main(list(args))

    def test_check_passes_on_committed_file(self):
        self.assertEqual(self.run_main("--check"), 0)

    def test_check_fails_when_one_byte_changes(self):
        out = self.tmp / "coefficients.bin"
        self.assertEqual(self.run_main("--output", str(out)), 0)
        self.assertEqual(self.run_main("--check", "--output", str(out)), 0)
        blob = bytearray(out.read_bytes())
        blob[len(blob) // 2] ^= 1
        out.write_bytes(blob)
        self.assertEqual(self.run_main("--check", "--output", str(out)), 1)

    def test_check_fails_when_file_is_missing(self):
        self.assertEqual(self.run_main("--check", "--output", str(self.tmp / "missing.bin")), 1)


if __name__ == "__main__":
    unittest.main()
