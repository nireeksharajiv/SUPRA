"""
Tests for tools/make_checkerboard.py (board generation and measurement recording).

Run from the project root:
    python -m unittest tests.test_make_checkerboard -v

Uses temporary folders only; never touches data/calibration/boards.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "make_checkerboard", ROOT / "tools" / "make_checkerboard.py")
mcb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcb)

STEM = "checkerboard_9x6_23mm_A4"

# The v1 spec exactly as tools/make_checkerboard.py v1 wrote it.
V1_SPEC = {
    "type": "checkerboard", "paper": "A4", "orientation": "landscape",
    "page_width_mm": 297.0, "page_height_mm": 210.0,
    "inner_corners_cols": 9, "inner_corners_rows": 6,
    "squares_cols": 10, "squares_rows": 7,
    "square_size_mm_nominal": 23.0,
    "board_width_mm": 230.0, "board_height_mm": 161.0,
    "margin_x_mm": 33.5, "margin_y_mm": 24.5,
    "nominal_span_x_mm": 184.0, "nominal_span_y_mm": 115.0,
    "square_size_mm_measured": None, "measurement": None,
    "pdf_file": STEM + ".pdf", "generated": "2026-12-10T19:01:36",
    "generator": "tools/make_checkerboard.py v1",
    "notes": "Calibration must use square_size_mm_measured. "
             "Record it with --record after printing and mounting.",
}


def run(argv):
    """Run the script's main() and return (exit code, printed text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = mcb.main(argv)
    return rc, buf.getvalue()


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


class EvaluateMeasurement(unittest.TestCase):
    """The pure calculation, without files."""

    def test_consistent_nominal_size(self):
        r = mcb.evaluate_measurement(V1_SPEC, 184.0, 115.0)
        self.assertEqual(r["problems"], [])
        self.assertEqual(r["warnings"], [])
        self.assertAlmostEqual(r["square_size_mm"], 23.0)
        self.assertAlmostEqual(r["xy_difference"], 0.0)

    def test_average_of_two_square_sizes(self):
        r = mcb.evaluate_measurement(V1_SPEC, 175.0, 109.0)
        self.assertAlmostEqual(r["square_from_x_mm"], 175.0 / 8)
        self.assertAlmostEqual(r["square_from_y_mm"], 109.0 / 5)
        self.assertAlmostEqual(r["square_size_mm"],
                               (175.0 / 8 + 109.0 / 5) / 2)      # 21.8375
        self.assertAlmostEqual(r["xy_difference"],
                               abs(21.875 - 21.8) / 21.8375)
        self.assertAlmostEqual(r["scale_factor"], 21.8375 / 23.0)

    def test_xy_mismatch_rejected(self):
        # 23.0 vs 23.3 mm squares: 1.3 % apart
        r = mcb.evaluate_measurement(V1_SPEC, 184.0, 116.5)
        self.assertTrue(any("x and y scales differ" in p for p in r["problems"]))

    def test_xy_limit_boundary(self):
        # Just inside and just outside 0.5 %
        sq_x = 184.0 / 8
        inside = mcb.evaluate_measurement(V1_SPEC, 184.0, sq_x * 1.0049 * 5)
        outside = mcb.evaluate_measurement(V1_SPEC, 184.0, sq_x * 1.0051 * 5)
        self.assertEqual(inside["problems"], [])
        self.assertTrue(outside["problems"])

    def test_more_than_2_percent_from_nominal_accepted_with_warning(self):
        r = mcb.evaluate_measurement(V1_SPEC, 175.0, 109.0)   # about -5 %
        self.assertEqual(r["problems"], [])
        self.assertEqual(len(r["warnings"]), 1)
        self.assertIn("smaller", r["warnings"][0])

    def test_larger_print_accepted_with_warning(self):
        r = mcb.evaluate_measurement(V1_SPEC, 193.2, 120.75)  # +5 %
        self.assertEqual(r["problems"], [])
        self.assertIn("larger", r["warnings"][0])

    def test_unit_mistake_rejected(self):
        # 17.5 and 10.9 typed in cm instead of mm
        r = mcb.evaluate_measurement(V1_SPEC, 17.5, 10.9)
        self.assertTrue(any("unit or typing" in p for p in r["problems"]))

    def test_non_positive_rejected(self):
        self.assertTrue(mcb.evaluate_measurement(V1_SPEC, 0, 109)["problems"])
        self.assertTrue(mcb.evaluate_measurement(V1_SPEC, 175, -1)["problems"])


class RecordCommand(unittest.TestCase):
    """The --record command working on a real spec file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.json = self.dir / (STEM + ".json")
        self.pdf = self.dir / (STEM + ".pdf")
        self.json.write_text(json.dumps(V1_SPEC, indent=2), encoding="utf-8")
        self.pdf.write_bytes(b"%PDF-1.6 placeholder board\n")

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, x, y, *extra):
        return run(["--record", str(self.json), "--span-x-mm", str(x),
                    "--span-y-mm", str(y), *extra])

    def load(self):
        return json.loads(self.json.read_text(encoding="utf-8"))

    def test_records_scaled_board_on_v1_spec(self):
        before_pdf = md5(self.pdf)
        rc, out = self.record(175, 109, "--mounting", "cardboard")
        self.assertEqual(rc, 0, out)
        self.assertIn("WARNING", out)
        s = self.load()
        m = s["measurement"]
        # Required values
        self.assertEqual(s["square_size_mm_nominal"], 23.0)
        self.assertEqual(m["square_size_mm_nominal"], 23.0)
        self.assertEqual(m["span_x_mm"], 175.0)
        self.assertEqual(m["span_y_mm"], 109.0)
        self.assertAlmostEqual(s["square_size_mm_measured"], 21.8375)
        self.assertAlmostEqual(m["square_size_mm_actual"], 21.8375)
        self.assertEqual(m["square_from_x_mm"], 21.875)
        self.assertEqual(m["square_from_y_mm"], 21.8)
        self.assertIn("arithmetic mean", m["averaging_method"])
        self.assertIn("inner corner", m["method"])
        self.assertEqual(len(m["warnings"]), 1)
        self.assertIn("smaller", m["warnings"][0])
        self.assertAlmostEqual(m["printed_scale_factor"], 0.94946, places=5)
        self.assertEqual(m["mounting"], "cardboard")
        # Backward compatibility: every v1 key is still there, unchanged
        for k, v in V1_SPEC.items():
            if k not in ("square_size_mm_measured", "measurement"):
                self.assertEqual(s[k], v, k)
        self.assertEqual(s["spec_version"], 2)
        # PDF untouched
        self.assertEqual(md5(self.pdf), before_pdf)

    def test_consistent_nominal_measurement_has_no_warning(self):
        rc, out = self.record(184, 115)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("WARNING", out)
        self.assertEqual(self.load()["measurement"]["warnings"], [])

    def test_xy_mismatch_records_nothing(self):
        before = self.json.read_bytes()
        rc, out = self.record(175, 112)           # 21.875 vs 22.4 mm
        self.assertEqual(rc, 1)
        self.assertIn("REJECTED", out)
        self.assertEqual(self.json.read_bytes(), before)

    def test_existing_measurement_needs_force_and_is_kept(self):
        self.assertEqual(self.record(175, 109)[0], 0)
        first = self.load()["measurement"]
        before = self.json.read_bytes()
        rc, out = self.record(175.5, 109.2)
        self.assertEqual(rc, 2)
        self.assertEqual(self.json.read_bytes(), before)
        rc, out = self.record(175.5, 109.2, "--force")
        self.assertEqual(rc, 0, out)
        s = self.load()
        self.assertEqual(s["measurement"]["span_x_mm"], 175.5)
        self.assertEqual(s["measurement_history"], [first])

    def test_missing_span_is_an_error(self):
        rc, out = run(["--record", str(self.json), "--span-x-mm", "175"])
        self.assertEqual(rc, 2)


class GenerateCommand(unittest.TestCase):

    def test_generate_then_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out = run(["--out-dir", d])
            self.assertEqual(rc, 0, out)
            pdf = pathlib.Path(d) / (STEM + ".pdf")
            spec = json.loads((pathlib.Path(d) / (STEM + ".json"))
                              .read_text(encoding="utf-8"))
            self.assertEqual(spec["square_size_mm_nominal"], 23.0)
            self.assertIsNone(spec["square_size_mm_measured"])
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
            before = md5(pdf)
            rc, out = run(["--out-dir", d])
            self.assertEqual(rc, 2)
            self.assertIn("Refusing", out)
            self.assertEqual(md5(pdf), before)

    def test_generate_refuses_measured_spec_without_force(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run(["--out-dir", d])[0], 0)
            j = pathlib.Path(d) / (STEM + ".json")
            self.assertEqual(run(["--record", str(j), "--span-x-mm", "175",
                                  "--span-y-mm", "109"])[0], 0)
            rc, out = run(["--out-dir", d])
            self.assertEqual(rc, 2)
            self.assertIn("recorded measurement", out)
            self.assertIsNotNone(json.loads(j.read_text())[
                "square_size_mm_measured"])

    def test_layout_rejects_board_that_does_not_fit(self):
        with self.assertRaises(ValueError):
            mcb.compute_layout(9, 6, 30.0, "A4", mcb.DEFAULT_MIN_MARGIN_MM)


if __name__ == "__main__":
    unittest.main()
