r"""
Tests for the calibration module (src/calibration) and tools/run_calibration.py.

Everything is synthetic: checkerboard images are rendered with a known camera,
so detected corners and calibration results can be compared with the truth.
No phone and no real capture session are needed.

Run from the project folder (PowerShell):
    python -m unittest tests.test_calibration -v
"""

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.calibration import board as B            # noqa: E402
from src.calibration import solver as S           # noqa: E402
from src.calibration import intrinsics_io as IO   # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "run_calibration", os.path.join(ROOT, "tools", "run_calibration.py"))
RC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RC)

W, H = 1280, 720
K_TRUE = np.array([[950.0, 0, 640.0], [0, 950.0, 360.0], [0, 0, 1]])

BOARD_DICT = {
    "type": "checkerboard", "inner_corners_cols": 9, "inner_corners_rows": 6,
    "square_size_mm_nominal": 23.0, "square_size_mm_measured": 21.8375,
}
SPEC = B.BoardSpec.from_dict(BOARD_DICT)

# A spread of board poses (rotation vector in rad, translation in m)
POSES = [
    ((0.00, 0.00, 0.00), (-0.09, -0.06, 0.45)),
    ((0.35, 0.00, 0.05), (-0.09, -0.05, 0.50)),
    ((-0.35, 0.10, 0.00), (-0.10, -0.05, 0.50)),
    ((0.00, 0.40, 0.00), (-0.08, -0.06, 0.48)),
    ((0.00, -0.40, 0.10), (-0.10, -0.06, 0.52)),
    ((0.25, 0.25, 0.30), (-0.05, -0.08, 0.55)),
    ((-0.25, -0.25, -0.20), (-0.12, -0.03, 0.55)),
    ((0.10, 0.00, 0.00), (-0.30, -0.16, 0.60)),
    ((0.10, 0.10, 0.00), (0.12, -0.16, 0.60)),
    ((-0.10, 0.10, 0.00), (-0.30, 0.04, 0.60)),
    ((-0.10, -0.10, 0.00), (0.12, 0.04, 0.60)),
    ((0.45, -0.20, 0.00), (-0.08, -0.05, 0.42)),
    ((-0.20, 0.45, 0.15), (-0.08, -0.06, 0.47)),
    ((0.00, 0.00, 0.40), (-0.06, -0.09, 0.50)),
]


def project(spec, K, dist, rvec, tvec):
    pts, _ = cv2.projectPoints(spec.object_points().reshape(-1, 1, 3),
                               np.array(rvec, float), np.array(tvec, float), K, dist)
    return pts.reshape(-1, 2)


def render_board(spec, rvec, tvec, K=K_TRUE, size=(W, H), px_per_mm=8.0, ss=4):
    """Image of the printed board (with white border) seen by a pinhole camera.

    Rendered at ss x the output resolution and averaged down (anti-aliasing),
    so corner positions are accurate to well below 0.1 px.
    """
    s_mm = spec.square_size_m * 1000
    # Scale so a square is a whole number of raster pixels (no rounding error).
    px_per_mm = round(s_mm * px_per_mm) / s_mm
    margin = s_mm
    cols_sq, rows_sq = spec.cols_inner + 1, spec.rows_inner + 1
    rw = int(round((cols_sq * s_mm + 2 * margin) * px_per_mm))
    rh = int(round((rows_sq * s_mm + 2 * margin) * px_per_mm))
    raster = np.full((rh, rw), 255, np.uint8)
    for r in range(rows_sq):
        for c in range(cols_sq):
            if (r + c) % 2 == 0:
                x0 = int(round((margin + c * s_mm) * px_per_mm))
                y0 = int(round((margin + r * s_mm) * px_per_mm))
                x1 = int(round((margin + (c + 1) * s_mm) * px_per_mm))
                y1 = int(round((margin + (r + 1) * s_mm) * px_per_mm))
                raster[y0:y1, x0:x1] = 0
    # raster pixel -> board metres (origin at first inner corner). Raster
    # pixel i covers [i - 0.5, i + 0.5], so square edges lie at index - 0.5.
    off = (margin + s_mm) * px_per_mm - 0.5
    A = np.array([[1 / (px_per_mm * 1000), 0, -off / (px_per_mm * 1000)],
                  [0, 1 / (px_per_mm * 1000), -off / (px_per_mm * 1000)],
                  [0, 0, 1]])
    R, _ = cv2.Rodrigues(np.array(rvec, float))
    # Supersampled camera: output pixel centre u maps to ss*u + (ss-1)/2.
    Ks = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1]]) @ K
    Hm = Ks @ np.column_stack([R[:, 0], R[:, 1], np.array(tvec, float)]) @ A
    big = cv2.warpPerspective(raster, Hm, (size[0] * ss, size[1] * ss),
                              flags=cv2.INTER_LINEAR, borderValue=255)
    img = cv2.resize(big, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def match_error(found, truth, spec):
    """Max corner error, allowing the 180-degree ordering OpenCV may choose."""
    a = np.linalg.norm(found - truth, axis=1).max()
    b = np.linalg.norm(found[::-1] - truth, axis=1).max()
    return min(a, b)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


# ===========================================================================
# Board geometry and spec loading
# ===========================================================================

class BoardGeometryTests(unittest.TestCase):

    def test_uses_measured_square_size_in_metres(self):
        self.assertAlmostEqual(SPEC.square_size_m, 0.0218375)
        self.assertEqual(SPEC.square_size_mm_nominal, 23.0)

    def test_object_points(self):
        p = SPEC.object_points()
        self.assertEqual(p.shape, (54, 3))
        self.assertEqual(p.dtype, np.float32)
        np.testing.assert_allclose(p[0], [0, 0, 0])
        np.testing.assert_allclose(p[1], [0.0218375, 0, 0], rtol=1e-6)      # along a row
        np.testing.assert_allclose(p[9], [0, 0.0218375, 0], rtol=1e-6)      # next row
        np.testing.assert_allclose(p[-1], [8 * 0.0218375, 5 * 0.0218375, 0], rtol=1e-6)
        self.assertTrue(np.all(p[:, 2] == 0))

    def test_pattern_size(self):
        self.assertEqual(SPEC.pattern_size, (9, 6))
        self.assertEqual(SPEC.corner_count, 54)

    def test_spec_errors(self):
        bad = [
            dict(BOARD_DICT, square_size_mm_measured=None),
            {k: v for k, v in BOARD_DICT.items() if k != "square_size_mm_measured"},
            dict(BOARD_DICT, square_size_mm_measured=-1),
            dict(BOARD_DICT, square_size_mm_measured="abc"),
            dict(BOARD_DICT, square_size_mm_measured=float("nan")),
            dict(BOARD_DICT, inner_corners_cols=6),                 # 6 x 6
            dict(BOARD_DICT, inner_corners_rows=2),
            {k: v for k, v in BOARD_DICT.items() if k != "inner_corners_cols"},
            dict(BOARD_DICT, type="charuco"),
        ]
        for d in bad:
            with self.subTest(d=d), self.assertRaises(B.BoardSpecError):
                B.BoardSpec.from_dict(d)
        with self.assertRaises(B.BoardSpecError):
            B.BoardSpec.from_dict(["not", "a", "dict"])

    def test_load_board_spec_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.json")
            with open(p, "w") as f:
                json.dump(BOARD_DICT, f)
            spec = IO.load_board_spec(p)
            self.assertEqual(spec.pattern_size, (9, 6))
            with self.assertRaises(B.BoardSpecError):
                IO.load_board_spec(os.path.join(d, "missing.json"))
            with open(p, "w") as f:
                f.write("{ not json")
            with self.assertRaises(B.BoardSpecError):
                IO.load_board_spec(p)

    def test_real_board_spec_if_present(self):
        p = os.path.join(ROOT, "data", "calibration", "boards",
                         "checkerboard_9x6_23mm_A4.json")
        if not os.path.exists(p):
            self.skipTest("board spec not in this checkout")
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("square_size_mm_measured") is None:
            self.skipTest("board not measured yet")
        spec = IO.load_board_spec(p)
        self.assertAlmostEqual(spec.square_size_m * 1000, d["square_size_mm_measured"])


# ===========================================================================
# Corner detection
# ===========================================================================

class DetectionTests(unittest.TestCase):

    def test_detects_rendered_board_accurately(self):
        for detector in B.DETECTORS:
            for rvec, tvec in (POSES[0], POSES[5], POSES[11]):
                with self.subTest(detector=detector, rvec=rvec):
                    img = render_board(SPEC, rvec, tvec)
                    det = B.detect_corners(img, SPEC, detector)
                    self.assertTrue(det.ok, det.reason)
                    self.assertEqual(det.corners.shape, (54, 2))
                    truth = project(SPEC, K_TRUE, None, rvec, tvec)
                    self.assertLess(match_error(det.corners, truth, SPEC), 0.2)
                    self.assertGreaterEqual(det.subpix_half_window, B.SUBPIX_MIN_HALF)

    def test_grayscale_input(self):
        img = cv2.cvtColor(render_board(SPEC, *POSES[0]), cv2.COLOR_BGR2GRAY)
        self.assertTrue(B.detect_corners(img, SPEC).ok)

    def test_no_board(self):
        det = B.detect_corners(np.full((H, W, 3), 200, np.uint8), SPEC)
        self.assertFalse(det.ok)
        self.assertEqual(det.reason, B.BOARD_NOT_FOUND)
        self.assertIsNone(det.corners)

    def test_wrong_board_dimensions_not_found(self):
        other = B.BoardSpec(8, 6, 0.0218375)
        img = render_board(SPEC, *POSES[0])
        self.assertEqual(B.detect_corners(img, other).reason, B.BOARD_NOT_FOUND)

    def test_partly_visible_board_not_found(self):
        img = render_board(SPEC, *POSES[0])
        img[:, : W // 2] = 255                       # hide the left half
        self.assertFalse(B.detect_corners(img, SPEC).ok)

    def test_invalid_images(self):
        for img in (np.zeros((0, 0), np.uint8), np.zeros((10, 10), np.float32),
                    np.zeros((10, 10, 4), np.uint8), None):
            with self.subTest(img=None if img is None else img.shape):
                det = B.detect_corners(img, SPEC)
                self.assertFalse(det.ok)
                self.assertEqual(det.reason, B.NOT_GRAYSCALE)

    def test_unknown_detector(self):
        with self.assertRaises(ValueError):
            B.detect_corners(np.zeros((10, 10), np.uint8), SPEC, "magic")

    def test_validate_corners(self):
        truth = project(SPEC, K_TRUE, None, *POSES[0]).astype(np.float32)
        self.assertIsNone(B.validate_corners(truth, SPEC, (W, H)))
        self.assertEqual(B.validate_corners(truth[:-1], SPEC, (W, H)), B.WRONG_CORNER_COUNT)
        out = truth.copy()
        out[0] = (-5, 10)
        self.assertEqual(B.validate_corners(out, SPEC, (W, H)), B.CORNERS_OUTSIDE_IMAGE)
        nan = truth.copy()
        nan[3] = np.nan
        self.assertEqual(B.validate_corners(nan, SPEC, (W, H)), B.CORNERS_NOT_FINITE)
        squash = np.full_like(truth, 100.0)
        self.assertEqual(B.validate_corners(squash, SPEC, (W, H)), B.DEGENERATE_CORNERS)

    def test_mirrored_order_is_fixed(self):
        truth = project(SPEC, K_TRUE, None, *POSES[0]).astype(np.float32)
        mirrored = truth.reshape(6, 9, 2)[:, ::-1].reshape(-1, 2)
        fixed, changed = B.normalize_orientation(mirrored, SPEC)
        self.assertTrue(changed)
        np.testing.assert_allclose(fixed, truth)
        same, changed = B.normalize_orientation(truth, SPEC)
        self.assertFalse(changed)
        rotated = truth[::-1].copy()                 # 180 deg: a proper rotation
        self.assertFalse(B.normalize_orientation(rotated, SPEC)[1])

    def test_subpix_window_limits(self):
        self.assertEqual(B.subpix_half_window(5), B.SUBPIX_MIN_HALF)
        self.assertEqual(B.subpix_half_window(20), 6)
        self.assertEqual(B.subpix_half_window(500), B.SUBPIX_MAX_HALF)


# ===========================================================================
# Calibration calculations
# ===========================================================================

def synthetic_views(K, dist, noise_px=0.0, seed=1, poses=POSES):
    rng = np.random.default_rng(seed)
    obj, img = [], []
    for rvec, tvec in poses:
        p = project(SPEC, K, dist, rvec, tvec)
        p = p + rng.normal(0, noise_px, p.shape) if noise_px else p
        obj.append(SPEC.object_points())
        img.append(p.astype(np.float32))
    return obj, img


class SolverTests(unittest.TestCase):
    DIST = np.array([0.08, -0.15, 0.0, 0.0, 0.0])

    def test_recovers_known_camera(self):
        obj, img = synthetic_views(K_TRUE, self.DIST, noise_px=0.1)
        r = S.calibrate(obj, img, (W, H))
        self.assertAlmostEqual(r.fx / 950.0, 1.0, delta=0.005)
        self.assertAlmostEqual(r.fy / 950.0, 1.0, delta=0.005)
        self.assertAlmostEqual(r.cx, 640.0, delta=3.0)
        self.assertAlmostEqual(r.cy, 360.0, delta=3.0)
        self.assertAlmostEqual(r.dist_coeffs[0], 0.08, delta=0.02)
        self.assertEqual(r.dist_coeffs[4], 0.0)                      # k3 fixed
        self.assertLess(r.rms_px, 0.2)                               # ~ noise level
        self.assertEqual(r.n_views, len(POSES))
        self.assertEqual(r.n_points, 54 * len(POSES))

    def test_noise_free_is_exact(self):
        obj, img = synthetic_views(K_TRUE, self.DIST)
        r = S.calibrate(obj, img, (W, H))
        self.assertLess(r.rms_px, 1e-3)
        np.testing.assert_allclose(r.camera_matrix, K_TRUE, atol=0.05)

    def test_per_view_errors_consistent_with_overall_rms(self):
        obj, img = synthetic_views(K_TRUE, self.DIST, noise_px=0.2, seed=3)
        r = S.calibrate(obj, img, (W, H))
        # same number of points per view -> overall RMS^2 = mean of view RMS^2
        self.assertAlmostEqual(np.sqrt(np.mean(r.per_view_rms_px ** 2)), r.rms_px, places=4)
        self.assertTrue(np.all(r.per_view_max_px >= r.per_view_rms_px))
        res = S.view_residuals(obj[0], img[0], r.camera_matrix, r.dist_coeffs,
                               r.rvecs[0], r.tvecs[0])
        self.assertAlmostEqual(S.rms(res), r.per_view_rms_px[0], places=9)

    def test_rms_definition(self):
        self.assertAlmostEqual(S.rms(np.array([[3.0, 4.0], [0.0, 0.0]])), np.sqrt(12.5))

    def test_std_devs_reported(self):
        obj, img = synthetic_views(K_TRUE, self.DIST, noise_px=0.1)
        r = S.calibrate(obj, img, (W, H))
        for k in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"):
            self.assertIn(k, r.std_intrinsics)
            self.assertGreater(r.std_intrinsics[k], 0)

    def test_k3_model(self):
        obj, img = synthetic_views(K_TRUE, self.DIST, noise_px=0.05)
        r = S.calibrate(obj, img, (W, H), model="k1k2p1p2k3")
        self.assertEqual(r.model, "k1k2p1p2k3")
        self.assertAlmostEqual(r.fx / 950.0, 1.0, delta=0.005)

    def test_invalid_inputs(self):
        obj, img = synthetic_views(K_TRUE, self.DIST)
        with self.assertRaises(S.CalibrationError):
            S.calibrate(obj[:5], img[:5], (W, H))                    # too few views
        with self.assertRaises(S.CalibrationError):
            S.calibrate(obj, img[:-1], (W, H))                       # count mismatch
        with self.assertRaises(S.CalibrationError):
            S.calibrate(obj, [i[:-1] for i in img], (W, H))          # point mismatch
        with self.assertRaises(S.CalibrationError):
            S.calibrate(obj, img, (0, H))
        with self.assertRaises(S.CalibrationError):
            S.calibrate(obj, img, (W, H), model="fisheye")
        bad = [i.copy() for i in img]
        bad[2][0] = np.nan
        with self.assertRaises(S.CalibrationError):
            S.calibrate(obj, bad, (W, H))

    def test_solve_view_and_geometry(self):
        rvec, tvec = (0.0, 0.0, 0.0), (-0.09, -0.06, 0.45)
        pts = project(SPEC, K_TRUE, None, rvec, tvec)
        rv, tv, res = S.solve_view(SPEC.object_points(), pts, K_TRUE, np.zeros(5))
        self.assertLess(S.rms(res), 1e-3)
        dist_m, tilt = S.view_geometry(rv, tv)
        self.assertAlmostEqual(dist_m, np.linalg.norm(tvec), places=3)
        self.assertAlmostEqual(tilt, 0.0, delta=0.1)
        _, tilt30 = S.view_geometry((np.radians(30), 0, 0), tvec)
        self.assertAlmostEqual(tilt30, 30.0, places=6)

    def test_outlier_review(self):
        e = [0.2] * 18 + [0.9, 1.2]                  # 2 of 20 = 10 %: not too many
        rv = S.review_outliers(e)
        self.assertAlmostEqual(rv.median_rms_px, 0.2)
        self.assertAlmostEqual(rv.threshold_px, 0.5)  # floor applies (2 x 0.2 < 0.5)
        self.assertEqual(rv.flagged, [18, 19])
        self.assertFalse(rv.too_many)
        rv = S.review_outliers([0.2] * 17 + [0.9, 1.2, 1.5])
        self.assertTrue(rv.too_many)
        rv = S.review_outliers([0.4] * 10 + [0.9])   # 0.9 > 2 x 0.4 -> flagged
        self.assertEqual(rv.flagged, [10])
        self.assertEqual(S.review_outliers([0.3] * 10 + [0.45]).flagged, [])
        self.assertEqual(S.review_outliers([]).flagged, [])

    def test_coverage(self):
        centre = [np.array([[640.0, 360.0], [600, 300]])]
        cov = S.coverage(centre, (W, H))
        self.assertEqual(cov.counts.sum(), 2)
        self.assertEqual(cov.corner_cells_hit, 0)
        corners = [np.array([[1, 1], [W - 2, 1], [1, H - 2], [W - 2, H - 2]], float)]
        self.assertEqual(S.coverage(corners, (W, H)).corner_cells_hit, 4)
        everywhere = [np.array([[x, y] for x in np.linspace(10, W - 10, 12)
                                for y in np.linspace(10, H - 10, 8)])]
        self.assertEqual(S.coverage(everywhere, (W, H)).fraction, 1.0)

    def test_quality_checks_fail_on_poor_coverage(self):
        obj, img = synthetic_views(K_TRUE, self.DIST, noise_px=0.1)
        r = S.calibrate(obj, img, (W, H))
        checks = {c.name.split(" (")[0]: c for c in S.quality_checks(r, img)}
        self.assertEqual(checks["views used"].status, "FAIL")      # 14 < 25
        self.assertEqual(checks["overall RMS reprojection error"].status, "PASS")
        self.assertEqual(S.overall_status(S.quality_checks(r, img)), "FAIL")
        self.assertEqual(S.overall_status([S.Check("a", "", "", "PASS"),
                                           S.Check("b", "", "", "WARN")]),
                         "PASS WITH WARNINGS")


# ===========================================================================
# Serialization
# ===========================================================================

class SerializationTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        obj, img = synthetic_views(K_TRUE, np.array([0.05, -0.1, 0, 0, 0]), 0.1)
        self.result = S.calibrate(obj, img, (W, H))
        self.path = os.path.join(self.tmp.name, "camera_intrinsics.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip(self):
        IO.save_json(self.path, IO.intrinsics_to_dict(self.result, {"note": "x"}))
        ci = IO.load_intrinsics(self.path)
        np.testing.assert_allclose(ci.camera_matrix, self.result.camera_matrix)
        np.testing.assert_allclose(ci.dist_coeffs, self.result.dist_coeffs)
        self.assertEqual(ci.image_size, (W, H))
        self.assertEqual(ci.data["metadata"]["note"], "x")
        self.assertEqual(ci.data["dist_names"], ["k1", "k2", "p1", "p2", "k3"])
        self.assertAlmostEqual(ci.data["rms_reprojection_error_px"], self.result.rms_px)

    def test_no_overwrite(self):
        IO.save_json(self.path, {"a": 1})
        with self.assertRaises(FileExistsError):
            IO.save_json(self.path, {"a": 2})
        IO.save_json(self.path, {"a": 3}, overwrite=True)
        with open(self.path) as f:
            self.assertEqual(json.load(f), {"a": 3})

    def test_nan_refused(self):
        with self.assertRaises(ValueError):
            IO.save_json(self.path, {"x": float("nan")})

    def test_load_rejects_bad_files(self):
        good = IO.intrinsics_to_dict(self.result)
        cases = {
            "wrong schema": dict(good, schema="other"),
            "version": dict(good, schema_version=99),
            "K shape": dict(good, camera_matrix=[[1, 0], [0, 1]]),
            "K negative": dict(good, camera_matrix=[[-5, 0, 1], [0, 5, 1], [0, 0, 1]]),
            "K not pinhole": dict(good, camera_matrix=[[5, 0, 1], [0, 5, 1], [1, 0, 1]]),
            "dist length": dict(good, dist_coeffs=[0.1, 0.2, 0.3]),
            "size": dict(good, image_width=0),
            "missing": {k: v for k, v in good.items() if k != "camera_matrix"},
        }
        for name, d in cases.items():
            with self.subTest(case=name):
                with open(self.path, "w") as f:
                    json.dump(d, f)
                with self.assertRaises(IO.IntrinsicsFileError):
                    IO.load_intrinsics(self.path)
        with open(self.path, "w") as f:
            f.write("{broken")
        with self.assertRaises(IO.IntrinsicsFileError):
            IO.load_intrinsics(self.path)
        with self.assertRaises(IO.IntrinsicsFileError):
            IO.load_intrinsics(os.path.join(self.tmp.name, "none.json"))


# ===========================================================================
# tools/run_calibration.py end to end
# ===========================================================================

def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def encode(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


class ToolTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.board = os.path.join(cls.root, "board.json")
        with open(cls.board, "w") as f:
            json.dump(BOARD_DICT, f)
        # Session: 14 good views + one of each problem case
        cls.session = os.path.join(cls.root, "session")
        imgs = os.path.join(cls.session, "images")
        os.makedirs(imgs)
        rows = []
        n = 0

        def add(data, listed_hash=None):
            nonlocal n
            n += 1
            name = f"calib_{n:04d}.jpg"
            with open(os.path.join(imgs, name), "wb") as f:
                f.write(data)
            rows.append((name, listed_hash or hashlib.sha256(data).hexdigest()))
            return name

        cls.good = [add(encode(render_board(SPEC, r, t))) for r, t in POSES]
        cls.blank = add(encode(np.full((H, W, 3), 210, np.uint8)))
        cls.corrupt = add(b"\xff\xd8\xff\xe0 this is not a jpeg \xff\xd9")
        cls.small = add(encode(cv2.resize(render_board(SPEC, *POSES[0]), (640, 360))))
        cls.dup = add(encode(render_board(SPEC, *POSES[0])))      # same bytes as #1
        cls.modified = add(encode(render_board(SPEC, *POSES[1])), listed_hash="0" * 64)
        with open(os.path.join(cls.session, "captures.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "sha256"])
            w.writerows(rows)
        with open(os.path.join(cls.session, "session.json"), "w") as f:
            json.dump({"image_size": [W, H],
                       "ipwebcam_settings_start": {"video_size": "1280x720",
                                                   "focusmode": "continuous-picture",
                                                   "zoom": "100"}}, f)
        cls.hashes_before = {n: sha_file(os.path.join(imgs, n)) for n in os.listdir(imgs)}

        cls.out = os.path.join(cls.root, "results", "run1")
        with quiet():
            cls.code = RC.main(["--session", cls.session, "--board", cls.board,
                                "--output", cls.out])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def read_rows(self):
        with open(os.path.join(self.out, "per_image_errors.csv"), newline="") as f:
            return {r["filename"]: r for r in csv.DictReader(f)}

    def test_completes(self):
        self.assertEqual(self.code, 0)
        for f in ("camera_intrinsics.json", "per_image_errors.csv",
                  "calibration_report.md", os.path.join("diagnostics", "coverage.png"),
                  os.path.join("diagnostics", "per_image_rms.png"),
                  os.path.join("diagnostics", "undistort_sample.jpg")):
            self.assertTrue(os.path.exists(os.path.join(self.out, f)), f)

    def test_rejections_have_explicit_reasons(self):
        rows = self.read_rows()
        self.assertEqual(rows[self.blank]["reason"], B.BOARD_NOT_FOUND)
        self.assertEqual(rows[self.corrupt]["reason"], RC.DECODE_FAILED)
        self.assertEqual(rows[self.small]["reason"], RC.WRONG_SIZE)
        self.assertEqual(rows[self.dup]["reason"], RC.DUPLICATE)
        self.assertEqual(rows[self.modified]["reason"], RC.MODIFIED)
        for n in self.good:
            self.assertEqual(rows[n]["status"], "used")
            self.assertTrue(float(rows[n]["rms_px"]) < 0.5)
        self.assertTrue(os.path.exists(os.path.join(
            self.out, "diagnostics", f"rejected_{os.path.splitext(self.blank)[0]}.jpg")))

    def test_intrinsics_file_and_metadata(self):
        ci = IO.load_intrinsics(os.path.join(self.out, "camera_intrinsics.json"))
        self.assertEqual(ci.image_size, (W, H))
        self.assertAlmostEqual(ci.camera_matrix[0, 0] / 950.0, 1.0, delta=0.01)
        m = ci.data["metadata"]
        self.assertEqual(m["images_found"], 19)
        self.assertEqual(m["images_used"], 14)
        self.assertEqual(len(m["rejected_images"]), 5)
        self.assertEqual(m["board"]["square_size_mm_measured"], 21.8375)
        self.assertEqual(m["board"]["inner_corners_cols"], 9)
        self.assertEqual(m["opencv_version"], cv2.__version__)
        self.assertIn("calibration_date", m)
        self.assertTrue(m["originals_unchanged"])
        self.assertTrue(any("continuous-picture" in w for w in m["warnings"]))
        # 14 views < 25 and poor coverage -> must not report PASS
        self.assertEqual(m["quality_status"], "FAIL")

    def test_report_mentions_limits(self):
        with open(os.path.join(self.out, "calibration_report.md"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("Quality status: **FAIL**", text)
        self.assertIn("does not by itself prove", text)
        self.assertIn("21.8375 mm", text)

    def test_originals_unchanged(self):
        imgs = os.path.join(self.session, "images")
        self.assertEqual({n: sha_file(os.path.join(imgs, n)) for n in os.listdir(imgs)},
                         self.hashes_before)

    def run_tool(self, *argv):
        with quiet() as buf:
            code = RC.main(list(argv))
        return code

    def test_refuses_non_empty_output(self):
        self.assertEqual(self.run_tool("--session", self.session, "--board", self.board,
                                       "--output", self.out), 2)

    def test_refuses_output_inside_session(self):
        self.assertEqual(self.run_tool("--session", self.session, "--board", self.board,
                                       "--output", os.path.join(self.session, "res")), 2)
        self.assertFalse(os.path.exists(os.path.join(self.session, "res")))

    def test_missing_session_and_images(self):
        out = os.path.join(self.root, "x1")
        self.assertEqual(self.run_tool("--session", os.path.join(self.root, "nope"),
                                       "--board", self.board, "--output", out), 2)
        empty = os.path.join(self.root, "empty_session", "images")
        os.makedirs(empty, exist_ok=True)
        self.assertEqual(self.run_tool("--session", os.path.dirname(empty),
                                       "--board", self.board, "--output", out), 2)

    def test_unmeasured_board_refused(self):
        p = os.path.join(self.root, "unmeasured.json")
        with open(p, "w") as f:
            json.dump(dict(BOARD_DICT, square_size_mm_measured=None), f)
        self.assertEqual(self.run_tool("--session", self.session, "--board", p,
                                       "--output", os.path.join(self.root, "x2")), 2)

    def test_unknown_exclude_name(self):
        self.assertEqual(self.run_tool("--session", self.session, "--board", self.board,
                                       "--output", os.path.join(self.root, "x3"),
                                       "--exclude", "calib_9999.jpg"), 2)

    def test_manual_exclude(self):
        out = os.path.join(self.root, "x4")
        self.assertEqual(self.run_tool("--session", self.session, "--board", self.board,
                                       "--output", out, "--exclude", self.good[0],
                                       "--no-overlays"), 0)
        with open(os.path.join(out, "per_image_errors.csv"), newline="") as f:
            rows = {r["filename"]: r for r in csv.DictReader(f)}
        self.assertEqual(rows[self.good[0]]["status"], "excluded")
        self.assertNotEqual(rows[self.good[0]]["rms_px"], "")     # still evaluated
        ci = IO.load_intrinsics(os.path.join(out, "camera_intrinsics.json"))
        self.assertEqual(ci.data["views_used"], 13)

    def test_too_few_views(self):
        few = os.path.join(self.root, "few")
        os.makedirs(os.path.join(few, "images"))
        for k in range(4):
            shutil.copy(os.path.join(self.session, "images", self.good[k]),
                        os.path.join(few, "images"))
        out = os.path.join(self.root, "x5")
        self.assertEqual(self.run_tool("--session", few, "--board", self.board,
                                       "--output", out), 3)
        self.assertTrue(os.path.exists(os.path.join(out, "per_image_errors.csv")))
        self.assertFalse(os.path.exists(os.path.join(out, "camera_intrinsics.json")))

    def test_help(self):
        with quiet(), self.assertRaises(SystemExit) as cm:
            RC.main(["--help"])
        self.assertEqual(cm.exception.code, 0)

    def test_session_argument_required(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            RC.main([])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
