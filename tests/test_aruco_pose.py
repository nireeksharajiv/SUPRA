r"""
Tests for src/markers/aruco_pose.py (camera-relative ArUco pose, no UAV position).

All data are synthetic: marker corners are projected with a known camera and
a known pose, so the recovered pose can be compared with the truth. These
tests check the mathematics and the error handling. They say NOTHING about
real-world accuracy, which needs tape-measured tests with the printed markers.

Run from the project folder (PowerShell):
    python -m unittest tests.test_aruco_pose -v
"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.markers import aruco_pose as P                       # noqa: E402
from src.markers.aruco_detector import (ArucoMarkerDetector, DetectionResult,  # noqa: E402
                                        MarkerDetection)

W, H = 1280, 720
# Fixture values: the provisional calibration's numbers, used only as a
# realistic test camera (with distortion). They are not validated here.
K = np.array([[953.2400853689018, 0.0, 634.0939086619127],
              [0.0, 952.3785127214715, 374.10150616387546],
              [0.0, 0.0, 1.0]])
DIST = np.array([0.12284933338792609, -0.2716241651408628,
                 -0.0003923211030829089, 0.0033461263607993943, 0.0])
SIDE = 0.095
REAL_CALIB = os.path.join(ROOT, "data", "calibration", "results",
                          "20261212_180800_20261212_181749", "camera_intrinsics.json")


def camera(dist=DIST, accepted=True):
    return P.CameraModel.from_arrays(K, dist, (W, H), accepted=accepted,
                                     quality_status="PASS" if accepted else "FAIL")


def project(rvec, tvec, side=SIDE, dist=DIST):
    img, _ = cv2.projectPoints(P.marker_object_points(side), np.asarray(rvec, float),
                               np.asarray(tvec, float), K, dist)
    return img.reshape(4, 2)


def rot_angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def facing(tilt_x_deg=0.0, tilt_y_deg=0.0, spin_deg=0.0):
    """Rotation of a marker that faces the camera (marker Z towards the camera),
    tilted about its X and Y axes and spun in its own plane."""
    face = cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]          # marker Z -> camera -Z, Y up -> -Y (up in image)
    tx = cv2.Rodrigues(np.array([np.radians(tilt_x_deg), 0, 0]))[0]
    ty = cv2.Rodrigues(np.array([0, np.radians(tilt_y_deg), 0]))[0]
    sp = cv2.Rodrigues(np.array([0, 0, np.radians(spin_deg)]))[0]
    R = face @ tx @ ty @ sp
    return cv2.Rodrigues(R)[0].ravel(), R


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def intrinsics_dict(status="PASS", **over):
    d = {"schema": "supra.camera_intrinsics", "schema_version": 1,
         "image_width": W, "image_height": H,
         "camera_matrix": K.tolist(), "dist_coeffs": DIST.tolist(),
         "metadata": {"quality_status": status, "warnings": ["test warning"]}}
    d.update(over)
    return d


# ---------------------------------------------------------------------------

class ObjectPointTests(unittest.TestCase):

    def test_order_dimensions_and_units(self):
        o = P.marker_object_points(SIDE)
        self.assertEqual(o.shape, (4, 3))
        np.testing.assert_allclose(o, [[-0.0475, 0.0475, 0], [0.0475, 0.0475, 0],
                                       [0.0475, -0.0475, 0], [-0.0475, -0.0475, 0]])
        sides = np.linalg.norm(o - np.roll(o, -1, 0), axis=1)
        np.testing.assert_allclose(sides, [0.095] * 4)            # metres, measured size
        np.testing.assert_allclose(o.mean(0), 0)                  # origin at the centre
        self.assertEqual(P.DEFAULT_MARKER_SIZE_M, 0.095)

    def test_order_matches_detector_in_an_image(self):
        """A marker facing the camera upright: corner 0 top-left, 1 top-right,
        2 bottom-right, 3 bottom-left in the image (v down)."""
        rv, _ = facing()
        c = project(rv, [0, 0, 0.5], dist=None)
        (tl, tr, br, bl) = c
        self.assertLess(tl[0], tr[0]); self.assertLess(bl[0], br[0])   # left < right
        self.assertLess(tl[1], bl[1]); self.assertLess(tr[1], br[1])   # top < bottom (v down)

    def test_ippe_square_requires_this_order(self):
        """Documents the compatibility check: IPPE_SQUARE with this order
        recovers the pose; a rotated order silently gives a wrong pose."""
        rv, _ = facing(20, -10, 30)
        c = project(rv, [0.05, -0.02, 0.6])
        obj = P.marker_object_points(SIDE)
        n, rvs, tvs, _ = cv2.solvePnPGeneric(obj, c, K, DIST, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        best = min(np.linalg.norm(t.ravel() - [0.05, -0.02, 0.6]) for t in tvs)
        self.assertLess(best, 1e-6)
        n, rvs, tvs, errs = cv2.solvePnPGeneric(np.roll(obj, 1, 0), c, K, DIST,
                                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
        self.assertGreater(min(np.ravel(errs)), 10.0)             # wrong order -> large error

    def test_bad_sizes(self):
        for bad in (0, -0.1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                P.marker_object_points(bad)


class RecoveryTests(unittest.TestCase):

    def setUp(self):
        self.est = P.ArucoPoseEstimator(camera())

    def test_translation_recovery(self):
        for t in ([0.0, 0.0, 0.5], [0.12, -0.08, 0.8], [-0.3, 0.2, 1.5], [0.4, 0.25, 3.0]):
            with self.subTest(t=t):
                rv, _ = facing(15, -10, 5)
                pose = self.est.estimate_corners(2, project(rv, t), (W, H))
                self.assertTrue(pose.valid, pose.detail)
                np.testing.assert_allclose(pose.tvec_m, t, atol=1e-6)
                self.assertAlmostEqual(pose.distance_m, float(np.linalg.norm(t)), places=6)

    def test_rotation_recovery(self):
        cases = [(0, 0, 0), (30, 0, 0), (0, -40, 0), (25, 20, 90), (10, -15, 180),
                 (-35, 10, -45), (45, 0, 270)]
        for tx, ty, sp in cases:
            with self.subTest(tilt=(tx, ty), spin=sp):
                rv, R = facing(tx, ty, sp)
                pose = self.est.estimate_corners(0, project(rv, [0.05, 0.02, 0.7]), (W, H))
                self.assertTrue(pose.valid, pose.detail)
                self.assertLess(rot_angle_deg(pose.rotation_matrix, R), 1e-4)
                np.testing.assert_allclose(cv2.Rodrigues(pose.rvec)[0], pose.rotation_matrix, atol=1e-12)
        # tilt: 0 when facing the camera, 30 when tilted 30 deg
        p0 = self.est.estimate_corners(0, project(facing()[0], [0, 0, 0.6]), (W, H))
        p30 = self.est.estimate_corners(0, project(facing(30)[0], [0, 0, 0.6]), (W, H))
        self.assertAlmostEqual(p0.tilt_deg, 0.0, places=4)
        self.assertAlmostEqual(p30.tilt_deg, 30.0, places=4)

    def test_special_angles_where_ippe_square_alone_fails(self):
        """On OpenCV 5.0.0, SOLVEPNP_IPPE_SQUARE alone returned rotations off by
        70-166 deg for these very common views (face-on, pure left/right tilt,
        in-plane turns of 90/180 deg). The estimator must recover all of them."""
        est = P.ArucoPoseEstimator(camera())
        cases = [((0, 0, 0), [0, 0, 0.8]), ((0, 0, 0), [0.2, -0.1, 1.5]), ((0, 0, 90), [0, 0, 0.6]),
                 ((0, 0, 180), [0, 0, 1.0]), ((0, 0, 270), [0.05, 0.05, 0.7]),
                 ((0, 40, 0), [0, 0, 0.6]), ((0, -40, 0), [0.05, 0.02, 0.7]), ((0, -60, 0), [0, 0, 0.5]),
                 ((40, 0, 0), [0, 0, 0.6]), ((-60, 0, 0), [0.1, 0, 0.9])]
        for (tx, ty, sp), t in cases:
            with self.subTest(tilt=(tx, ty), spin=sp, t=t):
                rv, R = facing(tx, ty, sp)
                pose = est.estimate_corners(0, project(rv, t), (W, H))
                self.assertTrue(pose.valid, pose.detail)
                self.assertLess(rot_angle_deg(pose.rotation_matrix, R), 1e-3)
                np.testing.assert_allclose(pose.tvec_m, t, atol=1e-6)
                self.assertLess(pose.reprojection_rms_px, 1e-3)

    def test_random_poses(self):
        est = P.ArucoPoseEstimator(camera())
        rng = np.random.default_rng(1)
        for _ in range(200):
            tx, ty = rng.uniform(-60, 60, 2); sp = rng.uniform(0, 360); Z = rng.uniform(0.3, 3.0)
            t = [rng.uniform(-0.3, 0.3) * Z, rng.uniform(-0.2, 0.2) * Z, Z]
            rv, R = facing(tx, ty, sp)
            pose = est.estimate_corners(0, project(rv, t), (W, H))
            self.assertTrue(pose.valid, pose.detail)
            self.assertLess(rot_angle_deg(pose.rotation_matrix, R), 1e-3)
            np.testing.assert_allclose(pose.tvec_m, t, atol=1e-5)

    def test_camera_position_in_marker_frame(self):
        rv, R = facing(0, 0, 0)
        pose = self.est.estimate_corners(1, project(rv, [0.0, 0.0, 0.8]), (W, H))
        # Camera straight in front of the marker face: +0.8 m along marker Z
        np.testing.assert_allclose(pose.camera_position_in_marker_m, [0, 0, 0.8], atol=1e-6)

    def test_units_metres_scale_with_marker_size(self):
        rv, _ = facing(10, 10, 0)
        c = project(rv, [0.1, 0.05, 1.0], side=0.095)
        p95 = self.est.estimate_corners(0, c, (W, H))
        p100 = P.ArucoPoseEstimator(camera(), marker_size_m=0.100).estimate_corners(0, c, (W, H))
        # Same image, a 100 mm assumption gives 100/95 x the distance: the size sets the scale
        self.assertAlmostEqual(p100.distance_m / p95.distance_m, 0.100 / 0.095, places=6)
        self.assertAlmostEqual(p95.distance_m, float(np.linalg.norm([0.1, 0.05, 1.0])), places=6)

    def test_noise_behaviour(self):
        """With 0.3 px corner noise the pose stays close; reprojection error is small but non-zero."""
        rng = np.random.default_rng(3)
        rv, R = facing(25, -15, 40)
        t = np.array([0.1, -0.05, 0.9])
        errs = []
        for _ in range(200):
            c = project(rv, t) + rng.normal(0, 0.3, (4, 2))
            pose = self.est.estimate_corners(0, c, (W, H))
            self.assertTrue(pose.valid)
            errs.append(abs(pose.distance_m - np.linalg.norm(t)) / np.linalg.norm(t))
            self.assertGreater(pose.reprojection_rms_px, 0)
        self.assertLess(np.median(errs), 0.01)

    def test_multiple_markers_and_per_id_sizes(self):
        truth = {0: (facing(0, 0, 0)[0], [-0.25, 0.0, 0.9]),
                 3: (facing(20, 0, 45)[0], [0.0, -0.1, 1.2]),
                 4: (facing(0, -30, 0)[0], [0.3, 0.12, 1.0])}
        est = P.ArucoPoseEstimator(camera(), marker_sizes={4: 0.150})
        markers = [MarkerDetection(i, project(rv, t, side=est.size_for(i)).astype(np.float32))
                   for i, (rv, t) in truth.items()]
        res = DetectionResult(markers, [], (W, H), 1.0)
        poses = est.estimate(res)
        self.assertEqual([p.marker_id for p in poses], [0, 3, 4])
        for p in poses:
            self.assertTrue(p.valid, p.detail)
            np.testing.assert_allclose(p.tvec_m, truth[p.marker_id][1], atol=2e-5)  # float32 corners
        self.assertEqual(poses[2].marker_size_m, 0.150)
        self.assertEqual(poses[0].marker_size_m, 0.095)
        self.assertEqual(est.estimate(DetectionResult([], [], (W, H), 0.0)), [])
        self.assertEqual(est.estimate([], image_size=(W, H)), [])

    def test_with_real_detector_on_rendered_marker(self):
        """End to end on a synthetic image: render, detect, estimate (no distortion)."""
        cam = camera(dist=np.zeros(5))
        est = P.ArucoPoseEstimator(cam)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for (tx, ty, sp), t in (((0, 0, 0), [0.0, 0.0, 0.6]), ((30, -20, 60), [0.1, -0.05, 0.8])):
            with self.subTest(tilt=(tx, ty), spin=sp):
                rv, R = facing(tx, ty, sp)
                quad = project(rv, t, dist=np.zeros(5))
                ss, n = 4, 600
                src = np.array([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]], np.float32)
                Hm = cv2.getPerspectiveTransform(src, (quad * ss + (ss - 1) / 2).astype(np.float32))
                big = cv2.warpPerspective(cv2.aruco.generateImageMarker(d, 1, n, borderBits=1), Hm,
                                          (W * ss, H * ss), borderValue=255)
                img = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
                det = ArucoMarkerDetector().detect(img)
                self.assertEqual(det.ids, [1])
                (pose,) = est.estimate(det)
                self.assertTrue(pose.valid, pose.detail)
                self.assertLess(abs(pose.distance_m - np.linalg.norm(t)) / np.linalg.norm(t), 0.01)
                self.assertLess(rot_angle_deg(pose.rotation_matrix, R), 2.0)


class ReprojectionTests(unittest.TestCase):

    def test_reprojection_error_matches_manual_calculation(self):
        est = P.ArucoPoseEstimator(camera())
        rv, _ = facing(20, 10, 0)
        c = project(rv, [0.0, 0.0, 0.7])
        c[1] += [1.5, -0.8]                                    # disturb one corner
        pose = est.estimate_corners(0, c, (W, H))
        proj, _ = cv2.projectPoints(P.marker_object_points(SIDE), pose.rvec, pose.tvec_m, K, DIST)
        e = np.linalg.norm(proj.reshape(4, 2) - c, axis=1)
        self.assertAlmostEqual(pose.reprojection_rms_px, float(np.sqrt(np.mean(e ** 2))), places=9)
        self.assertAlmostEqual(pose.reprojection_max_px, float(e.max()), places=9)
        self.assertGreater(pose.reprojection_rms_px, 0.05)
        self.assertIsNotNone(pose.ambiguity_ratio)
        self.assertGreaterEqual(pose.ambiguity_ratio, 1.0)

    def test_high_reprojection_error_is_flagged(self):
        est = P.ArucoPoseEstimator(camera(), max_reprojection_error_px=2.0)
        rv, _ = facing(0, 0, 0)
        c = project(rv, [0.0, 0.0, 0.6])
        c[2] += [25.0, 18.0]                                   # not the image of a square any more
        pose = est.estimate_corners(0, c, (W, H))
        self.assertEqual(pose.status, P.HIGH_REPROJECTION_ERROR)
        self.assertFalse(pose.valid)
        self.assertIsNotNone(pose.tvec_m)                      # still returned, for diagnostics
        self.assertGreater(pose.reprojection_rms_px, 2.0)


class InvalidInputTests(unittest.TestCase):

    def setUp(self):
        self.est = P.ArucoPoseEstimator(camera())
        self.good = project(facing()[0], [0, 0, 0.6])

    def test_invalid_corners(self):
        cases = {
            "wrong shape": np.zeros((3, 2)),
            "nan": np.where(np.arange(8).reshape(4, 2) == 3, np.nan, self.good),
            "outside image": self.good + [W, 0],
            "degenerate": np.array([[100, 100], [101, 100], [101, 101], [100, 101]], float),
            "collinear": np.array([[100, 100], [200, 100], [300, 100], [400, 100]], float),
            "mirrored": self.good[[1, 0, 3, 2]],
            "self-crossing": self.good[[0, 2, 1, 3]],
        }
        for name, c in cases.items():
            with self.subTest(case=name):
                pose = self.est.estimate_corners(0, c, (W, H))
                self.assertEqual(pose.status, P.INVALID_CORNERS, pose.detail)
                self.assertFalse(pose.valid)
                self.assertIsNone(pose.tvec_m)
                self.assertTrue(pose.detail)
        self.assertEqual(self.est.estimate_corners(0, "abc", (W, H)).status, P.INVALID_CORNERS)

    def test_failed_pnp(self):
        with mock.patch.object(P.cv2, "solvePnPGeneric",
                               side_effect=cv2.error("synthetic failure")):
            pose = self.est.estimate_corners(0, self.good, (W, H))
        self.assertEqual(pose.status, P.PNP_FAILED)
        self.assertIn("synthetic failure", pose.detail)
        with mock.patch.object(P.cv2, "solvePnPGeneric", return_value=(0, (), (), None)):
            self.assertEqual(self.est.estimate_corners(0, self.good, (W, H)).status, P.PNP_FAILED)
        nan = (1, (np.full((3, 1), np.nan),), (np.full((3, 1), np.nan),), None)
        with mock.patch.object(P.cv2, "solvePnPGeneric", return_value=nan):
            self.assertEqual(self.est.estimate_corners(0, self.good, (W, H)).status, P.PNP_FAILED)

    def test_behind_camera(self):
        behind = (1, (np.zeros((3, 1)),), (np.array([[0.0], [0.0], [-0.6]]),), None)
        with mock.patch.object(P.cv2, "solvePnPGeneric", return_value=behind), \
                mock.patch.object(P.cv2, "solvePnPRefineLM", side_effect=lambda o, i, k, d, r, t: (r, t)):
            pose = self.est.estimate_corners(0, self.good, (W, H))
        self.assertEqual(pose.status, P.BEHIND_CAMERA)

    def test_image_size_rules(self):
        with self.assertRaises(P.ImageSizeMismatchError):
            self.est.estimate_corners(0, self.good, (1920, 1080))
        with self.assertRaises(P.ImageSizeMismatchError):
            self.est.estimate(DetectionResult([], [], (640, 480), 0.0))
        with self.assertRaises(ValueError):
            self.est.estimate([MarkerDetection(0, self.good.astype(np.float32))])   # no image_size
        with self.assertRaises(ValueError):
            self.est.estimate(DetectionResult([], [], (W, H), 0.0), image_size=(640, 480))
        with self.assertRaises(TypeError):
            self.est.estimate([self.good], image_size=(W, H))

    def test_invalid_calibration_arrays(self):
        bad = [
            dict(camera_matrix=np.eye(2)),
            dict(camera_matrix=np.diag([-950.0, 950.0, 1.0])),
            dict(camera_matrix=np.full((3, 3), np.nan)),
            dict(camera_matrix=np.array([[950, 0, 640], [0, 950, 360], [1, 0, 1.0]])),
            dict(dist_coeffs=[0.1, 0.2, 0.3]),
            dict(dist_coeffs=[np.nan, 0, 0, 0, 0]),
            dict(image_size=(0, 720)),
            dict(image_size="1280x720"),
        ]
        for over in bad:
            args = dict(camera_matrix=K, dist_coeffs=DIST, image_size=(W, H))
            args.update(over)
            with self.subTest(over=list(over)), self.assertRaises(P.CalibrationError):
                P.CameraModel.from_arrays(**args)
        with self.assertRaises(P.CalibrationError):
            P.ArucoPoseEstimator("not a camera")
        with self.assertRaises(ValueError):
            P.ArucoPoseEstimator(camera(), marker_size_m=0)
        with self.assertRaises(ValueError):
            P.ArucoPoseEstimator(camera(), marker_sizes={2: -1})

    def test_intrinsics_file_loading(self):
        with tempfile.TemporaryDirectory() as d:
            good = os.path.join(d, "pass.json")
            write_json(good, intrinsics_dict("PASS"))
            cam = P.CameraModel.from_intrinsics_file(good)
            self.assertTrue(cam.accepted)
            self.assertEqual(cam.image_size, (W, H))
            np.testing.assert_allclose(cam.camera_matrix, K)

            prov = os.path.join(d, "fail.json")
            write_json(prov, intrinsics_dict("FAIL"))
            with self.assertRaises(P.ProvisionalCalibrationError):
                P.CameraModel.from_intrinsics_file(prov)
            cam = P.CameraModel.from_intrinsics_file(prov, allow_provisional=True)
            self.assertFalse(cam.accepted)
            self.assertEqual(cam.quality_status, "FAIL")
            pose = P.ArucoPoseEstimator(cam).estimate_corners(0, project(facing()[0], [0, 0, 0.6]), (W, H))
            self.assertTrue(pose.valid)
            self.assertFalse(pose.calibration_accepted)          # provisional flag travels with the pose

            for name, data in {"schema": intrinsics_dict(schema="other"),
                               "matrix": intrinsics_dict(camera_matrix=[[1, 0], [0, 1]]),
                               "dist": intrinsics_dict(dist_coeffs=[0.1])}.items():
                p = os.path.join(d, f"{name}.json")
                write_json(p, data)
                with self.subTest(bad=name), self.assertRaises(P.CalibrationError):
                    P.CameraModel.from_intrinsics_file(p, allow_provisional=True)
            with self.assertRaises(P.CalibrationError):
                P.CameraModel.from_intrinsics_file(os.path.join(d, "missing.json"))

    def test_real_provisional_calibration_if_present(self):
        if not os.path.exists(REAL_CALIB):
            self.skipTest("provisional calibration file not in this checkout")
        with self.assertRaises(P.ProvisionalCalibrationError):
            P.CameraModel.from_intrinsics_file(REAL_CALIB)
        cam = P.CameraModel.from_intrinsics_file(REAL_CALIB, allow_provisional=True)
        self.assertEqual(cam.image_size, (1280, 720))
        self.assertFalse(cam.accepted)
        np.testing.assert_allclose(cam.camera_matrix, K)
        np.testing.assert_allclose(cam.dist_coeffs, DIST)


if __name__ == "__main__":
    unittest.main()
