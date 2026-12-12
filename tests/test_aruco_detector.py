r"""
Tests for src/markers/aruco_detector.py (ArUco DETECTION only, no pose).

Markers are rendered synthetically with a known geometry: each marker image
from cv2.aruco.generateImageMarker is warped onto exact target corners
(4x supersampled, then averaged down), so the true corner positions are known.

Run from the project folder (PowerShell):
    python -m unittest tests.test_aruco_detector -v
"""

import glob
import os
import re
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.markers import aruco_detector as A   # noqa: E402

W, H = 640, 480
SS = 4                 # supersampling factor for rendering
SIDE_SRC = 600         # marker image size before warping
# Max corner error allowed with sub-pixel refinement. Measured on these renders
# (OpenCV 5.0.0, sides 40-240 px, every 7 deg): median about 0.19 px, worst
# 0.39 px. 0.5 px leaves margin for small differences between OpenCV versions.
CORNER_TOL_PX = 0.5


def square(cx, cy, side, angle_deg=0.0):
    """Corners of a square in the MARKER'S order (TL, TR, BR, BL), rotated
    clockwise on screen by angle_deg about its centre."""
    h = side / 2.0
    pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], np.float64)
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])   # v down: + = clockwise
    return (pts @ R.T + [cx, cy]).astype(np.float32)


def render(markers, size=(W, H), background=255, dictionary="DICT_4X4_50"):
    """markers: list of (marker_id, quad) with quad = (4, 2) target corners in
    the marker's own order. Returns a BGR uint8 image."""
    d = A.dictionary_from_name(dictionary)
    big = np.full((size[1] * SS, size[0] * SS), background, np.uint8)
    # Pixel-centre convention: source pixel i covers [i - 0.5, i + 0.5]
    src = np.array([[-0.5, -0.5], [SIDE_SRC - 0.5, -0.5],
                    [SIDE_SRC - 0.5, SIDE_SRC - 0.5], [-0.5, SIDE_SRC - 0.5]], np.float32)
    for marker_id, quad in markers:
        m = cv2.aruco.generateImageMarker(d, int(marker_id), SIDE_SRC, borderBits=1)
        dst = (np.asarray(quad, np.float32) * SS + (SS - 1) / 2.0).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(src, dst)
        cv2.warpPerspective(m, Hm, (big.shape[1], big.shape[0]), dst=big,
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    img = cv2.resize(big, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def max_corner_error(det, quad):
    return float(np.linalg.norm(det.corners - np.asarray(quad, np.float32), axis=1).max())


class ApiTests(unittest.TestCase):

    def test_opencv_api_present(self):
        """Confirms the API on the installed OpenCV (project: 5.1.0)."""
        A.check_opencv_aruco()                         # raises if missing
        for name in ("getPredefinedDictionary", "DetectorParameters", "ArucoDetector",
                     "generateImageMarker", "CORNER_REFINE_SUBPIX", "DICT_4X4_50"):
            self.assertTrue(hasattr(cv2.aruco, name), name)
        print(f"\n  OpenCV {cv2.__version__}: ArucoDetector available; "
              f"estimatePoseSingleMarkers present: "
              f"{hasattr(cv2.aruco, 'estimatePoseSingleMarkers')}", end="")

    def test_default_dictionary_matches_generator(self):
        path = os.path.join(ROOT, "tools", "generate_aruco.py")
        if not os.path.exists(path):
            self.skipTest("tools/generate_aruco.py not present")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        found = set(re.findall(r"DICT_\w+", text))
        self.assertEqual(found, {A.DEFAULT_DICTIONARY})

    def test_unknown_dictionary_and_options(self):
        for bad in ("DICT_9X9_1", "4x4", "", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                A.dictionary_from_name(bad)
        with self.assertRaises(ValueError):
            A.ArucoMarkerDetector(corner_refinement="magic")

    def test_invalid_images(self):
        det = A.ArucoMarkerDetector()
        for img in (None, np.zeros((0, 0), np.uint8), np.zeros((10, 10), np.float32),
                    np.zeros((10, 10, 2), np.uint8)):
            with self.subTest(shape=None if img is None else img.shape), \
                    self.assertRaises(ValueError):
                det.detect(img)

    def test_input_formats(self):
        img = render([(2, square(320, 240, 160))])
        det = A.ArucoMarkerDetector()
        for im in (img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                   cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)):
            with self.subTest(shape=im.shape):
                self.assertEqual(det.detect(im).ids, [2])


class DetectionTests(unittest.TestCase):

    def setUp(self):
        self.det = A.ArucoMarkerDetector()

    def test_known_ids_and_corners(self):
        layout = [(0, square(90, 110, 110)), (1, square(260, 110, 110)),
                  (2, square(440, 110, 110)), (3, square(150, 330, 130)),
                  (4, square(420, 330, 150))]
        res = self.det.detect(render(layout))
        self.assertEqual(res.ids, [0, 1, 2, 3, 4])
        self.assertEqual(res.image_size, (W, H))
        self.assertGreaterEqual(res.elapsed_ms, 0.0)
        self.assertEqual(res.duplicate_ids, [])
        for marker_id, quad in layout:
            (m,) = res.by_id(marker_id)
            self.assertEqual(m.corners.shape, (4, 2))
            self.assertEqual(m.corners.dtype, np.float32)
            self.assertLess(max_corner_error(m, quad), CORNER_TOL_PX, marker_id)

    def test_corner_order_follows_rotation(self):
        for angle in (0, 30, 90, 180, 270, -45):
            with self.subTest(angle=angle):
                quad = square(320, 240, 170, angle)
                (m,) = self.det.detect(render([(3, quad)])).markers
                self.assertEqual(m.marker_id, 3)
                # Same order, not just the same set: corner 0 is the marker's top-left
                self.assertLess(max_corner_error(m, quad), CORNER_TOL_PX)

    def test_perspective(self):
        quads = [
            np.array([[200, 140], [470, 170], [450, 360], [190, 330]], np.float32),   # tilted
            np.array([[250, 120], [390, 120], [470, 380], [170, 380]], np.float32),   # strong keystone
        ]
        for quad in quads:
            with self.subTest(quad=quad.tolist()):
                (m,) = self.det.detect(render([(1, quad)])).markers
                self.assertEqual(m.marker_id, 1)
                self.assertLess(max_corner_error(m, quad), CORNER_TOL_PX)

    def test_blank_images_return_empty_list(self):
        rng = np.random.default_rng(0)
        blanks = {
            "white": np.full((H, W, 3), 255, np.uint8),
            "black": np.zeros((H, W, 3), np.uint8),
            "grey": np.full((H, W), 128, np.uint8),
            "noise": rng.integers(0, 256, (H, W), dtype=np.uint8),
        }
        for name, img in blanks.items():
            with self.subTest(image=name):
                res = self.det.detect(img)
                self.assertEqual(res.markers, [])
                self.assertEqual(res.ids, [])
                self.assertEqual(A.detect_markers(img), [])

    def test_wrong_dictionary_not_decoded_but_rejected(self):
        img = render([(7, square(320, 240, 200))], dictionary="DICT_6X6_250")
        res = self.det.detect(img)
        self.assertEqual(res.markers, [])
        self.assertGreaterEqual(len(res.rejected), 1)       # kept for diagnostics
        r = res.rejected[0]
        self.assertEqual(r.shape, (4, 2))
        self.assertEqual(r.dtype, np.float32)
        # The same image IS found with the right dictionary
        self.assertEqual(A.ArucoMarkerDetector("DICT_6X6_250").detect(img).ids, [7])

    def test_missing_white_border(self):
        quad = square(320, 240, 200)
        self.assertEqual(self.det.detect(render([(0, quad)], background=255)).ids, [0])
        self.assertEqual(self.det.detect(render([(0, quad)], background=0)).markers, [])

    def test_cropped_marker_not_detected(self):
        for cx, cy in ((W - 40, 240), (30, 240), (320, 20), (320, H - 25)):
            with self.subTest(centre=(cx, cy)):
                self.assertEqual(self.det.detect(render([(4, square(cx, cy, 160))])).markers, [])

    def test_small_marker_limit(self):
        """Documents the size limit: a 12 px marker is not found, a 40 px one is."""
        self.assertEqual(self.det.detect(render([(2, square(320, 240, 12))])).markers, [])
        self.assertEqual(self.det.detect(render([(2, square(320, 240, 40))])).ids, [2])

    def test_duplicates_and_allowed_ids(self):
        img = render([(1, square(160, 240, 120)), (1, square(480, 240, 120)),
                      (3, square(320, 100, 90))])
        res = self.det.detect(img)
        self.assertEqual(res.ids, [1, 1, 3])
        self.assertEqual(res.duplicate_ids, [1])
        self.assertLess(res.by_id(1)[0].center[0], res.by_id(1)[1].center[0])   # left to right
        only = A.ArucoMarkerDetector(allowed_ids=[1]).detect(img)
        self.assertEqual(only.ids, [1, 1])
        self.assertEqual([m.marker_id for m in only.ignored], [3])

    def test_refinement_modes(self):
        quad = square(320, 240, 180, 20)
        img = render([(0, quad)])
        for mode in A.CORNER_REFINEMENT:
            with self.subTest(mode=mode):
                (m,) = A.ArucoMarkerDetector(corner_refinement=mode).detect(img).markers
                self.assertLess(max_corner_error(m, quad), 1.5)      # loose for "none"

    def test_marker_measurements(self):
        quad = square(320, 240, 200)
        (m,) = self.det.detect(render([(0, quad)])).markers
        np.testing.assert_allclose(m.center, [320, 240], atol=CORNER_TOL_PX)
        np.testing.assert_allclose(m.side_lengths_px, [200] * 4, atol=2 * CORNER_TOL_PX)
        self.assertAlmostEqual(m.mean_side_px, 200, delta=CORNER_TOL_PX)
        self.assertAlmostEqual(m.area_px, 200 * 200, delta=200 * 4 * CORNER_TOL_PX)

    def test_generated_marker_files_if_present(self):
        files = sorted(glob.glob(os.path.join(ROOT, "data", "aruco", "markers",
                                              "aruco_4x4_50_id_*.png")))
        if not files:
            self.skipTest("data/aruco/markers not present")
        for path in files:
            marker_id = int(re.search(r"id_(\d+)\.png$", path).group(1))
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            with self.subTest(file=os.path.basename(path)):
                padded = cv2.copyMakeBorder(img, 150, 150, 150, 150, cv2.BORDER_CONSTANT, value=255)
                small = cv2.resize(padded, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
                self.assertEqual(self.det.detect(small).ids, [marker_id])
                # The files have no white margin of their own: print them with one
                self.assertEqual(self.det.detect(img).markers, [])


class DrawingTests(unittest.TestCase):

    def test_draw_does_not_modify_input(self):
        img = render([(2, square(320, 240, 160))])
        before = img.copy()
        res = A.ArucoMarkerDetector().detect(img)
        out = A.draw_detections(img, res)
        np.testing.assert_array_equal(img, before)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(int(np.abs(out.astype(int) - img.astype(int)).sum()), 0)
        c0 = np.round(res.markers[0].corners[0]).astype(int)
        self.assertEqual(tuple(out[c0[1], c0[0]]), (0, 0, 255))   # corner 0 dot is red

    def test_draw_variants(self):
        gray = cv2.cvtColor(render([(7, square(320, 240, 200))], dictionary="DICT_6X6_250"),
                            cv2.COLOR_BGR2GRAY)
        res = A.ArucoMarkerDetector().detect(gray)
        out = A.draw_detections(gray, res, draw_rejected=True)
        self.assertEqual(out.shape, (H, W, 3))                     # gray -> BGR
        self.assertEqual(A.draw_detections(gray, []).shape, (H, W, 3))
        img = render([(1, square(320, 240, 160))])
        markers = A.detect_markers(img)
        same = A.draw_detections(img, markers, copy=False)
        self.assertIs(same, img)                                   # drawn in place
        with self.assertRaises(ValueError):
            A.draw_detections(np.zeros((0, 0), np.uint8), [])


if __name__ == "__main__":
    unittest.main()
