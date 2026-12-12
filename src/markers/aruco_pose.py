"""
SUPRA - ArUco marker POSE estimation (camera-relative), separate from detection.

Input : MarkerDetection objects (or raw corners) from src/markers/aruco_detector.py
        + camera intrinsics loaded from camera_intrinsics.json.
Output: one MarkerPose per marker: rotation and translation of the MARKER
        relative to the CAMERA, reprojection error and a status.

WHAT THIS IS NOT
  * Not the UAV's global position. tvec is where the marker centre is in the
    camera frame. Turning that into a drone position needs the marker's own
    known position in the plant, the camera-to-body transform, and the drone
    attitude - none of which exist yet.
  * Not flight-ready. The current calibration is PROVISIONAL (focus was not
    locked, no tape-measured validation yet). Every pose carries
    calibration_accepted=False until an accepted calibration is used.

Frames and units
  Camera frame C : OpenCV. +X right, +Y down, +Z forward along the optical axis. Metres.
  Marker frame M : origin at the marker centre, X to the marker's right,
                   Y to the marker's TOP, Z out of the printed face (towards a
                   camera that sees the marker). Metres.
  rvec, tvec     : p_C = R(rvec) @ p_M + tvec   (T_C_M). tvec = marker centre in C.
  Corners        : pixels in the RAW (distorted) image, the detector's order
                   0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left.

Solver (cv2.solvePnPGeneric, two planar solvers, every candidate refined)
  1. SOLVEPNP_IPPE_SQUARE, OpenCV's solver for the four corners of a square.
     It REQUIRES the object points in this order: (-s/2, s/2, 0), (s/2, s/2, 0),
     (s/2, -s/2, 0), (-s/2, -s/2, 0) - top-left, top-right, bottom-right,
     bottom-left with Y up, which is the detector's order. A wrong order is
     NOT reported by OpenCV (it returns a nonsense pose).
  2. SOLVEPNP_IPPE (general planar) on the same four corners expressed in an
     equivalent frame with Y down and Z into the marker, converted back.
  Each candidate is refined with cv2.solvePnPRefineLM (full distortion model)
  and the candidate with the lowest reprojection error is kept.
  Why both: on OpenCV 5.0.0, IPPE_SQUARE alone returned WRONG rotations
  (rotation errors of 70-166 deg, translation still right) for very common
  views - a marker exactly face-on, tilted only left/right, or turned 90 or
  180 deg in its plane - all cases whose rotation is close to 180 deg in the
  Y-up frame. In the Y-down frame those rotations are close to zero, and
  solver 2 handles them; tests/test_aruco_pose.py covers these angles.
  A square seen nearly face-on has two plausible poses (a tilt "flip");
  ambiguity_ratio = reprojection error of the best clearly different pose /
  error of the chosen pose (close to 1 = ambiguous, None = no other pose).
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.calibration.intrinsics_io import IntrinsicsFileError, load_intrinsics
from .aruco_detector import DetectionResult, MarkerDetection

# Measured outer black-square side of the printed markers (nominal 100 mm).
DEFAULT_MARKER_SIZE_M = 0.095

# A pose whose corners reproject worse than this is returned but not valid.
# My pick: sub-pixel corners reproject well under 1 px; 2 px leaves margin.
DEFAULT_MAX_REPROJECTION_ERROR_PX = 2.0

MIN_MARKER_AREA_PX = 16.0      # below 4 x 4 px a marker cannot give a pose

# Status codes
OK = "ok"
INVALID_CORNERS = "invalid_corners"
PNP_FAILED = "pnp_failed"
BEHIND_CAMERA = "behind_camera"
HIGH_REPROJECTION_ERROR = "high_reprojection_error"

_ALLOWED_DIST_LENGTHS = (4, 5, 8, 12, 14)


class CalibrationError(ValueError):
    """The camera model is missing, malformed or does not fit the image."""


class ProvisionalCalibrationError(CalibrationError):
    """The calibration did not pass its quality checks and was not explicitly allowed."""


class ImageSizeMismatchError(CalibrationError):
    """Image size differs from the size the intrinsics were estimated at."""


def check_opencv_pose() -> None:
    missing = [n for n in ("solvePnPGeneric", "SOLVEPNP_IPPE_SQUARE", "SOLVEPNP_IPPE",
                           "solvePnPRefineLM", "projectPoints", "Rodrigues")
               if not hasattr(cv2, n)]
    if missing:
        raise RuntimeError(f"OpenCV {cv2.__version__} lacks {', '.join('cv2.' + m for m in missing)}")


def marker_object_points(side_m: float) -> np.ndarray:
    """(4, 3) float64 marker corners in the marker frame, detector order
    (top-left, top-right, bottom-right, bottom-left), Y up, Z = 0, metres.
    This is the order SOLVEPNP_IPPE_SQUARE requires."""
    if not np.isfinite(side_m) or side_m <= 0:
        raise ValueError(f"marker side must be a positive length in metres, got {side_m!r}")
    h = side_m / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], np.float64)


def _object_points_y_down(side_m: float) -> np.ndarray:
    """Same four corners, same order, in a frame with Y down and Z into the
    marker (marker frame rotated 180 deg about X). Face-on views have a
    rotation near zero in this frame, where the solvers are well behaved."""
    return marker_object_points(side_m) * np.array([1.0, -1.0, -1.0])


_FLIP_X = np.diag([1.0, -1.0, -1.0])        # rotation by 180 deg about X (its own inverse)

# Two candidate poses closer than this (rotation) are the same solution
_SAME_POSE_DEG = 1.0


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraModel:
    camera_matrix: np.ndarray          # 3 x 3, pixels
    dist_coeffs: np.ndarray            # OpenCV order (k1, k2, p1, p2[, k3, ...])
    image_size: Tuple[int, int]        # (width, height) the intrinsics are valid for
    accepted: bool                     # True only if the calibration passed its checks
    quality_status: str = "UNKNOWN"
    source: str = ""
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_arrays(cls, camera_matrix, dist_coeffs, image_size, accepted=False,
                    quality_status="UNKNOWN", source="arrays", warnings=()):
        K = np.asarray(camera_matrix, np.float64)
        if K.shape != (3, 3) or not np.all(np.isfinite(K)):
            raise CalibrationError("camera_matrix must be a finite 3 x 3 matrix")
        if K[0, 0] <= 0 or K[1, 1] <= 0 or abs(K[2, 2] - 1.0) > 1e-9 \
                or K[1, 0] != 0 or K[2, 0] != 0 or K[2, 1] != 0:
            raise CalibrationError("camera_matrix must have the pinhole form "
                                   "[[fx, s, cx], [0, fy, cy], [0, 0, 1]] with fx, fy > 0")
        d = np.asarray(dist_coeffs, np.float64).ravel()
        if d.size not in _ALLOWED_DIST_LENGTHS or not np.all(np.isfinite(d)):
            raise CalibrationError(f"dist_coeffs must be finite with length in "
                                   f"{_ALLOWED_DIST_LENGTHS}, got {d.size}")
        try:
            if isinstance(image_size, (str, bytes)) or len(image_size) != 2:
                raise TypeError
            w, h = int(image_size[0]), int(image_size[1])
        except (TypeError, ValueError, IndexError):
            raise CalibrationError(f"image_size must be (width, height), got {image_size!r}")
        if w <= 0 or h <= 0:
            raise CalibrationError(f"image_size must be positive, got {image_size!r}")
        return cls(K, d, (w, h), bool(accepted), str(quality_status), str(source), tuple(warnings))

    @classmethod
    def from_intrinsics_file(cls, path, allow_provisional: bool = False):
        """Load camera_intrinsics.json (schema supra.camera_intrinsics v1).

        A calibration whose metadata.quality_status is not "PASS" is refused
        unless allow_provisional=True; poses then carry calibration_accepted=False.
        """
        try:
            ci = load_intrinsics(str(path))
        except IntrinsicsFileError as exc:
            raise CalibrationError(str(exc)) from exc
        meta = ci.data.get("metadata") or {}
        status = str(meta.get("quality_status", "UNKNOWN"))
        accepted = status == "PASS"
        if not accepted and not allow_provisional:
            raise ProvisionalCalibrationError(
                f"calibration {path} has quality_status {status!r}, not 'PASS'. "
                f"Pass allow_provisional=True to use it for development; "
                f"poses will be marked calibration_accepted=False.")
        return cls.from_arrays(ci.camera_matrix, ci.dist_coeffs, ci.image_size, accepted,
                               status, str(path), tuple(meta.get("warnings") or ()))

    def check_image_size(self, image_size) -> None:
        size = (int(image_size[0]), int(image_size[1]))
        if size != self.image_size:
            raise ImageSizeMismatchError(
                f"image is {size[0]}x{size[1]} but the intrinsics are for "
                f"{self.image_size[0]}x{self.image_size[1]}; recalibrate at this "
                f"resolution (scaling intrinsics is not supported)")


# ---------------------------------------------------------------------------
# Pose result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MarkerPose:
    """Pose of one marker relative to the camera (T_C_M). Metres, radians, pixels."""
    marker_id: int
    status: str
    marker_size_m: float
    corners_px: np.ndarray                        # (4, 2) the corners used
    calibration_accepted: bool
    rvec: Optional[np.ndarray] = None             # (3,) Rodrigues vector, radians
    tvec_m: Optional[np.ndarray] = None           # (3,) marker centre in the camera frame, metres
    rotation_matrix: Optional[np.ndarray] = None  # (3, 3) R_C_M
    reprojection_rms_px: Optional[float] = None
    reprojection_max_px: Optional[float] = None
    ambiguity_ratio: Optional[float] = None       # error of the rejected IPPE solution / chosen one
    detail: str = ""

    @property
    def valid(self) -> bool:
        return self.status == OK

    @property
    def distance_m(self) -> Optional[float]:
        """Straight-line camera-to-marker-centre distance (not depth, not distance along a row)."""
        return None if self.tvec_m is None else float(np.linalg.norm(self.tvec_m))

    @property
    def camera_position_in_marker_m(self) -> Optional[np.ndarray]:
        """Camera centre expressed in the marker frame: -R^T t."""
        if self.rotation_matrix is None:
            return None
        return -self.rotation_matrix.T @ self.tvec_m

    @property
    def tilt_deg(self) -> Optional[float]:
        """Angle between the marker's face normal and the camera's viewing axis (0 = facing the camera)."""
        if self.rotation_matrix is None:
            return None
        return float(np.degrees(np.arccos(np.clip(-self.rotation_matrix[2, 2], -1.0, 1.0))))


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

def _signed_area(c: np.ndarray) -> float:
    x, y = c[:, 0], c[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0


class ArucoPoseEstimator:
    """Estimates T_C_M for each detected marker with cv2.solvePnPGeneric + IPPE_SQUARE."""

    def __init__(self, camera: CameraModel, marker_size_m: float = DEFAULT_MARKER_SIZE_M,
                 max_reprojection_error_px: float = DEFAULT_MAX_REPROJECTION_ERROR_PX,
                 marker_sizes: Optional[Dict[int, float]] = None):
        check_opencv_pose()
        if not isinstance(camera, CameraModel):
            raise CalibrationError("camera must be a CameraModel")
        marker_object_points(marker_size_m)                       # validates the size
        for k, v in (marker_sizes or {}).items():
            marker_object_points(v)
        if not np.isfinite(max_reprojection_error_px) or max_reprojection_error_px <= 0:
            raise ValueError("max_reprojection_error_px must be positive")
        self.camera = camera
        self.marker_size_m = float(marker_size_m)
        self.marker_sizes = {int(k): float(v) for k, v in (marker_sizes or {}).items()}
        self.max_reprojection_error_px = float(max_reprojection_error_px)

    def size_for(self, marker_id: int) -> float:
        return self.marker_sizes.get(int(marker_id), self.marker_size_m)

    def estimate(self, detections, image_size=None) -> List[MarkerPose]:
        """Poses for every marker in a DetectionResult, or in a list of
        MarkerDetection (then image_size=(width, height) is required).
        Returns [] when there are no markers. Raises ImageSizeMismatchError if
        the image size differs from the calibration's."""
        if isinstance(detections, DetectionResult):
            markers = detections.markers
            size = detections.image_size if image_size is None else image_size
            if image_size is not None and tuple(image_size) != tuple(detections.image_size):
                raise ValueError(f"image_size {image_size} contradicts the detection result's "
                                 f"{detections.image_size}")
        else:
            markers = list(detections or [])
            if image_size is None:
                raise ValueError("image_size=(width, height) is required with a list of detections")
            size = image_size
            if any(not isinstance(m, MarkerDetection) for m in markers):
                raise TypeError("detections must be MarkerDetection objects")
        self.camera.check_image_size(size)
        return [self._solve(m.marker_id, m.corners) for m in markers]

    def estimate_corners(self, marker_id: int, corners, image_size) -> MarkerPose:
        """Pose from raw corners (4, 2), detector order, raw-image pixels."""
        self.camera.check_image_size(image_size)
        return self._solve(int(marker_id), corners)

    # -- internals --------------------------------------------------------

    def _solve(self, marker_id: int, corners) -> MarkerPose:
        side = self.size_for(marker_id)
        accepted = self.camera.accepted
        try:
            c = np.asarray(corners, np.float64).reshape(4, 2)
        except (ValueError, TypeError):
            arr = np.asarray(corners, dtype=object)
            return MarkerPose(marker_id, INVALID_CORNERS, side, np.empty((0, 2)), accepted,
                              detail=f"corners must be 4 x 2, got shape {arr.shape}")

        def fail(status, detail, **kw):
            return MarkerPose(marker_id, status, side, c.copy(), accepted, detail=detail, **kw)

        if not np.all(np.isfinite(c)):
            return fail(INVALID_CORNERS, "corners contain NaN or infinity")
        w, h = self.camera.image_size
        if (c[:, 0] < -0.5).any() or (c[:, 1] < -0.5).any() or \
                (c[:, 0] > w - 0.5).any() or (c[:, 1] > h - 0.5).any():
            return fail(INVALID_CORNERS, "a corner lies outside the image")
        area = _signed_area(c)
        if abs(area) < MIN_MARKER_AREA_PX:
            return fail(INVALID_CORNERS, f"marker area {abs(area):.1f} px^2 is too small or degenerate")
        if area < 0:
            return fail(INVALID_CORNERS, "corners are in mirrored order (not top-left, "
                                         "top-right, bottom-right, bottom-left as seen from the front)")
        if not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
            return fail(INVALID_CORNERS, "corners do not form a convex quadrilateral")

        obj = marker_object_points(side)
        K, d = self.camera.camera_matrix, self.camera.dist_coeffs
        raw = []                                   # (rvec, tvec) in the Y-up marker frame
        errors = []
        for flag, frame_obj, flip in ((cv2.SOLVEPNP_IPPE_SQUARE, obj, False),
                                      (cv2.SOLVEPNP_IPPE, _object_points_y_down(side), True)):
            try:
                n, rvecs, tvecs, _ = cv2.solvePnPGeneric(frame_obj, c, K, d, flags=flag)
            except cv2.error as exc:
                errors.append(str(exc).strip().splitlines()[-1])
                continue
            for rv, tv in zip(rvecs or (), tvecs or ()):
                rv = np.asarray(rv, np.float64).reshape(3, 1)
                tv = np.asarray(tv, np.float64).reshape(3, 1)
                if not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
                    continue
                try:
                    rv, tv = cv2.solvePnPRefineLM(frame_obj, c, K, d, rv.copy(), tv.copy())
                except cv2.error as exc:
                    errors.append(str(exc).strip().splitlines()[-1])
                rv, tv = rv.reshape(3), tv.reshape(3)
                if flip:                           # pose of the Y-down frame -> pose of the marker frame
                    rv = cv2.Rodrigues(cv2.Rodrigues(rv)[0] @ _FLIP_X)[0].reshape(3)
                if np.all(np.isfinite(rv)) and np.all(np.isfinite(tv)):
                    raw.append((rv, tv))
        if not raw:
            why = "; ".join(errors) if errors else "no finite solution"
            return fail(PNP_FAILED, f"cv2.solvePnPGeneric gave no usable pose ({why})")

        candidates = []
        for rv, tv in raw:
            proj, _ = cv2.projectPoints(obj, rv, tv, K, d)
            e = np.linalg.norm(proj.reshape(4, 2) - c, axis=1)
            candidates.append((float(np.sqrt(np.mean(e ** 2))), float(e.max()), rv, tv))
        candidates.sort(key=lambda t: t[0])
        rms, emax, rv, tv = candidates[0]
        R_best = cv2.Rodrigues(rv)[0]
        ambiguity = None
        for other in candidates[1:]:               # best clearly different pose (the "flip")
            R_o = cv2.Rodrigues(other[2])[0]
            ang = np.degrees(np.arccos(np.clip((np.trace(R_best.T @ R_o) - 1) / 2, -1, 1)))
            if ang > _SAME_POSE_DEG:
                ambiguity = float("inf") if rms == 0 else other[0] / rms
                break
        R, _ = cv2.Rodrigues(rv)
        pose = dict(rvec=rv, tvec_m=tv, rotation_matrix=R, reprojection_rms_px=rms,
                    reprojection_max_px=emax, ambiguity_ratio=ambiguity)
        if tv[2] <= 0:
            return fail(BEHIND_CAMERA, "solution places the marker behind the camera", **pose)
        if rms > self.max_reprojection_error_px:
            return fail(HIGH_REPROJECTION_ERROR,
                        f"reprojection RMS {rms:.2f} px exceeds {self.max_reprojection_error_px:.2f} px",
                        **pose)
        return MarkerPose(marker_id, OK, side, c.copy(), accepted, **pose)
