"""
SUPRA - camera calibration solver, reprojection errors, outlier review and
quality checks.

Library code only: no command-line handling and no file writing.

Camera model: OpenCV pinhole + Brown-Conrady distortion.
  Camera frame C: +X right, +Y down, +Z forward along the optical axis (metres).
  rvec/tvec of a view map board points into the camera frame:
      p_C = R(rvec) * p_B + tvec        (T_C_B in the project's notation)

All thresholds below are PROVISIONAL project criteria fixed before looking at
results. Passing them does not prove the calibration is accurate; held-out and
physical-distance validation are separate steps.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

# Distortion coefficient order is OpenCV's: k1, k2, p1, p2, k3.
MODELS = {
    # Default: radial k1, k2 + tangential p1, p2; k3 fixed at 0 to avoid
    # over-fitting a modest data set.
    "k1k2p1p2": cv2.CALIB_FIX_K3,
    # Adds k3. Use only if it improves held-out error, not just training RMS.
    "k1k2p1p2k3": 0,
}
DIST_NAMES = ["k1", "k2", "p1", "p2", "k3"]

MIN_VIEWS_TO_SOLVE = 10        # below this the tool refuses to calibrate at all
SOLVER_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-12)

# ---------------------------------------------------------------------------
# Provisional quality criteria
# ---------------------------------------------------------------------------

MIN_VIEWS = 25                 # accepted views used in the final solve
MAX_RMS_PX = 0.5               # overall RMS reprojection error
MAX_F_STD_FRACTION = 0.005     # sigma(fx)/fx and sigma(fy)/fy
MAX_C_STD_PX = 2.0             # sigma(cx), sigma(cy)
COVERAGE_GRID = (6, 4)         # image split into 6 x 4 cells
MIN_COVERAGE = 0.80            # fraction of cells containing corners
MAX_ASPECT_DEVIATION = 0.01    # |fx/fy - 1|            (warning only)
MAX_PP_OFFSET_FRACTION = 0.05  # principal point offset (warning only)

# Outlier review (never applied silently):
#   flagged if view RMS > max(OUTLIER_FACTOR * median view RMS, OUTLIER_FLOOR_PX)
#   flagged views may be excluded only on request, once, and only if they are
#   at most OUTLIER_MAX_FRACTION of the views.
OUTLIER_FACTOR = 2.0
OUTLIER_FLOOR_PX = 0.5
OUTLIER_MAX_FRACTION = 0.10


class CalibrationError(RuntimeError):
    """Calibration could not be performed with the given data."""


@dataclass
class CalibrationResult:
    camera_matrix: np.ndarray            # 3 x 3
    dist_coeffs: np.ndarray              # (5,) k1 k2 p1 p2 k3
    rms_px: float                        # OpenCV's overall RMS
    image_size: Tuple[int, int]          # (width, height)
    model: str
    flags: int
    rvecs: List[np.ndarray]
    tvecs: List[np.ndarray]
    per_view_rms_px: np.ndarray          # recomputed with projectPoints
    per_view_max_px: np.ndarray
    std_intrinsics: Dict[str, float]     # 1-sigma estimates from OpenCV
    n_points: int

    @property
    def n_views(self) -> int:
        return len(self.rvecs)

    @property
    def fx(self) -> float:
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.camera_matrix[1, 2])


@dataclass
class OutlierReview:
    median_rms_px: float
    threshold_px: float
    flagged: List[int]                   # indices into the views given
    too_many: bool                       # more than OUTLIER_MAX_FRACTION flagged
    rule: str = (f"flag a view if its RMS > max({OUTLIER_FACTOR} x median view "
                 f"RMS, {OUTLIER_FLOOR_PX} px); exclusion only on request, one "
                 f"round, at most {OUTLIER_MAX_FRACTION:.0%} of views")


@dataclass
class Check:
    name: str
    value: str
    target: str
    status: str            # "PASS", "FAIL", "WARN", "INFO"
    note: str = ""


@dataclass
class Coverage:
    grid: Tuple[int, int]
    counts: np.ndarray                   # rows x cols, corners per cell
    fraction: float
    corner_cells_hit: int                # of the 4 image-corner cells


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------

def _as_lists(object_points, image_points):
    if len(object_points) != len(image_points):
        raise CalibrationError("object_points and image_points have different "
                               "numbers of views")
    obj = [np.asarray(o, np.float32).reshape(-1, 1, 3) for o in object_points]
    img = [np.asarray(i, np.float32).reshape(-1, 1, 2) for i in image_points]
    for k, (o, i) in enumerate(zip(obj, img)):
        if o.shape[0] != i.shape[0] or o.shape[0] < 4:
            raise CalibrationError(f"view {k}: {o.shape[0]} object points vs "
                                   f"{i.shape[0]} image points")
        if not (np.all(np.isfinite(o)) and np.all(np.isfinite(i))):
            raise CalibrationError(f"view {k}: non-finite coordinates")
    return obj, img


def view_residuals(object_points, image_points, camera_matrix, dist_coeffs,
                   rvec, tvec) -> np.ndarray:
    """(N, 2) detected minus reprojected corner positions, pixels."""
    proj, _ = cv2.projectPoints(np.asarray(object_points, np.float32).reshape(-1, 1, 3),
                                rvec, tvec, camera_matrix, dist_coeffs)
    return (np.asarray(image_points, np.float32).reshape(-1, 2)
            - proj.reshape(-1, 2)).astype(np.float64)


def rms(residuals: np.ndarray) -> float:
    """Root mean square of the residual vector lengths."""
    r = np.asarray(residuals, np.float64).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(r * r, axis=1))))


def calibrate(object_points: Sequence[np.ndarray], image_points: Sequence[np.ndarray],
              image_size: Tuple[int, int], model: str = "k1k2p1p2") -> CalibrationResult:
    """Estimate intrinsics and distortion with cv2.calibrateCameraExtended."""
    if model not in MODELS:
        raise CalibrationError(f"unknown model {model!r}; choose from {list(MODELS)}")
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise CalibrationError(f"invalid image size {image_size}")
    obj, img = _as_lists(object_points, image_points)
    if len(obj) < MIN_VIEWS_TO_SOLVE:
        raise CalibrationError(f"{len(obj)} usable views; at least "
                               f"{MIN_VIEWS_TO_SOLVE} are needed to solve")
    flags = MODELS[model]
    try:
        out = cv2.calibrateCameraExtended(obj, img, (w, h), None, None,
                                          flags=flags, criteria=SOLVER_CRITERIA)
    except cv2.error as exc:
        raise CalibrationError(f"OpenCV calibration failed: {exc}") from exc
    rms_px, K, dist, rvecs, tvecs, std_intr = out[0], out[1], out[2], out[3], out[4], out[5]
    dist = np.asarray(dist, np.float64).ravel()
    dist = np.pad(dist, (0, max(0, 5 - dist.size)))[:5]
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(dist))):
        raise CalibrationError("calibration produced non-finite parameters")

    per_rms, per_max = [], []
    for o, i, rv, tv in zip(obj, img, rvecs, tvecs):
        r = view_residuals(o, i, K, dist, rv, tv)
        per_rms.append(rms(r))
        per_max.append(float(np.linalg.norm(r, axis=1).max()))

    s = np.asarray(std_intr, np.float64).ravel()
    names = ["fx", "fy", "cx", "cy"] + DIST_NAMES
    std = {n: float(s[k]) for k, n in enumerate(names) if k < s.size}

    return CalibrationResult(
        camera_matrix=np.asarray(K, np.float64), dist_coeffs=dist,
        rms_px=float(rms_px), image_size=(w, h), model=model, flags=int(flags),
        rvecs=[np.asarray(r, np.float64).reshape(3) for r in rvecs],
        tvecs=[np.asarray(t, np.float64).reshape(3) for t in tvecs],
        per_view_rms_px=np.asarray(per_rms), per_view_max_px=np.asarray(per_max),
        std_intrinsics=std, n_points=int(sum(o.shape[0] for o in obj)))


def solve_view(object_points, image_points, camera_matrix, dist_coeffs):
    """Pose of one view with fixed intrinsics (for views left out of the solve).
    Returns (rvec, tvec, residuals) or None."""
    ok, rvec, tvec = cv2.solvePnP(np.asarray(object_points, np.float32),
                                  np.asarray(image_points, np.float32),
                                  camera_matrix, dist_coeffs,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    return rvec.reshape(3), tvec.reshape(3), view_residuals(
        object_points, image_points, camera_matrix, dist_coeffs, rvec, tvec)


def view_geometry(rvec, tvec) -> Tuple[float, float]:
    """(distance to the board origin in metres, tilt in degrees).

    Tilt is the angle between the board normal and the optical axis:
    0 = board faces the camera squarely.
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    normal = R[:, 2]
    tilt = float(np.degrees(np.arccos(min(1.0, abs(normal[2])))))
    return float(np.linalg.norm(tvec)), tilt


# ---------------------------------------------------------------------------
# Review and checks
# ---------------------------------------------------------------------------

def review_outliers(per_view_rms_px: Sequence[float]) -> OutlierReview:
    e = np.asarray(per_view_rms_px, np.float64)
    if e.size == 0:
        return OutlierReview(float("nan"), float("nan"), [], False)
    med = float(np.median(e))
    thr = max(OUTLIER_FACTOR * med, OUTLIER_FLOOR_PX)
    flagged = [int(k) for k in np.nonzero(e > thr)[0]]
    too_many = len(flagged) > OUTLIER_MAX_FRACTION * e.size
    return OutlierReview(med, thr, flagged, too_many)


def coverage(image_points: Sequence[np.ndarray], image_size: Tuple[int, int],
             grid: Tuple[int, int] = COVERAGE_GRID) -> Coverage:
    """Which cells of a cols x rows grid over the image contain corners."""
    w, h = image_size
    gc, gr = grid
    counts = np.zeros((gr, gc), np.int64)
    for pts in image_points:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        cx = np.clip((p[:, 0] / w * gc).astype(int), 0, gc - 1)
        cy = np.clip((p[:, 1] / h * gr).astype(int), 0, gr - 1)
        np.add.at(counts, (cy, cx), 1)
    hit = counts > 0
    corners = int(hit[0, 0]) + int(hit[0, -1]) + int(hit[-1, 0]) + int(hit[-1, -1])
    return Coverage(grid, counts, float(hit.mean()), corners)


def quality_checks(result: CalibrationResult, image_points: Sequence[np.ndarray]) -> List[Check]:
    """Compare a result against the provisional criteria."""
    checks = []
    w, h = result.image_size

    def pf(ok):
        return "PASS" if ok else "FAIL"

    checks.append(Check("views used", str(result.n_views), f">= {MIN_VIEWS}",
                        pf(result.n_views >= MIN_VIEWS)))
    checks.append(Check("overall RMS reprojection error", f"{result.rms_px:.3f} px",
                        f"<= {MAX_RMS_PX} px", pf(result.rms_px <= MAX_RMS_PX)))
    for name, val in (("fx", result.fx), ("fy", result.fy)):
        sd = result.std_intrinsics.get(name, float("nan"))
        frac = sd / val if val else float("nan")
        checks.append(Check(f"sigma({name}) / {name}", f"{frac * 100:.3f} %",
                            f"<= {MAX_F_STD_FRACTION * 100:.1f} %",
                            pf(np.isfinite(frac) and frac <= MAX_F_STD_FRACTION)))
    for name in ("cx", "cy"):
        sd = result.std_intrinsics.get(name, float("nan"))
        checks.append(Check(f"sigma({name})", f"{sd:.2f} px", f"<= {MAX_C_STD_PX} px",
                            pf(np.isfinite(sd) and sd <= MAX_C_STD_PX)))
    cov = coverage(image_points, result.image_size)
    checks.append(Check(f"image coverage ({cov.grid[0]} x {cov.grid[1]} cells)",
                        f"{cov.fraction * 100:.0f} % of cells, {cov.corner_cells_hit}/4 corner cells",
                        f">= {MIN_COVERAGE * 100:.0f} % and 4/4 corner cells",
                        pf(cov.fraction >= MIN_COVERAGE and cov.corner_cells_hit == 4),
                        "distortion is weakly constrained where no corners were observed"))
    aspect = result.fx / result.fy if result.fy else float("nan")
    checks.append(Check("fx / fy", f"{aspect:.4f}",
                        f"within {MAX_ASPECT_DEVIATION * 100:.0f} % of 1",
                        "PASS" if abs(aspect - 1) <= MAX_ASPECT_DEVIATION else "WARN",
                        "phone sensors have square pixels; a large deviation suggests a problem"))
    off = max(abs(result.cx - (w - 1) / 2) / w, abs(result.cy - (h - 1) / 2) / h)
    checks.append(Check("principal point offset from image centre",
                        f"{off * 100:.1f} % of image size",
                        f"<= {MAX_PP_OFFSET_FRACTION * 100:.0f} %",
                        "PASS" if off <= MAX_PP_OFFSET_FRACTION else "WARN"))
    return checks


def overall_status(checks: Sequence[Check]) -> str:
    if any(c.status == "FAIL" for c in checks):
        return "FAIL"
    if any(c.status == "WARN" for c in checks):
        return "PASS WITH WARNINGS"
    return "PASS"
