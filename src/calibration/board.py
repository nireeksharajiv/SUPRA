"""
SUPRA - checkerboard geometry and corner detection.

Library code only: no command-line handling and no file writing.

Coordinate conventions (see the calibration report and docs):
  Board frame B   origin at the first inner corner OpenCV reports, X along a
                  row of inner corners, Y along a column, board on Z = 0.
                  Units: metres.
  Image           u to the right, v down, pixels; OpenCV places the centre of
                  pixel (0, 0) at (0.0, 0.0).

Corner order: row by row, cols_inner points per row, exactly as OpenCV's
findChessboardCorners returns them for pattern size (cols_inner, rows_inner).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Detection status codes (used as explicit rejection reasons).
OK = "ok"
NOT_GRAYSCALE = "invalid_image"
BOARD_NOT_FOUND = "board_not_found"
WRONG_CORNER_COUNT = "wrong_corner_count"
CORNERS_OUTSIDE_IMAGE = "corners_outside_image"
CORNERS_NOT_FINITE = "corners_not_finite"
DEGENERATE_CORNERS = "degenerate_corners"

DETECTORS = ("classic", "sb")

# Subpixel refinement window: half-size = 30 % of the smallest spacing between
# neighbouring corners, clamped to [3, 11] px, so the window never reaches the
# next corner (OpenCV requires the window to stay inside one square).
SUBPIX_FRACTION = 0.30
SUBPIX_MIN_HALF = 3
SUBPIX_MAX_HALF = 11
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)


class BoardSpecError(ValueError):
    """The board specification is missing data or inconsistent."""


@dataclass(frozen=True)
class BoardSpec:
    """Checkerboard geometry. square_size_m is the MEASURED square size."""
    cols_inner: int
    rows_inner: int
    square_size_m: float
    square_size_mm_nominal: Optional[float] = None
    source: str = ""

    @property
    def pattern_size(self) -> Tuple[int, int]:
        """(columns, rows) of inner corners, as OpenCV expects."""
        return (self.cols_inner, self.rows_inner)

    @property
    def corner_count(self) -> int:
        return self.cols_inner * self.rows_inner

    @classmethod
    def from_dict(cls, spec: dict, source: str = "") -> "BoardSpec":
        """Build from the JSON written by tools/make_checkerboard.py.

        Uses square_size_mm_measured; refuses if it was never recorded,
        because the nominal size may differ from the printed board.
        """
        if not isinstance(spec, dict):
            raise BoardSpecError("board spec must be a JSON object")
        if spec.get("type", "checkerboard") != "checkerboard":
            raise BoardSpecError(f"unsupported board type {spec.get('type')!r}")
        try:
            cols = int(spec["inner_corners_cols"])
            rows = int(spec["inner_corners_rows"])
        except (KeyError, TypeError, ValueError):
            raise BoardSpecError("board spec needs integer inner_corners_cols "
                                 "and inner_corners_rows")
        if cols < 3 or rows < 3:
            raise BoardSpecError(f"board needs at least 3 x 3 inner corners, "
                                 f"got {cols} x {rows}")
        if cols == rows:
            raise BoardSpecError("square inner-corner grids are ambiguous in "
                                 "orientation; use e.g. 9 x 6")
        measured = spec.get("square_size_mm_measured")
        if measured is None:
            raise BoardSpecError(
                "square_size_mm_measured is not recorded. Measure the printed "
                "board and record it with tools/make_checkerboard.py --record")
        try:
            measured = float(measured)
        except (TypeError, ValueError):
            raise BoardSpecError(f"square_size_mm_measured is not a number: "
                                 f"{measured!r}")
        if not np.isfinite(measured) or measured <= 0:
            raise BoardSpecError(f"square_size_mm_measured must be positive, "
                                 f"got {measured}")
        nominal = spec.get("square_size_mm_nominal")
        return cls(cols_inner=cols, rows_inner=rows,
                   square_size_m=measured / 1000.0,
                   square_size_mm_nominal=float(nominal) if nominal is not None else None,
                   source=source)

    def object_points(self) -> np.ndarray:
        """(N, 3) float32 board-frame coordinates in metres, OpenCV order."""
        grid = np.zeros((self.corner_count, 3), np.float32)
        xs, ys = np.meshgrid(np.arange(self.cols_inner), np.arange(self.rows_inner))
        grid[:, 0] = xs.ravel() * self.square_size_m
        grid[:, 1] = ys.ravel() * self.square_size_m
        return grid


@dataclass
class Detection:
    """Result of detect_corners. corners is (N, 2) float32 when ok."""
    ok: bool
    reason: str
    corners: Optional[np.ndarray] = None
    detector: str = ""
    subpix_half_window: Optional[int] = None
    min_corner_spacing_px: Optional[float] = None
    orientation_fixed: bool = False
    notes: List[str] = field(default_factory=list)


def to_gray(image: np.ndarray) -> np.ndarray:
    """BGR or grayscale uint8 image -> grayscale. Raises ValueError otherwise."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image is empty or not an array")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be 8-bit, got {image.dtype}")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    raise ValueError(f"unsupported image shape {image.shape}")


def min_neighbour_spacing(corners: np.ndarray, spec: BoardSpec) -> float:
    """Smallest distance between horizontally or vertically adjacent corners."""
    g = corners.reshape(spec.rows_inner, spec.cols_inner, 2)
    dx = np.linalg.norm(np.diff(g, axis=1), axis=2)
    dy = np.linalg.norm(np.diff(g, axis=0), axis=2)
    return float(min(dx.min(), dy.min()))


def subpix_half_window(spacing_px: float) -> int:
    half = int(spacing_px * SUBPIX_FRACTION)
    return max(SUBPIX_MIN_HALF, min(SUBPIX_MAX_HALF, half))


def normalize_orientation(corners: np.ndarray, spec: BoardSpec) -> Tuple[np.ndarray, bool]:
    """Make the corner order a proper (non-mirrored) view of the board.

    The board's X (along a row) and Y (along a column) axes, seen from the
    front, must keep the same handedness as the image axes (u right, v down).
    OpenCV may return a mirrored ordering; it is then fixed by reversing each
    row. Returns (corners, changed).
    """
    g = corners.reshape(spec.rows_inner, spec.cols_inner, 2)
    x_axis = g[:, -1].mean(axis=0) - g[:, 0].mean(axis=0)
    y_axis = g[-1].mean(axis=0) - g[0].mean(axis=0)
    cross = x_axis[0] * y_axis[1] - x_axis[1] * y_axis[0]
    if cross < 0:
        return g[:, ::-1].reshape(-1, 2).copy(), True
    return corners, False


def validate_corners(corners: np.ndarray, spec: BoardSpec,
                     image_size: Tuple[int, int]) -> Optional[str]:
    """Return a rejection reason, or None if the corners are usable."""
    if corners is None or corners.reshape(-1, 2).shape[0] != spec.corner_count:
        return WRONG_CORNER_COUNT
    c = corners.reshape(-1, 2)
    if not np.all(np.isfinite(c)):
        return CORNERS_NOT_FINITE
    w, h = image_size
    if (c[:, 0] < 0).any() or (c[:, 1] < 0).any() or \
            (c[:, 0] > w - 1).any() or (c[:, 1] > h - 1).any():
        return CORNERS_OUTSIDE_IMAGE
    if min_neighbour_spacing(c, spec) < 2.0:
        return DEGENERATE_CORNERS
    return None


def detect_corners(image: np.ndarray, spec: BoardSpec,
                   detector: str = "classic") -> Detection:
    """Find and refine the inner corners of the checkerboard.

    detector "classic": cv2.findChessboardCorners, then cv2.cornerSubPix with a
        window sized from the corner spacing (see SUBPIX_*).
    detector "sb": cv2.findChessboardCornersSB (already sub-pixel accurate);
        cornerSubPix is still applied with the same rules for consistency.
    Never raises for a normal image; problems are returned as a reason.
    """
    if detector not in DETECTORS:
        raise ValueError(f"detector must be one of {DETECTORS}")
    try:
        gray = to_gray(image)
    except ValueError as exc:
        return Detection(False, NOT_GRAYSCALE, detector=detector, notes=[str(exc)])
    h, w = gray.shape[:2]

    if detector == "classic":
        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        found, corners = cv2.findChessboardCorners(gray, spec.pattern_size, flags=flags)
    else:
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, spec.pattern_size, flags=flags)
    if not found or corners is None:
        return Detection(False, BOARD_NOT_FOUND, detector=detector)

    corners = corners.reshape(-1, 2).astype(np.float32)
    reason = validate_corners(corners, spec, (w, h))
    if reason:
        return Detection(False, reason, detector=detector)

    spacing = min_neighbour_spacing(corners, spec)
    half = subpix_half_window(spacing)
    refined = cv2.cornerSubPix(gray, corners.reshape(-1, 1, 2).copy(), (half, half),
                               (-1, -1), SUBPIX_CRITERIA).reshape(-1, 2)
    notes = []
    shift = np.linalg.norm(refined - corners, axis=1).max()
    if shift > half:
        notes.append(f"subpixel refinement moved a corner by {shift:.2f} px")
    reason = validate_corners(refined, spec, (w, h))
    if reason:
        return Detection(False, reason, detector=detector)

    refined, fixed = normalize_orientation(refined.astype(np.float32), spec)
    return Detection(True, OK, refined, detector, half, spacing, fixed, notes)
