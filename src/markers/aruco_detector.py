"""
SUPRA - ArUco marker DETECTION (no pose estimation).

Library code only: no command-line handling, no file writing, no camera
stream, no camera intrinsics. Detection works on raw (distorted) images and
does not need calibration. Pose estimation will be a separate module that
takes these detections plus validated intrinsics and a measured marker size.

Conventions
  Image       u to the right, v down, pixels; OpenCV places the centre of
              pixel (0, 0) at (0.0, 0.0).
  Corners     (4, 2) float32 in the MARKER'S OWN order, as OpenCV returns it:
              0 = marker top-left, 1 = top-right, 2 = bottom-right,
              3 = bottom-left, where "top-left" is the corner that is
              top-left in the printed marker image. When the marker is
              rotated in the image, corner 0 rotates with it.

Default dictionary DICT_4X4_50 matches tools/generate_aruco.py (IDs 0-4).
A printed marker needs a white margin around its black border; without it
the marker is not found (see tests).

OpenCV API (4.7 and later, including 5.x):
  cv2.aruco.getPredefinedDictionary, cv2.aruco.DetectorParameters,
  cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
"""

import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_DICTIONARY = "DICT_4X4_50"

# Corner refinement choices -> OpenCV constant name
CORNER_REFINEMENT = {
    "none": "CORNER_REFINE_NONE",
    "subpix": "CORNER_REFINE_SUBPIX",
    "contour": "CORNER_REFINE_CONTOUR",
}
# Default: sub-pixel refinement. OpenCV's own default is "none"; sub-pixel
# corners cost little and are what pose estimation will need later.
DEFAULT_CORNER_REFINEMENT = "subpix"

_REQUIRED_API = ("getPredefinedDictionary", "DetectorParameters", "ArucoDetector")


def check_opencv_aruco() -> None:
    """Raise RuntimeError with a clear message if the ArUco API is missing."""
    aruco = getattr(cv2, "aruco", None)
    missing = [n for n in _REQUIRED_API if aruco is None or not hasattr(aruco, n)]
    if missing:
        raise RuntimeError(
            f"OpenCV {cv2.__version__} lacks cv2.aruco."
            f"{', cv2.aruco.'.join(missing)}. Install opencv-contrib-python "
            f">= 4.7 (the project uses 5.1.0).")


def dictionary_from_name(name: str):
    """'DICT_4X4_50' -> cv2.aruco dictionary. ValueError for unknown names."""
    check_opencv_aruco()
    if not isinstance(name, str) or not name.startswith("DICT_") \
            or not hasattr(cv2.aruco, name):
        raise ValueError(f"unknown ArUco dictionary {name!r} "
                         f"(expected e.g. {DEFAULT_DICTIONARY!r})")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def to_gray(image: np.ndarray) -> np.ndarray:
    """BGR / BGRA / grayscale uint8 -> grayscale. ValueError otherwise."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image is empty or not a numpy array")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be 8-bit, got {image.dtype}")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    raise ValueError(f"unsupported image shape {image.shape}")


@dataclass(frozen=True)
class MarkerDetection:
    """One decoded marker. corners: (4, 2) float32, marker's own order."""
    marker_id: int
    corners: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    @property
    def side_lengths_px(self) -> np.ndarray:
        """Lengths of sides 0-1, 1-2, 2-3, 3-0 in pixels."""
        return np.linalg.norm(self.corners - np.roll(self.corners, -1, axis=0), axis=1)

    @property
    def mean_side_px(self) -> float:
        return float(self.side_lengths_px.mean())

    @property
    def area_px(self) -> float:
        """Polygon area in square pixels (shoelace formula)."""
        x, y = self.corners[:, 0].astype(np.float64), self.corners[:, 1].astype(np.float64)
        return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


@dataclass
class DetectionResult:
    """Everything one detect() call found in one image."""
    markers: List[MarkerDetection]
    rejected: List[np.ndarray]                 # (4, 2) candidates that did not decode
    image_size: Tuple[int, int]                # (width, height)
    elapsed_ms: float
    ignored: List[MarkerDetection] = field(default_factory=list)  # outside allowed_ids

    @property
    def ids(self) -> List[int]:
        return [m.marker_id for m in self.markers]

    @property
    def duplicate_ids(self) -> List[int]:
        """IDs seen more than once (e.g. two printed copies of one marker)."""
        ids = self.ids
        return sorted({i for i in ids if ids.count(i) > 1})

    def by_id(self, marker_id: int) -> List[MarkerDetection]:
        return [m for m in self.markers if m.marker_id == marker_id]


class ArucoMarkerDetector:
    """Reusable detector: build once, call detect() on every frame."""

    def __init__(self, dictionary: str = DEFAULT_DICTIONARY,
                 corner_refinement: str = DEFAULT_CORNER_REFINEMENT,
                 allowed_ids: Optional[Iterable[int]] = None,
                 parameters=None):
        check_opencv_aruco()
        if corner_refinement not in CORNER_REFINEMENT:
            raise ValueError(f"corner_refinement must be one of {list(CORNER_REFINEMENT)}")
        self.dictionary_name = dictionary
        self.corner_refinement = corner_refinement
        self.allowed_ids = None if allowed_ids is None else frozenset(int(i) for i in allowed_ids)
        self._dictionary = dictionary_from_name(dictionary)
        params = parameters if parameters is not None else cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = getattr(cv2.aruco, CORNER_REFINEMENT[corner_refinement])
        self.parameters = params
        self._detector = cv2.aruco.ArucoDetector(self._dictionary, params)

    def detect(self, image: np.ndarray) -> DetectionResult:
        """Detect markers. Never raises for an image without markers."""
        gray = to_gray(image)
        t0 = time.perf_counter()
        corners, ids, rejected = self._detector.detectMarkers(gray)
        elapsed = (time.perf_counter() - t0) * 1000.0

        markers, ignored = [], []
        if ids is not None and len(ids):
            for c, i in zip(corners, np.asarray(ids).ravel()):
                det = MarkerDetection(int(i), np.asarray(c, np.float32).reshape(4, 2).copy())
                if self.allowed_ids is not None and det.marker_id not in self.allowed_ids:
                    ignored.append(det)
                else:
                    markers.append(det)
        # Stable order: by id, then left to right
        markers.sort(key=lambda m: (m.marker_id, float(m.center[0]), float(m.center[1])))
        rej = [np.asarray(r, np.float32).reshape(4, 2).copy() for r in (rejected or [])]
        h, w = gray.shape[:2]
        return DetectionResult(markers, rej, (w, h), elapsed, ignored)


def detect_markers(image: np.ndarray, dictionary: str = DEFAULT_DICTIONARY,
                   **kwargs) -> List[MarkerDetection]:
    """One-off convenience call. Returns [] when no markers are found.
    For video, build one ArucoMarkerDetector and reuse it."""
    return ArucoMarkerDetector(dictionary, **kwargs).detect(image).markers


# ---------------------------------------------------------------------------
# Drawing (preview only; never used for measurements)
# ---------------------------------------------------------------------------

_CORNER_COLOURS = ((0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255))  # BGR: 0 red, 1 green, 2 blue, 3 yellow


def draw_detections(image: np.ndarray, result, draw_rejected: bool = False,
                    copy: bool = True) -> np.ndarray:
    """Draw marker outlines, IDs and the four corners (0 red, 1 green,
    2 blue, 3 yellow). `result` is a DetectionResult or a list of
    MarkerDetection. Returns a BGR image; the input is untouched if copy=True.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image is empty or not a numpy array")
    if image.ndim == 2:
        out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        out = image.copy() if copy else image
    if isinstance(result, DetectionResult):
        markers: Sequence[MarkerDetection] = result.markers
        rejected = result.rejected
    else:
        markers, rejected = list(result or []), []

    if draw_rejected:
        for r in rejected:
            cv2.polylines(out, [np.round(r).astype(np.int32)], True, (128, 128, 128), 1, cv2.LINE_AA)
    for m in markers:
        pts = np.round(m.corners).astype(np.int32)
        cv2.polylines(out, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
        for k, p in enumerate(pts):
            cv2.circle(out, (int(p[0]), int(p[1])), 4, _CORNER_COLOURS[k], -1, cv2.LINE_AA)
        c = np.round(m.center).astype(int)
        label = f"id {m.marker_id}"
        cv2.putText(out, label, (int(c[0]) - 20, int(c[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, label, (int(c[0]) - 20, int(c[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return out
