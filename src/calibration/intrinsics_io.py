"""
SUPRA - reading and writing calibration data (JSON).

  load_board_spec(path)          board JSON from tools/make_checkerboard.py
  intrinsics_to_dict(result,...) CalibrationResult -> JSON-ready dict
  save_json(path, data)          atomic write; refuses to overwrite by default
  load_intrinsics(path)          camera_intrinsics.json -> CameraIntrinsics

camera_intrinsics.json schema ("supra.camera_intrinsics", version 1):
  image_width, image_height       pixels; the intrinsics are valid ONLY for
                                  this resolution (and the same zoom/focus)
  camera_matrix                   3 x 3, pixels: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
  dist_coeffs, dist_model         OpenCV order k1, k2, p1, p2, k3
  std_intrinsics                  1-sigma estimates from OpenCV
  rms_reprojection_error_px, views_used, ...
  metadata                        board, session, rejected images, dates, versions
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .board import BoardSpec, BoardSpecError
from .solver import DIST_NAMES, CalibrationResult

SCHEMA = "supra.camera_intrinsics"
SCHEMA_VERSION = 1


class IntrinsicsFileError(ValueError):
    """camera_intrinsics.json is missing, unreadable or inconsistent."""


@dataclass
class CameraIntrinsics:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: Tuple[int, int]
    data: Dict[str, Any]


def read_json(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read JSON {path}: {exc}") from exc


def load_board_spec(path: str) -> BoardSpec:
    """Read the board JSON and return a BoardSpec using the MEASURED size."""
    if not os.path.isfile(path):
        raise BoardSpecError(f"board spec not found: {path}")
    try:
        data = read_json(path)
    except ValueError as exc:
        raise BoardSpecError(str(exc)) from exc
    return BoardSpec.from_dict(data, source=os.path.abspath(path))


def save_json(path: str, data: Any, overwrite: bool = False) -> None:
    """Write JSON atomically (temp file + rename). Never overwrites unless asked."""
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} already exists")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def intrinsics_to_dict(result: CalibrationResult,
                       metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    K = result.camera_matrix
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "image_width": int(result.image_size[0]),
        "image_height": int(result.image_size[1]),
        "camera_model": "pinhole + OpenCV distortion",
        "camera_matrix": [[float(v) for v in row] for row in K],
        "fx": result.fx, "fy": result.fy, "cx": result.cx, "cy": result.cy,
        "dist_model": result.model,
        "dist_names": DIST_NAMES,
        "dist_coeffs": [float(v) for v in result.dist_coeffs],
        "std_intrinsics": {k: float(v) for k, v in result.std_intrinsics.items()},
        "rms_reprojection_error_px": float(result.rms_px),
        "views_used": int(result.n_views),
        "points_used": int(result.n_points),
        "calibration_flags": int(result.flags),
        "units": {"camera_matrix": "pixels", "board": "metres",
                  "pixel_convention": "OpenCV: centre of pixel (0,0) at (0,0)"},
        "metadata": metadata or {},
    }


def load_intrinsics(path: str) -> CameraIntrinsics:
    """Read and validate camera_intrinsics.json."""
    try:
        d = read_json(path)
    except FileNotFoundError:
        raise IntrinsicsFileError(f"intrinsics file not found: {path}")
    except ValueError as exc:
        raise IntrinsicsFileError(str(exc)) from exc
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise IntrinsicsFileError(f"{path} is not a {SCHEMA} file")
    if d.get("schema_version") != SCHEMA_VERSION:
        raise IntrinsicsFileError(f"unsupported schema_version {d.get('schema_version')}")
    try:
        K = np.asarray(d["camera_matrix"], np.float64)
        dist = np.asarray(d["dist_coeffs"], np.float64).ravel()
        size = (int(d["image_width"]), int(d["image_height"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise IntrinsicsFileError(f"{path}: missing or invalid field ({exc})")
    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise IntrinsicsFileError("camera_matrix must be a finite 3 x 3 matrix")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or abs(K[2, 2] - 1.0) > 1e-9 \
            or K[1, 0] != 0 or K[2, 0] != 0 or K[2, 1] != 0:
        raise IntrinsicsFileError("camera_matrix does not have the pinhole form")
    if dist.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(dist)):
        raise IntrinsicsFileError(f"dist_coeffs has invalid length {dist.size}")
    if size[0] <= 0 or size[1] <= 0:
        raise IntrinsicsFileError(f"invalid image size {size}")
    return CameraIntrinsics(K, dist, size, d)
