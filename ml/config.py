"""Centralized dataset and model path configuration for SUPRA ML."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional


DEFAULT_DATA_ROOT = Path(r"C:\SUPRA_DATASET")
DEFAULT_MODEL_FILENAME = "supra_mobilenetv3_best.pth"
DEFAULT_MODEL_INFO_FILENAME = "model_info.json"

ENV_DATA_ROOT = "SUPRA_DATA_ROOT"
ENV_MODEL_PATH = "SUPRA_MODEL_PATH"


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved dataset, inspection, evaluation, and model paths."""

    data_root: Path
    raw_root: Path
    raw_camera_dir: Path
    raw_videos_dir: Path
    public_root: Path
    solnet_root: Path
    solarfcd_root: Path
    processed_dir: Path
    train_dir: Path
    validation_dir: Path
    test_dir: Path
    models_dir: Path
    model_path: Path
    model_info_path: Path
    demo_samples_dir: Path
    inspection_dir: Path
    solnet_inspection_dir: Path
    solarfcd_inspection_dir: Path
    evaluation_dir: Path
    audit_reports_dir: Path


def get_data_root() -> Path:
    """Return the configured dataset root, honoring SUPRA_DATA_ROOT."""

    override = os.environ.get(ENV_DATA_ROOT, "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_DATA_ROOT


def get_model_path(data_root: Optional[Path] = None) -> Path:
    """Return the model checkpoint path, honoring SUPRA_MODEL_PATH."""

    override = os.environ.get(ENV_MODEL_PATH, "").strip()
    if override:
        return Path(override).expanduser()
    root = Path(data_root) if data_root is not None else get_data_root()
    return root / "models" / DEFAULT_MODEL_FILENAME


def get_paths(
    data_root: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> DatasetPaths:
    """Resolve all SUPRA ML paths from data_root and environment overrides."""

    root = Path(data_root).expanduser() if data_root is not None else get_data_root()
    raw_root = root / "raw"
    public_root = raw_root / "public"
    processed_dir = root / "processed"
    models_dir = root / "models"
    resolved_model_path = (
        Path(model_path).expanduser()
        if model_path is not None
        else get_model_path(root)
    )
    inspection_dir = root / "inspection"
    evaluation_dir = root / "evaluation"

    return DatasetPaths(
        data_root=root,
        raw_root=raw_root,
        raw_camera_dir=raw_root / "supra_camera",
        raw_videos_dir=raw_root / "videos",
        public_root=public_root,
        solnet_root=public_root / "solnet" / "extracted",
        solarfcd_root=public_root / "solarfcd" / "extracted" / "SolarFCD-Final",
        processed_dir=processed_dir,
        train_dir=processed_dir / "train",
        validation_dir=processed_dir / "validation",
        test_dir=processed_dir / "test",
        models_dir=models_dir,
        model_path=resolved_model_path,
        model_info_path=resolved_model_path.parent / DEFAULT_MODEL_INFO_FILENAME,
        demo_samples_dir=root / "demo_samples",
        inspection_dir=inspection_dir,
        solnet_inspection_dir=inspection_dir / "solnet",
        solarfcd_inspection_dir=inspection_dir / "solarfcd",
        evaluation_dir=evaluation_dir,
        audit_reports_dir=evaluation_dir / "audit_reports",
    )


_DEFAULT_PATHS = get_paths()

DATA_ROOT = _DEFAULT_PATHS.data_root
RAW_ROOT = _DEFAULT_PATHS.raw_root
RAW_CAMERA_DIR = _DEFAULT_PATHS.raw_camera_dir
RAW_VIDEOS_DIR = _DEFAULT_PATHS.raw_videos_dir
PUBLIC_ROOT = _DEFAULT_PATHS.public_root
SOLNET_ROOT = _DEFAULT_PATHS.solnet_root
SOLARFCD_ROOT = _DEFAULT_PATHS.solarfcd_root
PROCESSED_DIR = _DEFAULT_PATHS.processed_dir
TRAIN_DIR = _DEFAULT_PATHS.train_dir
VALIDATION_DIR = _DEFAULT_PATHS.validation_dir
TEST_DIR = _DEFAULT_PATHS.test_dir
MODELS_DIR = _DEFAULT_PATHS.models_dir
MODEL_PATH = _DEFAULT_PATHS.model_path
MODEL_INFO_PATH = _DEFAULT_PATHS.model_info_path
DEMO_SAMPLES_DIR = _DEFAULT_PATHS.demo_samples_dir
INSPECTION_DIR = _DEFAULT_PATHS.inspection_dir
SOLNET_INSPECTION_DIR = _DEFAULT_PATHS.solnet_inspection_dir
SOLARFCD_INSPECTION_DIR = _DEFAULT_PATHS.solarfcd_inspection_dir
EVALUATION_DIR = _DEFAULT_PATHS.evaluation_dir
AUDIT_REPORTS_DIR = _DEFAULT_PATHS.audit_reports_dir
