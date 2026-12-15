"""Centralized dataset and model path configuration for SUPRA ML."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional


DEFAULT_DATA_ROOT = Path(r"C:\SUPRA_DATASET")
DEFAULT_MODEL_FILENAME = "supra_mobilenetv3_best.pth"
DEFAULT_SOLNET_BINARY_MODEL_FILENAME = "solnet_binary_mobilenetv3_best.pth"
DEFAULT_MODEL_INFO_FILENAME = "model_info.json"
SOLNET_BINARY_LIVE_FOLD = 5

ENV_DATA_ROOT = "SUPRA_DATA_ROOT"
ENV_MODEL_PATH = "SUPRA_MODEL_PATH"
ENV_SOLNET_BINARY_MODEL_PATH = "SUPRA_SOLNET_BINARY_MODEL_PATH"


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
    downloads_dir: Path
    solnet_downloads_dir: Path
    reports_dir: Path
    solnet_phash_pairs_path: Path
    solnet_duplicate_clusters_path: Path
    solnet_duplicate_exclusions_path: Path
    solnet_duplicate_audit_summary_path: Path
    solnet_processed_dir: Path
    solnet_train_dir: Path
    solnet_validation_dir: Path
    solnet_test_dir: Path
    solnet_processed_manifest_path: Path
    solnet_split_distribution_path: Path
    solnet_split_quality_report_path: Path
    solnet_preparation_summary_path: Path
    solnet_macro_processed_dir: Path
    solnet_macro_train_dir: Path
    solnet_macro_validation_dir: Path
    solnet_macro_test_dir: Path
    solnet_macro_manifest_path: Path
    solnet_macro_sessions_path: Path
    solnet_macro_explicit_exclusions_path: Path
    solnet_macro_split_distribution_path: Path
    solnet_macro_split_quality_report_path: Path
    solnet_macro_groupkfold_plan_path: Path
    solnet_macro_summary_path: Path
    processed_dir: Path
    train_dir: Path
    validation_dir: Path
    test_dir: Path
    models_dir: Path
    model_path: Path
    model_info_path: Path
    solnet_binary_models_dir: Path
    solnet_binary_model_path: Path
    solnet_binary_model_info_path: Path
    solnet_binary_history_path: Path
    solnet_binary_groupkfold_models_dir: Path
    solnet_binary_e1_groupkfold_models_dir: Path
    solnet_binary_e2a_groupkfold_models_dir: Path
    demo_samples_dir: Path
    inspection_dir: Path
    solnet_inspection_dir: Path
    solarfcd_inspection_dir: Path
    evaluation_dir: Path
    audit_reports_dir: Path
    solnet_binary_evaluation_dir: Path
    solnet_binary_holdout_eval_dir: Path
    solnet_binary_groupkfold_eval_dir: Path
    solnet_binary_e1_groupkfold_eval_dir: Path
    solnet_binary_e2a_groupkfold_eval_dir: Path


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


def get_solnet_binary_model_path(data_root: Optional[Path] = None) -> Path:
    """Return the binary SolNet checkpoint path, honoring SUPRA_SOLNET_BINARY_MODEL_PATH."""

    override = os.environ.get(ENV_SOLNET_BINARY_MODEL_PATH, "").strip()
    if override:
        return Path(override).expanduser()
    root = Path(data_root) if data_root is not None else get_data_root()
    return root / "models" / "solnet_binary" / DEFAULT_SOLNET_BINARY_MODEL_FILENAME


def get_solnet_binary_live_model_path() -> Path:
    """Resolve the experimental live E2A fold checkpoint without ML imports."""
    override = os.environ.get(ENV_SOLNET_BINARY_MODEL_PATH, "").strip()
    if override:
        return Path(override).expanduser()
    paths = get_paths()
    fold = SOLNET_BINARY_LIVE_FOLD
    return (
        paths.solnet_binary_e2a_groupkfold_models_dir
        / f"fold_{fold:02d}"
        / f"solnet_binary_fold_{fold:02d}_best.pth"
    )


def get_paths(
    data_root: Optional[Path] = None,
    model_path: Optional[Path] = None,
    solnet_binary_model_path: Optional[Path] = None,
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
    resolved_solnet_binary_model_path = (
        Path(solnet_binary_model_path).expanduser()
        if solnet_binary_model_path is not None
        else get_solnet_binary_model_path(root)
    )
    solnet_binary_models_dir = models_dir / "solnet_binary"
    inspection_dir = root / "inspection"
    evaluation_dir = root / "evaluation"
    solnet_binary_evaluation_dir = evaluation_dir / "solnet_binary"
    downloads_dir = root / "downloads"
    reports_dir = root / "reports"
    solnet_processed_dir = root / "processed_solnet"
    solnet_macro_processed_dir = root / "processed_solnet_macro"

    return DatasetPaths(
        data_root=root,
        raw_root=raw_root,
        raw_camera_dir=raw_root / "supra_camera",
        raw_videos_dir=raw_root / "videos",
        public_root=public_root,
        solnet_root=public_root / "solnet" / "extracted",
        solarfcd_root=public_root / "solarfcd" / "extracted" / "SolarFCD-Final",
        downloads_dir=downloads_dir,
        solnet_downloads_dir=downloads_dir / "solnet" / "extracted",
        reports_dir=reports_dir,
        solnet_phash_pairs_path=reports_dir / "solnet_phash_pairs.csv",
        solnet_duplicate_clusters_path=reports_dir / "duplicate_clusters.csv",
        solnet_duplicate_exclusions_path=reports_dir / "duplicate_exclusions.csv",
        solnet_duplicate_audit_summary_path=reports_dir / "duplicate_audit_summary.txt",
        solnet_processed_dir=solnet_processed_dir,
        solnet_train_dir=solnet_processed_dir / "train",
        solnet_validation_dir=solnet_processed_dir / "validation",
        solnet_test_dir=solnet_processed_dir / "test",
        solnet_processed_manifest_path=solnet_processed_dir / "solnet_manifest.csv",
        solnet_split_distribution_path=solnet_processed_dir / "split_class_distribution.csv",
        solnet_split_quality_report_path=solnet_processed_dir / "split_quality_report.csv",
        solnet_preparation_summary_path=solnet_processed_dir / "preparation_summary.txt",
        solnet_macro_processed_dir=solnet_macro_processed_dir,
        solnet_macro_train_dir=solnet_macro_processed_dir / "train",
        solnet_macro_validation_dir=solnet_macro_processed_dir / "validation",
        solnet_macro_test_dir=solnet_macro_processed_dir / "test",
        solnet_macro_manifest_path=solnet_macro_processed_dir / "solnet_macro_manifest.csv",
        solnet_macro_sessions_path=solnet_macro_processed_dir / "macro_sessions.csv",
        solnet_macro_explicit_exclusions_path=(
            solnet_macro_processed_dir / "explicit_duplicate_exclusions.csv"
        ),
        solnet_macro_split_distribution_path=(
            solnet_macro_processed_dir / "split_class_distribution.csv"
        ),
        solnet_macro_split_quality_report_path=(
            solnet_macro_processed_dir / "split_quality_report.csv"
        ),
        solnet_macro_groupkfold_plan_path=(
            solnet_macro_processed_dir / "macro_session_groupkfold_plan.csv"
        ),
        solnet_macro_summary_path=solnet_macro_processed_dir / "preparation_summary.txt",
        processed_dir=processed_dir,
        train_dir=processed_dir / "train",
        validation_dir=processed_dir / "validation",
        test_dir=processed_dir / "test",
        models_dir=models_dir,
        model_path=resolved_model_path,
        model_info_path=resolved_model_path.parent / DEFAULT_MODEL_INFO_FILENAME,
        solnet_binary_models_dir=solnet_binary_models_dir,
        solnet_binary_model_path=resolved_solnet_binary_model_path,
        solnet_binary_model_info_path=(
            resolved_solnet_binary_model_path.parent / DEFAULT_MODEL_INFO_FILENAME
        ),
        solnet_binary_history_path=(
            resolved_solnet_binary_model_path.parent / "training_history.csv"
        ),
        solnet_binary_groupkfold_models_dir=solnet_binary_models_dir / "groupkfold",
        solnet_binary_e1_groupkfold_models_dir=solnet_binary_models_dir / "e1_orientation_groupkfold",
        solnet_binary_e2a_groupkfold_models_dir=(
            solnet_binary_models_dir / "e2a_lighting_colour_groupkfold"
        ),
        demo_samples_dir=root / "demo_samples",
        inspection_dir=inspection_dir,
        solnet_inspection_dir=inspection_dir / "solnet",
        solarfcd_inspection_dir=inspection_dir / "solarfcd",
        evaluation_dir=evaluation_dir,
        audit_reports_dir=evaluation_dir / "audit_reports",
        solnet_binary_evaluation_dir=solnet_binary_evaluation_dir,
        solnet_binary_holdout_eval_dir=solnet_binary_evaluation_dir / "holdout",
        solnet_binary_groupkfold_eval_dir=solnet_binary_evaluation_dir / "groupkfold",
        solnet_binary_e1_groupkfold_eval_dir=solnet_binary_evaluation_dir / "e1_orientation_groupkfold",
        solnet_binary_e2a_groupkfold_eval_dir=(
            solnet_binary_evaluation_dir / "e2a_lighting_colour_groupkfold"
        ),
    )


_DEFAULT_PATHS = get_paths()

DATA_ROOT = _DEFAULT_PATHS.data_root
RAW_ROOT = _DEFAULT_PATHS.raw_root
RAW_CAMERA_DIR = _DEFAULT_PATHS.raw_camera_dir
RAW_VIDEOS_DIR = _DEFAULT_PATHS.raw_videos_dir
PUBLIC_ROOT = _DEFAULT_PATHS.public_root
SOLNET_ROOT = _DEFAULT_PATHS.solnet_root
SOLARFCD_ROOT = _DEFAULT_PATHS.solarfcd_root
DOWNLOADS_DIR = _DEFAULT_PATHS.downloads_dir
SOLNET_DOWNLOADS_DIR = _DEFAULT_PATHS.solnet_downloads_dir
REPORTS_DIR = _DEFAULT_PATHS.reports_dir
SOLNET_PHASH_PAIRS_PATH = _DEFAULT_PATHS.solnet_phash_pairs_path
SOLNET_DUPLICATE_CLUSTERS_PATH = _DEFAULT_PATHS.solnet_duplicate_clusters_path
SOLNET_DUPLICATE_EXCLUSIONS_PATH = _DEFAULT_PATHS.solnet_duplicate_exclusions_path
SOLNET_DUPLICATE_AUDIT_SUMMARY_PATH = _DEFAULT_PATHS.solnet_duplicate_audit_summary_path
SOLNET_PROCESSED_DIR = _DEFAULT_PATHS.solnet_processed_dir
SOLNET_TRAIN_DIR = _DEFAULT_PATHS.solnet_train_dir
SOLNET_VALIDATION_DIR = _DEFAULT_PATHS.solnet_validation_dir
SOLNET_TEST_DIR = _DEFAULT_PATHS.solnet_test_dir
SOLNET_PROCESSED_MANIFEST_PATH = _DEFAULT_PATHS.solnet_processed_manifest_path
SOLNET_SPLIT_DISTRIBUTION_PATH = _DEFAULT_PATHS.solnet_split_distribution_path
SOLNET_SPLIT_QUALITY_REPORT_PATH = _DEFAULT_PATHS.solnet_split_quality_report_path
SOLNET_PREPARATION_SUMMARY_PATH = _DEFAULT_PATHS.solnet_preparation_summary_path
SOLNET_MACRO_PROCESSED_DIR = _DEFAULT_PATHS.solnet_macro_processed_dir
SOLNET_MACRO_TRAIN_DIR = _DEFAULT_PATHS.solnet_macro_train_dir
SOLNET_MACRO_VALIDATION_DIR = _DEFAULT_PATHS.solnet_macro_validation_dir
SOLNET_MACRO_TEST_DIR = _DEFAULT_PATHS.solnet_macro_test_dir
SOLNET_MACRO_MANIFEST_PATH = _DEFAULT_PATHS.solnet_macro_manifest_path
SOLNET_MACRO_SESSIONS_PATH = _DEFAULT_PATHS.solnet_macro_sessions_path
SOLNET_MACRO_EXPLICIT_EXCLUSIONS_PATH = _DEFAULT_PATHS.solnet_macro_explicit_exclusions_path
SOLNET_MACRO_SPLIT_DISTRIBUTION_PATH = _DEFAULT_PATHS.solnet_macro_split_distribution_path
SOLNET_MACRO_SPLIT_QUALITY_REPORT_PATH = _DEFAULT_PATHS.solnet_macro_split_quality_report_path
SOLNET_MACRO_GROUPKFOLD_PLAN_PATH = _DEFAULT_PATHS.solnet_macro_groupkfold_plan_path
SOLNET_MACRO_SUMMARY_PATH = _DEFAULT_PATHS.solnet_macro_summary_path
PROCESSED_DIR = _DEFAULT_PATHS.processed_dir
TRAIN_DIR = _DEFAULT_PATHS.train_dir
VALIDATION_DIR = _DEFAULT_PATHS.validation_dir
TEST_DIR = _DEFAULT_PATHS.test_dir
MODELS_DIR = _DEFAULT_PATHS.models_dir
MODEL_PATH = _DEFAULT_PATHS.model_path
MODEL_INFO_PATH = _DEFAULT_PATHS.model_info_path
SOLNET_BINARY_MODELS_DIR = _DEFAULT_PATHS.solnet_binary_models_dir
SOLNET_BINARY_MODEL_PATH = _DEFAULT_PATHS.solnet_binary_model_path
SOLNET_BINARY_MODEL_INFO_PATH = _DEFAULT_PATHS.solnet_binary_model_info_path
SOLNET_BINARY_HISTORY_PATH = _DEFAULT_PATHS.solnet_binary_history_path
SOLNET_BINARY_GROUPKFOLD_MODELS_DIR = _DEFAULT_PATHS.solnet_binary_groupkfold_models_dir
SOLNET_BINARY_E1_GROUPKFOLD_MODELS_DIR = _DEFAULT_PATHS.solnet_binary_e1_groupkfold_models_dir
SOLNET_BINARY_E2A_GROUPKFOLD_MODELS_DIR = _DEFAULT_PATHS.solnet_binary_e2a_groupkfold_models_dir
DEMO_SAMPLES_DIR = _DEFAULT_PATHS.demo_samples_dir
INSPECTION_DIR = _DEFAULT_PATHS.inspection_dir
SOLNET_INSPECTION_DIR = _DEFAULT_PATHS.solnet_inspection_dir
SOLARFCD_INSPECTION_DIR = _DEFAULT_PATHS.solarfcd_inspection_dir
EVALUATION_DIR = _DEFAULT_PATHS.evaluation_dir
AUDIT_REPORTS_DIR = _DEFAULT_PATHS.audit_reports_dir
SOLNET_BINARY_EVALUATION_DIR = _DEFAULT_PATHS.solnet_binary_evaluation_dir
SOLNET_BINARY_HOLDOUT_EVAL_DIR = _DEFAULT_PATHS.solnet_binary_holdout_eval_dir
SOLNET_BINARY_GROUPKFOLD_EVAL_DIR = _DEFAULT_PATHS.solnet_binary_groupkfold_eval_dir
SOLNET_BINARY_E1_GROUPKFOLD_EVAL_DIR = _DEFAULT_PATHS.solnet_binary_e1_groupkfold_eval_dir
SOLNET_BINARY_E2A_GROUPKFOLD_EVAL_DIR = _DEFAULT_PATHS.solnet_binary_e2a_groupkfold_eval_dir
