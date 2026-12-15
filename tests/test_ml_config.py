"""Tests for centralized ML dataset and model path configuration (ml/config.py)."""

import importlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml import config as ml_config

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import PIL  # noqa: F401
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _clean_env(**updates):
    env = dict(os.environ)
    env.pop("SUPRA_DATA_ROOT", None)
    env.pop("SUPRA_MODEL_PATH", None)
    env.pop("SUPRA_SOLNET_BINARY_MODEL_PATH", None)
    for k, v in updates.items():
        if v is not None:
            env[k] = v
    return mock.patch.dict(os.environ, env, clear=True)


class DatasetConfigTests(unittest.TestCase):

    def test_solnet_live_model_path_defaults_to_e2a_fold_five(self):
        with _clean_env():
            path = ml_config.get_solnet_binary_live_model_path()
            self.assertEqual(
                path,
                Path(r"C:\SUPRA_DATASET\models\solnet_binary\e2a_lighting_colour_groupkfold\fold_05\solnet_binary_fold_05_best.pth"),
            )

    def test_solnet_live_model_path_honors_override(self):
        override = Path("C:/custom/checkpoint.pth")
        with _clean_env(SUPRA_SOLNET_BINARY_MODEL_PATH=str(override)):
            self.assertEqual(ml_config.get_solnet_binary_live_model_path(), override)

    def test_default_paths_under_c_supra_dataset(self):
        with _clean_env():
            paths = ml_config.get_paths()
            base = Path(r"C:\SUPRA_DATASET")
            self.assertEqual(paths.data_root, base)
            self.assertEqual(paths.raw_root, base / "raw")
            self.assertEqual(paths.raw_camera_dir, base / "raw" / "supra_camera")
            self.assertEqual(paths.raw_videos_dir, base / "raw" / "videos")
            self.assertEqual(paths.public_root, base / "raw" / "public")
            self.assertEqual(paths.solnet_root, base / "raw" / "public" / "solnet" / "extracted")
            self.assertEqual(
                paths.solnet_downloads_dir,
                base / "downloads" / "solnet" / "extracted",
            )
            self.assertEqual(paths.reports_dir, base / "reports")
            self.assertEqual(
                paths.solnet_phash_pairs_path,
                base / "reports" / "solnet_phash_pairs.csv",
            )
            self.assertEqual(
                paths.solnet_duplicate_clusters_path,
                base / "reports" / "duplicate_clusters.csv",
            )
            self.assertEqual(
                paths.solnet_duplicate_exclusions_path,
                base / "reports" / "duplicate_exclusions.csv",
            )
            self.assertEqual(
                paths.solnet_duplicate_audit_summary_path,
                base / "reports" / "duplicate_audit_summary.txt",
            )
            self.assertEqual(paths.solnet_processed_dir, base / "processed_solnet")
            self.assertEqual(paths.solnet_train_dir, base / "processed_solnet" / "train")
            self.assertEqual(
                paths.solnet_validation_dir,
                base / "processed_solnet" / "validation",
            )
            self.assertEqual(paths.solnet_test_dir, base / "processed_solnet" / "test")
            self.assertEqual(
                paths.solnet_processed_manifest_path,
                base / "processed_solnet" / "solnet_manifest.csv",
            )
            self.assertEqual(
                paths.solnet_macro_processed_dir,
                base / "processed_solnet_macro",
            )
            self.assertEqual(
                paths.solnet_macro_train_dir,
                base / "processed_solnet_macro" / "train",
            )
            self.assertEqual(
                paths.solnet_macro_groupkfold_plan_path,
                base / "processed_solnet_macro" / "macro_session_groupkfold_plan.csv",
            )
            self.assertEqual(
                paths.solarfcd_root,
                base / "raw" / "public" / "solarfcd" / "extracted" / "SolarFCD-Final",
            )
            self.assertEqual(paths.processed_dir, base / "processed")
            self.assertEqual(paths.train_dir, base / "processed" / "train")
            self.assertEqual(paths.validation_dir, base / "processed" / "validation")
            self.assertEqual(paths.test_dir, base / "processed" / "test")
            self.assertEqual(paths.models_dir, base / "models")
            self.assertEqual(paths.model_path, base / "models" / "supra_mobilenetv3_best.pth")
            self.assertEqual(paths.model_info_path, base / "models" / "model_info.json")
            self.assertEqual(paths.solnet_binary_models_dir, base / "models" / "solnet_binary")
            self.assertEqual(
                paths.solnet_binary_model_path,
                base / "models" / "solnet_binary" / "solnet_binary_mobilenetv3_best.pth",
            )
            self.assertEqual(
                paths.solnet_binary_model_info_path,
                base / "models" / "solnet_binary" / "model_info.json",
            )
            self.assertEqual(
                paths.solnet_binary_history_path,
                base / "models" / "solnet_binary" / "training_history.csv",
            )
            self.assertEqual(
                paths.solnet_binary_groupkfold_models_dir,
                base / "models" / "solnet_binary" / "groupkfold",
            )
            self.assertEqual(
                paths.solnet_binary_e1_groupkfold_models_dir,
                base / "models" / "solnet_binary" / "e1_orientation_groupkfold",
            )
            self.assertEqual(
                paths.solnet_binary_evaluation_dir,
                base / "evaluation" / "solnet_binary",
            )
            self.assertEqual(
                paths.solnet_binary_holdout_eval_dir,
                base / "evaluation" / "solnet_binary" / "holdout",
            )
            self.assertEqual(
                paths.solnet_binary_groupkfold_eval_dir,
                base / "evaluation" / "solnet_binary" / "groupkfold",
            )
            self.assertEqual(
                paths.solnet_binary_e1_groupkfold_eval_dir,
                base / "evaluation" / "solnet_binary" / "e1_orientation_groupkfold",
            )
            self.assertEqual(
                paths.solnet_binary_e2a_groupkfold_models_dir,
                base / "models" / "solnet_binary" / "e2a_lighting_colour_groupkfold",
            )
            self.assertEqual(
                paths.solnet_binary_e2a_groupkfold_eval_dir,
                base / "evaluation" / "solnet_binary" / "e2a_lighting_colour_groupkfold",
            )
            self.assertEqual(paths.demo_samples_dir, base / "demo_samples")
            self.assertEqual(paths.inspection_dir, base / "inspection")
            self.assertEqual(paths.solnet_inspection_dir, base / "inspection" / "solnet")
            self.assertEqual(paths.solarfcd_inspection_dir, base / "inspection" / "solarfcd")
            self.assertEqual(paths.evaluation_dir, base / "evaluation")
            self.assertEqual(paths.audit_reports_dir, base / "evaluation" / "audit_reports")

    def test_supra_data_root_override_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "custom_supra"
            with _clean_env(SUPRA_DATA_ROOT=str(custom_root)):
                paths = ml_config.get_paths()
                self.assertEqual(paths.data_root, custom_root)
                self.assertEqual(paths.raw_camera_dir, custom_root / "raw" / "supra_camera")
                self.assertEqual(
                    paths.solnet_downloads_dir,
                    custom_root / "downloads" / "solnet" / "extracted",
                )
                self.assertEqual(paths.reports_dir, custom_root / "reports")
                self.assertEqual(
                    paths.solnet_phash_pairs_path,
                    custom_root / "reports" / "solnet_phash_pairs.csv",
                )
                self.assertEqual(
                    paths.solnet_processed_dir,
                    custom_root / "processed_solnet",
                )
                self.assertEqual(
                    paths.solnet_train_dir,
                    custom_root / "processed_solnet" / "train",
                )
                self.assertEqual(
                    paths.solnet_macro_processed_dir,
                    custom_root / "processed_solnet_macro",
                )
                self.assertEqual(
                    paths.solnet_macro_test_dir,
                    custom_root / "processed_solnet_macro" / "test",
                )
                self.assertEqual(paths.train_dir, custom_root / "processed" / "train")
                self.assertEqual(paths.validation_dir, custom_root / "processed" / "validation")
                self.assertEqual(paths.test_dir, custom_root / "processed" / "test")
                self.assertEqual(paths.demo_samples_dir, custom_root / "demo_samples")
                self.assertEqual(paths.evaluation_dir, custom_root / "evaluation")
                self.assertEqual(
                    paths.model_path,
                    custom_root / "models" / "supra_mobilenetv3_best.pth",
                )
                self.assertEqual(
                    paths.solnet_binary_model_path,
                    custom_root / "models" / "solnet_binary" / "solnet_binary_mobilenetv3_best.pth",
                )
                self.assertEqual(
                    paths.solnet_binary_holdout_eval_dir,
                    custom_root / "evaluation" / "solnet_binary" / "holdout",
                )
                self.assertEqual(
                    paths.solnet_binary_groupkfold_eval_dir,
                    custom_root / "evaluation" / "solnet_binary" / "groupkfold",
                )
                self.assertEqual(
                    paths.solnet_binary_e1_groupkfold_models_dir,
                    custom_root / "models" / "solnet_binary" / "e1_orientation_groupkfold",
                )
                self.assertEqual(
                    paths.solnet_binary_e1_groupkfold_eval_dir,
                    custom_root / "evaluation" / "solnet_binary" / "e1_orientation_groupkfold",
                )
                self.assertEqual(
                    paths.solnet_binary_e2a_groupkfold_models_dir,
                    custom_root / "models" / "solnet_binary" / "e2a_lighting_colour_groupkfold",
                )
                self.assertEqual(
                    paths.solnet_binary_e2a_groupkfold_eval_dir,
                    custom_root / "evaluation" / "solnet_binary" / "e2a_lighting_colour_groupkfold",
                )
                self.assertFalse(custom_root.exists())

    def test_supra_solnet_binary_model_path_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "custom_supra"
            custom_bin_ckpt = Path(tmp) / "binary_ckpt" / "solnet_bin.pth"
            with _clean_env(
                SUPRA_DATA_ROOT=str(custom_root),
                SUPRA_SOLNET_BINARY_MODEL_PATH=str(custom_bin_ckpt),
            ):
                paths = ml_config.get_paths()
                self.assertEqual(
                    paths.model_path,
                    custom_root / "models" / "supra_mobilenetv3_best.pth",
                )
                self.assertEqual(paths.solnet_binary_model_path, custom_bin_ckpt)
                self.assertEqual(
                    paths.solnet_binary_model_info_path,
                    custom_bin_ckpt.parent / "model_info.json",
                )
                self.assertEqual(
                    paths.solnet_binary_history_path,
                    custom_bin_ckpt.parent / "training_history.csv",
                )

    def test_supra_model_path_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "custom_supra"
            custom_ckpt = Path(tmp) / "weights" / "override_model.pth"
            with _clean_env(
                SUPRA_DATA_ROOT=str(custom_root),
                SUPRA_MODEL_PATH=str(custom_ckpt),
            ):
                paths = ml_config.get_paths()
                self.assertEqual(paths.data_root, custom_root)
                self.assertEqual(paths.model_path, custom_ckpt)
                self.assertEqual(paths.model_info_path, custom_ckpt.parent / "model_info.json")

    def test_no_d_drive_references_in_ml(self):
        ml_dir = ROOT / "ml"
        for py_file in ml_dir.rglob("*.py"):
            if ".venv" in py_file.parts:
                continue
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn("D:\\SUPRA_DATASET", text, str(py_file))
            self.assertNotIn("D:/SUPRA_DATASET", text, str(py_file))

    def test_scripts_resolve_overrides_without_creating_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "env_root"
            with _clean_env(SUPRA_DATA_ROOT=str(custom_root)):
                import ml.scripts.prepare_dataset as prep
                import ml.scripts.audit_public_datasets as audit
                import ml.scripts.inspect_solnet as ins_net
                import ml.scripts.inspect_selected as ins_sel
                import ml.scripts.inspect_solarfcd as ins_fcd
                import ml.scripts.inspect_solarfcd_surface as ins_surf

                mods = [prep, audit, ins_net, ins_sel, ins_fcd, ins_surf]
                if HAS_PIL:
                    import ml.scripts.create_demo_images as demo
                    mods.append(demo)

                for mod in mods:
                    importlib.reload(mod)

                self.assertEqual(prep.RAW_ROOT, custom_root / "raw" / "supra_camera")
                self.assertEqual(prep.OUTPUT_ROOT, custom_root / "processed")
                if HAS_PIL:
                    self.assertEqual(demo.OUTPUT, custom_root / "demo_samples")
                self.assertEqual(audit.OUTPUT_DIR, custom_root / "evaluation" / "audit_reports")
                self.assertEqual(ins_net.OUTPUT, custom_root / "inspection" / "solnet")
                self.assertEqual(ins_sel.output, custom_root / "inspection" / "solnet")
                self.assertTrue(
                    str(ins_sel.samples["CLEAN"][0]).startswith(
                        str(custom_root / "raw" / "public" / "solnet" / "extracted")
                    )
                )
                self.assertEqual(ins_fcd.OUTPUT, custom_root / "inspection" / "solarfcd")
                self.assertEqual(ins_surf.OUTPUT, custom_root / "inspection" / "solarfcd")
                self.assertFalse(custom_root.exists())

            with _clean_env():
                for mod in mods:
                    importlib.reload(mod)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this Python environment")
    def test_torch_modules_respect_env_overrides(self):
        from ml import inference as inf
        from ml.scripts import predict_image, train_classifier

        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "torch_root"
            custom_ckpt = Path(tmp) / "ckpt" / "custom.pth"
            with _clean_env(
                SUPRA_DATA_ROOT=str(custom_root),
                SUPRA_MODEL_PATH=str(custom_ckpt),
            ):
                clf = inf.SUPRAClassifier(allow_untrained=True)
                self.assertEqual(clf.model_path, custom_ckpt)
                self.assertEqual(predict_image._active_model_path(), custom_ckpt)

                importlib.reload(train_classifier)
                self.assertEqual(train_classifier.DATA_ROOT, custom_root / "processed")
                self.assertEqual(train_classifier.MODEL_DIR, custom_root / "models")
                self.assertEqual(train_classifier.MODEL_PATH, custom_ckpt)
                self.assertEqual(train_classifier.INFO_PATH, custom_ckpt.parent / "model_info.json")
                self.assertFalse(custom_root.exists())

            with _clean_env():
                importlib.reload(train_classifier)


if __name__ == "__main__":
    unittest.main()
