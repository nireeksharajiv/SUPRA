"""Unit tests for isolated binary SolNet training, checkpointing, paths, and evaluation."""

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.config import get_paths
from ml.scripts import (
    evaluate_solnet_binary,
    evaluate_solnet_binary_groupkfold,
    run_solnet_binary_e1,
    train_solnet_binary,
)
from ml.solnet_binary import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    IMAGE_SIZE,
    RandomRightAngleRotate,
    SOLNET_BINARY_CLASSES,
    SOLNET_BINARY_CLASS_TO_IDX,
    build_groupkfold_fold_datasets,
    build_solnet_binary_transforms,
    compute_binary_classification_metrics,
    count_model_parameters,
    create_solnet_binary_model,
    describe_binary_transforms,
    inspect_compute_device,
    load_holdout_split_dataset,
    load_solnet_binary_checkpoint,
    set_reproducible_seed,
    validate_batch_size,
)


def _write_rgb_image(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (224, 224)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb
    arr[:40, :40] = (220, 200, 40)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


def _create_binary_split_tree(base: Path) -> None:
    counts = {"train": (4, 4), "validation": (3, 3), "test": (3, 3)}
    for split, (n_clean, n_dirty) in counts.items():
        for i in range(n_clean):
            _write_rgb_image(base / split / "clean" / f"clean_{split}_{i}.jpg", (80, 120, 160))
        for i in range(n_dirty):
            _write_rgb_image(base / split / "dirty" / f"dirty_{split}_{i}.jpg", (110, 95, 70))


class SolnetBinaryPipelineTests(unittest.TestCase):
    def test_binary_class_mapping_model_freeze_and_batch_validation(self) -> None:
        self.assertEqual(SOLNET_BINARY_CLASSES, ["clean", "dirty"])
        self.assertEqual(SOLNET_BINARY_CLASS_TO_IDX, {"clean": 0, "dirty": 1})
        self.assertEqual(validate_batch_size(16), 16)
        self.assertEqual(validate_batch_size(32), 32)
        for bad in (0, -4, True):
            with self.assertRaises(ValueError):
                validate_batch_size(bad)

        model = create_solnet_binary_model(pretrained=False, freeze_features=True)
        self.assertTrue(all(not p.requires_grad for p in model.features.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))
        self.assertEqual(model.classifier[-1].out_features, 2)
        total_p, trainable_p = count_model_parameters(model)
        self.assertGreater(total_p, trainable_p)
        self.assertGreater(trainable_p, 0)

        device, mem_info = inspect_compute_device("cpu")
        self.assertEqual(device.type, "cpu")
        self.assertEqual(mem_info.device_type, "cpu")

    def test_transforms_match_224_rgb_imagenet_spec(self) -> None:
        train_tf, eval_tf = build_solnet_binary_transforms(IMAGE_SIZE)
        gray = Image.new("L", (160, 120), color=128)
        for tf in (train_tf, eval_tf):
            tensor = tf(gray)
            self.assertEqual(tuple(tensor.shape), (3, 224, 224))
            self.assertEqual(tensor.dtype, torch.float32)

    def test_dataset_loader_enforces_binary_classes_and_rejects_3class_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_binary_split_tree(root / "valid")
            _train_tf, eval_tf = build_solnet_binary_transforms()
            ds = load_holdout_split_dataset(root / "valid" / "train", eval_tf)
            self.assertEqual(ds.classes, ["clean", "dirty"])
            self.assertEqual(ds.class_to_idx, {"clean": 0, "dirty": 1})

            _write_rgb_image(root / "three_class" / "clean" / "a.jpg", (50, 80, 100))
            _write_rgb_image(root / "three_class" / "dirty" / "b.jpg", (90, 70, 50))
            _write_rgb_image(root / "three_class" / "damaged" / "c.jpg", (30, 30, 30))
            with self.assertRaises(ValueError):
                load_holdout_split_dataset(root / "three_class", eval_tf)

    def test_cli_defaults_and_env_overrides_are_isolated_from_production(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "supra_env"
            custom_ckpt = Path(tmp) / "alt_models" / "custom_solnet_bin.pth"
            env = dict(os.environ)
            env["SUPRA_DATA_ROOT"] = str(custom_root)
            env["SUPRA_SOLNET_BINARY_MODEL_PATH"] = str(custom_ckpt)
            env.pop("SUPRA_MODEL_PATH", None)
            with mock.patch.dict(os.environ, env, clear=True):
                paths = get_paths()
                t_args = train_solnet_binary.parse_args([])
                e_args = evaluate_solnet_binary.parse_args([])
                k_args = evaluate_solnet_binary_groupkfold.parse_args([])

                self.assertEqual(t_args.data_dir, custom_root / "processed_solnet_macro")
                self.assertEqual(t_args.output_model, custom_ckpt)
                self.assertEqual(t_args.batch_size, DEFAULT_BATCH_SIZE)
                self.assertEqual(t_args.epochs, DEFAULT_EPOCHS)
                self.assertEqual(t_args.patience, DEFAULT_PATIENCE)

                self.assertEqual(e_args.data_dir, custom_root / "processed_solnet_macro")
                self.assertEqual(e_args.model_path, custom_ckpt)
                self.assertEqual(
                    e_args.results_dir, custom_root / "evaluation" / "solnet_binary" / "holdout"
                )
                self.assertEqual(e_args.split, "test")

                self.assertEqual(
                    k_args.manifest_csv,
                    custom_root / "processed_solnet_macro" / "solnet_macro_manifest.csv",
                )
                self.assertEqual(
                    k_args.plan_csv,
                    custom_root / "processed_solnet_macro" / "macro_session_groupkfold_plan.csv",
                )
                self.assertEqual(
                    k_args.results_dir,
                    custom_root / "evaluation" / "solnet_binary" / "groupkfold",
                )
                self.assertNotEqual(paths.model_path, t_args.output_model)
                self.assertFalse(custom_root.exists())

    def test_checkpoint_rejects_swapped_or_invalid_class_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = create_solnet_binary_model(pretrained=False, freeze_features=True)
            bad_ckpt = Path(tmp) / "swapped.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": ["dirty", "clean"],
                    "class_to_idx": {"dirty": 0, "clean": 1},
                },
                bad_ckpt,
            )
            with self.assertRaises(ValueError):
                load_solnet_binary_checkpoint(bad_ckpt, device=torch.device("cpu"))

            three_class_ckpt = Path(tmp) / "three.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": ["clean", "damaged", "dusty"],
                    "class_to_idx": {"clean": 0, "damaged": 1, "dusty": 2},
                },
                three_class_ckpt,
            )
            with self.assertRaises(ValueError):
                load_solnet_binary_checkpoint(three_class_ckpt, device=torch.device("cpu"))

    def test_binary_metrics_and_end_to_end_holdout_train_and_eval(self) -> None:
        # Exact metric verification on fixed predictions: TP=3, FN=1, FP=2, TN=4
        y_true = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
        y_pred = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
        m = compute_binary_classification_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["accuracy"], 0.7, places=5)
        self.assertAlmostEqual(m["precision"], 3 / 5, places=5)
        self.assertAlmostEqual(m["recall"], 3 / 4, places=5)
        self.assertAlmostEqual(m["f1_score"], 2 * 0.6 * 0.75 / (0.6 + 0.75), places=5)
        self.assertEqual(m["confusion_matrix"], [[4, 2], [1, 3]])
        self.assertEqual(m["per_class"]["clean"]["support"], 6)
        self.assertEqual(m["per_class"]["dirty"]["support"], 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "processed_solnet_macro"
            _create_binary_split_tree(data_dir)
            ckpt_path = root / "models" / "solnet_binary" / "solnet_binary_mobilenetv3_best.pth"
            eval_dir = root / "evaluation" / "solnet_binary" / "holdout"

            train_res = train_solnet_binary.run_holdout_training(
                data_dir=data_dir,
                checkpoint_path=ckpt_path,
                batch_size=4,
                max_epochs=2,
                learning_rate=0.001,
                patience=2,
                requested_device="cpu",
                pretrained=False,
                verbose=False,
            )
            self.assertTrue(train_res.checkpoint_path.exists())
            self.assertTrue(train_res.info_path.exists())
            self.assertTrue(train_res.history_path.exists())

            info_data = json.loads(train_res.info_path.read_text(encoding="utf-8"))
            self.assertEqual(info_data["class_to_idx"], {"clean": 0, "dirty": 1})
            self.assertEqual(info_data["config"]["batch_size"], 4)
            self.assertEqual(info_data["config"]["freeze_features"], True)
            self.assertEqual(len(info_data["history"]), train_res.epochs_completed)

            _model, classes, mapping, _raw = load_solnet_binary_checkpoint(
                ckpt_path, device=torch.device("cpu")
            )
            self.assertEqual(classes, ["clean", "dirty"])
            self.assertEqual(mapping, {"clean": 0, "dirty": 1})

            metrics, artifacts = evaluate_solnet_binary.run_holdout_evaluation(
                data_dir=data_dir,
                checkpoint_path=ckpt_path,
                results_dir=eval_dir,
                split="test",
                batch_size=2,
                requested_device="cpu",
                verbose=False,
            )
            self.assertEqual(metrics["num_samples"], 6)
            for key in ("metrics_path", "per_class_path", "confusion_matrix_path", "predictions_path"):
                self.assertTrue(artifacts[key].exists(), f"Missing eval artifact: {key}")

    def test_groupkfold_isolation_and_separated_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_dir = root / "processed_solnet_macro"
            manifest_rows: list[dict[str, object]] = []
            plan_rows: list[dict[str, object]] = []

            # Build 5 macro-sessions per class with 2 images each
            for idx in range(1, 6):
                c_sid = f"clean_MS_{idx:02d}"
                d_sid = f"dirty_MS_{idx:02d}"
                for j in range(2):
                    c_path = proc_dir / "train" / "clean" / f"{c_sid}_{j}.jpg"
                    _write_rgb_image(c_path, (70 + idx * 10, 120, 150))
                    manifest_rows.append(
                        {
                            "class_label": "clean",
                            "included_in_processed": "True",
                            "macro_session_id": c_sid,
                            "processed_path": str(c_path),
                            "duplicate_cluster_id": f"CLUSTER_C_{idx}",
                            "split": "train",
                        }
                    )

                    d_path = proc_dir / "train" / "dirty" / f"{d_sid}_{j}.jpg"
                    _write_rgb_image(d_path, (100 + idx * 5, 85, 65))
                    manifest_rows.append(
                        {
                            "class_label": "dirty",
                            "included_in_processed": "True",
                            "macro_session_id": d_sid,
                            "processed_path": str(d_path),
                            "duplicate_cluster_id": f"CLUSTER_D_{idx}",
                            "split": "train",
                        }
                    )

            # Excluded row must never appear in GroupKFold datasets
            manifest_rows.append(
                {
                    "class_label": "clean",
                    "included_in_processed": "False",
                    "macro_session_id": "",
                    "processed_path": "",
                    "duplicate_cluster_id": "CLUSTER_EXCL",
                    "split": "",
                }
            )

            all_c = [f"clean_MS_{i:02d}" for i in range(1, 6)]
            all_d = [f"dirty_MS_{i:02d}" for i in range(1, 6)]
            for fold_id in range(1, 6):
                ev_c = all_c[fold_id - 1]
                ev_d = all_d[fold_id - 1]
                plan_rows.append(
                    {
                        "fold_id": fold_id,
                        "eval_clean_sessions": ev_c,
                        "eval_dirty_sessions": ev_d,
                        "train_clean_sessions": ";".join(s for s in all_c if s != ev_c),
                        "train_dirty_sessions": ";".join(s for s in all_d if s != ev_d),
                        "fold_notes": f"Hold out {ev_c} & {ev_d}",
                    }
                )

            manifest_csv = proc_dir / "solnet_macro_manifest.csv"
            with manifest_csv.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
                writer.writeheader()
                writer.writerows(manifest_rows)

            plan_csv = proc_dir / "macro_session_groupkfold_plan.csv"
            with plan_csv.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(plan_rows[0].keys()))
                writer.writeheader()
                writer.writerows(plan_rows)

            train_tf, eval_tf = build_solnet_binary_transforms()
            fold1 = build_groupkfold_fold_datasets(
                manifest_csv=manifest_csv,
                plan_csv=plan_csv,
                fold_id=1,
                train_transform=train_tf,
                eval_transform=eval_tf,
                use_nested_val=True,
            )
            self.assertFalse(set(fold1.fit_sessions) & set(fold1.eval_sessions))
            self.assertFalse(set(fold1.nested_val_sessions) & set(fold1.eval_sessions))
            self.assertFalse(set(fold1.fit_sessions) & set(fold1.nested_val_sessions))
            self.assertEqual(len(fold1.eval_dataset), 4)
            self.assertEqual(len(fold1.nested_val_dataset), 4)
            self.assertEqual(len(fold1.fit_dataset), 12)

            holdout_dir = root / "evaluation" / "solnet_binary" / "holdout"
            gk_models = root / "models" / "solnet_binary" / "groupkfold"
            gk_eval = root / "evaluation" / "solnet_binary" / "groupkfold"

            gk_summary = evaluate_solnet_binary_groupkfold.run_groupkfold_evaluation(
                manifest_csv=manifest_csv,
                plan_csv=plan_csv,
                models_dir=gk_models,
                results_dir=gk_eval,
                fold_ids=[1, 2],
                batch_size=4,
                max_epochs=2,
                patience=2,
                requested_device="cpu",
                pretrained=False,
                verbose=False,
            )
            self.assertEqual(gk_summary["num_folds_completed"], 2)
            self.assertTrue(gk_summary["results_isolated_from_holdout"])
            self.assertTrue((gk_eval / "fold_metrics.csv").exists())
            self.assertTrue((gk_eval / "groupkfold_summary.json").exists())
            self.assertFalse(holdout_dir.exists())

    def test_e1_right_angle_rotation_training_only_and_preserves_224(self) -> None:
        base_augs, base_eval_augs = describe_binary_transforms(right_angle_rotation=False)
        e1_augs, e1_eval_augs = describe_binary_transforms(right_angle_rotation=True)
        self.assertEqual(e1_eval_augs, ())
        self.assertEqual(base_eval_augs, ())
        self.assertEqual(e1_augs[0], "RandomRightAngleRotate(0,90,180,270)")
        self.assertEqual(e1_augs[1:], base_augs)

        # Asymmetric square image ensures 0, 90, 180, and 270 outputs are all distinct
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        arr[:80, :40] = (255, 0, 0)
        arr[140:, 180:] = (0, 255, 0)
        img = Image.fromarray(arr, mode="RGB")

        rotator = RandomRightAngleRotate()
        seen_hashes: set[bytes] = set()
        set_reproducible_seed(123)
        for _ in range(40):
            rotated = rotator(img)
            self.assertEqual(rotated.size, (224, 224))
            seen_hashes.add(rotated.tobytes())
        self.assertEqual(len(seen_hashes), 4)

        # Both landscape and portrait inputs resize to exact 224x224; eval stays deterministic
        base_train_tf, base_eval_tf = build_solnet_binary_transforms(224, right_angle_rotation=False)
        e1_train_tf, e1_eval_tf = build_solnet_binary_transforms(224, right_angle_rotation=True)
        self.assertEqual(len(base_eval_tf.transforms), len(e1_eval_tf.transforms))

        for size in ((160, 120), (120, 160)):
            sample = Image.fromarray(
                np.random.default_rng(7).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
            )
            t_train = e1_train_tf(sample)
            self.assertEqual(tuple(t_train.shape), (3, 224, 224))
            t_eval_1 = e1_eval_tf(sample)
            t_eval_2 = e1_eval_tf(sample)
            t_base_eval = base_eval_tf(sample)
            self.assertEqual(tuple(t_eval_1.shape), (3, 224, 224))
            self.assertTrue(torch.equal(t_eval_1, t_eval_2))
            self.assertTrue(torch.equal(t_eval_1, t_base_eval))

    def test_e1_isolation_guard_defaults_and_orientation_metadata_comparison(self) -> None:
        paths = get_paths()
        args = run_solnet_binary_e1.parse_args([])
        self.assertEqual(args.manifest_csv, paths.solnet_macro_manifest_path)
        self.assertEqual(args.plan_csv, paths.solnet_macro_groupkfold_plan_path)
        self.assertEqual(args.models_dir, paths.solnet_binary_e1_groupkfold_models_dir)
        self.assertEqual(args.results_dir, paths.solnet_binary_e1_groupkfold_eval_dir)
        self.assertEqual(args.baseline_eval_dir, paths.solnet_binary_groupkfold_eval_dir)
        self.assertEqual(args.batch_size, DEFAULT_BATCH_SIZE)
        self.assertEqual(args.epochs, DEFAULT_EPOCHS)
        self.assertEqual(args.patience, DEFAULT_PATIENCE)
        self.assertEqual(args.seed, DEFAULT_SEED)

        with self.assertRaises(ValueError):
            run_solnet_binary_e1.validate_isolated_e1_paths(
                paths.solnet_binary_groupkfold_models_dir,
                paths.solnet_binary_e1_groupkfold_eval_dir,
            )
        with self.assertRaises(ValueError):
            run_solnet_binary_e1.validate_isolated_e1_paths(
                paths.solnet_binary_e1_groupkfold_models_dir,
                paths.solnet_binary_groupkfold_eval_dir,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_dir = root / "processed_solnet_macro"
            manifest_rows: list[dict[str, object]] = []
            plan_rows: list[dict[str, object]] = []

            # Processed files on disk are 224x224 squares, while orig_width/orig_height track orientation
            for idx in range(1, 6):
                c_sid = f"clean_MS_{idx:02d}"
                d_sid = f"dirty_MS_{idx:02d}"
                for j in range(2):
                    is_port = (j == 1)
                    ow, oh = (3468, 4624) if is_port else (4624, 3468)
                    c_path = proc_dir / "train" / "clean" / f"{c_sid}_{j}.jpg"
                    _write_rgb_image(c_path, (70 + idx * 8, 120, 150))
                    manifest_rows.append(
                        {
                            "class_label": "clean",
                            "included_in_processed": "True",
                            "macro_session_id": c_sid,
                            "processed_path": str(c_path),
                            "duplicate_cluster_id": f"CLUSTER_C_{idx}",
                            "split": "train",
                            "orig_width": ow,
                            "orig_height": oh,
                        }
                    )

                    d_path = proc_dir / "train" / "dirty" / f"{d_sid}_{j}.jpg"
                    _write_rgb_image(d_path, (105 + idx * 5, 85, 65))
                    manifest_rows.append(
                        {
                            "class_label": "dirty",
                            "included_in_processed": "True",
                            "macro_session_id": d_sid,
                            "processed_path": str(d_path),
                            "duplicate_cluster_id": f"CLUSTER_D_{idx}",
                            "split": "train",
                            "orig_width": ow,
                            "orig_height": oh,
                        }
                    )

            all_c = [f"clean_MS_{i:02d}" for i in range(1, 6)]
            all_d = [f"dirty_MS_{i:02d}" for i in range(1, 6)]
            for fold_id in range(1, 6):
                plan_rows.append(
                    {
                        "fold_id": fold_id,
                        "eval_clean_sessions": all_c[fold_id - 1],
                        "eval_dirty_sessions": all_d[fold_id - 1],
                        "train_clean_sessions": ";".join(s for s in all_c if s != all_c[fold_id - 1]),
                        "train_dirty_sessions": ";".join(s for s in all_d if s != all_d[fold_id - 1]),
                        "fold_notes": f"Fold {fold_id}",
                    }
                )

            manifest_csv = proc_dir / "solnet_macro_manifest.csv"
            with manifest_csv.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
                writer.writeheader()
                writer.writerows(manifest_rows)

            plan_csv = proc_dir / "macro_session_groupkfold_plan.csv"
            with plan_csv.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(plan_rows[0].keys()))
                writer.writeheader()
                writer.writerows(plan_rows)

            base_models = root / "models" / "solnet_binary" / "groupkfold"
            base_eval = root / "evaluation" / "solnet_binary" / "groupkfold"
            evaluate_solnet_binary_groupkfold.run_groupkfold_evaluation(
                manifest_csv=manifest_csv,
                plan_csv=plan_csv,
                models_dir=base_models,
                results_dir=base_eval,
                fold_ids=[1, 2],
                batch_size=4,
                max_epochs=2,
                patience=2,
                requested_device="cpu",
                pretrained=False,
                right_angle_rotation=False,
                verbose=False,
            )
            base_before = (base_eval / "groupkfold_summary.json").read_text(encoding="utf-8")

            e1_models = root / "models" / "solnet_binary" / "e1_orientation_groupkfold"
            e1_eval = root / "evaluation" / "solnet_binary" / "e1_orientation_groupkfold"
            e1_summary, report_paths = run_solnet_binary_e1.run_e1_experiment(
                manifest_csv=manifest_csv,
                plan_csv=plan_csv,
                models_dir=e1_models,
                results_dir=e1_eval,
                baseline_eval_dir=base_eval,
                fold_ids=[1, 2],
                batch_size=4,
                max_epochs=2,
                patience=2,
                seed=42,
                requested_device="cpu",
                pretrained=False,
                verbose=False,
            )

            # Baseline untouched and E1 provenance + original-orientation CSV verified
            self.assertEqual((base_eval / "groupkfold_summary.json").read_text(encoding="utf-8"), base_before)
            self.assertTrue(e1_summary["train_right_angle_rotation"])
            self.assertEqual(e1_summary["base_seed"], 42)
            self.assertEqual(e1_summary["eval_augmentations"], [])
            self.assertIn("RandomRightAngleRotate(0,90,180,270)", e1_summary["train_augmentations"])

            loaded = torch.load(
                e1_models / "fold_01" / "solnet_binary_fold_01_best.pth",
                map_location="cpu",
                weights_only=True,
            )
            self.assertTrue(loaded["config"]["right_angle_rotation"])
            self.assertEqual(loaded["config"]["seed"], 43)

            with report_paths["orientation_recall_csv"].open("r", encoding="utf-8-sig") as handle:
                o_rows = list(csv.DictReader(handle))
            pooled_rows = [r for r in o_rows if r["scope"] == "ALL_FOLDS_POOLED"]
            self.assertEqual(len(pooled_rows), 2)
            self.assertEqual({r["orientation"]: int(r["dirty_count"]) for r in pooled_rows}, {"landscape": 2, "portrait": 2})
            self.assertTrue(report_paths["comparison_csv"].exists())
            self.assertTrue(report_paths["report_txt"].exists())


if __name__ == "__main__":
    unittest.main()
