"""Tests for Experiment E2A (lighting & colour augmentation) and baseline/E1 non-regression."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.config import get_paths
from ml.scripts import (
    evaluate_solnet_binary_groupkfold,
    preview_e2a_augmentations,
    run_solnet_binary_e1,
    run_solnet_binary_e2a,
)
from ml.solnet_binary import (
    ARCHITECTURE_NAME,
    E2A_BRIGHTNESS_RANGE,
    E2A_CONTRAST_RANGE,
    E2A_GAMMA_RANGE,
    E2A_SATURATION_RANGE,
    E2A_TEMPERATURE_RANGE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    BinaryTrainingConfig,
    RandomColorTemperature,
    RandomGamma,
    RandomLightingColour,
    RandomRightAngleRotate,
    adjust_colour_temperature,
    build_groupkfold_fold_datasets,
    build_solnet_binary_transforms,
    colour_temperature_gains,
    describe_binary_transforms,
    set_reproducible_seed,
)

BASELINE_AUGS = (
    "RandomHorizontalFlip(p=0.5)",
    "RandomRotation(8)",
    "ColorJitter(brightness=0.15,contrast=0.15)",
)
E1_AUGS = ("RandomRightAngleRotate(0,90,180,270)",) + BASELINE_AUGS


def _rand_image(seed: int, size: tuple[int, int] = (224, 224)) -> Image.Image:
    arr = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _solid(rgb: tuple[int, int, int], size: int = 32) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :] = rgb
    return Image.fromarray(arr, mode="RGB")


def _step_types(tf: transforms.Compose) -> list[type]:
    return [type(step) for step in tf.transforms]


def _tree_hashes(*dirs: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class TestE2ATransforms(unittest.TestCase):
    def test_disabled_option_keeps_baseline_and_e1_exactly(self) -> None:
        self.assertEqual(describe_binary_transforms(False), (BASELINE_AUGS, ()))
        self.assertEqual(describe_binary_transforms(True), (E1_AUGS, ()))
        self.assertEqual(describe_binary_transforms(True, lighting_colour_augmentation=False), (E1_AUGS, ()))

        for rar in (False, True):
            default_tr, default_ev = build_solnet_binary_transforms(224, right_angle_rotation=rar)
            off_tr, off_ev = build_solnet_binary_transforms(
                224, right_angle_rotation=rar, lighting_colour_augmentation=False
            )
            expected = [transforms.Lambda, transforms.Resize]
            if rar:
                expected.append(RandomRightAngleRotate)
            expected += [
                transforms.RandomHorizontalFlip,
                transforms.RandomRotation,
                transforms.ColorJitter,
                transforms.ToTensor,
                transforms.Normalize,
            ]
            self.assertEqual(_step_types(off_tr), expected)
            jitter = off_tr.transforms[-3]
            self.assertEqual(tuple(jitter.brightness), (0.85, 1.15))
            self.assertEqual(tuple(jitter.contrast), (0.85, 1.15))
            self.assertIsNone(jitter.saturation)
            self.assertIsNone(jitter.hue)

            # Seeded outputs identical between default call and explicit flag=False
            imgs = [_rand_image(s, size) for s, size in ((1, (224, 224)), (2, (160, 120)))]
            outs = []
            for tf in (default_tr, off_tr):
                set_reproducible_seed(5)
                outs.append([tf(im) for _ in range(10) for im in imgs])
            for a, b in zip(*outs):
                self.assertTrue(torch.equal(a, b))
            for im in imgs:
                self.assertTrue(torch.equal(default_ev(im), off_ev(im)))

    def test_e2a_pipeline_keeps_rotation_replaces_jitter_and_precedes_normalize(self) -> None:
        train_augs, eval_augs = describe_binary_transforms(True, lighting_colour_augmentation=True)
        self.assertEqual(eval_augs, ())
        self.assertEqual(train_augs[:3], E1_AUGS[:3])
        self.assertTrue(train_augs[3].startswith("RandomLightingColour(p=0.8,"))
        self.assertIn("hue=none", train_augs[3])
        self.assertFalse(any("ColorJitter" in a for a in train_augs))

        train_tf, _ = build_solnet_binary_transforms(
            224, right_angle_rotation=True, lighting_colour_augmentation=True
        )
        self.assertEqual(
            _step_types(train_tf),
            [
                transforms.Lambda,
                transforms.Resize,
                RandomRightAngleRotate,
                transforms.RandomHorizontalFlip,
                transforms.RandomRotation,
                RandomLightingColour,
                transforms.ToTensor,
                transforms.Normalize,
            ],
        )
        types = _step_types(train_tf)
        # Photometric (incl. gamma) strictly before ToTensor and ImageNet Normalize
        self.assertLess(types.index(RandomLightingColour), types.index(transforms.ToTensor))
        self.assertLess(types.index(transforms.ToTensor), types.index(transforms.Normalize))
        self.assertEqual(repr(train_tf.transforms[5]), train_augs[3])
        for size in ((160, 120), (120, 160), (224, 224)):
            out = train_tf(_rand_image(3, size))
            self.assertEqual(tuple(out.shape), (3, 224, 224))
            self.assertEqual(out.dtype, torch.float32)

    def test_gamma_operates_on_pixel_values_before_normalization(self) -> None:
        img = _solid((128, 128, 128))
        gamma_img = RandomLightingColour.apply(img, {"gamma": 2.0, "order": ("gamma",)})
        expected_px = round(255.0 * (128.0 / 255.0) ** 2.0)
        self.assertEqual(np.asarray(gamma_img)[0, 0].tolist(), [expected_px] * 3)
        normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        tensor = normalize(transforms.ToTensor()(gamma_img))
        for c in range(3):
            expected = (expected_px / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
            self.assertAlmostEqual(float(tensor[c, 0, 0]), expected, places=5)

    def test_eval_transform_never_augmented(self) -> None:
        img = _rand_image(9, (160, 120))
        reference = None
        for rar in (False, True):
            for light in (False, True):
                _, ev = build_solnet_binary_transforms(
                    224, right_angle_rotation=rar, lighting_colour_augmentation=light
                )
                self.assertEqual(
                    _step_types(ev),
                    [transforms.Lambda, transforms.Resize, transforms.ToTensor, transforms.Normalize],
                )
                out_a, out_b = ev(img), ev(img)
                self.assertTrue(torch.equal(out_a, out_b))
                if reference is None:
                    reference = out_a
                self.assertTrue(torch.equal(out_a, reference))

    def test_fixed_parameter_operations(self) -> None:
        img = _rand_image(4, (64, 64))
        identity = {"brightness": 1.0, "contrast": 1.0, "saturation": 1.0, "gamma": 1.0, "temperature": 0.0}
        self.assertEqual(RandomLightingColour.apply(img, identity).tobytes(), img.tobytes())

        grey = _solid((150, 150, 150))
        dark = RandomLightingColour.apply(grey, {"brightness": 0.6, "order": ("brightness",)})
        self.assertEqual(np.asarray(dark)[0, 0].tolist(), [90, 90, 90])

        self.assertEqual(colour_temperature_gains(0.0), (1.0, 1.0, 1.0))
        self.assertEqual(colour_temperature_gains(-1.0), (0.75, 1.0, 1.15))
        r, g, b = colour_temperature_gains(1.0)
        self.assertAlmostEqual(r, 1.10)
        self.assertAlmostEqual(b, 0.90)
        r_half, _, b_half = colour_temperature_gains(-0.5)
        self.assertAlmostEqual(r_half, 0.875)
        self.assertAlmostEqual(b_half, 1.075)

        cool = np.asarray(adjust_colour_temperature(_solid((100, 100, 100)), -1.0))[0, 0]
        self.assertEqual(cool.tolist(), [75, 100, 115])
        warm = np.asarray(adjust_colour_temperature(_solid((100, 100, 100)), 1.0))[0, 0]
        self.assertEqual(warm.tolist(), [110, 100, 90])
        clipped = np.asarray(adjust_colour_temperature(_solid((250, 10, 250)), -1.0))[0, 0]
        self.assertEqual(clipped.tolist(), [188, 10, 255])

        black = _solid((0, 0, 0))
        for params in (
            {"temperature": -1.0, "order": ("temperature",)},
            {"gamma": 0.8, "order": ("gamma",)},
            {"brightness": 1.3, "order": ("brightness",)},
            {"saturation": 1.3, "order": ("saturation",)},
        ):
            self.assertEqual(RandomLightingColour.apply(black, params).tobytes(), black.tobytes())

        self.assertNotIn("hue", RandomLightingColour.OPERATIONS)
        with self.assertRaises(ValueError):
            RandomLightingColour.apply(img, {"hue": 0.1, "order": ("hue",)})

    def test_sampled_params_within_ranges_and_probability(self) -> None:
        block = RandomLightingColour()
        ranges = {
            "brightness": E2A_BRIGHTNESS_RANGE,
            "contrast": E2A_CONTRAST_RANGE,
            "saturation": E2A_SATURATION_RANGE,
            "gamma": E2A_GAMMA_RANGE,
            "temperature": E2A_TEMPERATURE_RANGE,
        }
        set_reproducible_seed(2024)
        skipped = 0
        n = 3000
        mins = {k: float("inf") for k in ranges}
        maxs = {k: float("-inf") for k in ranges}
        for _ in range(n):
            params = block.sample_params()
            if params is None:
                skipped += 1
                continue
            self.assertEqual(sorted(params["order"]), sorted(RandomLightingColour.OPERATIONS))
            for key, (lo, hi) in ranges.items():
                self.assertGreaterEqual(params[key], lo)
                self.assertLessEqual(params[key], hi)
                mins[key] = min(mins[key], params[key])
                maxs[key] = max(maxs[key], params[key])
        self.assertTrue(0.16 < skipped / n < 0.24, skipped / n)
        for key, (lo, hi) in ranges.items():
            span = hi - lo
            self.assertLess(mins[key] - lo, 0.02 * span)
            self.assertLess(hi - maxs[key], 0.02 * span)

    def test_torch_seed_reproducibility(self) -> None:
        train_tf, _ = build_solnet_binary_transforms(
            224, right_angle_rotation=True, lighting_colour_augmentation=True
        )
        img = _rand_image(11)

        def _run(seed: int) -> list[torch.Tensor]:
            set_reproducible_seed(seed)
            return [train_tf(img) for _ in range(6)]

        a, b, c = _run(7), _run(7), _run(8)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))
        self.assertFalse(all(torch.equal(x, y) for x, y in zip(a, c)))

        set_reproducible_seed(3)
        g1 = [RandomGamma()(img).tobytes() for _ in range(3)]
        t1 = [RandomColorTemperature()(img).tobytes() for _ in range(3)]
        set_reproducible_seed(3)
        g2 = [RandomGamma()(img).tobytes() for _ in range(3)]
        t2 = [RandomColorTemperature()(img).tobytes() for _ in range(3)]
        self.assertEqual(g1, g2)
        self.assertEqual(t1, t2)

    def test_invalid_ranges_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RandomLightingColour(brightness=(0.0, 1.2))
        with self.assertRaises(ValueError):
            RandomLightingColour(contrast=(1.2, 0.8))
        with self.assertRaises(ValueError):
            RandomLightingColour(temperature=(-1.5, 1.0))
        with self.assertRaises(ValueError):
            RandomLightingColour(p=1.5)
        with self.assertRaises(ValueError):
            RandomGamma((-0.1, 1.0))
        with self.assertRaises(ValueError):
            colour_temperature_gains(2.0)

    def test_config_flag_default_and_weights_only_roundtrip(self) -> None:
        kwargs = dict(
            architecture=ARCHITECTURE_NAME,
            classes=("clean", "dirty"),
            class_to_idx={"clean": 0, "dirty": 1},
            positive_class="dirty",
            image_size=224,
            imagenet_mean=tuple(IMAGENET_MEAN),
            imagenet_std=tuple(IMAGENET_STD),
            pretrained_weights="none",
            freeze_features=True,
            optimizer="Adam",
            loss_function="CrossEntropyLoss",
            batch_size=16,
            max_epochs=15,
            learning_rate=0.001,
            early_stopping_patience=5,
            num_workers=0,
            seed=42,
            dataset_root="x",
            split_strategy="y",
            right_angle_rotation=True,
        )
        self.assertFalse(BinaryTrainingConfig(**kwargs).lighting_colour_augmentation)
        cfg = BinaryTrainingConfig(
            **kwargs,
            train_augmentations=describe_binary_transforms(True, True)[0],
            lighting_colour_augmentation=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.pth"
            torch.save({"config": cfg.to_serializable_dict()}, path)
            loaded = torch.load(path, map_location="cpu", weights_only=True)
        self.assertTrue(loaded["config"]["lighting_colour_augmentation"])
        self.assertTrue(loaded["config"]["right_angle_rotation"])


class TestE2AIsolationAndCli(unittest.TestCase):
    def test_cli_defaults_and_isolation_guard(self) -> None:
        paths = get_paths()
        args = run_solnet_binary_e2a.parse_args([])
        self.assertEqual(args.models_dir, paths.solnet_binary_e2a_groupkfold_models_dir)
        self.assertEqual(args.results_dir, paths.solnet_binary_e2a_groupkfold_eval_dir)
        self.assertEqual(args.baseline_eval_dir, paths.solnet_binary_groupkfold_eval_dir)
        self.assertEqual(args.e1_eval_dir, paths.solnet_binary_e1_groupkfold_eval_dir)
        self.assertEqual(args.sessions_csv, paths.solnet_macro_sessions_path)
        self.assertEqual((args.epochs, args.batch_size, args.lr, args.patience, args.seed), (15, 16, 0.001, 5, 42))
        self.assertFalse(args.allow_overwrite)

        e2a_m, e2a_e = paths.solnet_binary_e2a_groupkfold_models_dir, paths.solnet_binary_e2a_groupkfold_eval_dir
        run_solnet_binary_e2a.validate_isolated_e2a_paths(e2a_m, e2a_e)
        protected_models = [
            paths.models_dir,
            paths.solnet_binary_models_dir,
            paths.solnet_binary_groupkfold_models_dir,
            paths.solnet_binary_e1_groupkfold_models_dir,
            paths.solnet_binary_e1_groupkfold_models_dir / "fold_01",
        ]
        protected_evals = [
            paths.evaluation_dir,
            paths.solnet_binary_evaluation_dir,
            paths.solnet_binary_holdout_eval_dir,
            paths.solnet_binary_groupkfold_eval_dir,
            paths.solnet_binary_e1_groupkfold_eval_dir,
            paths.solnet_binary_e1_groupkfold_eval_dir / "nested",
        ]
        for bad in protected_models:
            with self.assertRaises(ValueError):
                run_solnet_binary_e2a.validate_isolated_e2a_paths(bad, e2a_e)
        for bad in protected_evals:
            with self.assertRaises(ValueError):
                run_solnet_binary_e2a.validate_isolated_e2a_paths(e2a_m, bad)
        with self.assertRaises(ValueError):
            run_solnet_binary_e2a.validate_isolated_e2a_paths(e2a_e, e2a_e)

        gk = evaluate_solnet_binary_groupkfold.parse_args([])
        self.assertFalse(gk.lighting_colour_augmentation)
        gk_on = evaluate_solnet_binary_groupkfold.parse_args(["--lighting-colour-augmentation"])
        self.assertTrue(gk_on.lighting_colour_augmentation)

    def test_existing_outputs_are_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models, results = Path(tmp) / "m", Path(tmp) / "r"
            run_solnet_binary_e2a.ensure_no_existing_e2a_outputs(models, results)
            (models / "fold_01").mkdir(parents=True)
            (models / "fold_01" / "x.pth").write_bytes(b"0")
            with self.assertRaises(FileExistsError):
                run_solnet_binary_e2a.ensure_no_existing_e2a_outputs(models, results)
            run_solnet_binary_e2a.ensure_no_existing_e2a_outputs(models, results, allow_overwrite=True)

    def test_lighting_domain_classification(self) -> None:
        f = run_solnet_binary_e2a.classify_lighting_domain
        self.assertEqual(f("LOW_LIGHT_DOMAIN;BLUE_CAST_SKY_DOMAIN"), "low_light_or_blue_cast")
        self.assertEqual(f("BLUE_CAST_SKY_DOMAIN;PORTRAIT_DOMINANT"), "low_light_or_blue_cast")
        self.assertEqual(f("DAYTIME_STANDARD"), "daytime")
        self.assertEqual(f("LANDSCAPE_DOMINANT"), "daytime")


def _write_image(path: Path, rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :] = rgb
    arr[:40, :40] = (220, 200, 40)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


class TestE2AEndToEnd(unittest.TestCase):
    def test_e2a_end_to_end_isolated_from_baseline_and_e1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "processed_solnet_macro"
            manifest_rows, plan_rows, session_rows = [], [], []
            for idx in range(1, 6):
                for label, base_rgb in (("clean", (70 + idx * 8, 120, 150)), ("dirty", (105 + idx * 5, 85, 65))):
                    sid = f"{label}_MS_{idx:02d}"
                    tags = "LOW_LIGHT_DOMAIN;BLUE_CAST_SKY_DOMAIN" if sid == "dirty_MS_03" else "DAYTIME_STANDARD"
                    session_rows.append({"macro_session_id": sid, "domain_tags": tags, "mean_luminance": "100"})
                    for j in range(2):
                        ow, oh = (3468, 4624) if j == 1 else (4624, 3468)
                        p = proc / "train" / label / f"{sid}_{j}.jpg"
                        _write_image(p, base_rgb)
                        manifest_rows.append(
                            {
                                "class_label": label,
                                "included_in_processed": "True",
                                "macro_session_id": sid,
                                "processed_path": str(p),
                                "duplicate_cluster_id": f"CLUSTER_{sid}",
                                "split": "train",
                                "orig_width": ow,
                                "orig_height": oh,
                            }
                        )
            all_c = [f"clean_MS_{i:02d}" for i in range(1, 6)]
            all_d = [f"dirty_MS_{i:02d}" for i in range(1, 6)]
            for fid in range(1, 6):
                plan_rows.append(
                    {
                        "fold_id": fid,
                        "eval_clean_sessions": all_c[fid - 1],
                        "eval_dirty_sessions": all_d[fid - 1],
                        "train_clean_sessions": ";".join(s for s in all_c if s != all_c[fid - 1]),
                        "train_dirty_sessions": ";".join(s for s in all_d if s != all_d[fid - 1]),
                        "fold_notes": f"Fold {fid}",
                    }
                )
            manifest_csv = proc / "solnet_macro_manifest.csv"
            plan_csv = proc / "macro_session_groupkfold_plan.csv"
            sessions_csv = proc / "macro_sessions.csv"
            _write_csv(manifest_csv, manifest_rows)
            _write_csv(plan_csv, plan_rows)
            _write_csv(sessions_csv, session_rows)

            common = dict(fold_ids=[1, 3], batch_size=4, max_epochs=2, patience=2,
                          requested_device="cpu", pretrained=False, verbose=False)
            base_models = root / "models" / "solnet_binary" / "groupkfold"
            base_eval = root / "evaluation" / "solnet_binary" / "groupkfold"
            evaluate_solnet_binary_groupkfold.run_groupkfold_evaluation(
                manifest_csv=manifest_csv, plan_csv=plan_csv, models_dir=base_models,
                results_dir=base_eval, right_angle_rotation=False, **common,
            )
            e1_models = root / "models" / "solnet_binary" / "e1_orientation_groupkfold"
            e1_eval = root / "evaluation" / "solnet_binary" / "e1_orientation_groupkfold"
            e1_summary, _ = run_solnet_binary_e1.run_e1_experiment(
                manifest_csv=manifest_csv, plan_csv=plan_csv, models_dir=e1_models,
                results_dir=e1_eval, baseline_eval_dir=base_eval, seed=42, **common,
            )
            before = _tree_hashes(base_models, base_eval, e1_models, e1_eval)

            e2a_models = root / "models" / "solnet_binary" / "e2a_lighting_colour_groupkfold"
            e2a_eval = root / "evaluation" / "solnet_binary" / "e2a_lighting_colour_groupkfold"
            e2a_summary, reports = run_solnet_binary_e2a.run_e2a_experiment(
                manifest_csv=manifest_csv, plan_csv=plan_csv, sessions_csv=sessions_csv,
                models_dir=e2a_models, results_dir=e2a_eval, baseline_eval_dir=base_eval,
                e1_eval_dir=e1_eval, seed=42, **common,
            )

            # Baseline and E1 artifacts byte-identical after E2A
            self.assertEqual(_tree_hashes(base_models, base_eval, e1_models, e1_eval), before)

            # Same folds, sessions, nested-val choice and hyperparameters as E1
            self.assertEqual(e2a_summary["hyperparameters"], e1_summary["hyperparameters"])
            for f_e1, f_e2a in zip(e1_summary["folds"], e2a_summary["folds"]):
                for key in ("fold_id", "eval_sessions", "nested_val_sessions", "fit_samples",
                            "nested_val_samples", "eval_samples"):
                    self.assertEqual(f_e1[key], f_e2a[key])

            self.assertEqual(e2a_summary["experiment_name"], run_solnet_binary_e2a.E2A_EXPERIMENT_NAME)
            self.assertTrue(e2a_summary["train_right_angle_rotation"])
            self.assertTrue(e2a_summary["train_lighting_colour_augmentation"])
            self.assertEqual(e2a_summary["eval_augmentations"], [])
            self.assertEqual(e2a_summary["train_augmentations"][0], "RandomRightAngleRotate(0,90,180,270)")
            self.assertTrue(e2a_summary["train_augmentations"][-1].startswith("RandomLightingColour("))
            self.assertFalse(e1_summary["train_lighting_colour_augmentation"])

            ckpt = torch.load(e2a_models / "fold_03" / "solnet_binary_fold_03_best.pth",
                              map_location="cpu", weights_only=True)
            self.assertTrue(ckpt["config"]["lighting_colour_augmentation"])
            self.assertTrue(ckpt["config"]["right_angle_rotation"])
            self.assertEqual(ckpt["config"]["seed"], 45)

            for path in reports.values():
                self.assertTrue(path.exists(), path)
                self.assertTrue(str(path).startswith(str(e2a_eval)))
            with reports["lighting_domain_csv"].open("r", encoding="utf-8-sig") as handle:
                light = {r["lighting_domain"]: r for r in csv.DictReader(handle)}
            self.assertEqual(int(light["low_light_or_blue_cast"]["dirty_count"]), 2)
            self.assertEqual(int(light["daytime"]["dirty_count"]), 2)
            self.assertNotEqual(light["low_light_or_blue_cast"]["e1_dirty_recall_pct"], "")
            with reports["comparison_csv"].open("r", encoding="utf-8-sig") as handle:
                comp = {r["metric"]: r for r in csv.DictReader(handle)}
            self.assertNotEqual(comp["Dirty Recall (%)"]["e1_mean"], "")
            self.assertNotEqual(comp["Dirty Recall (%)"]["baseline_mean"], "")

            # Re-running must refuse to overwrite the previous E2A run
            with self.assertRaises(FileExistsError):
                run_solnet_binary_e2a.run_e2a_experiment(
                    manifest_csv=manifest_csv, plan_csv=plan_csv, sessions_csv=sessions_csv,
                    models_dir=e2a_models, results_dir=e2a_eval, **common,
                )

            # Preview renders from both classes into the E2A directory only
            preview_dir = e2a_eval / "augmentation_preview"
            out = preview_e2a_augmentations.render_preview(
                manifest_csv=manifest_csv, sessions_csv=sessions_csv, output_dir=preview_dir,
                per_class=1, random_draws=2, seed=1, tile=64,
            )
            self.assertTrue(out["preview_png"].exists())
            with out["stats_csv"].open("r", encoding="utf-8-sig") as handle:
                stats = list(csv.DictReader(handle))
            self.assertEqual({r["class_label"] for r in stats}, {"clean", "dirty"})
            dusk = [r for r in stats if r["column"] == "Dusk-like"]
            orig = [r for r in stats if r["column"] == "Original (eval)"]
            for d, o in zip(dusk, orig):
                self.assertLess(float(d["mean_luminance"]), float(o["mean_luminance"]))
                self.assertLess(float(d["r_over_b"]), float(o["r_over_b"]))
            self.assertEqual(_tree_hashes(base_models, base_eval, e1_models, e1_eval), before)


REAL_PATHS = get_paths()


@unittest.skipUnless(
    REAL_PATHS.solnet_macro_manifest_path.exists() and REAL_PATHS.solnet_macro_groupkfold_plan_path.exists(),
    "Real SolNet macro dataset not available",
)
class TestRealGroupKFoldAssignments(unittest.TestCase):
    EXPECTED = {
        1: (("clean_MS_04", "dirty_MS_02"), ("clean_MS_01", "dirty_MS_03"), 425, 526),
        2: (("clean_MS_02", "dirty_MS_04"), ("clean_MS_01", "dirty_MS_03"), 688, 263),
        3: (("clean_MS_01", "dirty_MS_03"), ("clean_MS_02", "dirty_MS_04"), 688, 138),
        4: (("clean_MS_03", "dirty_MS_05"), ("clean_MS_02", "dirty_MS_04"), 727, 99),
        5: (("clean_MS_05", "dirty_MS_01"), ("clean_MS_02", "dirty_MS_04"), 763, 63),
    }

    def test_five_fold_assignments_unchanged(self) -> None:
        train_tf, eval_tf = build_solnet_binary_transforms(
            224, right_angle_rotation=True, lighting_colour_augmentation=True
        )
        for fold_id, (eval_s, nested_s, n_fit, n_eval) in self.EXPECTED.items():
            d = build_groupkfold_fold_datasets(
                REAL_PATHS.solnet_macro_manifest_path,
                REAL_PATHS.solnet_macro_groupkfold_plan_path,
                fold_id,
                train_tf,
                eval_tf,
            )
            self.assertEqual(d.eval_sessions, eval_s)
            self.assertEqual(d.nested_val_sessions, nested_s)
            self.assertEqual(len(d.fit_dataset), n_fit)
            self.assertEqual(len(d.eval_dataset), n_eval)
            self.assertIs(d.fit_dataset.transform, train_tf)
            self.assertIs(d.eval_dataset.transform, eval_tf)
            self.assertIs(d.nested_val_dataset.transform, eval_tf)


if __name__ == "__main__":
    unittest.main()
