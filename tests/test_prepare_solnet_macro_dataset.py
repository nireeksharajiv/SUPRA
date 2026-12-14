"""Tests for revised 300s macro-session SolNet preparation, exclusions, and GroupKFold."""

import csv
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.scripts.prepare_solnet_dataset import collect_solnet_entries
from ml.scripts.prepare_solnet_macro_dataset import (
    MACRO_SESSION_GAP_SECONDS,
    MacroSessionProfile,
    assign_macro_sessions_to_splits,
    build_groupkfold_plan,
    build_macro_sessions,
    deduplicate_exact_source_clusters,
    run_macro_preparation,
)


def _save_textured_jpeg(
    path: Path,
    size: tuple[int, int],
    base_rgb: tuple[int, int, int],
    variant: int = 0,
    camera_make: str = "samsung",
    camera_model: str = "SM-M315F",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = base_rgb
    # Add high-frequency deterministic pattern unique to variant so 224x224 hashes stay distinct
    band_h = max(4, h // 5)
    band_w = max(4, w // 3)
    arr[:band_h, :band_w] = (
        (base_rgb[0] + 55 + variant * 17) % 255,
        (base_rgb[1] + 35 + variant * 29) % 255,
        (base_rgb[2] + 75 + variant * 13) % 255,
    )
    arr[-band_h:, -(min(w, 8 + (variant * 5) % max(4, w - 8))):] = (230, 210, 90)
    im = Image.fromarray(arr, mode="RGB")
    exif = im.getexif()
    if camera_make:
        exif[271] = camera_make
    if camera_model:
        exif[272] = camera_model
    im.save(path, format="JPEG", quality=95, exif=exif)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _make_profile(
    ms_id: str,
    label: str,
    count: int,
    landscape: int,
    portrait: int,
    lum: float = 105.0,
    tags: tuple[str, ...] = (),
) -> MacroSessionProfile:
    return MacroSessionProfile(
        macro_session_id=ms_id,
        class_label=label,
        members=(),
        image_count=count,
        share_of_class_pct=0.0,
        start_timestamp="2021-09-17 10:00:00",
        end_timestamp="2021-09-17 10:05:00",
        duration_seconds=300,
        duplicate_cluster_count=1,
        review_cluster_image_count=0,
        review_hold_image_count=0,
        landscape_count=landscape,
        portrait_count=portrait,
        square_count=max(0, count - landscape - portrait),
        mean_r=90.0,
        mean_g=100.0,
        mean_b=110.0,
        mean_luminance=lum,
        dominant_camera="NO_EXIF_CAMERA" if "CAMERA_OUTLIER" in tags else "samsung SM-M315F",
        exif_cameras=("NO_EXIF_CAMERA",) if "CAMERA_OUTLIER" in tags else ("samsung SM-M315F",),
        domain_tags=tags,
    )


class PrepareSolnetMacroDatasetTests(unittest.TestCase):
    def test_300s_macro_grouping_merges_sub5min_pauses_and_keeps_clusters_whole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "extracted"
            # Two captures 210s apart (merged at 300s, split at 60s), third capture 600s later,
            # plus a 4th capture linked by cluster ID across an hour gap.
            img1 = src / "clean" / "20210917_100000_a.jpg"
            img2 = src / "clean" / "20210917_100330_b.jpg"  # +210s
            img3 = src / "clean" / "20210917_101500_c.jpg"  # +690s
            img4 = src / "clean" / "20210917_113000_d.jpg"  # linked via CLUSTER_X to img1
            dirty1 = src / "dirty" / "20210917_120000_e.jpg"

            for i, p in enumerate((img1, img2, img3, img4, dirty1)):
                _save_textured_jpeg(p, (120, 90), (80, 100, 120), variant=i)

            clusters_csv = root / "duplicate_clusters.csv"
            exclusions_csv = root / "duplicate_exclusions.csv"
            _write_csv(
                clusters_csv,
                ["cluster_id", "image_path", "role", "review_required", "review_reasons"],
                [
                    {
                        "cluster_id": "CLUSTER_X",
                        "image_path": str(img1),
                        "role": "REPRESENTATIVE",
                        "review_required": "True",
                        "review_reasons": "VISUAL_CONTENT_DIVERGENCE",
                    },
                    {
                        "cluster_id": "CLUSTER_X",
                        "image_path": str(img4),
                        "role": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                        "review_reasons": "VISUAL_CONTENT_DIVERGENCE",
                    },
                ],
            )
            _write_csv(
                exclusions_csv,
                ["cluster_id", "image_path", "exclusion_action", "review_required"],
                [
                    {
                        "cluster_id": "CLUSTER_X",
                        "image_path": str(img1),
                        "exclusion_action": "KEEP",
                        "review_required": "True",
                    },
                    {
                        "cluster_id": "CLUSTER_X",
                        "image_path": str(img4),
                        "exclusion_action": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                    },
                ],
            )

            entries = collect_solnet_entries(src, clusters_csv, exclusions_csv)
            retained = [e for e in entries if e.included]
            macros = build_macro_sessions(retained, session_gap_seconds=MACRO_SESSION_GAP_SECONDS)

            clean_ms = macros["clean"]
            self.assertEqual(len(clean_ms), 2)
            self.assertEqual(clean_ms[0][0], "clean_MS_01")
            self.assertEqual({m.source_path.name for m in clean_ms[0][1]}, {
                "20210917_100000_a.jpg",
                "20210917_100330_b.jpg",
                "20210917_113000_d.jpg",
            })
            self.assertEqual(clean_ms[1][0], "clean_MS_02")
            self.assertEqual([m.source_path.name for m in clean_ms[1][1]], ["20210917_101500_c.jpg"])

    def test_explicit_exact_source_duplicate_exclusion_preserves_distinct_twins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "extracted"
            rep = src / "clean" / "20210922_094833_1_11zon.jpg"
            dup = src / "clean" / "20210922_094833_7_11zon.jpg"
            distinct_hold = src / "clean" / "20210922_094900_9_11zon.jpg"
            dirty_img = src / "dirty" / "20210916_130000_x.jpg"

            _save_textured_jpeg(rep, (120, 160), (95, 110, 130), variant=1)
            shutil.copy2(rep, dup)
            _save_textured_jpeg(distinct_hold, (120, 160), (95, 110, 130), variant=2)
            _save_textured_jpeg(dirty_img, (160, 120), (105, 100, 90), variant=3)

            clusters_csv = root / "duplicate_clusters.csv"
            exclusions_csv = root / "duplicate_exclusions.csv"
            _write_csv(
                clusters_csv,
                ["cluster_id", "image_path", "role", "review_required", "review_reasons"],
                [
                    {
                        "cluster_id": "CLUSTER_053",
                        "image_path": str(rep),
                        "role": "REPRESENTATIVE",
                        "review_required": "True",
                        "review_reasons": "VISUAL_CONTENT_DIVERGENCE",
                    },
                    {
                        "cluster_id": "CLUSTER_053",
                        "image_path": str(dup),
                        "role": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                        "review_reasons": "VISUAL_CONTENT_DIVERGENCE",
                    },
                    {
                        "cluster_id": "CLUSTER_053",
                        "image_path": str(distinct_hold),
                        "role": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                        "review_reasons": "VISUAL_CONTENT_DIVERGENCE",
                    },
                ],
            )
            _write_csv(
                exclusions_csv,
                ["cluster_id", "image_path", "exclusion_action", "review_required"],
                [
                    {
                        "cluster_id": "CLUSTER_053",
                        "image_path": str(rep),
                        "exclusion_action": "KEEP",
                        "review_required": "True",
                    },
                    {
                        "cluster_id": "CLUSTER_053",
                        "image_path": str(dup),
                        "exclusion_action": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                    },
                    {
                        "cluster_id": "CLUSTER_053",
                        "image_path": str(distinct_hold),
                        "exclusion_action": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                    },
                ],
            )

            entries = collect_solnet_entries(src, clusters_csv, exclusions_csv)
            updated, explicit = deduplicate_exact_source_clusters(entries)
            by_name = {e.source_path.name: e for e in updated}

            self.assertEqual(len(explicit), 1)
            self.assertEqual(explicit[0].cluster_id, "CLUSTER_053")
            self.assertEqual(explicit[0].excluded_path.name, "20210922_094833_7_11zon.jpg")
            self.assertEqual(explicit[0].kept_twin_path.name, "20210922_094833_1_11zon.jpg")
            self.assertEqual(explicit[0].sha256, by_name[rep.name].sha256)

            self.assertTrue(by_name[rep.name].included)
            self.assertFalse(by_name[dup.name].included)
            self.assertEqual(by_name[dup.name].inclusion_status, "EXCLUDED_EXACT_SOURCE_DUPLICATE")
            self.assertTrue(by_name[distinct_hold.name].included)

    def test_diversity_aware_split_and_groupkfold_plan(self) -> None:
        profiles = {
            "clean": [
                _make_profile("clean_MS_01", "clean", 94, 29, 65),
                _make_profile("clean_MS_02", "clean", 161, 126, 35),
                _make_profile(
                    "clean_MS_03",
                    "clean",
                    59,
                    2,
                    57,
                    lum=120.0,
                    tags=("BLUE_CAST_SKY_DOMAIN", "PORTRAIT_DOMINANT"),
                ),
                _make_profile("clean_MS_04", "clean", 298, 116, 182),
                _make_profile(
                    "clean_MS_05",
                    "clean",
                    39,
                    5,
                    34,
                    lum=54.0,
                    tags=("LOW_LIGHT_DOMAIN", "CAMERA_OUTLIER", "PORTRAIT_DOMINANT"),
                ),
            ],
            "dirty": [
                _make_profile("dirty_MS_01", "dirty", 24, 9, 15),
                _make_profile("dirty_MS_02", "dirty", 228, 212, 16, tags=("LANDSCAPE_DOMINANT",)),
                _make_profile(
                    "dirty_MS_03",
                    "dirty",
                    44,
                    18,
                    26,
                    lum=64.0,
                    tags=("LOW_LIGHT_DOMAIN", "BLUE_CAST_SKY_DOMAIN"),
                ),
                _make_profile("dirty_MS_04", "dirty", 102, 30, 72),
                _make_profile("dirty_MS_05", "dirty", 40, 23, 17),
            ],
        }

        ms_to_split, _ = assign_macro_sessions_to_splits(profiles)
        for cls in ("clean", "dirty"):
            split_counts = {
                s: sum(1 for p in profiles[cls] if ms_to_split[p.macro_session_id] == s)
                for s in ("train", "validation", "test")
            }
            self.assertGreaterEqual(split_counts["train"], 2)
            self.assertGreaterEqual(split_counts["validation"], 2)
            self.assertGreaterEqual(split_counts["test"], 1)

        # Clean unusual sessions spread across train & val (not isolated in test); dusk dirty in train
        self.assertEqual(ms_to_split["clean_MS_03"], "train")
        self.assertEqual(ms_to_split["clean_MS_05"], "validation")
        self.assertEqual(ms_to_split["clean_MS_02"], "test")
        self.assertEqual(ms_to_split["dirty_MS_03"], "train")
        self.assertEqual(ms_to_split["dirty_MS_04"], "test")

        folds = build_groupkfold_plan(profiles, n_folds=5)
        self.assertEqual(len(folds), 5)
        seen_clean_eval: list[str] = []
        seen_dirty_eval: list[str] = []
        for f in folds:
            self.assertTrue(f.both_classes_in_eval)
            self.assertTrue(f.both_classes_in_train)
            self.assertFalse(set(f.eval_clean_sessions) & set(f.train_clean_sessions))
            self.assertFalse(set(f.eval_dirty_sessions) & set(f.train_dirty_sessions))
            seen_clean_eval.extend(f.eval_clean_sessions)
            seen_dirty_eval.extend(f.eval_dirty_sessions)

        self.assertEqual(sorted(seen_clean_eval), [f"clean_MS_0{i}" for i in range(1, 6)])
        self.assertEqual(sorted(seen_dirty_eval), [f"dirty_MS_0{i}" for i in range(1, 6)])

    def test_end_to_end_macro_preparation_generates_isolated_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "downloads" / "solnet" / "extracted"
            out = root / "processed_solnet_macro"
            clusters_csv = root / "reports" / "duplicate_clusters.csv"
            exclusions_csv = root / "reports" / "duplicate_exclusions.csv"

            # Build 5 clean sessions & 5 dirty sessions (separated by >= 1 hour gaps)
            # plus 1 audit EXCLUDE_DUPLICATE and 1 exact-source cluster twin.
            cluster_rows: list[dict[str, object]] = []
            excl_rows: list[dict[str, object]] = []
            variant = 0

            # Clean: 5 timestamps spaced 1 hour apart, with normal + dark + portrait blue sessions
            clean_specs = [
                ("20210917_1000", (80, 100, 110), (160, 120), "samsung", "SM-M315F", 2),
                ("20210918_1000", (85, 105, 115), (160, 120), "samsung", "SM-M315F", 2),
                ("20210919_1000", (85, 125, 160), (120, 160), "samsung", "SM-M315F", 2),  # blue/portrait
                ("20210920_1000", (90, 105, 115), (160, 120), "samsung", "SM-M315F", 3),
                ("20210921_1000", (35, 42, 48), (120, 160), "", "", 2),  # dark + camera outlier
            ]
            clean_files_s3: list[Path] = []
            for s_idx, (prefix, rgb, size, mk, md, n_imgs) in enumerate(clean_specs):
                for j in range(n_imgs):
                    p = src / "clean" / f"{prefix}{10 + j * 10:02d}_c{s_idx}_{j}.jpg"
                    _save_textured_jpeg(p, size, rgb, variant=variant, camera_make=mk, camera_model=md)
                    variant += 1
                    if s_idx == 3:
                        clean_files_s3.append(p)

            # Add an exact-source review twin inside session 3 and an EXCLUDE_DUPLICATE inside session 0
            rep_c = clean_files_s3[0]
            exact_dup_c = src / "clean" / "20210920_100050_exact_dup.jpg"
            shutil.copy2(rep_c, exact_dup_c)

            clean_s0_first = sorted((src / "clean").glob("20210917_*.jpg"))[0]
            audit_excl_c = src / "clean" / "20210917_100025_audit_dup.jpg"
            shutil.copy2(clean_s0_first, audit_excl_c)

            cluster_rows.extend(
                [
                    {
                        "cluster_id": "CLUSTER_T1",
                        "image_path": str(rep_c),
                        "role": "REPRESENTATIVE",
                        "review_required": "True",
                        "review_reasons": "VISUAL_CONTENT_DIVERGENCE",
                    },
                    {
                        "cluster_id": "CLUSTER_T1",
                        "image_path": str(exact_dup_c),
                        "role": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                        "review_reasons": "VISUAL_CONTENT_DIVERGENCE",
                    },
                    {
                        "cluster_id": "CLUSTER_T2",
                        "image_path": str(clean_s0_first),
                        "role": "REPRESENTATIVE",
                        "review_required": "False",
                        "review_reasons": "",
                    },
                    {
                        "cluster_id": "CLUSTER_T2",
                        "image_path": str(audit_excl_c),
                        "role": "DUPLICATE",
                        "review_required": "False",
                        "review_reasons": "",
                    },
                ]
            )
            excl_rows.extend(
                [
                    {
                        "cluster_id": "CLUSTER_T1",
                        "image_path": str(rep_c),
                        "exclusion_action": "KEEP",
                        "review_required": "True",
                    },
                    {
                        "cluster_id": "CLUSTER_T1",
                        "image_path": str(exact_dup_c),
                        "exclusion_action": "HOLD_FOR_REVIEW",
                        "review_required": "True",
                    },
                    {
                        "cluster_id": "CLUSTER_T2",
                        "image_path": str(clean_s0_first),
                        "exclusion_action": "KEEP",
                        "review_required": "False",
                    },
                    {
                        "cluster_id": "CLUSTER_T2",
                        "image_path": str(audit_excl_c),
                        "exclusion_action": "EXCLUDE_DUPLICATE",
                        "review_required": "False",
                    },
                ]
            )

            # Dirty: 5 timestamps 1 hour apart including dark dusk session
            dirty_specs = [
                ("20210916_0900", (95, 105, 110), (160, 120), 2),
                ("20210916_1300", (105, 110, 115), (160, 120), 4),
                ("20210916_1800", (32, 65, 92), (120, 160), 2),  # dark + blue cast
                ("20210917_1000", (90, 100, 115), (120, 160), 3),
                ("20210917_1500", (100, 115, 125), (160, 120), 2),
            ]
            for s_idx, (prefix, rgb, size, n_imgs) in enumerate(dirty_specs):
                for j in range(n_imgs):
                    p = src / "dirty" / f"{prefix}{10 + j * 10:02d}_d{s_idx}_{j}.jpg"
                    _save_textured_jpeg(p, size, rgb, variant=variant)
                    variant += 1

            _write_csv(
                clusters_csv,
                ["cluster_id", "image_path", "role", "review_required", "review_reasons"],
                cluster_rows,
            )
            _write_csv(
                exclusions_csv,
                ["cluster_id", "image_path", "exclusion_action", "review_required"],
                excl_rows,
            )

            summary = run_macro_preparation(
                input_dir=src,
                clusters_csv=clusters_csv,
                exclusions_csv=exclusions_csv,
                output_dir=out,
            )

            self.assertEqual(summary.total_source_images, 26)
            self.assertEqual(summary.audit_excluded_images, 1)
            self.assertEqual(summary.explicit_exact_excluded_images, 1)
            self.assertEqual(summary.retained_images, 24)
            self.assertEqual(summary.retained_by_class, {"clean": 11, "dirty": 13})
            self.assertEqual(summary.macro_session_counts_by_class, {"clean": 5, "dirty": 5})

            expected_files = [
                "solnet_macro_manifest.csv",
                "macro_sessions.csv",
                "explicit_duplicate_exclusions.csv",
                "split_class_distribution.csv",
                "split_quality_report.csv",
                "macro_session_groupkfold_plan.csv",
                "preparation_summary.txt",
            ]
            for fname in expected_files:
                self.assertTrue((out / fname).exists(), f"Missing report file: {fname}")

            with (out / "split_quality_report.csv").open("r", encoding="utf-8-sig") as handle:
                q_rows = list(csv.DictReader(handle))
            self.assertEqual(len(q_rows), 6)
            for q_row in q_rows:
                self.assertEqual(q_row["all_processed_readable"], "True")
                self.assertEqual(q_row["all_exact_224x224"], "True")
                self.assertEqual(q_row["unique_source_sha256"], q_row["image_count"])
                self.assertEqual(q_row["unique_processed_sha256"], q_row["image_count"])


if __name__ == "__main__":
    unittest.main()
