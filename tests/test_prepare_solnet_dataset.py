"""Tests for SolNet group-aware dataset preparation and aspect-preserving resize."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.scripts.prepare_solnet_dataset import (
    LETTERBOX_PAD_RGB,
    TARGET_SIZE,
    letterbox_resize_image,
    run_preparation,
)


def _save_jpeg(path: Path, size: tuple[int, int], color: tuple[int, int, int], orient: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    # Add asymmetric textured stripe so Laplacian blur & orientation checks are non-trivial
    arr[: max(2, h // 4), : max(2, w // 2)] = (240, 200, 40)
    im = Image.fromarray(arr, mode="RGB")
    if orient != 1:
        exif = im.getexif()
        exif[274] = orient
        im.save(path, format="JPEG", quality=95, exif=exif)
    else:
        im.save(path, format="JPEG", quality=95)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class PrepareSolnetDatasetTests(unittest.TestCase):

    def test_letterbox_resize_preserves_aspect_ratio_and_exif(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Raw 400x200 with EXIF orientation 6 (90 deg CW -> upright 200x400 portrait)
            src = Path(tmp) / "portrait_exif.jpg"
            _save_jpeg(src, (400, 200), (20, 120, 180), orient=6)
            with Image.open(src) as im:
                canvas, ow, oh, rw, rh, scale, pl, pt, pr, pb = letterbox_resize_image(im)

            self.assertEqual(canvas.size, TARGET_SIZE)
            self.assertEqual((ow, oh), (200, 400))
            self.assertEqual((rw, rh), (112, 224))
            self.assertAlmostEqual(scale, 224 / 400, places=5)
            self.assertEqual((pl, pt, pr, pb), (56, 0, 56, 0))
            # Left/right bars must match letterbox pad color
            self.assertEqual(canvas.getpixel((5, 100)), LETTERBOX_PAD_RGB)
            self.assertEqual(canvas.getpixel((218, 100)), LETTERBOX_PAD_RGB)

    def test_retains_review_holds_excludes_only_confirmed_and_keeps_groups_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            input_dir = base / "downloads" / "solnet" / "extracted"
            clean_dir = input_dir / "clean_archive" / "clean"
            dirty_dir = input_dir / "dirty_archive" / "dirty"
            output_dir = base / "processed_solnet"
            clusters_csv = base / "reports" / "duplicate_clusters.csv"
            exclusions_csv = base / "reports" / "duplicate_exclusions.csv"

            # Create 14 clean images across separated timestamp windows (>60s)
            # including one clean duplicate cluster (2 imgs -> 1 excluded)
            # and one review-required cluster spanning 20s (2 imgs -> BOTH retained, same split)
            c_cluster_rep = clean_dir / "20210917_100000.jpg"
            c_cluster_dup = clean_dir / "20210917_100000_1_11zon.jpg"
            c_rev_rep = clean_dir / "20210917_100010.jpg"
            c_rev_hold = clean_dir / "20210917_100030(0).jpg"
            _save_jpeg(c_cluster_rep, (400, 300), (30, 80, 140))
            _save_jpeg(c_cluster_dup, (400, 300), (30, 80, 140))
            _save_jpeg(c_rev_rep, (400, 300), (60, 90, 150))
            _save_jpeg(c_rev_hold, (300, 400), (70, 100, 160))

            clean_singles = [
                clean_dir / "20210917_101000.jpg",
                clean_dir / "20210917_101020.jpg",  # consecutive <=60s with 101000
                clean_dir / "20210917_102000.jpg",
                clean_dir / "20210917_102010.jpg",  # consecutive <=60s with 102000
                clean_dir / "20210917_103000.jpg",
                clean_dir / "20210917_104000.jpg",
                clean_dir / "20210917_105000.jpg",
                clean_dir / "20210917_110000.jpg",
                clean_dir / "20210917_111000.jpg",
                clean_dir / "20210917_112000.jpg",
            ]
            for idx, p in enumerate(clean_singles):
                _save_jpeg(p, (400, 300), (40 + idx, 90, 130))

            # Create 9 dirty images across separated sessions + 1 EXCLUDE_DUPLICATE
            d_cluster_rep = dirty_dir / "20210916_090000.jpg"
            d_cluster_dup = dirty_dir / "20210916_090000_2_11zon.jpg"
            _save_jpeg(d_cluster_rep, (400, 300), (120, 70, 50))
            _save_jpeg(d_cluster_dup, (400, 300), (120, 70, 50))
            dirty_singles = [
                dirty_dir / "20210916_091000.jpg",
                dirty_dir / "20210916_091015.jpg",  # same <=60s group
                dirty_dir / "20210916_092000.jpg",
                dirty_dir / "20210916_093000.jpg",
                dirty_dir / "20210916_094000.jpg",
                dirty_dir / "20210916_095000.jpg",
                dirty_dir / "20210916_100000.jpg",
            ]
            for idx, p in enumerate(dirty_singles):
                _save_jpeg(p, (300, 400), (140, 80 + idx, 50))

            cluster_fields = ["cluster_id", "image_path", "role", "review_required", "review_reasons"]
            exclusion_fields = ["cluster_id", "image_path", "exclusion_action", "review_required"]

            _write_csv(
                clusters_csv,
                cluster_fields,
                [
                    {"cluster_id": "CLUSTER_001", "image_path": str(c_cluster_rep.resolve()), "role": "REPRESENTATIVE", "review_required": "False", "review_reasons": ""},
                    {"cluster_id": "CLUSTER_001", "image_path": str(c_cluster_dup.resolve()), "role": "DUPLICATE_CANDIDATE", "review_required": "False", "review_reasons": ""},
                    {"cluster_id": "CLUSTER_002", "image_path": str(c_rev_rep.resolve()), "role": "REPRESENTATIVE", "review_required": "True", "review_reasons": "MULTIPLE_TIMESTAMPS"},
                    {"cluster_id": "CLUSTER_002", "image_path": str(c_rev_hold.resolve()), "role": "DUPLICATE_CANDIDATE", "review_required": "True", "review_reasons": "MULTIPLE_TIMESTAMPS"},
                    {"cluster_id": "CLUSTER_003", "image_path": str(d_cluster_rep.resolve()), "role": "REPRESENTATIVE", "review_required": "False", "review_reasons": ""},
                    {"cluster_id": "CLUSTER_003", "image_path": str(d_cluster_dup.resolve()), "role": "DUPLICATE_CANDIDATE", "review_required": "False", "review_reasons": ""},
                ],
            )
            _write_csv(
                exclusions_csv,
                exclusion_fields,
                [
                    {"cluster_id": "CLUSTER_001", "image_path": str(c_cluster_dup.resolve()), "exclusion_action": "EXCLUDE_DUPLICATE", "review_required": "False"},
                    {"cluster_id": "CLUSTER_002", "image_path": str(c_rev_hold.resolve()), "exclusion_action": "HOLD_FOR_REVIEW", "review_required": "True"},
                    {"cluster_id": "CLUSTER_003", "image_path": str(d_cluster_dup.resolve()), "exclusion_action": "EXCLUDE_DUPLICATE", "review_required": "False"},
                ],
            )

            before_sizes = {str(p.resolve()): p.stat().st_size for p in input_dir.rglob("*.jpg")}

            summary = run_preparation(
                input_dir=input_dir,
                clusters_csv=clusters_csv,
                exclusions_csv=exclusions_csv,
                output_dir=output_dir,
            )

            # Original files untouched and not resized in place
            after_sizes = {str(p.resolve()): p.stat().st_size for p in input_dir.rglob("*.jpg")}
            self.assertEqual(before_sizes, after_sizes)
            with Image.open(c_cluster_rep) as orig_im:
                self.assertEqual(orig_im.size, (400, 300))

            # Total 23 -> 2 excluded (1 clean, 1 dirty), 21 retained (13 clean, 8 dirty)
            self.assertEqual(summary.total_source_images, 23)
            self.assertEqual(summary.excluded_images, 2)
            self.assertEqual(summary.retained_images, 21)
            self.assertEqual(summary.retained_by_class, {"clean": 13, "dirty": 8})
            self.assertEqual(summary.review_cluster_images_retained, 2)
            self.assertEqual(summary.review_hold_images_retained, 1)

            # Manifest verification
            manifest_path = output_dir / "solnet_manifest.csv"
            with manifest_path.open(encoding="utf-8-sig") as handle:
                manifest = list(csv.DictReader(handle))
            self.assertEqual(len(manifest), 23)

            by_src = {r["image_path"]: r for r in manifest}
            self.assertEqual(by_src[str(c_cluster_dup.resolve())]["inclusion_status"], "EXCLUDED_DUPLICATE")
            self.assertEqual(by_src[str(c_cluster_dup.resolve())]["included_in_processed"], "False")
            self.assertEqual(by_src[str(d_cluster_dup.resolve())]["inclusion_status"], "EXCLUDED_DUPLICATE")
            self.assertEqual(by_src[str(c_rev_hold.resolve())]["inclusion_status"], "INCLUDED_REVIEW_HOLD")
            self.assertEqual(by_src[str(c_rev_hold.resolve())]["included_in_processed"], "True")

            # Review cluster and consecutive pairs must share exact split & group_id
            self.assertEqual(
                by_src[str(c_rev_rep.resolve())]["split"],
                by_src[str(c_rev_hold.resolve())]["split"],
            )
            self.assertEqual(
                by_src[str(clean_singles[0].resolve())]["group_id"],
                by_src[str(clean_singles[1].resolve())]["group_id"],
            )
            self.assertEqual(
                by_src[str(dirty_singles[0].resolve())]["split"],
                by_src[str(dirty_singles[1].resolve())]["split"],
            )

            # Only clean/dirty directories exist in processed splits (never damaged)
            for split_name in ("train", "validation", "test"):
                dirs = sorted(p.name for p in (output_dir / split_name).iterdir() if p.is_dir())
                self.assertEqual(dirs, ["clean", "dirty"])

            # All saved processed files are 224x224
            saved_imgs = list(output_dir.rglob("*.jpg"))
            self.assertEqual(len(saved_imgs), 21)
            for out_img in saved_imgs:
                with Image.open(out_img) as im:
                    self.assertEqual(im.size, (224, 224))

    def test_heuristic_splitter_large_group_count_and_damaged_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            input_dir = base / "extracted"
            clusters_csv = base / "clusters.csv"
            exclusions_csv = base / "exclusions.csv"

            # >18 independent timestamp groups triggers heuristic group splitter
            for i in range(22):
                hour = 8 + i // 6
                minute = (i % 6) * 10
                _save_jpeg(input_dir / "clean_archive" / "clean" / f"20210917_{hour:02d}{minute:02d}00.jpg", (260, 200), (50, 90, 120))
                _save_jpeg(input_dir / "dirty_archive" / "dirty" / f"20210916_{hour:02d}{minute:02d}00.jpg", (260, 200), (140, 80, 60))

            _write_csv(clusters_csv, ["cluster_id", "image_path", "role", "review_required", "review_reasons"], [])
            _write_csv(exclusions_csv, ["cluster_id", "image_path", "exclusion_action", "review_required"], [])

            summary = run_preparation(
                input_dir=input_dir,
                clusters_csv=clusters_csv,
                exclusions_csv=exclusions_csv,
                output_dir=base / "processed_solnet",
            )
            self.assertEqual(summary.retained_images, 44)
            self.assertEqual(summary.group_counts_by_class, {"clean": 22, "dirty": 22})
            for split_name in ("train", "validation", "test"):
                self.assertGreater(summary.split_counts[split_name]["clean"], 0)
                self.assertGreater(summary.split_counts[split_name]["dirty"], 0)

            # Unexpected 'damaged' class directory must be rejected
            _save_jpeg(input_dir / "damaged" / "bad.jpg", (260, 200), (200, 30, 30))
            with self.assertRaises(ValueError):
                run_preparation(
                    input_dir=input_dir,
                    clusters_csv=clusters_csv,
                    exclusions_csv=exclusions_csv,
                    output_dir=base / "processed_solnet",
                )


if __name__ == "__main__":
    unittest.main()
