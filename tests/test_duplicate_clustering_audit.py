"""Tests for the SolNet connected duplicate-clustering audit."""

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

from ml.config import get_paths
from ml.scripts.audit_solnet_duplicates import run_audit


def _save_solid_pattern(path: Path, size: tuple[int, int], seed: int, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    img = Image.fromarray(grid, mode="RGB").resize(size, Image.Resampling.BILINEAR)
    img.save(path, format="JPEG", quality=quality)


def _save_gradient_pattern(path: Path, size: tuple[int, int], shift: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    r = ((x + shift) % 256).astype(np.uint8) * np.ones((h, 1), dtype=np.uint8)
    g = ((y + shift) % 256).astype(np.uint8) * np.ones((1, w), dtype=np.uint8)
    b = (((x + y) * 0.5) % 256).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


def _write_phash_csv(csv_path: Path, rows: list[tuple[Path, str, Path, str, int, bool]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_1",
                "label_1",
                "image_2",
                "label_2",
                "hamming_distance",
                "cross_class",
            ],
        )
        writer.writeheader()
        for img1, l1, img2, l2, dist, cc in rows:
            writer.writerow(
                {
                    "image_1": str(img1),
                    "label_1": l1,
                    "image_2": str(img2),
                    "label_2": l2,
                    "hamming_distance": dist,
                    "cross_class": str(cc),
                }
            )


class DuplicateClusteringAuditTests(unittest.TestCase):

    def test_clusters_collapse_cliques_merge_sha256_and_flag_reviews(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            input_dir = base / "downloads" / "solnet" / "extracted"
            clean_dir = input_dir / "clean_archive" / "clean"
            dirty_dir = input_dir / "dirty_archive" / "dirty"
            reports_dir = base / "reports"
            phash_csv = reports_dir / "solnet_phash_pairs.csv"

            # Cluster 1 (clean): 3-image clique at d=0 (orig + (1) copy + _11zon recompress)
            # Only 1 representative should remain; 3 pairs must collapse to 1 cluster, not 3.
            c1_orig = clean_dir / "20210917_151412.jpg"
            c1_copy = clean_dir / "20210917_151412(1).jpg"
            c1_11z = clean_dir / "20210917_151412_14_11zon.jpg"
            _save_solid_pattern(c1_orig, (160, 120), seed=10, quality=98)
            c1_copy.write_bytes(c1_orig.read_bytes())  # exact SHA-256 copy
            _save_solid_pattern(c1_11z, (160, 120), seed=10, quality=70)

            # Cluster 2 (dirty): transitive chain D1-D2 and D2-D3 with missing D1-D3 edge,
            # plus an exact SHA-256 twin D4 NOT listed in the CSV at all.
            d_orig = dirty_dir / "20210916_130401.jpg"
            d_11z_a = dirty_dir / "20210916_130401_1_11zon.jpg"
            d_11z_b = dirty_dir / "20210916_130401_1_11zon_2_11zon.jpg"
            d_sha_unlisted = dirty_dir / "20210916_130401(1).jpg"
            _save_solid_pattern(d_orig, (160, 120), seed=25, quality=96)
            _save_solid_pattern(d_11z_a, (160, 120), seed=25, quality=85)
            _save_solid_pattern(d_11z_b, (160, 120), seed=25, quality=72)
            d_sha_unlisted.write_bytes(d_orig.read_bytes())

            # Cluster 3 (clean, REVIEW_REQUIRED): different timestamps & different aspect ratio/content
            r1 = clean_dir / "20210922_094803.jpg"
            r2 = clean_dir / "20210922_094832(0).jpg"
            _save_gradient_pattern(r1, (160, 120), shift=0)
            _save_gradient_pattern(r2, (120, 160), shift=80)

            # Cluster 4 (cross_class, REVIEW_REQUIRED): clean vs dirty false edge
            x_clean = clean_dir / "20210923_100000.jpg"
            x_dirty = dirty_dir / "20210923_100005.jpg"
            _save_solid_pattern(x_clean, (160, 120), seed=99, quality=95)
            _save_solid_pattern(x_dirty, (140, 120), seed=99, quality=90)

            # Isolated singletons (must not appear as duplicate clusters)
            s1 = clean_dir / "20210924_111111.jpg"
            s2 = dirty_dir / "20210924_222222.jpg"
            _save_solid_pattern(s1, (160, 120), seed=200)
            _save_solid_pattern(s2, (160, 120), seed=300)

            _write_phash_csv(
                phash_csv,
                [
                    (c1_orig, "clean", c1_copy, "clean", 0, False),
                    (c1_orig, "clean", c1_11z, "clean", 0, False),
                    (c1_copy, "clean", c1_11z, "clean", 0, False),
                    (d_orig, "dirty", d_11z_a, "dirty", 0, False),
                    (d_11z_a, "dirty", d_11z_b, "dirty", 2, False),
                    (r1, "clean", r2, "clean", 4, False),
                    (x_clean, "clean", x_dirty, "dirty", 2, True),
                ],
            )

            before_files = {
                str(p): (p.stat().st_size, p.read_bytes())
                for p in sorted(input_dir.rglob("*.jpg"))
            }

            summary = run_audit(
                input_dir=input_dir,
                phash_csv_path=phash_csv,
                output_dir=reports_dir,
            )

            # Original files must remain completely untouched
            after_files = {
                str(p): (p.stat().st_size, p.read_bytes())
                for p in sorted(input_dir.rglob("*.jpg"))
            }
            self.assertEqual(before_files, after_files)

            self.assertEqual(summary.total_images, 13)
            self.assertEqual(summary.singleton_images, 2)
            self.assertEqual(summary.cluster_count, 4)
            self.assertEqual(summary.clustered_images, 11)
            self.assertEqual(summary.unique_images, 6)  # 2 singletons + 4 reps
            self.assertEqual(summary.suggested_exclusions, 7)  # 11 - 4
            self.assertEqual(summary.safe_exclusions, 5)  # 2 in Cluster1 + 3 in Cluster2
            self.assertEqual(summary.review_held_exclusions, 2)  # 1 in Cluster3 + 1 in Cluster4
            self.assertEqual(summary.review_required_clusters, 2)
            self.assertEqual(summary.review_required_images, 4)  # r1, r2, x_clean, x_dirty
            self.assertEqual(summary.sha256_duplicate_groups, 2)
            self.assertEqual(summary.sha256_extra_copies, 2)

            clusters_csv = reports_dir / "duplicate_clusters.csv"
            exclusions_csv = reports_dir / "duplicate_exclusions.csv"
            summary_txt = reports_dir / "duplicate_audit_summary.txt"
            self.assertTrue(clusters_csv.exists())
            self.assertTrue(exclusions_csv.exists())
            self.assertTrue(summary_txt.exists())

            with clusters_csv.open(encoding="utf-8-sig") as handle:
                cluster_rows = list(csv.DictReader(handle))
            with exclusions_csv.open(encoding="utf-8-sig") as handle:
                exclusion_rows = list(csv.DictReader(handle))
            self.assertEqual(len(cluster_rows), 11)
            self.assertEqual(len(exclusion_rows), 7)

            # Check representative choices: c1_orig and d_orig
            reps = {
                r["cluster_id"]: r["image_path"]
                for r in cluster_rows
                if r["is_representative"] == "True"
            }
            self.assertIn(str(c1_orig.resolve()), reps.values())
            self.assertIn(str(d_orig.resolve()), reps.values())

            # Transitive node d_11z_b and unlisted SHA twin must be inside d_orig's cluster
            d_cid = next(r["cluster_id"] for r in cluster_rows if r["image_path"] == str(d_orig.resolve()))
            d_members = {r["image_path"]: r for r in cluster_rows if r["cluster_id"] == d_cid}
            self.assertEqual(len(d_members), 4)
            self.assertEqual(d_members[str(d_11z_b.resolve())]["match_type"], "INDIRECT_COMPONENT")
            self.assertEqual(d_members[str(d_sha_unlisted.resolve())]["match_type"], "SHA256_EXACT")

            # Review reasons populated cleanly
            r_row = next(r for r in cluster_rows if r["image_path"] == str(r1.resolve()))
            self.assertEqual(r_row["review_required"], "True")
            self.assertIn("MULTIPLE_TIMESTAMPS", r_row["review_reasons"])
            self.assertIn("ORIENTATION_OR_ASPECT_MISMATCH", r_row["review_reasons"])
            self.assertIn("DIMENSION_MISMATCH", r_row["review_reasons"])

            x_row = next(r for r in cluster_rows if r["image_path"] == str(x_clean.resolve()))
            self.assertEqual(x_row["review_required"], "True")
            self.assertIn("CROSS_CLASS_CONFLICT", x_row["review_reasons"])

            summary_text = summary_txt.read_text(encoding="utf-8")
            self.assertIn("Total images                  : 13", summary_text)
            self.assertIn("Unique images (kept total)    : 6", summary_text)

    def test_empty_pairs_produces_header_valid_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            input_dir = base / "extracted"
            reports_dir = base / "reports"
            phash_csv = reports_dir / "solnet_phash_pairs.csv"

            img1 = input_dir / "clean_archive" / "clean" / "a.jpg"
            img2 = input_dir / "dirty_archive" / "dirty" / "b.jpg"
            _save_solid_pattern(img1, (100, 100), seed=1)
            _save_solid_pattern(img2, (100, 100), seed=2)
            _write_phash_csv(phash_csv, [])

            summary = run_audit(input_dir, phash_csv, reports_dir)
            self.assertEqual(summary.total_images, 2)
            self.assertEqual(summary.unique_images, 2)
            self.assertEqual(summary.cluster_count, 0)
            self.assertEqual(summary.suggested_exclusions, 0)
            self.assertEqual(summary.review_required_images, 0)

            with (reports_dir / "duplicate_clusters.csv").open(encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                header = next(reader)
                self.assertIn("cluster_id", header)
                self.assertEqual(list(reader), [])


if __name__ == "__main__":
    unittest.main()
