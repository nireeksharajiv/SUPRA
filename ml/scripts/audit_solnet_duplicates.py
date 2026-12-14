"""Connected-component duplicate-clustering audit for the SUPRA SolNet dataset.

Groups pHash pair candidates from ``solnet_phash_pairs.csv`` together with
SHA-256 exact duplicates into connected clusters, selects one representative
image per cluster, flags clusters with potential framing or content differences
for manual review, and writes read-only CSV and summary reports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sys
from typing import Iterable, Optional

import imagehash
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ORIENTATION_SWAP_TAGS = {5, 6, 7, 8}
THUMBNAIL_SIZE = (64, 64)
MAX_WORKERS = min(4, os.cpu_count() or 1)

# Thresholds tuned on full EXIF-normalized RGB decoding so lossless/recompressed
# variants pass while shifted burst shots, crops, and rotations flag for review.
ASPECT_RATIO_SPREAD_THRESHOLD = 1.01
VISUAL_MAE_REVIEW_THRESHOLD = 0.015
VISUAL_DHASH_REVIEW_THRESHOLD = 6
VISUAL_PHASH_REVIEW_THRESHOLD = 6

_TIMESTAMP_PREFIX_RE = re.compile(r"^(\d{8}_\d{6})")
_COPY_SUFFIX_RE = re.compile(r"\(\d+\)")

CLUSTER_FIELDNAMES = [
    "cluster_id",
    "cluster_size",
    "cluster_labels",
    "cross_class",
    "image_path",
    "relative_path",
    "label",
    "role",
    "is_representative",
    "suggested_representative",
    "suggested_action",
    "sha256",
    "sha256_group_id",
    "sha256_group_size",
    "same_sha256_as_rep",
    "match_type",
    "csv_hamming_to_rep",
    "min_cluster_hamming",
    "max_cluster_hamming",
    "max_cluster_exif_phash",
    "max_cluster_exif_dhash",
    "max_cluster_pixel_mae",
    "file_size_bytes",
    "width",
    "height",
    "aspect_ratio",
    "exif_orientation",
    "distinct_timestamps",
    "review_required",
    "review_reasons",
]

EXCLUSION_FIELDNAMES = [
    "cluster_id",
    "cluster_size",
    "image_path",
    "relative_path",
    "label",
    "suggested_representative",
    "representative_relative_path",
    "exclusion_action",
    "review_required",
    "review_reasons",
    "match_type",
    "same_sha256_as_rep",
    "csv_hamming_to_rep",
    "min_cluster_hamming",
    "max_cluster_hamming",
    "max_cluster_exif_phash",
    "max_cluster_exif_dhash",
    "max_cluster_pixel_mae",
    "file_size_bytes",
    "rep_file_size_bytes",
    "width",
    "height",
    "exif_orientation",
    "sha256",
    "sha256_group_id",
]


@dataclass(frozen=True)
class ImageRecord:
    """Immutable metadata for a single image file in the dataset."""

    key: str
    path: Path
    relative_path: str
    filename: str
    label: str
    file_size_bytes: int
    sha256: str
    width: int
    height: int
    aspect_ratio: float
    pixel_area: int
    exif_orientation: int
    readable: bool
    timestamp_key: str
    recompress_hops: int
    copy_suffix_count: int


@dataclass(frozen=True)
class PhashEdge:
    """Normalized undirected similarity edge loaded from the pHash pair CSV."""

    key_a: str
    key_b: str
    hamming_distance: int
    cross_class: bool


@dataclass
class ClusterVisualMetrics:
    """Visual comparison metrics across members within one cluster."""

    max_exif_phash: int = 0
    max_exif_dhash: int = 0
    max_pixel_mae: float = 0.0
    unreadable_count: int = 0


@dataclass(frozen=True)
class AuditSummary:
    """Aggregate audit counts written to summary report and returned to callers."""

    total_images: int
    singleton_images: int
    cluster_count: int
    clustered_images: int
    unique_images: int
    suggested_exclusions: int
    safe_exclusions: int
    review_held_exclusions: int
    review_required_clusters: int
    review_required_images: int
    unique_sha256_hashes: int
    sha256_duplicate_groups: int
    sha256_extra_copies: int
    csv_pair_rows: int
    csv_distance_zero_pairs: int
    class_counts: dict[str, int]
    cluster_size_distribution: dict[int, int]
    review_reason_cluster_counts: dict[str, int]
    review_reason_image_counts: dict[str, int]


class UnionFind:
    """Disjoint-set data structure with path compression and union by rank."""

    def __init__(self, keys: Iterable[str]) -> None:
        unique_keys = list(keys)
        self.parent = {key: key for key in unique_keys}
        self.rank = {key: 0 for key in unique_keys}

    def find(self, key: str) -> str:
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != root:
            nxt = self.parent[key]
            self.parent[key] = root
            key = nxt
        return root

    def union(self, key_a: str, key_b: str) -> None:
        root_a = self.find(key_a)
        root_b = self.find(key_b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def normalize_path_key(path: Path | str) -> str:
    """Return a canonical case-normalized key suitable for Windows path joins."""

    return os.path.normcase(os.path.normpath(str(Path(path).resolve())))


def calculate_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest without modifying or rewriting source files."""

    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _infer_label(
    image_path: Path,
    input_dir: Path,
    csv_labels: dict[str, str],
    key: str,
) -> str:
    rel_parts = [part.lower() for part in image_path.relative_to(input_dir).parts[:-1]]
    for part in rel_parts:
        if part in {"clean", "clean_archive"}:
            return "clean"
        if part in {"dirty", "dirty_archive", "dusty"}:
            return "dirty" if "dirty" in part else "dusty"
        if part == "damaged":
            return "damaged"
    if key in csv_labels and csv_labels[key]:
        return csv_labels[key]
    return image_path.parent.name


def _read_image_header(image_path: Path) -> tuple[int, int, int, bool]:
    """Read image dimensions and EXIF orientation via header inspection."""

    try:
        with Image.open(image_path) as image:
            raw_w, raw_h = image.size
            orientation = int(image.getexif().get(274, 1) or 1)
            width, height = (
                (raw_h, raw_w) if orientation in ORIENTATION_SWAP_TAGS else (raw_w, raw_h)
            )
            return int(width), int(height), orientation, True
    except (OSError, ValueError):
        return 0, 0, 1, False


def load_phash_pairs(
    phash_csv_path: Path,
) -> tuple[list[PhashEdge], dict[str, str], int, int]:
    """Load and deduplicate undirected edges from the existing pHash pair CSV."""

    if not phash_csv_path.exists():
        raise FileNotFoundError(f"pHash pair report not found: {phash_csv_path}")

    edge_map: dict[tuple[str, str], tuple[int, bool]] = {}
    csv_labels: dict[str, str] = {}
    total_rows = 0
    zero_distance_rows = 0

    with phash_csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "image_1",
            "label_1",
            "image_2",
            "label_2",
            "hamming_distance",
            "cross_class",
        }
        missing_cols = required - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(
                f"pHash CSV missing required columns {sorted(missing_cols)}: {phash_csv_path}"
            )

        for row in reader:
            total_rows += 1
            key_1 = normalize_path_key(row["image_1"])
            key_2 = normalize_path_key(row["image_2"])
            label_1 = row["label_1"].strip()
            label_2 = row["label_2"].strip()
            distance = int(row["hamming_distance"])
            cross_class = row["cross_class"].strip().lower() == "true" or (
                bool(label_1 and label_2 and label_1 != label_2)
            )
            if distance == 0:
                zero_distance_rows += 1

            csv_labels.setdefault(key_1, label_1)
            csv_labels.setdefault(key_2, label_2)
            if key_1 == key_2:
                continue

            pair = (key_1, key_2) if key_1 < key_2 else (key_2, key_1)
            if pair in edge_map:
                prev_dist, prev_cross = edge_map[pair]
                edge_map[pair] = (min(prev_dist, distance), prev_cross or cross_class)
            else:
                edge_map[pair] = (distance, cross_class)

    edges = [
        PhashEdge(
            key_a=pair[0],
            key_b=pair[1],
            hamming_distance=dist,
            cross_class=cross_class,
        )
        for pair, (dist, cross_class) in sorted(edge_map.items())
    ]
    return edges, csv_labels, total_rows, zero_distance_rows


def collect_image_inventory(
    input_dir: Path,
    csv_labels: dict[str, str],
) -> dict[str, ImageRecord]:
    """Scan extracted dataset directory and build read-only metadata inventory."""

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dataset directory not found: {input_dir}")

    image_paths = sorted(
        (
            path
            for path in input_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path.relative_to(input_dir)).lower(),
    )
    if not image_paths:
        raise RuntimeError(f"No valid images found under: {input_dir}")

    records: dict[str, ImageRecord] = {}
    for path in image_paths:
        resolved = path.resolve()
        key = normalize_path_key(resolved)
        rel_path = str(path.relative_to(input_dir))
        filename = path.name
        label = _infer_label(path, input_dir, csv_labels, key)
        size_bytes = path.stat().st_size
        sha256 = calculate_sha256(resolved)
        width, height, orientation, readable = _read_image_header(resolved)
        aspect_ratio = round(width / height, 4) if width > 0 and height > 0 else 0.0
        ts_match = _TIMESTAMP_PREFIX_RE.match(filename)

        records[key] = ImageRecord(
            key=key,
            path=resolved,
            relative_path=rel_path,
            filename=filename,
            label=label,
            file_size_bytes=size_bytes,
            sha256=sha256,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            pixel_area=width * height,
            exif_orientation=orientation,
            readable=readable,
            timestamp_key=ts_match.group(1) if ts_match else "",
            recompress_hops=filename.count("_11zon"),
            copy_suffix_count=len(_COPY_SUFFIX_RE.findall(path.stem)),
        )
    return records


def _decode_visual_signature(
    record: ImageRecord,
) -> tuple[str, Optional[imagehash.ImageHash], Optional[imagehash.ImageHash], Optional[np.ndarray]]:
    """Load one EXIF-normalized RGB thumbnail and perceptual hashes."""

    try:
        with Image.open(record.path) as image:
            transposed = ImageOps.exif_transpose(image).convert("RGB")
            phash_val = imagehash.phash(transposed)
            dhash_val = imagehash.dhash(transposed)
            thumb = np.asarray(
                transposed.resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            return record.key, phash_val, dhash_val, thumb
    except (OSError, ValueError):
        return record.key, None, None, None


def compute_cluster_visual_metrics(
    clusters: list[list[str]],
    records: dict[str, ImageRecord],
) -> dict[int, ClusterVisualMetrics]:
    """Compute EXIF-normalized visual distance metrics inside heterogeneous clusters."""

    signatures: dict[
        str,
        tuple[Optional[imagehash.ImageHash], Optional[imagehash.ImageHash], Optional[np.ndarray]],
    ] = {}
    keys_to_decode: list[str] = []

    for members in clusters:
        unique_shas = {records[key].sha256 for key in members}
        if len(unique_shas) > 1:
            keys_to_decode.extend(members)

    unique_decode_records = [records[key] for key in sorted(set(keys_to_decode))]
    if unique_decode_records:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            for key, phash_val, dhash_val, thumb in pool.map(
                _decode_visual_signature,
                unique_decode_records,
            ):
                signatures[key] = (phash_val, dhash_val, thumb)

    metrics_by_idx: dict[int, ClusterVisualMetrics] = {}
    for idx, members in enumerate(clusters):
        unique_shas = {records[key].sha256 for key in members}
        if len(unique_shas) <= 1:
            metrics_by_idx[idx] = ClusterVisualMetrics()
            continue

        valid_keys = [key for key in members if signatures[key][2] is not None]
        unreadable = len(members) - len(valid_keys)
        max_ph = 0
        max_dh = 0
        max_mae = 0.0

        for i in range(len(valid_keys)):
            ph_i, dh_i, arr_i = signatures[valid_keys[i]]
            for j in range(i + 1, len(valid_keys)):
                ph_j, dh_j, arr_j = signatures[valid_keys[j]]
                if ph_i is not None and ph_j is not None:
                    max_ph = max(max_ph, int(ph_i - ph_j))
                if dh_i is not None and dh_j is not None:
                    max_dh = max(max_dh, int(dh_i - dh_j))
                mae = float(np.mean(np.abs(arr_i - arr_j)))
                if mae > max_mae:
                    max_mae = mae

        metrics_by_idx[idx] = ClusterVisualMetrics(
            max_exif_phash=max_ph,
            max_exif_dhash=max_dh,
            max_pixel_mae=max_mae,
            unreadable_count=unreadable,
        )
    return metrics_by_idx


def representative_sort_key(record: ImageRecord) -> tuple:
    """Rank cluster members to choose the highest-fidelity original representative."""

    return (
        record.recompress_hops,
        record.copy_suffix_count,
        not record.readable,
        -record.pixel_area,
        -record.file_size_bytes,
        record.exif_orientation != 1,
        record.relative_path.lower(),
    )


def evaluate_cluster_review_reasons(
    member_records: list[ImageRecord],
    cluster_edges: list[PhashEdge],
    visual: ClusterVisualMetrics,
) -> list[str]:
    """Identify potential framing, label, resolution, or visual-content conflicts."""

    reasons: list[str] = []
    labels = {rec.label for rec in member_records}
    if len(labels) > 1 or any(edge.cross_class for edge in cluster_edges):
        reasons.append("CROSS_CLASS_CONFLICT")

    if visual.unreadable_count > 0 or any(not rec.readable for rec in member_records):
        reasons.append("UNREADABLE_MEMBER")

    timestamps = {rec.timestamp_key for rec in member_records if rec.timestamp_key}
    if len(timestamps) > 1:
        reasons.append("MULTIPLE_TIMESTAMPS")

    orientations = {rec.exif_orientation for rec in member_records}
    ars = [rec.aspect_ratio for rec in member_records if rec.aspect_ratio > 0]
    ar_spread = (max(ars) / min(ars)) if len(ars) >= 2 and min(ars) > 0 else 1.0
    if len(orientations) > 1 or ar_spread > ASPECT_RATIO_SPREAD_THRESHOLD:
        reasons.append("ORIENTATION_OR_ASPECT_MISMATCH")

    dims = {(rec.width, rec.height) for rec in member_records if rec.readable}
    if len(dims) > 1:
        reasons.append("DIMENSION_MISMATCH")

    if (
        visual.max_pixel_mae >= VISUAL_MAE_REVIEW_THRESHOLD
        or visual.max_exif_dhash >= VISUAL_DHASH_REVIEW_THRESHOLD
        or visual.max_exif_phash >= VISUAL_PHASH_REVIEW_THRESHOLD
    ):
        reasons.append("VISUAL_CONTENT_DIVERGENCE")

    return reasons


def run_audit(
    input_dir: Path,
    phash_csv_path: Path,
    output_dir: Path,
) -> AuditSummary:
    """Execute the full SolNet duplicate-clustering audit and write output artifacts."""

    edges, csv_labels, total_csv_rows, zero_csv_rows = load_phash_pairs(phash_csv_path)
    records = collect_image_inventory(input_dir, csv_labels)

    missing_in_inventory = sorted(
        {key for edge in edges for key in (edge.key_a, edge.key_b)} - set(records.keys())
    )
    if missing_in_inventory:
        raise FileNotFoundError(
            f"{len(missing_in_inventory)} image(s) listed in {phash_csv_path} "
            f"were not found under {input_dir}: e.g. {missing_in_inventory[0]}"
        )

    sha_to_keys: dict[str, list[str]] = defaultdict(list)
    for key, rec in records.items():
        sha_to_keys[rec.sha256].append(key)

    sha_group_id_by_digest: dict[str, str] = {}
    multi_sha_digests = sorted(
        (digest, sorted(keys, key=lambda k: records[k].relative_path.lower()))
        for digest, keys in sha_to_keys.items()
        if len(keys) > 1
    )
    sha_width = max(3, len(str(len(multi_sha_digests))))
    for idx, (digest, _) in enumerate(multi_sha_digests, start=1):
        sha_group_id_by_digest[digest] = f"SHA256_{idx:0{sha_width}d}"

    uf = UnionFind(records.keys())
    pair_edge_lookup: dict[tuple[str, str], PhashEdge] = {}
    for edge in edges:
        uf.union(edge.key_a, edge.key_b)
        pair_edge_lookup[(edge.key_a, edge.key_b)] = edge

    for _, group_keys in multi_sha_digests:
        anchor = group_keys[0]
        for other in group_keys[1:]:
            uf.union(anchor, other)

    components_map: dict[str, list[str]] = defaultdict(list)
    for key in records:
        components_map[uf.find(key)].append(key)

    multi_components: list[list[str]] = []
    singletons: list[str] = []
    for members in components_map.values():
        sorted_members = sorted(members, key=lambda k: records[k].relative_path.lower())
        if len(sorted_members) >= 2:
            multi_components.append(sorted_members)
        else:
            singletons.append(sorted_members[0])

    multi_components.sort(
        key=lambda members: (
            records[members[0]].label,
            records[members[0]].relative_path.lower(),
        )
    )

    visual_metrics_map = compute_cluster_visual_metrics(multi_components, records)

    cluster_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    review_cluster_details: list[dict[str, object]] = []
    review_reason_cluster_counts: Counter[str] = Counter()
    review_reason_image_counts: Counter[str] = Counter()

    cluster_id_width = max(3, len(str(len(multi_components))))
    safe_exclusions = 0
    review_held_exclusions = 0
    review_required_clusters = 0
    review_required_images = 0

    for idx, members in enumerate(multi_components, start=1):
        cluster_id = f"CLUSTER_{idx:0{cluster_id_width}d}"
        member_set = set(members)
        member_records = [records[key] for key in members]
        cluster_edges = [
            edge for edge in edges if edge.key_a in member_set and edge.key_b in member_set
        ]

        rep = min(member_records, key=representative_sort_key)
        ordered_members = [rep] + sorted(
            (rec for rec in member_records if rec.key != rep.key),
            key=representative_sort_key,
        )

        visual = visual_metrics_map[idx - 1]
        reasons = evaluate_cluster_review_reasons(member_records, cluster_edges, visual)
        review_required = bool(reasons)
        reasons_str = ";".join(reasons)

        edge_distances = [edge.hamming_distance for edge in cluster_edges]
        min_cluster_h = min(edge_distances) if edge_distances else 0
        max_cluster_h = max(edge_distances) if edge_distances else 0
        cluster_labels = sorted({rec.label for rec in member_records})
        cross_class = len(cluster_labels) > 1 or any(edge.cross_class for edge in cluster_edges)
        distinct_timestamps = len({rec.timestamp_key for rec in member_records if rec.timestamp_key})

        if review_required:
            review_required_clusters += 1
            review_required_images += len(ordered_members)
            for reason in reasons:
                review_reason_cluster_counts[reason] += 1
                review_reason_image_counts[reason] += len(ordered_members)
            review_cluster_details.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_size": len(ordered_members),
                    "label": ";".join(cluster_labels),
                    "reasons": reasons_str,
                    "max_cluster_hamming": max_cluster_h,
                    "max_pixel_mae": round(visual.max_pixel_mae, 4),
                    "representative": rep.filename,
                    "members": [rec.filename for rec in ordered_members],
                }
            )

        for rec in ordered_members:
            is_rep = rec.key == rep.key
            same_sha = rec.sha256 == rep.sha256
            sha_group_id = sha_group_id_by_digest.get(rec.sha256, "")
            sha_group_size = len(sha_to_keys[rec.sha256])

            edge_to_rep: Optional[PhashEdge] = None
            if not is_rep:
                pair = (rep.key, rec.key) if rep.key < rec.key else (rec.key, rep.key)
                edge_to_rep = pair_edge_lookup.get(pair)

            if is_rep:
                match_type = "SELF"
                suggested_action = "KEEP_REPRESENTATIVE"
                role = "REPRESENTATIVE"
                csv_h_rep: object = ""
            else:
                role = "DUPLICATE_CANDIDATE"
                suggested_action = "HOLD_FOR_REVIEW" if review_required else "EXCLUDE_DUPLICATE"
                if review_required:
                    review_held_exclusions += 1
                else:
                    safe_exclusions += 1

                if same_sha:
                    match_type = "SHA256_EXACT"
                    csv_h_rep = edge_to_rep.hamming_distance if edge_to_rep else 0
                elif edge_to_rep is not None:
                    csv_h_rep = edge_to_rep.hamming_distance
                    match_type = "PHASH_0" if edge_to_rep.hamming_distance == 0 else "PHASH_NEAR"
                else:
                    csv_h_rep = ""
                    match_type = "INDIRECT_COMPONENT"

            cluster_rows.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_size": len(ordered_members),
                    "cluster_labels": ";".join(cluster_labels),
                    "cross_class": cross_class,
                    "image_path": str(rec.path),
                    "relative_path": rec.relative_path,
                    "label": rec.label,
                    "role": role,
                    "is_representative": is_rep,
                    "suggested_representative": str(rep.path),
                    "suggested_action": suggested_action,
                    "sha256": rec.sha256,
                    "sha256_group_id": sha_group_id,
                    "sha256_group_size": sha_group_size,
                    "same_sha256_as_rep": same_sha,
                    "match_type": match_type,
                    "csv_hamming_to_rep": csv_h_rep,
                    "min_cluster_hamming": min_cluster_h,
                    "max_cluster_hamming": max_cluster_h,
                    "max_cluster_exif_phash": visual.max_exif_phash,
                    "max_cluster_exif_dhash": visual.max_exif_dhash,
                    "max_cluster_pixel_mae": round(visual.max_pixel_mae, 4),
                    "file_size_bytes": rec.file_size_bytes,
                    "width": rec.width,
                    "height": rec.height,
                    "aspect_ratio": rec.aspect_ratio,
                    "exif_orientation": rec.exif_orientation,
                    "distinct_timestamps": distinct_timestamps,
                    "review_required": review_required,
                    "review_reasons": reasons_str,
                }
            )

            if not is_rep:
                exclusion_rows.append(
                    {
                        "cluster_id": cluster_id,
                        "cluster_size": len(ordered_members),
                        "image_path": str(rec.path),
                        "relative_path": rec.relative_path,
                        "label": rec.label,
                        "suggested_representative": str(rep.path),
                        "representative_relative_path": rep.relative_path,
                        "exclusion_action": suggested_action,
                        "review_required": review_required,
                        "review_reasons": reasons_str,
                        "match_type": match_type,
                        "same_sha256_as_rep": same_sha,
                        "csv_hamming_to_rep": csv_h_rep,
                        "min_cluster_hamming": min_cluster_h,
                        "max_cluster_hamming": max_cluster_h,
                        "max_cluster_exif_phash": visual.max_exif_phash,
                        "max_cluster_exif_dhash": visual.max_exif_dhash,
                        "max_cluster_pixel_mae": round(visual.max_pixel_mae, 4),
                        "file_size_bytes": rec.file_size_bytes,
                        "rep_file_size_bytes": rep.file_size_bytes,
                        "width": rec.width,
                        "height": rec.height,
                        "exif_orientation": rec.exif_orientation,
                        "sha256": rec.sha256,
                        "sha256_group_id": sha_group_id,
                    }
                )

    total_images = len(records)
    singleton_images = len(singletons)
    cluster_count = len(multi_components)
    clustered_images = sum(len(members) for members in multi_components)
    unique_images = singleton_images + cluster_count
    suggested_exclusions = clustered_images - cluster_count

    summary = AuditSummary(
        total_images=total_images,
        singleton_images=singleton_images,
        cluster_count=cluster_count,
        clustered_images=clustered_images,
        unique_images=unique_images,
        suggested_exclusions=suggested_exclusions,
        safe_exclusions=safe_exclusions,
        review_held_exclusions=review_held_exclusions,
        review_required_clusters=review_required_clusters,
        review_required_images=review_required_images,
        unique_sha256_hashes=len(sha_to_keys),
        sha256_duplicate_groups=len(multi_sha_digests),
        sha256_extra_copies=sum(len(keys) - 1 for _, keys in multi_sha_digests),
        csv_pair_rows=total_csv_rows,
        csv_distance_zero_pairs=zero_csv_rows,
        class_counts=dict(sorted(Counter(rec.label for rec in records.values()).items())),
        cluster_size_distribution=dict(
            sorted(Counter(len(members) for members in multi_components).items())
        ),
        review_reason_cluster_counts=dict(sorted(review_reason_cluster_counts.items())),
        review_reason_image_counts=dict(sorted(review_reason_image_counts.items())),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    clusters_csv_path = output_dir / "duplicate_clusters.csv"
    exclusions_csv_path = output_dir / "duplicate_exclusions.csv"
    summary_txt_path = output_dir / "duplicate_audit_summary.txt"

    _write_csv(clusters_csv_path, cluster_rows, CLUSTER_FIELDNAMES)
    _write_csv(exclusions_csv_path, exclusion_rows, EXCLUSION_FIELDNAMES)
    _write_summary(
        summary_txt_path=summary_txt_path,
        input_dir=input_dir,
        phash_csv_path=phash_csv_path,
        clusters_csv_path=clusters_csv_path,
        exclusions_csv_path=exclusions_csv_path,
        summary=summary,
        review_cluster_details=review_cluster_details,
    )
    return summary


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(
    summary_txt_path: Path,
    input_dir: Path,
    phash_csv_path: Path,
    clusters_csv_path: Path,
    exclusions_csv_path: Path,
    summary: AuditSummary,
    review_cluster_details: list[dict[str, object]],
) -> None:
    lines = [
        "====================================================================",
        "SUPRA SOLNET DUPLICATE-CLUSTERING AUDIT SUMMARY",
        "====================================================================",
        f"Input image directory : {input_dir}",
        f"Input pHash CSV       : {phash_csv_path}",
        f"Clusters CSV          : {clusters_csv_path}",
        f"Exclusions CSV        : {exclusions_csv_path}",
        "Dataset modification  : None (all original images preserved untouched)",
        "",
        "--- CORE COUNTS ---",
        f"Total images                  : {summary.total_images}",
        f"Class breakdown               : {summary.class_counts}",
        f"Isolated singleton images     : {summary.singleton_images}",
        f"Duplicate candidate clusters  : {summary.cluster_count}",
        f"Clustered images              : {summary.clustered_images}",
        f"Unique images (kept total)    : {summary.unique_images} "
        f"({summary.singleton_images} singletons + {summary.cluster_count} cluster representatives)",
        f"Suggested exclusions (total)  : {summary.suggested_exclusions}",
        f"  - Safe auto-exclude         : {summary.safe_exclusions}",
        f"  - Held for manual review    : {summary.review_held_exclusions}",
        f"Review-required clusters      : {summary.review_required_clusters}",
        f"Review-required images        : {summary.review_required_images} "
        f"(all members of flagged clusters)",
        "",
        "--- PAIRWISE GRAPH & SHA-256 DEDUPLICATION DETAILS ---",
        f"Source CSV pair rows          : {summary.csv_pair_rows} "
        f"(distance=0 pairs: {summary.csv_distance_zero_pairs})",
        f"Cluster size distribution     : {summary.cluster_size_distribution}",
        f"Unique SHA-256 digests        : {summary.unique_sha256_hashes}",
        f"Exact SHA-256 groups (>=2)    : {summary.sha256_duplicate_groups}",
        f"Exact SHA-256 extra copies    : {summary.sha256_extra_copies}",
        "",
        "--- MANUAL REVIEW FLAGS BREAKDOWN ---",
    ]

    if summary.review_reason_cluster_counts:
        for reason, cluster_cnt in summary.review_reason_cluster_counts.items():
            img_cnt = summary.review_reason_image_counts[reason]
            lines.append(f"  {reason:<32s} clusters={cluster_cnt:3d}, images={img_cnt:3d}")
    else:
        lines.append("  None")

    lines.extend(["", "--- REVIEW-REQUIRED CLUSTERS ---"])
    if review_cluster_details:
        for detail in review_cluster_details:
            lines.append(
                f"  {detail['cluster_id']} (size={detail['cluster_size']}, "
                f"label={detail['label']}, max_h={detail['max_cluster_hamming']}, "
                f"mae={detail['max_pixel_mae']:.4f}) [{detail['reasons']}]"
            )
            lines.append(f"    rep     : {detail['representative']}")
            lines.append(f"    members : {', '.join(detail['members'])}")
    else:
        lines.append("  None")

    summary_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Run connected duplicate-clustering audit for SolNet images."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=paths.solnet_downloads_dir,
        help="Root directory of extracted SolNet images.",
    )
    parser.add_argument(
        "--phash-csv",
        type=Path,
        default=paths.solnet_phash_pairs_path,
        help="Path to existing solnet_phash_pairs.csv report.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=paths.reports_dir,
        help="Directory where audit CSVs and summary text are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_audit(
        input_dir=args.input_dir,
        phash_csv_path=args.phash_csv,
        output_dir=args.output_dir,
    )
    print(f"Total images: {summary.total_images}")
    print(f"Unique images: {summary.unique_images}")
    print(f"Clusters: {summary.cluster_count} ({summary.clustered_images} clustered images)")
    print(
        f"Suggested exclusions: {summary.suggested_exclusions} "
        f"(safe={summary.safe_exclusions}, review_held={summary.review_held_exclusions})"
    )
    print(
        f"Review-required: {summary.review_required_clusters} clusters, "
        f"{summary.review_required_images} images"
    )
    print(f"Reports written to: {args.output_dir}")


if __name__ == "__main__":
    main()
