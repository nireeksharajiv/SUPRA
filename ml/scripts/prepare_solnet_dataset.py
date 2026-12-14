"""Prepare a leak-free, aspect-preserving SolNet dataset from the duplicate audit.

Consumes the extracted SolNet images together with ``duplicate_clusters.csv``
and ``duplicate_exclusions.csv``, retains all non-excluded images (including all
images inside review-required clusters), builds group-aware 70:15:15 splits across
duplicate clusters and consecutive capture-timestamp sequences, saves
EXIF-normalized 224x224 letterbox-resized copies into ``processed_solnet/``,
and writes full manifest, split distribution, and quality reports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths
from ml.scripts.audit_solnet_duplicates import (
    IMAGE_EXTENSIONS,
    ORIENTATION_SWAP_TAGS,
    UnionFind,
    calculate_sha256,
    normalize_path_key,
)


SOLNET_CLASSES = ["clean", "dirty"]
SPLITS = ["train", "validation", "test"]
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}

TARGET_SIZE = (224, 224)
LETTERBOX_PAD_RGB = (114, 114, 114)
JPEG_QUALITY = 95
SESSION_GAP_SECONDS = 60
LOW_BLUR_THRESHOLD = 50.0
SEED = 42
MAX_WORKERS = min(4, os.cpu_count() or 1)
EXACT_SEARCH_GROUP_LIMIT = 18

_TIMESTAMP_PREFIX_RE = re.compile(r"^(\d{8}_\d{6})")


@dataclass(frozen=True)
class SourceImageEntry:
    """Metadata and audit disposition for a single source image."""

    key: str
    source_path: Path
    relative_path: str
    label: str
    sha256: str
    orig_width: int
    orig_height: int
    exif_orientation: int
    readable: bool
    timestamp_str: str
    capture_dt: Optional[datetime]
    duplicate_cluster_id: str
    cluster_role: str
    review_required: bool
    review_reasons: str
    exclusion_action: str
    inclusion_status: str
    included: bool


@dataclass(frozen=True)
class ProcessedImageMetrics:
    """Quality measurements verified directly on the saved 224x224 output image."""

    source_key: str
    split: str
    processed_path: Path
    processed_width: int
    processed_height: int
    processed_readable: bool
    processed_sha256: str
    resized_width: int
    resized_height: int
    letterbox_scale: float
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    blur_laplacian: float
    mean_brightness: float


@dataclass(frozen=True)
class PreparationSummary:
    """Summary statistics returned by ``run_preparation``."""

    total_source_images: int
    retained_images: int
    excluded_images: int
    retained_by_class: dict[str, int]
    excluded_by_class: dict[str, int]
    review_cluster_images_retained: int
    review_hold_images_retained: int
    group_counts_by_class: dict[str, int]
    split_counts: dict[str, dict[str, int]]
    warnings: list[str]


def parse_capture_timestamp(filename: str) -> tuple[str, Optional[datetime]]:
    """Parse ``YYYYMMDD_HHMMSS`` prefix into ISO string and naive ``datetime``."""

    match = _TIMESTAMP_PREFIX_RE.match(filename)
    if not match:
        return "", None
    raw = match.group(1)
    dt = datetime.strptime(raw, "%Y%m%d_%H%M%S")
    return dt.isoformat(), dt


def _infer_solnet_label(image_path: Path, input_dir: Path) -> str:
    parts = [part.lower() for part in image_path.relative_to(input_dir).parts[:-1]]
    for part in parts:
        if part in {"clean", "clean_archive"}:
            return "clean"
        if part in {"dirty", "dirty_archive"}:
            return "dirty"
        if part in {"damaged", "dusty"}:
            raise ValueError(
                f"Unexpected non-SolNet class directory '{part}' in {image_path}; "
                f"SolNet preparation accepts only {SOLNET_CLASSES}."
            )
    raise ValueError(f"Could not infer SolNet class (clean/dirty) for {image_path}")


def _load_audit_metadata(
    clusters_csv: Path,
    exclusions_csv: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    if not clusters_csv.exists():
        raise FileNotFoundError(f"Duplicate clusters CSV not found: {clusters_csv}")
    if not exclusions_csv.exists():
        raise FileNotFoundError(f"Duplicate exclusions CSV not found: {exclusions_csv}")

    clusters_by_key: dict[str, dict[str, str]] = {}
    with clusters_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"cluster_id", "image_path", "role", "review_required", "review_reasons"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Clusters CSV missing columns {sorted(missing)}: {clusters_csv}")
        for row in reader:
            key = normalize_path_key(row["image_path"])
            clusters_by_key[key] = row

    exclusions_by_key: dict[str, dict[str, str]] = {}
    with exclusions_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"cluster_id", "image_path", "exclusion_action", "review_required"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Exclusions CSV missing columns {sorted(missing)}: {exclusions_csv}"
            )
        for row in reader:
            key = normalize_path_key(row["image_path"])
            exclusions_by_key[key] = row

    return clusters_by_key, exclusions_by_key


def _inspect_source_file(
    path: Path,
    input_dir: Path,
    clusters_by_key: dict[str, dict[str, str]],
    exclusions_by_key: dict[str, dict[str, str]],
) -> SourceImageEntry:
    resolved = path.resolve()
    key = normalize_path_key(resolved)
    rel_path = str(path.relative_to(input_dir))
    label = _infer_solnet_label(path, input_dir)
    sha256 = calculate_sha256(resolved)

    try:
        with Image.open(resolved) as im:
            raw_w, raw_h = im.size
            orientation = int(im.getexif().get(274, 1) or 1)
        orig_w, orig_h = (
            (raw_h, raw_w) if orientation in ORIENTATION_SWAP_TAGS else (raw_w, raw_h)
        )
        readable = True
    except (OSError, ValueError):
        orig_w, orig_h, orientation, readable = 0, 0, 1, False

    ts_str, capture_dt = parse_capture_timestamp(path.name)
    c_row = clusters_by_key.get(key)
    e_row = exclusions_by_key.get(key)

    cluster_id = c_row["cluster_id"] if c_row else ""
    cluster_role = c_row["role"] if c_row else "SINGLETON"
    review_required = (c_row["review_required"] == "True") if c_row else False
    review_reasons = c_row["review_reasons"] if c_row else ""
    exclusion_action = e_row["exclusion_action"] if e_row else "KEEP"

    if exclusion_action == "EXCLUDE_DUPLICATE":
        if review_required:
            raise ValueError(
                f"Audit invariant violation: review-required image {resolved} marked EXCLUDE_DUPLICATE"
            )
        inclusion_status = "EXCLUDED_DUPLICATE"
        included = False
    elif exclusion_action == "HOLD_FOR_REVIEW":
        inclusion_status = "INCLUDED_REVIEW_HOLD"
        included = True
    elif review_required:
        inclusion_status = "INCLUDED_REVIEW_REP"
        included = True
    elif cluster_id:
        inclusion_status = "INCLUDED_CLUSTER_REP"
        included = True
    else:
        inclusion_status = "INCLUDED_SINGLETON"
        included = True

    return SourceImageEntry(
        key=key,
        source_path=resolved,
        relative_path=rel_path,
        label=label,
        sha256=sha256,
        orig_width=int(orig_w),
        orig_height=int(orig_h),
        exif_orientation=orientation,
        readable=readable,
        timestamp_str=ts_str,
        capture_dt=capture_dt,
        duplicate_cluster_id=cluster_id,
        cluster_role=cluster_role,
        review_required=review_required,
        review_reasons=review_reasons,
        exclusion_action=exclusion_action,
        inclusion_status=inclusion_status,
        included=included,
    )


def collect_solnet_entries(
    input_dir: Path,
    clusters_csv: Path,
    exclusions_csv: Path,
) -> list[SourceImageEntry]:
    """Scan SolNet images cleanly and attach duplicate audit dispositions."""

    if not input_dir.exists():
        raise FileNotFoundError(f"SolNet source directory not found: {input_dir}")

    clusters_by_key, exclusions_by_key = _load_audit_metadata(clusters_csv, exclusions_csv)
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

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        entries = list(
            pool.map(
                lambda p: _inspect_source_file(
                    p, input_dir, clusters_by_key, exclusions_by_key
                ),
                image_paths,
            )
        )

    found_keys = {entry.key for entry in entries}
    missing_audit = (set(clusters_by_key) | set(exclusions_by_key)) - found_keys
    if missing_audit:
        raise FileNotFoundError(
            f"{len(missing_audit)} image(s) from duplicate audit CSVs were missing under {input_dir}"
        )

    return entries


def build_capture_groups(
    retained_entries: list[SourceImageEntry],
    session_gap_seconds: int = SESSION_GAP_SECONDS,
) -> dict[str, list[tuple[str, list[SourceImageEntry]]]]:
    """Group retained images per class by duplicate cluster + consecutive capture window.

    Grouping logic:
        1. Images sharing a ``duplicate_cluster_id`` are unioned into the same
           leakage group so no cluster (including review-required clusters) is
           ever split across subsets.
        2. Chronologically adjacent images within the same class whose parseable
           ``YYYYMMDD_HHMMSS`` timestamps differ by at most ``session_gap_seconds``
           (default 60s) are unioned into the same capture sequence group.
    """

    groups_by_class: dict[str, list[tuple[str, list[SourceImageEntry]]]] = {}

    for label in SOLNET_CLASSES:
        class_entries = [entry for entry in retained_entries if entry.label == label]
        if not class_entries:
            raise ValueError(f"No retained images found for class '{label}'.")

        class_entries.sort(
            key=lambda e: (
                e.capture_dt if e.capture_dt is not None else datetime.max,
                e.relative_path.lower(),
            )
        )

        uf = UnionFind(entry.key for entry in class_entries)

        # Merge all members of any duplicate cluster within this class
        cluster_members: dict[str, list[str]] = defaultdict(list)
        for entry in class_entries:
            if entry.duplicate_cluster_id:
                cluster_members[entry.duplicate_cluster_id].append(entry.key)
        for member_keys in cluster_members.values():
            anchor = member_keys[0]
            for other in member_keys[1:]:
                uf.union(anchor, other)

        # Merge chronologically consecutive captures separated by <= session_gap_seconds
        timestamped = [entry for entry in class_entries if entry.capture_dt is not None]
        for idx in range(1, len(timestamped)):
            prev_entry = timestamped[idx - 1]
            curr_entry = timestamped[idx]
            gap = (curr_entry.capture_dt - prev_entry.capture_dt).total_seconds()
            if gap <= session_gap_seconds:
                uf.union(prev_entry.key, curr_entry.key)

        raw_groups: dict[str, list[SourceImageEntry]] = defaultdict(list)
        for entry in class_entries:
            raw_groups[uf.find(entry.key)].append(entry)

        ordered_lists = sorted(
            raw_groups.values(),
            key=lambda members: (
                min((m.capture_dt or datetime.max) for m in members),
                min(m.relative_path.lower() for m in members),
            ),
        )
        width = max(3, len(str(len(ordered_lists))))
        groups_by_class[label] = [
            (f"{label}_GRP_{idx:0{width}d}", members)
            for idx, members in enumerate(ordered_lists, start=1)
        ]

    return groups_by_class


def _assign_class_groups_exact(
    groups: list[tuple[str, list[SourceImageEntry]]],
    targets: tuple[float, float, float],
    rng: random.Random,
) -> list[list[tuple[str, list[SourceImageEntry]]]]:
    """Assign K <= 18 groups optimally to (train, val, test) using branch-and-bound."""

    sizes = [len(members) for _, members in groups]
    order = sorted(range(len(groups)), key=lambda idx: (-sizes[idx], rng.random()))
    sorted_sizes = [sizes[idx] for idx in order]

    suffix_sum = [0] * (len(sorted_sizes) + 1)
    for i in range(len(sorted_sizes) - 1, -1, -1):
        suffix_sum[i] = suffix_sum[i + 1] + sorted_sizes[i]

    best_score: Optional[tuple[float, float, int]] = None
    best_assign: Optional[list[int]] = None
    current = [0] * len(order)

    def _lower_bound(counts: tuple[int, int, int], rem: int) -> float:
        # Minimum L1 deviation achievable given remaining total count `rem`.
        lb = 0.0
        for c, t in zip(counts, targets):
            if c > t:
                lb += c - t
        needed = sum(max(0.0, t - c) for c, t in zip(counts, targets))
        lb += abs(needed - rem)
        return lb

    def _dfs(pos: int, c0: int, c1: int, c2: int, n0: int, n1: int, n2: int) -> None:
        nonlocal best_score, best_assign
        counts = (c0, c1, c2)
        if best_score is not None and _lower_bound(counts, suffix_sum[pos]) > best_score[0] + 1e-9:
            return

        rem_groups = len(order) - pos
        empty_splits = (n0 == 0) + (n1 == 0) + (n2 == 0)
        if empty_splits > rem_groups:
            return

        if pos == len(order):
            if n0 == 0 or n1 == 0 or n2 == 0:
                return
            l1 = abs(c0 - targets[0]) + abs(c1 - targets[1]) + abs(c2 - targets[2])
            l2 = (c0 - targets[0]) ** 2 + (c1 - targets[1]) ** 2 + (c2 - targets[2]) ** 2
            # Prefer train >= max(val, test) when tied
            tie_penalty = 0 if c0 >= c1 and c0 >= c2 else 1
            score = (round(l1, 9), round(l2, 9), tie_penalty)
            if best_score is None or score < best_score:
                best_score = score
                best_assign = list(current)
            return

        w = sorted_sizes[pos]
        split_order = [0, 1, 2]
        # Explore whichever split reduces deficit fastest first to tighten bound immediately
        split_order.sort(key=lambda s: counts[s] - targets[s])
        for s in split_order:
            current[pos] = s
            if s == 0:
                _dfs(pos + 1, c0 + w, c1, c2, n0 + 1, n1, n2)
            elif s == 1:
                _dfs(pos + 1, c0, c1 + w, c2, n0, n1 + 1, n2)
            else:
                _dfs(pos + 1, c0, c1, c2 + w, n0, n1, n2 + 1)

    _dfs(0, 0, 0, 0, 0, 0, 0)
    if best_assign is None:
        raise RuntimeError("Failed to find non-empty 3-way group partition.")

    buckets: list[list[tuple[str, list[SourceImageEntry]]]] = [[], [], []]
    for pos, split_idx in enumerate(best_assign):
        buckets[split_idx].append(groups[order[pos]])
    return buckets


def _assign_class_groups_heuristic(
    groups: list[tuple[str, list[SourceImageEntry]]],
    targets: tuple[float, float, float],
    rng: random.Random,
) -> list[list[tuple[str, list[SourceImageEntry]]]]:
    """Heuristic LPT + single-group move refinement for large group counts."""

    shuffled = list(groups)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda g: -len(g[1]))

    buckets: list[list[tuple[str, list[SourceImageEntry]]]] = [[], [], []]
    counts = [0, 0, 0]

    for idx, group in enumerate(shuffled):
        size = len(group[1])
        remaining = len(shuffled) - idx
        empty = [s for s in range(3) if not buckets[s]]
        if empty and len(empty) >= remaining:
            target_split = empty[0]
        else:
            target_split = min(
                range(3),
                key=lambda s: ((counts[s] + size - targets[s]) / max(targets[s], 1.0), counts[s]),
            )
        buckets[target_split].append(group)
        counts[target_split] += size

    improved = True
    while improved:
        improved = False
        cur_err = sum(abs(counts[s] - targets[s]) for s in range(3))
        for src_s in range(3):
            if len(buckets[src_s]) <= 1:
                continue
            for idx, group in enumerate(list(buckets[src_s])):
                w = len(group[1])
                for dst_s in range(3):
                    if src_s == dst_s:
                        continue
                    new_counts = list(counts)
                    new_counts[src_s] -= w
                    new_counts[dst_s] += w
                    new_err = sum(abs(new_counts[s] - targets[s]) for s in range(3))
                    if new_err + 1e-9 < cur_err:
                        buckets[dst_s].append(buckets[src_s].pop(idx))
                        counts = new_counts
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break

    return buckets


def assign_groups_to_splits(
    groups_by_class: dict[str, list[tuple[str, list[SourceImageEntry]]]],
    seed: int = SEED,
) -> dict[str, tuple[str, str]]:
    """Assign every retained image key to ``(split_name, group_id)`` preserving groups."""

    rng = random.Random(seed)
    assignment: dict[str, tuple[str, str]] = {}

    for label in SOLNET_CLASSES:
        groups = groups_by_class[label]
        if len(groups) < len(SPLITS):
            raise ValueError(
                f"Class '{label}' has only {len(groups)} leakage groups; at least "
                f"{len(SPLITS)} independent groups are required for train/validation/test."
            )

        total_imgs = sum(len(members) for _, members in groups)
        targets = (
            total_imgs * SPLIT_RATIOS["train"],
            total_imgs * SPLIT_RATIOS["validation"],
            total_imgs * SPLIT_RATIOS["test"],
        )

        if len(groups) <= EXACT_SEARCH_GROUP_LIMIT:
            buckets = _assign_class_groups_exact(groups, targets, rng)
        else:
            buckets = _assign_class_groups_heuristic(groups, targets, rng)

        for split_name, split_groups in zip(SPLITS, buckets):
            for group_id, members in split_groups:
                for entry in members:
                    assignment[entry.key] = (split_name, group_id)

    return assignment


def letterbox_resize_image(
    image: Image.Image,
    target_size: tuple[int, int] = TARGET_SIZE,
    pad_rgb: tuple[int, int, int] = LETTERBOX_PAD_RGB,
) -> tuple[Image.Image, int, int, int, int, float, int, int, int, int]:
    """EXIF-transpose and resize image inside ``target_size`` without aspect distortion."""

    transposed = ImageOps.exif_transpose(image).convert("RGB")
    orig_w, orig_h = transposed.size
    target_w, target_h = target_size

    scale = min(target_w / orig_w, target_h / orig_h)
    resized_w = max(1, min(target_w, round(orig_w * scale)))
    resized_h = max(1, min(target_h, round(orig_h * scale)))

    resized = transposed.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", target_size, pad_rgb)

    pad_left = (target_w - resized_w) // 2
    pad_top = (target_h - resized_h) // 2
    pad_right = target_w - resized_w - pad_left
    pad_bottom = target_h - resized_h - pad_top
    canvas.paste(resized, (pad_left, pad_top))

    return (
        canvas,
        orig_w,
        orig_h,
        resized_w,
        resized_h,
        scale,
        pad_left,
        pad_top,
        pad_right,
        pad_bottom,
    )


def _process_and_verify_one(
    task: tuple[SourceImageEntry, str, Path],
) -> ProcessedImageMetrics:
    entry, split_name, dest_path = task
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(entry.source_path) as src_im:
        (
            canvas,
            _orig_w,
            _orig_h,
            resized_w,
            resized_h,
            scale,
            pad_left,
            pad_top,
            pad_right,
            pad_bottom,
        ) = letterbox_resize_image(src_im)

    canvas.save(dest_path, format="JPEG", quality=JPEG_QUALITY, subsampling=0)

    # Verify saved output readability, dimensions, quality, and SHA-256 directly
    with Image.open(dest_path) as out_im:
        out_im.verify()
    with Image.open(dest_path) as out_im:
        out_im.load()
        out_w, out_h = out_im.size
        rgb_arr = np.asarray(out_im.convert("RGB"), dtype=np.uint8)

    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    out_sha = calculate_sha256(dest_path)

    return ProcessedImageMetrics(
        source_key=entry.key,
        split=split_name,
        processed_path=dest_path,
        processed_width=int(out_w),
        processed_height=int(out_h),
        processed_readable=True,
        processed_sha256=out_sha,
        resized_width=resized_w,
        resized_height=resized_h,
        letterbox_scale=round(scale, 6),
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        blur_laplacian=round(blur_score, 2),
        mean_brightness=round(brightness, 2),
    )


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_preparation(
    input_dir: Path,
    clusters_csv: Path,
    exclusions_csv: Path,
    output_dir: Path,
    session_gap_seconds: int = SESSION_GAP_SECONDS,
    seed: int = SEED,
) -> PreparationSummary:
    """Execute SolNet filtering, group-aware splitting, letterbox resizing, and reporting."""

    warnings: list[str] = []
    entries = collect_solnet_entries(input_dir, clusters_csv, exclusions_csv)

    unreadable_sources = [entry for entry in entries if not entry.readable]
    if unreadable_sources:
        raise RuntimeError(
            f"Found {len(unreadable_sources)} unreadable source image(s): "
            f"{unreadable_sources[0].source_path}"
        )

    retained = [entry for entry in entries if entry.included]
    excluded = [entry for entry in entries if not entry.included]

    retained_by_class = {
        cls: sum(1 for entry in retained if entry.label == cls) for cls in SOLNET_CLASSES
    }
    excluded_by_class = {
        cls: sum(1 for entry in excluded if entry.label == cls) for cls in SOLNET_CLASSES
    }

    review_cluster_images_retained = sum(1 for entry in retained if entry.review_required)
    review_hold_images_retained = sum(
        1 for entry in retained if entry.inclusion_status == "INCLUDED_REVIEW_HOLD"
    )
    review_cluster_ids_all = {
        entry.duplicate_cluster_id for entry in entries if entry.review_required and entry.duplicate_cluster_id
    }
    review_cluster_ids_retained = {
        entry.duplicate_cluster_id for entry in retained if entry.review_required and entry.duplicate_cluster_id
    }
    if review_cluster_ids_all != review_cluster_ids_retained:
        raise RuntimeError("Mismatch in review-required clusters preserved.")

    groups_by_class = build_capture_groups(retained, session_gap_seconds=session_gap_seconds)
    assignment = assign_groups_to_splits(groups_by_class, seed=seed)

    # Verify invariant: zero duplicate clusters split across train/validation/test
    cluster_to_splits: dict[str, set[str]] = defaultdict(set)
    for entry in retained:
        if entry.duplicate_cluster_id:
            split_name, _ = assignment[entry.key]
            cluster_to_splits[entry.duplicate_cluster_id].add(split_name)
    split_clusters = {cid: splits for cid, splits in cluster_to_splits.items() if len(splits) > 1}
    if split_clusters:
        raise RuntimeError(f"Duplicate cluster(s) split across subsets: {split_clusters}")

    # Prepare clean split directories only inside processed_solnet/
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in SPLITS:
        split_dir = output_dir / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls in SOLNET_CLASSES:
            (split_dir / cls).mkdir(parents=True, exist_ok=True)

    # Order processing tasks deterministically per split and class
    tasks: list[tuple[SourceImageEntry, str, Path]] = []
    per_split_class_idx: Counter[tuple[str, str]] = Counter()
    retained_sorted = sorted(
        retained,
        key=lambda e: (
            SPLITS.index(assignment[e.key][0]),
            SOLNET_CLASSES.index(e.label),
            e.relative_path.lower(),
        ),
    )
    for entry in retained_sorted:
        split_name, _ = assignment[entry.key]
        idx = per_split_class_idx[(split_name, entry.label)]
        per_split_class_idx[(split_name, entry.label)] += 1
        dest_name = f"{entry.label}_{idx:05d}_{entry.source_path.stem}.jpg"
        dest_path = output_dir / split_name / entry.label / dest_name
        tasks.append((entry, split_name, dest_path))

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        processed_list = list(pool.map(_process_and_verify_one, tasks))
    processed_by_key = {m.source_key: m for m in processed_list}

    # Build manifest covering all 1,440 source images
    manifest_rows: list[dict[str, object]] = []
    for entry in entries:
        split_name, group_id = assignment.get(entry.key, ("", ""))
        proc = processed_by_key.get(entry.key)
        manifest_rows.append(
            {
                "image_path": str(entry.source_path),
                "relative_path": entry.relative_path,
                "class_label": entry.label,
                "sha256": entry.sha256,
                "orig_width": entry.orig_width,
                "orig_height": entry.orig_height,
                "orig_aspect_ratio": (
                    round(entry.orig_width / entry.orig_height, 4)
                    if entry.orig_height > 0
                    else 0.0
                ),
                "exif_orientation": entry.exif_orientation,
                "duplicate_cluster_id": entry.duplicate_cluster_id,
                "cluster_role": entry.cluster_role,
                "review_required": entry.review_required,
                "review_reasons": entry.review_reasons,
                "capture_timestamp": entry.timestamp_str,
                "inclusion_status": entry.inclusion_status,
                "included_in_processed": entry.included,
                "group_id": group_id,
                "split": split_name,
                "processed_path": str(proc.processed_path) if proc else "",
                "processed_width": proc.processed_width if proc else "",
                "processed_height": proc.processed_height if proc else "",
                "letterbox_scale": proc.letterbox_scale if proc else "",
                "pad_left": proc.pad_left if proc else "",
                "pad_top": proc.pad_top if proc else "",
                "pad_right": proc.pad_right if proc else "",
                "pad_bottom": proc.pad_bottom if proc else "",
                "processed_sha256": proc.processed_sha256 if proc else "",
            }
        )

    manifest_path = output_dir / "solnet_manifest.csv"
    _write_csv(
        manifest_path,
        manifest_rows,
        [
            "image_path",
            "relative_path",
            "class_label",
            "sha256",
            "orig_width",
            "orig_height",
            "orig_aspect_ratio",
            "exif_orientation",
            "duplicate_cluster_id",
            "cluster_role",
            "review_required",
            "review_reasons",
            "capture_timestamp",
            "inclusion_status",
            "included_in_processed",
            "group_id",
            "split",
            "processed_path",
            "processed_width",
            "processed_height",
            "letterbox_scale",
            "pad_left",
            "pad_top",
            "pad_right",
            "pad_bottom",
            "processed_sha256",
        ],
    )

    # Build per-split class distribution report & quality report
    split_counts: dict[str, dict[str, int]] = {
        split_name: {cls: 0 for cls in SOLNET_CLASSES} for split_name in SPLITS
    }
    dist_rows: list[dict[str, object]] = []
    quality_rows: list[dict[str, object]] = []

    for split_name in SPLITS:
        split_entries = [e for e in retained if assignment[e.key][0] == split_name]
        split_total = len(split_entries)
        for cls in SOLNET_CLASSES:
            cls_entries = [e for e in split_entries if e.label == cls]
            split_counts[split_name][cls] = len(cls_entries)
            cls_groups = {assignment[e.key][1] for e in cls_entries}
            cls_procs = [processed_by_key[e.key] for e in cls_entries]

            dist_rows.append(
                {
                    "split": split_name,
                    "class_label": cls,
                    "image_count": len(cls_entries),
                    "share_of_class_pct": round(100.0 * len(cls_entries) / retained_by_class[cls], 2),
                    "share_of_split_pct": round(100.0 * len(cls_entries) / split_total, 2),
                    "group_count": len(cls_groups),
                    "singleton_count": sum(
                        1 for e in cls_entries if e.inclusion_status == "INCLUDED_SINGLETON"
                    ),
                    "clean_cluster_rep_count": sum(
                        1 for e in cls_entries if e.inclusion_status == "INCLUDED_CLUSTER_REP"
                    ),
                    "review_rep_count": sum(
                        1 for e in cls_entries if e.inclusion_status == "INCLUDED_REVIEW_REP"
                    ),
                    "review_hold_count": sum(
                        1 for e in cls_entries if e.inclusion_status == "INCLUDED_REVIEW_HOLD"
                    ),
                }
            )

            proc_shas = [p.processed_sha256 for p in cls_procs]
            low_blur_cnt = sum(1 for p in cls_procs if p.blur_laplacian < LOW_BLUR_THRESHOLD)
            quality_rows.append(
                {
                    "split": split_name,
                    "class_label": cls,
                    "image_count": len(cls_entries),
                    "all_processed_readable": all(p.processed_readable for p in cls_procs),
                    "target_dimensions": f"{TARGET_SIZE[0]}x{TARGET_SIZE[1]}",
                    "all_exact_224x224": all(
                        (p.processed_width, p.processed_height) == TARGET_SIZE for p in cls_procs
                    ),
                    "min_orig_width": min(e.orig_width for e in cls_entries),
                    "max_orig_width": max(e.orig_width for e in cls_entries),
                    "min_orig_height": min(e.orig_height for e in cls_entries),
                    "max_orig_height": max(e.orig_height for e in cls_entries),
                    "mean_orig_aspect_ratio": round(
                        sum(e.orig_width / e.orig_height for e in cls_entries) / len(cls_entries), 4
                    ),
                    "exif_rotated_source_count": sum(
                        1 for e in cls_entries if e.exif_orientation != 1
                    ),
                    "mean_blur_laplacian_224": round(
                        sum(p.blur_laplacian for p in cls_procs) / len(cls_procs), 2
                    ),
                    "min_blur_laplacian_224": min(p.blur_laplacian for p in cls_procs),
                    "low_blur_lt50_count": low_blur_cnt,
                    "mean_brightness_224": round(
                        sum(p.mean_brightness for p in cls_procs) / len(cls_procs), 2
                    ),
                    "unique_processed_sha256": len(set(proc_shas)),
                }
            )

    _write_csv(
        output_dir / "split_class_distribution.csv",
        dist_rows,
        [
            "split",
            "class_label",
            "image_count",
            "share_of_class_pct",
            "share_of_split_pct",
            "group_count",
            "singleton_count",
            "clean_cluster_rep_count",
            "review_rep_count",
            "review_hold_count",
        ],
    )
    _write_csv(
        output_dir / "split_quality_report.csv",
        quality_rows,
        [
            "split",
            "class_label",
            "image_count",
            "all_processed_readable",
            "target_dimensions",
            "all_exact_224x224",
            "min_orig_width",
            "max_orig_width",
            "min_orig_height",
            "max_orig_height",
            "mean_orig_aspect_ratio",
            "exif_rotated_source_count",
            "mean_blur_laplacian_224",
            "min_blur_laplacian_224",
            "low_blur_lt50_count",
            "mean_brightness_224",
            "unique_processed_sha256",
        ],
    )

    if retained_by_class["clean"] != retained_by_class["dirty"]:
        ratio = retained_by_class["clean"] / retained_by_class["dirty"]
        warnings.append(
            f"Class imbalance retained: clean={retained_by_class['clean']} vs "
            f"dirty={retained_by_class['dirty']} (ratio {ratio:.2f}:1)."
        )
    if review_hold_images_retained > 0:
        warnings.append(
            f"Preserved {review_hold_images_retained} unreviewed HOLD_FOR_REVIEW images "
            f"across {len(review_cluster_ids_retained)} review-required clusters "
            f"({review_cluster_images_retained} total cluster members kept grouped together)."
        )
    warnings.append(
        "SolNet provides binary classes ['clean', 'dirty'] only; no 'damaged' class exists. "
        "Outputs were isolated into processed_solnet/ so existing 3-class scripts targeting "
        "processed/ (prepare_dataset.py, train_classifier.py, evaluate_model.py) remain unaffected."
    )

    group_counts_by_class = {cls: len(groups_by_class[cls]) for cls in SOLNET_CLASSES}
    summary = PreparationSummary(
        total_source_images=len(entries),
        retained_images=len(retained),
        excluded_images=len(excluded),
        retained_by_class=retained_by_class,
        excluded_by_class=excluded_by_class,
        review_cluster_images_retained=review_cluster_images_retained,
        review_hold_images_retained=review_hold_images_retained,
        group_counts_by_class=group_counts_by_class,
        split_counts=split_counts,
        warnings=warnings,
    )

    _write_summary(
        output_dir / "preparation_summary.txt",
        input_dir=input_dir,
        clusters_csv=clusters_csv,
        exclusions_csv=exclusions_csv,
        output_dir=output_dir,
        session_gap_seconds=session_gap_seconds,
        summary=summary,
        groups_by_class=groups_by_class,
        assignment=assignment,
    )
    return summary


def _write_summary(
    summary_path: Path,
    input_dir: Path,
    clusters_csv: Path,
    exclusions_csv: Path,
    output_dir: Path,
    session_gap_seconds: int,
    summary: PreparationSummary,
    groups_by_class: dict[str, list[tuple[str, list[SourceImageEntry]]]],
    assignment: dict[str, tuple[str, str]],
) -> None:
    lines = [
        "====================================================================",
        "SUPRA SOLNET DATASET PREPARATION SUMMARY",
        "====================================================================",
        f"Source directory     : {input_dir}",
        f"Clusters CSV         : {clusters_csv}",
        f"Exclusions CSV       : {exclusions_csv}",
        f"Output directory     : {output_dir}",
        f"Resize specification : {TARGET_SIZE[0]}x{TARGET_SIZE[1]} EXIF-transposed RGB letterbox "
        f"(pad RGB={LETTERBOX_PAD_RGB}, LANCZOS, no aspect stretch)",
        "Original files       : Preserved completely untouched",
        "",
        "--- INCLUSION & EXCLUSION COUNTS ---",
        f"Total source images              : {summary.total_source_images}",
        f"Excluded (EXCLUDE_DUPLICATE)     : {summary.excluded_images} ({summary.excluded_by_class})",
        f"Retained images                  : {summary.retained_images} ({summary.retained_by_class})",
        f"Review-cluster images retained   : {summary.review_cluster_images_retained} "
        f"(includes all {summary.review_hold_images_retained} HOLD_FOR_REVIEW images)",
        "",
        "--- GROUP-AWARE SPLITTING LOGIC (70:15:15) ---",
        f"1. Connected components union all retained members sharing a duplicate_cluster_id.",
        f"2. Within each class, retained images sorted by YYYYMMDD_HHMMSS filename timestamp",
        f"   are also unioned whenever adjacent capture gap <= {session_gap_seconds}s.",
        "3. Entire leakage groups are assigned without splitting to train/validation/test",
        "   matching 70/15/15 targets per class (exact branch-and-bound when K <= 18,",
        "   LPT + pairwise swap refinement for larger group counts).",
        f"Leakage groups per class         : {summary.group_counts_by_class}",
        "",
        "--- SPLIT DISTRIBUTIONS ---",
    ]

    for split_name in SPLITS:
        c_cnt = summary.split_counts[split_name]["clean"]
        d_cnt = summary.split_counts[split_name]["dirty"]
        tot = c_cnt + d_cnt
        pct = 100.0 * tot / summary.retained_images
        lines.append(
            f"  {split_name:<10s} total={tot:4d} ({pct:5.2f}%) | clean={c_cnt:3d} | dirty={d_cnt:3d}"
        )

    lines.extend(["", "--- GROUP DETAILS BY CLASS ---"])
    for cls in SOLNET_CLASSES:
        lines.append(f"Class: {cls}")
        for group_id, members in groups_by_class[cls]:
            split_name, _ = assignment[members[0].key]
            times = [m.timestamp_str for m in members if m.timestamp_str]
            t_range = f"{min(times)} .. {max(times)}" if times else "no_timestamp"
            cids = sorted({m.duplicate_cluster_id for m in members if m.duplicate_cluster_id})
            lines.append(
                f"  {group_id} -> split={split_name:<10s} size={len(members):3d} "
                f"clusters={len(cids):2d} window=[{t_range}]"
            )

    lines.extend(["", "--- WARNINGS & NOTES ---"])
    for warning in summary.warnings:
        lines.append(f"  - {warning}")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Prepare SolNet clean/dirty dataset using validated duplicate audit."
    )
    parser.add_argument("--input-dir", type=Path, default=paths.solnet_downloads_dir)
    parser.add_argument("--clusters-csv", type=Path, default=paths.solnet_duplicate_clusters_path)
    parser.add_argument(
        "--exclusions-csv", type=Path, default=paths.solnet_duplicate_exclusions_path
    )
    parser.add_argument("--output-dir", type=Path, default=paths.solnet_processed_dir)
    parser.add_argument("--session-gap-seconds", type=int, default=SESSION_GAP_SECONDS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_preparation(
        input_dir=args.input_dir,
        clusters_csv=args.clusters_csv,
        exclusions_csv=args.exclusions_csv,
        output_dir=args.output_dir,
        session_gap_seconds=args.session_gap_seconds,
        seed=args.seed,
    )
    print(f"Total source images: {summary.total_source_images}")
    print(f"Excluded (EXCLUDE_DUPLICATE): {summary.excluded_images} ({summary.excluded_by_class})")
    print(f"Retained images: {summary.retained_images} ({summary.retained_by_class})")
    print(
        f"Review-cluster images retained: {summary.review_cluster_images_retained} "
        f"(hold={summary.review_hold_images_retained})"
    )
    for split_name in SPLITS:
        print(f"  {split_name}: {summary.split_counts[split_name]}")
    for warning in summary.warnings:
        print(f"[WARNING] {warning}")
    print(f"Processed dataset written to: {args.output_dir}")


if __name__ == "__main__":
    main()
