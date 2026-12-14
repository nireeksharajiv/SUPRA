"""Prepare revised macro-session SolNet dataset (clean vs. dirty) in C:\\SUPRA_DATASET\\processed_solnet_macro.

Revises the 60-second capture grouping from ``prepare_solnet_dataset.py`` using the
validated duplicate audit (preserving all original source images and existing
``processed_solnet/`` outputs):
    1. Explicitly detects and excludes intra-cluster exact byte-identical source
       duplicates (recording hashes, kept twin paths, and exclusion reasons).
    2. Groups retained images per class using a 300-second consecutive-capture
       gap threshold while preserving all duplicate-cluster components intact.
    3. Measures per-session visual/metadata domain characteristics (luminance,
       RGB color cast, EXIF camera make/model, portrait/landscape mix).
    4. Selects an integrity-first, diversity-aware macro-session assignment to
       ``train`` / ``validation`` / ``test`` (multiple independent sessions in
       train and validation where feasible, without cramming all unusual lighting
       or camera sessions into a single split or forcing 70:15:15 over integrity).
    5. Builds a 5-fold macro-session GroupKFold evaluation plan with verified
       dual-class representation across all folds and documented limitations.
    6. Exports 224x224 aspect-ratio-preserved (letterboxed) processed images and
       audit/quality reports under ``paths.solnet_macro_processed_dir``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import product
from pathlib import Path
import re
import statistics
import sys
from typing import Iterable, Optional

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths
from ml.scripts.prepare_solnet_dataset import (
    LOW_BLUR_THRESHOLD,
    MAX_WORKERS,
    ProcessedImageMetrics,
    SOLNET_CLASSES,
    SPLITS,
    SourceImageEntry,
    TARGET_SIZE,
    _process_and_verify_one,
    _write_csv,
    build_capture_groups,
    collect_solnet_entries,
)

MACRO_SESSION_GAP_SECONDS = 300
GROUPKFOLD_N_FOLDS = 5

LOW_LIGHT_LUM_RATIO = 0.72
BLUE_CAST_DIFF_THRESHOLD = 52.0
ORIENTATION_DOMINANCE_SHARE = 0.85

SOFT_SPLIT_TARGETS = {
    "train": 0.60,
    "validation": 0.20,
    "test": 0.20,
}

LIGHTING_CAMERA_TAGS = frozenset(
    {"LOW_LIGHT_DOMAIN", "BLUE_CAST_SKY_DOMAIN", "CAMERA_OUTLIER"}
)


@dataclass(frozen=True)
class ExplicitExclusionRecord:
    """Audit record for a redundant exact-byte source twin inside a cluster."""

    cluster_id: str
    class_label: str
    excluded_relative_path: str
    excluded_path: Path
    kept_twin_relative_path: str
    kept_twin_path: Path
    excluded_role: str
    kept_twin_role: str
    sha256: str
    file_size_bytes: int
    width: int
    height: int
    review_reasons: str
    reason: str


@dataclass(frozen=True)
class ImageDomainSignal:
    """Fast visual and EXIF header attributes used for session profiling."""

    source_key: str
    exif_camera: str
    mean_r: float
    mean_g: float
    mean_b: float
    mean_luminance: float


@dataclass(frozen=True)
class MacroSessionProfile:
    """Membership and domain profile of one 300-second macro-session."""

    macro_session_id: str
    class_label: str
    members: tuple[SourceImageEntry, ...]
    image_count: int
    share_of_class_pct: float
    start_timestamp: str
    end_timestamp: str
    duration_seconds: int
    duplicate_cluster_count: int
    review_cluster_image_count: int
    review_hold_image_count: int
    landscape_count: int
    portrait_count: int
    square_count: int
    mean_r: float
    mean_g: float
    mean_b: float
    mean_luminance: float
    dominant_camera: str
    exif_cameras: tuple[str, ...]
    domain_tags: tuple[str, ...]

    @property
    def has_unusual_lighting_or_camera(self) -> bool:
        return any(tag in LIGHTING_CAMERA_TAGS for tag in self.domain_tags)

    @property
    def has_domain_outlier(self) -> bool:
        return bool(self.domain_tags)


@dataclass(frozen=True)
class GroupKFoldRow:
    """Single fold specification in the 5-fold macro-session GroupKFold plan."""

    fold_id: int
    eval_clean_sessions: tuple[str, ...]
    eval_dirty_sessions: tuple[str, ...]
    eval_clean_count: int
    eval_dirty_count: int
    eval_total: int
    eval_ratio_clean_to_dirty: float
    train_clean_sessions: tuple[str, ...]
    train_dirty_sessions: tuple[str, ...]
    train_clean_count: int
    train_dirty_count: int
    train_total: int
    train_ratio_clean_to_dirty: float
    both_classes_in_eval: bool
    both_classes_in_train: bool
    fold_notes: str


@dataclass(frozen=True)
class MacroPreparationSummary:
    """Summary returned by ``run_macro_preparation``."""

    total_source_images: int
    audit_excluded_images: int
    explicit_exact_excluded_images: int
    retained_images: int
    retained_by_class: dict[str, int]
    macro_session_counts_by_class: dict[str, int]
    macro_session_assignments: dict[str, str]
    split_counts: dict[str, dict[str, int]]
    explicit_exclusions: tuple[ExplicitExclusionRecord, ...]
    warnings: list[str]


def _natural_sort_key(text: str) -> tuple[tuple[int, object], ...]:
    tokens = re.split(r"(\d+)", text.lower())
    return tuple((0, int(tok)) if tok.isdigit() else (1, tok) for tok in tokens if tok)


def _keeper_sort_key(entry: SourceImageEntry) -> tuple[object, ...]:
    """Deterministically rank byte-identical copies so kept twin selection is reproducible."""

    name = entry.source_path.name
    stem = entry.source_path.stem
    file_size = entry.source_path.stat().st_size if entry.source_path.exists() else 0
    return (
        0 if entry.cluster_role == "REPRESENTATIVE" else 1,
        name.count("_11zon"),
        len(re.findall(r"\(\d+\)", stem)),
        -(entry.orig_width * entry.orig_height),
        -file_size,
        _natural_sort_key(entry.relative_path),
    )


def deduplicate_exact_source_clusters(
    entries: list[SourceImageEntry],
) -> tuple[list[SourceImageEntry], list[ExplicitExclusionRecord]]:
    """Explicitly exclude redundant byte-identical twins inside duplicate clusters.

    Only considers currently included entries (already past the validated pHash
    ``EXCLUDE_DUPLICATE`` filter). Whenever two or more included entries in the same
    ``duplicate_cluster_id`` share an identical source SHA-256 digest, the highest-
    priority twin is retained and all redundant copies are transitioned cleanly to
    ``EXCLUDED_EXACT_SOURCE_DUPLICATE`` with full audit traceability.
    """

    grouped: dict[tuple[str, str], list[SourceImageEntry]] = defaultdict(list)
    for entry in entries:
        if entry.included and entry.duplicate_cluster_id:
            grouped[(entry.duplicate_cluster_id, entry.sha256)].append(entry)

    exclude_map: dict[str, tuple[SourceImageEntry, SourceImageEntry]] = {}
    for (cluster_id, _sha), twins in sorted(grouped.items()):
        if len(twins) < 2:
            continue
        ranked = sorted(twins, key=_keeper_sort_key)
        keeper = ranked[0]
        for redundant in ranked[1:]:
            if redundant.label != keeper.label:
                raise ValueError(
                    f"Exact source SHA-256 twin mismatch across classes in {cluster_id}: "
                    f"{keeper.relative_path} vs {redundant.relative_path}"
                )
            exclude_map[redundant.key] = (redundant, keeper)

    updated_entries: list[SourceImageEntry] = []
    exclusions: list[ExplicitExclusionRecord] = []
    for entry in entries:
        pair = exclude_map.get(entry.key)
        if pair is None:
            updated_entries.append(entry)
            continue

        redundant, keeper = pair
        updated_entries.append(
            replace(
                entry,
                included=False,
                inclusion_status="EXCLUDED_EXACT_SOURCE_DUPLICATE",
            )
        )
        file_size = redundant.source_path.stat().st_size if redundant.source_path.exists() else 0
        exclusions.append(
            ExplicitExclusionRecord(
                cluster_id=redundant.duplicate_cluster_id,
                class_label=redundant.label,
                excluded_relative_path=redundant.relative_path,
                excluded_path=redundant.source_path,
                kept_twin_relative_path=keeper.relative_path,
                kept_twin_path=keeper.source_path,
                excluded_role=redundant.cluster_role,
                kept_twin_role=keeper.cluster_role,
                sha256=redundant.sha256,
                file_size_bytes=file_size,
                width=redundant.orig_width,
                height=redundant.orig_height,
                review_reasons=redundant.review_reasons,
                reason=(
                    f"Exact byte-identical source duplicate (same SHA-256 {redundant.sha256[:16]}... "
                    f"as kept twin {keeper.relative_path} inside review cluster "
                    f"{redundant.duplicate_cluster_id})"
                ),
            )
        )

    exclusions.sort(key=lambda r: (r.cluster_id, r.excluded_relative_path.lower()))
    return updated_entries, exclusions


def build_macro_sessions(
    retained_entries: list[SourceImageEntry],
    session_gap_seconds: int = MACRO_SESSION_GAP_SECONDS,
) -> dict[str, list[tuple[str, list[SourceImageEntry]]]]:
    """Group retained entries per class into macro-sessions via ``session_gap_seconds``."""

    raw_groups = build_capture_groups(
        retained_entries, session_gap_seconds=session_gap_seconds
    )
    macro_groups: dict[str, list[tuple[str, list[SourceImageEntry]]]] = {}
    for label, grp_list in raw_groups.items():
        width = max(2, len(str(len(grp_list))))
        macro_groups[label] = [
            (f"{label}_MS_{idx:0{width}d}", members)
            for idx, (_orig_gid, members) in enumerate(grp_list, start=1)
        ]
    return macro_groups


def _extract_image_domain_signal(entry: SourceImageEntry) -> ImageDomainSignal:
    """Read EXIF camera header and hardware-reduced RGB/luminance statistics."""

    exif_camera = "NO_EXIF_CAMERA"
    try:
        with Image.open(entry.source_path) as im:
            exif = im.getexif()
            make = str(exif.get(271) or "").strip()
            model = str(exif.get(272) or "").strip()
            combined = f"{make} {model}".strip()
            if combined:
                exif_camera = combined
    except (OSError, ValueError):
        pass

    raw_bytes = np.fromfile(str(entry.source_path), dtype=np.uint8)
    flag = cv2.IMREAD_REDUCED_COLOR_8 if min(entry.orig_width, entry.orig_height) >= 64 else cv2.IMREAD_COLOR
    bgr = cv2.imdecode(raw_bytes, flag)
    if bgr is None or bgr.size == 0:
        bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return ImageDomainSignal(entry.key, exif_camera, 0.0, 0.0, 0.0, 0.0)

    mean_b, mean_g, mean_r = (float(x) for x in bgr.mean(axis=(0, 1)))
    lum = 0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b
    return ImageDomainSignal(
        source_key=entry.key,
        exif_camera=exif_camera,
        mean_r=mean_r,
        mean_g=mean_g,
        mean_b=mean_b,
        mean_luminance=lum,
    )


def compute_session_profiles(
    macro_groups_by_class: dict[str, list[tuple[str, list[SourceImageEntry]]]],
) -> dict[str, list[MacroSessionProfile]]:
    """Measure membership, geometry, lighting, and camera outlier tags per macro-session."""

    all_entries = [
        member
        for cls_groups in macro_groups_by_class.values()
        for _ms_id, members in cls_groups
        for member in members
    ]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        signal_map = {
            sig.source_key: sig for sig in pool.map(_extract_image_domain_signal, all_entries)
        }

    profiles_by_class: dict[str, list[MacroSessionProfile]] = {}

    for label, grp_list in macro_groups_by_class.items():
        total_cls_images = sum(len(members) for _ms_id, members in grp_list)

        # Determine class-majority non-empty EXIF camera model for camera-outlier tagging
        camera_counts = Counter(
            signal_map[m.key].exif_camera
            for _ms_id, members in grp_list
            for m in members
            if signal_map[m.key].exif_camera != "NO_EXIF_CAMERA"
        )
        majority_camera = camera_counts.most_common(1)[0][0] if camera_counts else ""

        # First pass computes session luminance so second pass can compare vs class median
        raw_stats: list[dict[str, object]] = []
        session_lums: list[float] = []
        for ms_id, members in grp_list:
            sigs = [signal_map[m.key] for m in members]
            mean_lum = statistics.mean(s.mean_luminance for s in sigs)
            session_lums.append(mean_lum)
            raw_stats.append(
                {
                    "ms_id": ms_id,
                    "members": members,
                    "sigs": sigs,
                    "mean_r": statistics.mean(s.mean_r for s in sigs),
                    "mean_g": statistics.mean(s.mean_g for s in sigs),
                    "mean_b": statistics.mean(s.mean_b for s in sigs),
                    "mean_lum": mean_lum,
                }
            )

        class_median_lum = statistics.median(session_lums) if session_lums else 0.0
        cls_profiles: list[MacroSessionProfile] = []

        for item in raw_stats:
            ms_id = str(item["ms_id"])
            members = list(item["members"])  # type: ignore[arg-type]
            sigs: list[ImageDomainSignal] = list(item["sigs"])  # type: ignore[arg-type]
            count = len(members)

            times = sorted(m.capture_dt for m in members if m.capture_dt is not None)
            ts_strs = sorted(m.timestamp_str for m in members if m.timestamp_str)
            duration_s = (
                int(round((times[-1] - times[0]).total_seconds())) if len(times) >= 2 else 0
            )
            landscape_cnt = sum(1 for m in members if m.orig_width > m.orig_height)
            portrait_cnt = sum(1 for m in members if m.orig_height > m.orig_width)
            square_cnt = count - landscape_cnt - portrait_cnt

            cams_counter = Counter(s.exif_camera for s in sigs)
            dom_cam = cams_counter.most_common(1)[0][0]

            mean_r = float(item["mean_r"])
            mean_g = float(item["mean_g"])
            mean_b = float(item["mean_b"])
            mean_lum = float(item["mean_lum"])

            tags: list[str] = []
            if class_median_lum > 0.0 and mean_lum < LOW_LIGHT_LUM_RATIO * class_median_lum:
                tags.append("LOW_LIGHT_DOMAIN")
            if (mean_b - mean_r) >= BLUE_CAST_DIFF_THRESHOLD:
                tags.append("BLUE_CAST_SKY_DOMAIN")
            if majority_camera and majority_camera not in cams_counter:
                tags.append("CAMERA_OUTLIER")
            if count > 0 and portrait_cnt / count >= ORIENTATION_DOMINANCE_SHARE:
                tags.append("PORTRAIT_DOMINANT")
            elif count > 0 and landscape_cnt / count >= ORIENTATION_DOMINANCE_SHARE:
                tags.append("LANDSCAPE_DOMINANT")

            cls_profiles.append(
                MacroSessionProfile(
                    macro_session_id=ms_id,
                    class_label=label,
                    members=tuple(members),
                    image_count=count,
                    share_of_class_pct=round(100.0 * count / max(total_cls_images, 1), 2),
                    start_timestamp=ts_strs[0] if ts_strs else "",
                    end_timestamp=ts_strs[-1] if ts_strs else "",
                    duration_seconds=duration_s,
                    duplicate_cluster_count=len(
                        {m.duplicate_cluster_id for m in members if m.duplicate_cluster_id}
                    ),
                    review_cluster_image_count=sum(1 for m in members if m.review_required),
                    review_hold_image_count=sum(
                        1 for m in members if m.inclusion_status == "INCLUDED_REVIEW_HOLD"
                    ),
                    landscape_count=landscape_cnt,
                    portrait_count=portrait_cnt,
                    square_count=square_cnt,
                    mean_r=round(mean_r, 2),
                    mean_g=round(mean_g, 2),
                    mean_b=round(mean_b, 2),
                    mean_luminance=round(mean_lum, 2),
                    dominant_camera=dom_cam,
                    exif_cameras=tuple(sorted(cams_counter)),
                    domain_tags=tuple(tags),
                )
            )

        profiles_by_class[label] = cls_profiles

    return profiles_by_class


def _required_min_sessions(num_sessions: int) -> tuple[int, int, int]:
    if num_sessions >= 5:
        return (2, 2, 1)
    if num_sessions == 4:
        return (2, 1, 1)
    if num_sessions == 3:
        return (1, 1, 1)
    raise ValueError(
        f"Need at least 3 macro-sessions per class for train/validation/test; got {num_sessions}."
    )


def _score_class_partition(
    profiles: list[MacroSessionProfile],
    assignment_indices: tuple[int, ...],
    min_counts: tuple[int, int, int],
) -> tuple[object, ...]:
    """Score a complete macro-session partition across integrity, diversity, and balance."""

    split_buckets: list[list[MacroSessionProfile]] = [[], [], []]
    for profile, split_idx in zip(profiles, assignment_indices):
        split_buckets[split_idx].append(profile)

    for bucket, req in zip(split_buckets, min_counts):
        if len(bucket) < req:
            return (1, 1, 1, 1, 1, 999.0, "")

    total_imgs = sum(p.image_count for p in profiles)
    split_totals = [sum(p.image_count for p in b) for b in split_buckets]
    fracs = [cnt / max(total_imgs, 1) for cnt in split_totals]

    unusual_splits = {
        idx
        for idx, bucket in enumerate(split_buckets)
        if any(p.has_unusual_lighting_or_camera for p in bucket)
    }
    total_unusual = sum(1 for p in profiles if p.has_unusual_lighting_or_camera)
    total_non_unusual = len(profiles) - total_unusual

    # 1. Never isolate all unusual lighting/camera sessions into a single split when >=2 exist
    pen_unusual_isolated = 1 if (total_unusual >= 2 and len(unusual_splits) <= 1) else 0
    # 2. Training must see at least one unusual lighting/camera session when >=1 exists
    pen_unusual_missing_train = 1 if (total_unusual >= 1 and 0 not in unusual_splits) else 0
    # 3. Avoid making test consist exclusively of unusual lighting/camera outliers
    pen_test_only_outlier = (
        1
        if (
            total_non_unusual >= 1
            and split_buckets[2]
            and all(p.has_unusual_lighting_or_camera for p in split_buckets[2])
        )
        else 0
    )
    # 4. Soft feasibility floor without forcing rigid 70:15:15 over group integrity
    pen_size_floor = 1 if (fracs[0] < 0.50 or fracs[1] < 0.14 or fracs[2] < 0.14) else 0

    balance_err = (
        abs(fracs[0] - SOFT_SPLIT_TARGETS["train"])
        + abs(fracs[1] - SOFT_SPLIT_TARGETS["validation"])
        + abs(fracs[2] - SOFT_SPLIT_TARGETS["test"])
    )

    # Secondary gentle tie-breaker favoring balanced orientation across splits
    split_land_shares = [
        sum(p.landscape_count for p in b) / max(split_totals[idx], 1)
        for idx, b in enumerate(split_buckets)
    ]
    orient_spread = statistics.pstdev(split_land_shares)

    canonical_tie = "|".join(
        ",".join(p.macro_session_id for p in b) for b in split_buckets
    )
    return (
        0,
        pen_unusual_isolated,
        pen_unusual_missing_train,
        pen_test_only_outlier,
        pen_size_floor,
        round(balance_err + 0.15 * orient_spread, 8),
        canonical_tie,
    )


def assign_macro_sessions_to_splits(
    profiles_by_class: dict[str, list[MacroSessionProfile]],
) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Assign entire macro-sessions per class to ``train`` / ``validation`` / ``test``."""

    ms_to_split: dict[str, str] = {}
    entry_assignment: dict[str, tuple[str, str]] = {}

    for label in SOLNET_CLASSES:
        profiles = profiles_by_class[label]
        min_counts = _required_min_sessions(len(profiles))

        if len(profiles) <= 10:
            best_assign = min(
                product(range(len(SPLITS)), repeat=len(profiles)),
                key=lambda cand: _score_class_partition(profiles, cand, min_counts),
            )
        else:
            # Deterministic round-robin seed + greedy 1-move refinement for large K
            sorted_idx = sorted(range(len(profiles)), key=lambda i: -profiles[i].image_count)
            current = [0] * len(profiles)
            for pos, i in enumerate(sorted_idx):
                if pos < min_counts[1]:
                    current[i] = 1
                elif pos < min_counts[1] + min_counts[2]:
                    current[i] = 2
                else:
                    current[i] = 0
            best_score = _score_class_partition(profiles, tuple(current), min_counts)
            improved = True
            while improved:
                improved = False
                for i in range(len(profiles)):
                    orig_s = current[i]
                    for dst_s in range(len(SPLITS)):
                        if dst_s == orig_s:
                            continue
                        current[i] = dst_s
                        cand_score = _score_class_partition(profiles, tuple(current), min_counts)
                        if cand_score < best_score:
                            best_score = cand_score
                            improved = True
                            break
                        current[i] = orig_s
                    if improved:
                        break
            best_assign = tuple(current)

        final_score = _score_class_partition(profiles, best_assign, min_counts)
        if final_score[0] != 0:
            raise RuntimeError(
                f"Unable to satisfy minimum macro-session split counts {min_counts} for class '{label}'."
            )

        for profile, split_idx in zip(profiles, best_assign):
            split_name = SPLITS[split_idx]
            ms_to_split[profile.macro_session_id] = split_name
            for member in profile.members:
                entry_assignment[member.key] = (split_name, profile.macro_session_id)

    return ms_to_split, entry_assignment


def _distribute_sessions_to_folds(
    profiles: list[MacroSessionProfile],
    n_folds: int,
) -> list[list[MacroSessionProfile]]:
    """Assign each class's macro-sessions descending by size into ``n_folds`` eval folds."""

    ordered = sorted(profiles, key=lambda p: (-p.image_count, p.macro_session_id))
    folds: list[list[MacroSessionProfile]] = [[] for _ in range(n_folds)]
    for rank, profile in enumerate(ordered):
        cycle, rem = divmod(rank, n_folds)
        fold_idx = rem if cycle % 2 == 0 else (n_folds - 1 - rem)
        folds[fold_idx].append(profile)
    return folds


def build_groupkfold_plan(
    profiles_by_class: dict[str, list[MacroSessionProfile]],
    n_folds: int = GROUPKFOLD_N_FOLDS,
) -> list[GroupKFoldRow]:
    """Construct an ``n_folds`` macro-session GroupKFold evaluation plan with dual classes."""

    clean_profiles = profiles_by_class["clean"]
    dirty_profiles = profiles_by_class["dirty"]
    if len(clean_profiles) < n_folds or len(dirty_profiles) < n_folds:
        raise ValueError(
            f"Cannot form {n_folds}-fold GroupKFold where every fold evaluates both classes: "
            f"clean={len(clean_profiles)}, dirty={len(dirty_profiles)}."
        )

    clean_folds = _distribute_sessions_to_folds(clean_profiles, n_folds)
    dirty_folds = _distribute_sessions_to_folds(dirty_profiles, n_folds)

    rows: list[GroupKFoldRow] = []
    for fold_idx in range(n_folds):
        eval_c = clean_folds[fold_idx]
        eval_d = dirty_folds[fold_idx]
        eval_c_ids = {p.macro_session_id for p in eval_c}
        eval_d_ids = {p.macro_session_id for p in eval_d}

        train_c = [p for p in clean_profiles if p.macro_session_id not in eval_c_ids]
        train_d = [p for p in dirty_profiles if p.macro_session_id not in eval_d_ids]

        eval_c_cnt = sum(p.image_count for p in eval_c)
        eval_d_cnt = sum(p.image_count for p in eval_d)
        train_c_cnt = sum(p.image_count for p in train_c)
        train_d_cnt = sum(p.image_count for p in train_d)

        outlier_notes = [
            f"{p.macro_session_id}[{','.join(p.domain_tags)}]"
            for p in (*eval_c, *eval_d)
            if p.domain_tags
        ]
        note = (
            "Holds out exclusive domain/outlier session(s): " + "; ".join(outlier_notes)
            if outlier_notes
            else "Daytime / representative capture conditions held out."
        )

        rows.append(
            GroupKFoldRow(
                fold_id=fold_idx + 1,
                eval_clean_sessions=tuple(p.macro_session_id for p in eval_c),
                eval_dirty_sessions=tuple(p.macro_session_id for p in eval_d),
                eval_clean_count=eval_c_cnt,
                eval_dirty_count=eval_d_cnt,
                eval_total=eval_c_cnt + eval_d_cnt,
                eval_ratio_clean_to_dirty=round(eval_c_cnt / max(eval_d_cnt, 1), 2),
                train_clean_sessions=tuple(p.macro_session_id for p in train_c),
                train_dirty_sessions=tuple(p.macro_session_id for p in train_d),
                train_clean_count=train_c_cnt,
                train_dirty_count=train_d_cnt,
                train_total=train_c_cnt + train_d_cnt,
                train_ratio_clean_to_dirty=round(train_c_cnt / max(train_d_cnt, 1), 2),
                both_classes_in_eval=(eval_c_cnt > 0 and eval_d_cnt > 0),
                both_classes_in_train=(train_c_cnt > 0 and train_d_cnt > 0),
                fold_notes=note,
            )
        )

    return rows


def _verify_macro_invariants(
    retained: list[SourceImageEntry],
    entry_assignment: dict[str, tuple[str, str]],
    processed_list: list[ProcessedImageMetrics],
) -> None:
    """Enforce zero cluster leakage, zero session leakage, and exact SHA uniqueness."""

    cluster_splits: dict[str, set[str]] = defaultdict(set)
    session_splits: dict[str, set[str]] = defaultdict(set)
    for entry in retained:
        split_name, ms_id = entry_assignment[entry.key]
        session_splits[ms_id].add(split_name)
        if entry.duplicate_cluster_id:
            cluster_splits[entry.duplicate_cluster_id].add(split_name)

    cross_clusters = {cid: s for cid, s in cluster_splits.items() if len(s) > 1}
    if cross_clusters:
        raise RuntimeError(f"Duplicate clusters crossed splits: {cross_clusters}")

    cross_sessions = {ms: s for ms, s in session_splits.items() if len(s) > 1}
    if cross_sessions:
        raise RuntimeError(f"Macro-sessions crossed splits: {cross_sessions}")

    if any(not p.processed_readable for p in processed_list):
        raise RuntimeError("One or more processed images failed post-write readability verification.")

    proc_shas = [p.processed_sha256 for p in processed_list]
    if len(set(proc_shas)) != len(proc_shas):
        dup_cnt = len(proc_shas) - len(set(proc_shas))
        raise RuntimeError(
            f"Detected {dup_cnt} duplicate 224x224 processed SHA-256 hash(es) after exact-source removal."
        )


def _write_summary(
    summary_path: Path,
    summary: MacroPreparationSummary,
    profiles_by_class: dict[str, list[MacroSessionProfile]],
    kfold_rows: list[GroupKFoldRow],
    input_dir: Path,
    output_dir: Path,
    session_gap_seconds: int,
) -> None:
    lines = [
        "SUPRA SolNet Revised Macro-Session Dataset Preparation Summary",
        "=" * 64,
        f"Source directory     : {input_dir}",
        f"Output directory     : {output_dir}",
        f"Session gap window   : {session_gap_seconds} seconds",
        f"Resized dimensions   : {TARGET_SIZE[0]}x{TARGET_SIZE[1]} (aspect-ratio letterboxed)",
        "Original files       : Preserved completely untouched",
        "Prior processed_solnet : Preserved completely untouched",
        "",
        "--- INCLUSION & EXCLUSION COUNTS ---",
        f"Total source images                : {summary.total_source_images}",
        f"Audit-excluded (EXCLUDE_DUPLICATE) : {summary.audit_excluded_images}",
        f"Explicit exact-source exclusions   : {summary.explicit_exact_excluded_images}",
        f"Retained unique-source images      : {summary.retained_images} ({summary.retained_by_class})",
        "",
        "--- EXPLICIT EXACT-SOURCE DUPLICATE EXCLUSIONS ---",
    ]
    for rec in summary.explicit_exclusions:
        lines.append(
            f"  {rec.cluster_id} ({rec.class_label}) sha256={rec.sha256[:16]}... | "
            f"excluded={rec.excluded_relative_path} | kept={rec.kept_twin_relative_path}"
        )

    lines.extend(["", "--- MACRO-SESSION PROFILES & SPLIT ASSIGNMENTS ---"])
    for cls in SOLNET_CLASSES:
        lines.append(f"Class: {cls}")
        for prof in profiles_by_class[cls]:
            split_name = summary.macro_session_assignments[prof.macro_session_id]
            tags = ",".join(prof.domain_tags) if prof.domain_tags else "DAYTIME_STANDARD"
            lines.append(
                f"  {prof.macro_session_id} -> {split_name:<10s} n={prof.image_count:3d} "
                f"({prof.share_of_class_pct:5.2f}%) L/P={prof.landscape_count}/{prof.portrait_count} "
                f"lum={prof.mean_luminance:5.1f} cam={prof.dominant_camera} tags=[{tags}] "
                f"[{prof.start_timestamp} .. {prof.end_timestamp}]"
            )

    lines.extend(["", "--- FINAL SPLIT DISTRIBUTIONS ---"])
    for split_name in SPLITS:
        c_cnt = summary.split_counts[split_name]["clean"]
        d_cnt = summary.split_counts[split_name]["dirty"]
        tot = c_cnt + d_cnt
        pct = 100.0 * tot / max(summary.retained_images, 1)
        lines.append(
            f"  {split_name:<10s} total={tot:4d} ({pct:5.2f}%) | clean={c_cnt:3d} | dirty={d_cnt:3d}"
        )

    lines.extend(["", "--- 5-FOLD MACRO-SESSION GROUPKFOLD PLAN ---"])
    for fold in kfold_rows:
        lines.append(
            f"  Fold {fold.fold_id}: eval=({','.join(fold.eval_clean_sessions)} [{fold.eval_clean_count}] + "
            f"{','.join(fold.eval_dirty_sessions)} [{fold.eval_dirty_count}], total={fold.eval_total}, "
            f"ratio={fold.eval_ratio_clean_to_dirty:.2f}:1) | "
            f"train=(clean={fold.train_clean_count}, dirty={fold.train_dirty_count}, total={fold.train_total}, "
            f"ratio={fold.train_ratio_clean_to_dirty:.2f}:1) | {fold.fold_notes}"
        )

    lines.extend(["", "--- WARNINGS & LIMITATIONS ---"])
    for warning in summary.warnings:
        lines.append(f"  - {warning}")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_macro_preparation(
    input_dir: Path,
    clusters_csv: Path,
    exclusions_csv: Path,
    output_dir: Path,
    session_gap_seconds: int = MACRO_SESSION_GAP_SECONDS,
    n_folds: int = GROUPKFOLD_N_FOLDS,
) -> MacroPreparationSummary:
    """Execute revised 300s macro-session preparation into ``output_dir``."""

    entries = collect_solnet_entries(input_dir, clusters_csv, exclusions_csv)
    audit_excluded = [e for e in entries if not e.included]

    entries, explicit_exclusions = deduplicate_exact_source_clusters(entries)
    retained = [e for e in entries if e.included]

    retained_source_shas = [e.sha256 for e in retained]
    warnings: list[str] = []
    residual_dups = len(retained_source_shas) - len(set(retained_source_shas))
    if residual_dups > 0:
        warnings.append(
            f"Detected {residual_dups} residual exact source SHA-256 duplicate(s) across clusters/singletons."
        )

    macro_groups = build_macro_sessions(retained, session_gap_seconds=session_gap_seconds)
    profiles_by_class = compute_session_profiles(macro_groups)
    ms_to_split, entry_assignment = assign_macro_sessions_to_splits(profiles_by_class)
    kfold_rows = build_groupkfold_plan(profiles_by_class, n_folds=n_folds)

    for split_name in SPLITS:
        for cls in SOLNET_CLASSES:
            (output_dir / split_name / cls).mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[SourceImageEntry, str, Path]] = []
    per_split_class_idx: Counter[tuple[str, str]] = Counter()
    retained_sorted = sorted(
        retained,
        key=lambda e: (
            SPLITS.index(entry_assignment[e.key][0]),
            SOLNET_CLASSES.index(e.label),
            e.relative_path.lower(),
        ),
    )
    for entry in retained_sorted:
        split_name, _ms_id = entry_assignment[entry.key]
        idx = per_split_class_idx[(split_name, entry.label)]
        per_split_class_idx[(split_name, entry.label)] += 1
        dest_name = f"{entry.label}_{idx:05d}_{entry.source_path.stem}.jpg"
        tasks.append((entry, split_name, output_dir / split_name / entry.label / dest_name))

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        processed_list = list(pool.map(_process_and_verify_one, tasks))

    _verify_macro_invariants(retained, entry_assignment, processed_list)
    processed_by_key = {m.source_key: m for m in processed_list}

    # 1. Explicit exact-source duplicate exclusions CSV
    _write_csv(
        output_dir / "explicit_duplicate_exclusions.csv",
        [
            {
                "cluster_id": r.cluster_id,
                "class_label": r.class_label,
                "excluded_relative_path": r.excluded_relative_path,
                "excluded_path": str(r.excluded_path),
                "kept_twin_relative_path": r.kept_twin_relative_path,
                "kept_twin_path": str(r.kept_twin_path),
                "excluded_role": r.excluded_role,
                "kept_twin_role": r.kept_twin_role,
                "sha256": r.sha256,
                "file_size_bytes": r.file_size_bytes,
                "width": r.width,
                "height": r.height,
                "review_reasons": r.review_reasons,
                "reason": r.reason,
            }
            for r in explicit_exclusions
        ],
        [
            "cluster_id",
            "class_label",
            "excluded_relative_path",
            "excluded_path",
            "kept_twin_relative_path",
            "kept_twin_path",
            "excluded_role",
            "kept_twin_role",
            "sha256",
            "file_size_bytes",
            "width",
            "height",
            "review_reasons",
            "reason",
        ],
    )

    # 2. Macro-sessions CSV
    session_rows: list[dict[str, object]] = []
    for cls in SOLNET_CLASSES:
        for prof in profiles_by_class[cls]:
            session_rows.append(
                {
                    "macro_session_id": prof.macro_session_id,
                    "class_label": prof.class_label,
                    "assigned_split": ms_to_split[prof.macro_session_id],
                    "image_count": prof.image_count,
                    "share_of_class_pct": prof.share_of_class_pct,
                    "start_timestamp": prof.start_timestamp,
                    "end_timestamp": prof.end_timestamp,
                    "duration_seconds": prof.duration_seconds,
                    "duplicate_cluster_count": prof.duplicate_cluster_count,
                    "review_cluster_image_count": prof.review_cluster_image_count,
                    "review_hold_image_count": prof.review_hold_image_count,
                    "landscape_count": prof.landscape_count,
                    "portrait_count": prof.portrait_count,
                    "square_count": prof.square_count,
                    "mean_r": prof.mean_r,
                    "mean_g": prof.mean_g,
                    "mean_b": prof.mean_b,
                    "mean_luminance": prof.mean_luminance,
                    "dominant_camera": prof.dominant_camera,
                    "exif_cameras": ";".join(prof.exif_cameras),
                    "domain_tags": ";".join(prof.domain_tags) if prof.domain_tags else "DAYTIME_STANDARD",
                }
            )
    _write_csv(
        output_dir / "macro_sessions.csv",
        session_rows,
        [
            "macro_session_id",
            "class_label",
            "assigned_split",
            "image_count",
            "share_of_class_pct",
            "start_timestamp",
            "end_timestamp",
            "duration_seconds",
            "duplicate_cluster_count",
            "review_cluster_image_count",
            "review_hold_image_count",
            "landscape_count",
            "portrait_count",
            "square_count",
            "mean_r",
            "mean_g",
            "mean_b",
            "mean_luminance",
            "dominant_camera",
            "exif_cameras",
            "domain_tags",
        ],
    )

    # 3. Manifest CSV covering all source images
    manifest_rows: list[dict[str, object]] = []
    for entry in entries:
        split_name, ms_id = entry_assignment.get(entry.key, ("", ""))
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
                "macro_session_id": ms_id,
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
    _write_csv(
        output_dir / "solnet_macro_manifest.csv",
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
            "macro_session_id",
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

    # 4. Split distribution and quality reports
    retained_by_class = {
        cls: sum(1 for e in retained if e.label == cls) for cls in SOLNET_CLASSES
    }
    split_counts: dict[str, dict[str, int]] = {
        split_name: {cls: 0 for cls in SOLNET_CLASSES} for split_name in SPLITS
    }
    dist_rows: list[dict[str, object]] = []
    quality_rows: list[dict[str, object]] = []

    for split_name in SPLITS:
        split_entries = [e for e in retained if entry_assignment[e.key][0] == split_name]
        split_total = len(split_entries)
        for cls in SOLNET_CLASSES:
            cls_entries = [e for e in split_entries if e.label == cls]
            split_counts[split_name][cls] = len(cls_entries)
            cls_sessions = sorted({entry_assignment[e.key][1] for e in cls_entries})
            cls_procs = [processed_by_key[e.key] for e in cls_entries]
            proc_shas = [p.processed_sha256 for p in cls_procs]
            src_shas = [e.sha256 for e in cls_entries]

            dist_rows.append(
                {
                    "split": split_name,
                    "class_label": cls,
                    "image_count": len(cls_entries),
                    "share_of_class_pct": round(
                        100.0 * len(cls_entries) / max(retained_by_class[cls], 1), 2
                    ),
                    "share_of_split_pct": round(
                        100.0 * len(cls_entries) / max(split_total, 1), 2
                    ),
                    "macro_session_count": len(cls_sessions),
                    "macro_sessions": ";".join(cls_sessions),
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
            quality_rows.append(
                {
                    "split": split_name,
                    "class_label": cls,
                    "image_count": len(cls_entries),
                    "all_processed_readable": all(p.processed_readable for p in cls_procs),
                    "target_dimensions": f"{TARGET_SIZE[0]}x{TARGET_SIZE[1]}",
                    "all_exact_224x224": all(
                        (p.processed_width, p.processed_height) == TARGET_SIZE
                        for p in cls_procs
                    ),
                    "landscape_count": sum(
                        1 for e in cls_entries if e.orig_width > e.orig_height
                    ),
                    "portrait_count": sum(
                        1 for e in cls_entries if e.orig_height > e.orig_width
                    ),
                    "mean_blur_laplacian_224": round(
                        sum(p.blur_laplacian for p in cls_procs) / max(len(cls_procs), 1), 2
                    ),
                    "low_blur_lt50_count": sum(
                        1 for p in cls_procs if p.blur_laplacian < LOW_BLUR_THRESHOLD
                    ),
                    "mean_brightness_224": round(
                        sum(p.mean_brightness for p in cls_procs) / max(len(cls_procs), 1), 2
                    ),
                    "unique_source_sha256": len(set(src_shas)),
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
            "macro_session_count",
            "macro_sessions",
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
            "landscape_count",
            "portrait_count",
            "mean_blur_laplacian_224",
            "low_blur_lt50_count",
            "mean_brightness_224",
            "unique_source_sha256",
            "unique_processed_sha256",
        ],
    )

    # 5. 5-fold macro-session GroupKFold CSV
    _write_csv(
        output_dir / "macro_session_groupkfold_plan.csv",
        [
            {
                "fold_id": row.fold_id,
                "eval_clean_sessions": ";".join(row.eval_clean_sessions),
                "eval_dirty_sessions": ";".join(row.eval_dirty_sessions),
                "eval_clean_count": row.eval_clean_count,
                "eval_dirty_count": row.eval_dirty_count,
                "eval_total": row.eval_total,
                "eval_ratio_clean_to_dirty": row.eval_ratio_clean_to_dirty,
                "train_clean_sessions": ";".join(row.train_clean_sessions),
                "train_dirty_sessions": ";".join(row.train_dirty_sessions),
                "train_clean_count": row.train_clean_count,
                "train_dirty_count": row.train_dirty_count,
                "train_total": row.train_total,
                "train_ratio_clean_to_dirty": row.train_ratio_clean_to_dirty,
                "both_classes_in_eval": row.both_classes_in_eval,
                "both_classes_in_train": row.both_classes_in_train,
                "fold_notes": row.fold_notes,
            }
            for row in kfold_rows
        ],
        [
            "fold_id",
            "eval_clean_sessions",
            "eval_dirty_sessions",
            "eval_clean_count",
            "eval_dirty_count",
            "eval_total",
            "eval_ratio_clean_to_dirty",
            "train_clean_sessions",
            "train_dirty_sessions",
            "train_clean_count",
            "train_dirty_count",
            "train_total",
            "train_ratio_clean_to_dirty",
            "both_classes_in_eval",
            "both_classes_in_train",
            "fold_notes",
        ],
    )

    warnings.append(
        "Unavoidable single-session domain exclusivity remains due to 5 macro-sessions per class: "
        "any session with unique lighting or camera metadata can appear in only one holdout split "
        "and is therefore recommended for evaluation via the 5-fold macro-session GroupKFold plan."
    )
    warnings.append(
        "SolNet contains clean and dirty classes only (no damaged class); outputs are isolated in "
        f"{output_dir} leaving existing processed_solnet/ and processed/ datasets untouched."
    )

    summary = MacroPreparationSummary(
        total_source_images=len(entries),
        audit_excluded_images=len(audit_excluded),
        explicit_exact_excluded_images=len(explicit_exclusions),
        retained_images=len(retained),
        retained_by_class=retained_by_class,
        macro_session_counts_by_class={
            cls: len(profiles_by_class[cls]) for cls in SOLNET_CLASSES
        },
        macro_session_assignments=ms_to_split,
        split_counts=split_counts,
        explicit_exclusions=tuple(explicit_exclusions),
        warnings=warnings,
    )
    _write_summary(
        output_dir / "preparation_summary.txt",
        summary,
        profiles_by_class,
        kfold_rows,
        input_dir,
        output_dir,
        session_gap_seconds,
    )
    return summary


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Prepare SolNet clean/dirty macro-session dataset with GroupKFold plan."
    )
    parser.add_argument("--input-dir", type=Path, default=paths.solnet_downloads_dir)
    parser.add_argument(
        "--clusters-csv", type=Path, default=paths.solnet_duplicate_clusters_path
    )
    parser.add_argument(
        "--exclusions-csv", type=Path, default=paths.solnet_duplicate_exclusions_path
    )
    parser.add_argument(
        "--output-dir", type=Path, default=paths.solnet_macro_processed_dir
    )
    parser.add_argument(
        "--session-gap-seconds", type=int, default=MACRO_SESSION_GAP_SECONDS
    )
    parser.add_argument("--n-folds", type=int, default=GROUPKFOLD_N_FOLDS)
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    summary = run_macro_preparation(
        input_dir=args.input_dir,
        clusters_csv=args.clusters_csv,
        exclusions_csv=args.exclusions_csv,
        output_dir=args.output_dir,
        session_gap_seconds=args.session_gap_seconds,
        n_folds=args.n_folds,
    )
    print(f"Total source images              : {summary.total_source_images}")
    print(f"Audit-excluded (EXCLUDE_DUPLICATE): {summary.audit_excluded_images}")
    print(f"Explicit exact-source exclusions : {summary.explicit_exact_excluded_images}")
    print(f"Retained unique-source images    : {summary.retained_images} ({summary.retained_by_class})")
    print(f"Macro-sessions per class         : {summary.macro_session_counts_by_class}")
    for split_name in SPLITS:
        print(f"  {split_name}: {summary.split_counts[split_name]}")
    print(f"Processed macro dataset written to: {args.output_dir}")


if __name__ == "__main__":
    main()
