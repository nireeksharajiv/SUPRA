"""Render a visual preview grid of E2A lighting & colour augmentation (no training).

Rows: daytime clean and dirty samples (to show dusk-like simulation of both classes) plus
real low-light reference sessions for comparison. Columns: unaugmented eval view, fixed
dusk-like / cool / warm-bright settings, and random draws from the actual E2A training
pipeline (geometric + photometric, before ToTensor/Normalize). Each tile is annotated with
mean luminance (L) and mean R/B ratio so augmented daytime tiles can be compared with the
real dusk session.

Outputs are written only to the E2A evaluation directory (``augmentation_preview``).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths
from ml.scripts.run_solnet_binary_e2a import load_session_domain_map, validate_isolated_e2a_paths
from ml.solnet_binary import (
    IMAGE_SIZE,
    RandomLightingColour,
    build_solnet_binary_transforms,
    load_manifest_samples,
    set_reproducible_seed,
)

FIXED_SETTINGS: list[tuple[str, dict[str, Any]]] = [
    (
        "Dusk-like",
        {"brightness": 0.60, "contrast": 0.90, "saturation": 0.85, "gamma": 1.25, "temperature": -1.0,
         "order": RandomLightingColour.OPERATIONS},
    ),
    (
        "Cool (t=-1)",
        {"temperature": -1.0, "order": ("temperature",)},
    ),
    (
        "Warm-bright",
        {"brightness": 1.30, "contrast": 1.10, "saturation": 1.20, "gamma": 0.80, "temperature": 1.0,
         "order": RandomLightingColour.OPERATIONS},
    ),
]
REFERENCE_SESSIONS = ("dirty_MS_03", "clean_MS_05")


def image_stats(image: Image.Image) -> tuple[float, float]:
    """Return ``(mean luminance, mean R / mean B)`` over the whole 224x224 tile."""

    arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    lum = float((0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).mean())
    rb = float(arr[..., 0].mean() / max(arr[..., 2].mean(), 1e-6))
    return lum, rb


def pil_train_pipeline() -> transforms.Compose:
    """Return the real E2A training transform truncated before ToTensor/Normalize."""

    train_tf, _ = build_solnet_binary_transforms(
        IMAGE_SIZE, right_angle_rotation=True, lighting_colour_augmentation=True
    )
    steps = list(train_tf.transforms)
    if not (isinstance(steps[-2], transforms.ToTensor) and isinstance(steps[-1], transforms.Normalize)):
        raise RuntimeError("Unexpected E2A train transform layout; expected ToTensor, Normalize at the end.")
    if not any(isinstance(s, RandomLightingColour) for s in steps[:-2]):
        raise RuntimeError("RandomLightingColour must precede ToTensor/Normalize in the E2A pipeline.")
    return transforms.Compose(steps[:-2])


def select_preview_rows(
    manifest_csv: Path,
    sessions_csv: Path,
    per_class: int,
    seed: int,
) -> list[tuple[str, Any]]:
    """Pick deterministic daytime clean/dirty samples plus one image from each reference session."""

    samples = load_manifest_samples(manifest_csv)
    domains = load_session_domain_map(sessions_csv)
    rng = random.Random(seed)
    rows: list[tuple[str, Any]] = []
    for label in ("clean", "dirty"):
        pool = sorted(
            (s for s in samples
             if s.label == label and domains.get(s.macro_session_id, {}).get("lighting_domain") == "daytime"),
            key=lambda s: str(s.processed_path),
        )
        if len(pool) < per_class:
            raise ValueError(f"Not enough daytime {label} samples for preview: {len(pool)}")
        for s in rng.sample(pool, per_class):
            rows.append((f"{label} daytime ({s.macro_session_id})", s))
    for sid in REFERENCE_SESSIONS:
        pool = sorted((s for s in samples if s.macro_session_id == sid), key=lambda s: str(s.processed_path))
        if pool:
            s = rng.choice(pool)
            rows.append((f"REAL {s.label} {domains.get(sid, {}).get('domain_tags', '')} ({sid})", s))
    return rows


def render_preview(
    manifest_csv: Path,
    sessions_csv: Path,
    output_dir: Path,
    per_class: int = 2,
    random_draws: int = 4,
    seed: int = 42,
    tile: int = 168,
) -> dict[str, Path]:
    validate_isolated_e2a_paths(get_paths().solnet_binary_e2a_groupkfold_models_dir, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = select_preview_rows(manifest_csv, sessions_csv, per_class, seed)
    pipeline = pil_train_pipeline()
    set_reproducible_seed(seed)

    col_titles = ["Original (eval)"] + [name for name, _ in FIXED_SETTINGS] + [
        f"Random E2A #{i + 1}" for i in range(random_draws)
    ]
    try:
        font = ImageFont.truetype("arial.ttf", 13)
        font_small = ImageFont.truetype("arial.ttf", 12)
        font_title = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = font_small = font_title = ImageFont.load_default()

    left, top, label_h, row_title_h, pad = 12, 96, 20, 20, 8
    width = left * 2 + len(col_titles) * (tile + pad)
    height = top + len(rows) * (row_title_h + tile + label_h + pad) + 10
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((left, 10), "SUPRA E2A - lighting & colour augmentation preview (training only; eval is never augmented)",
              fill=(20, 28, 40), font=font_title)
    draw.text((left, 36), repr(RandomLightingColour()), fill=(60, 72, 90), font=font_small)
    draw.text((left, 54), "Random columns = full E2A train pipeline (right-angle rot, flip, rot(8), photometric). "
              "L = mean luminance, R/B = red/blue ratio (real dusk session dirty_MS_03: L~64, R/B~0.39).",
              fill=(60, 72, 90), font=font_small)
    for c, title in enumerate(col_titles):
        draw.text((left + c * (tile + pad), top - 18), title, fill=(20, 28, 40), font=font)

    stats_rows: list[dict[str, Any]] = []
    y = top
    for row_label, sample in rows:
        draw.text((left, y), row_label, fill=(120, 30, 30) if row_label.startswith("REAL") else (20, 28, 40), font=font)
        y_img = y + row_title_h
        with Image.open(sample.processed_path) as im:
            original = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        tiles: list[tuple[str, Image.Image, str]] = [("Original (eval)", original, "{}")]
        for name, params in FIXED_SETTINGS:
            tiles.append((name, RandomLightingColour.apply(original, params), json.dumps(params)))
        for i in range(random_draws):
            tiles.append((f"Random E2A #{i + 1}", pipeline(original), "random"))
        for c, (col_name, img, params_txt) in enumerate(tiles):
            x = left + c * (tile + pad)
            canvas.paste(img.resize((tile, tile)), (x, y_img))
            lum, rb = image_stats(img)
            draw.text((x, y_img + tile + 3), f"L={lum:5.1f}  R/B={rb:4.2f}", fill=(40, 48, 60), font=font_small)
            stats_rows.append(
                {
                    "row": row_label,
                    "class_label": sample.label,
                    "macro_session_id": sample.macro_session_id,
                    "image_path": str(sample.processed_path),
                    "column": col_name,
                    "mean_luminance": round(lum, 2),
                    "r_over_b": round(rb, 4),
                    "params": params_txt,
                }
            )
        y = y_img + tile + label_h + pad

    png_path = output_dir / "e2a_augmentation_preview.png"
    csv_path = output_dir / "e2a_augmentation_preview_stats.csv"
    canvas.save(png_path, format="PNG")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stats_rows)
    return {"preview_png": png_path, "stats_csv": csv_path}


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(description="Render an E2A augmentation preview grid (no training).")
    parser.add_argument("--manifest-csv", type=Path, default=paths.solnet_macro_manifest_path)
    parser.add_argument("--sessions-csv", type=Path, default=paths.solnet_macro_sessions_path)
    parser.add_argument(
        "--output-dir", type=Path, default=paths.solnet_binary_e2a_groupkfold_eval_dir / "augmentation_preview"
    )
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--random-draws", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    out = render_preview(
        manifest_csv=args.manifest_csv,
        sessions_csv=args.sessions_csv,
        output_dir=args.output_dir,
        per_class=args.per_class,
        random_draws=args.random_draws,
        seed=args.seed,
    )
    for name, path in out.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
