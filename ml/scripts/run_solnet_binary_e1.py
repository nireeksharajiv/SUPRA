"""Run Experiment E1: Right-angle rotation augmentation (0/90/180/270 deg) on 5-fold GroupKFold.

Strictly preserves all baseline checkpoints, configs, split assignments, and results
while storing E1 outputs inside isolated ``e1_orientation_groupkfold`` directories and
comparing portrait vs. landscape dirty recall against the preserved baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths
from ml.scripts.evaluate_solnet_binary_groupkfold import run_groupkfold_evaluation
from ml.solnet_binary import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
)

E1_EXPERIMENT_NAME = "solnet_binary_e1_orientation_groupkfold"


def validate_isolated_e1_paths(models_dir: Path, results_dir: Path) -> None:
    """Prevent accidental writes into baseline, holdout, or production directories."""

    paths = get_paths()
    protected_dirs = {
        paths.models_dir.resolve(),
        paths.solnet_binary_models_dir.resolve(),
        paths.solnet_binary_groupkfold_models_dir.resolve(),
        paths.evaluation_dir.resolve(),
        paths.solnet_binary_evaluation_dir.resolve(),
        paths.solnet_binary_holdout_eval_dir.resolve(),
        paths.solnet_binary_groupkfold_eval_dir.resolve(),
    }
    resolved_models = models_dir.resolve()
    resolved_results = results_dir.resolve()
    if resolved_models in protected_dirs:
        raise ValueError(
            f"Refusing to write E1 models into protected directory: {resolved_models}"
        )
    if resolved_results in protected_dirs:
        raise ValueError(
            f"Refusing to write E1 evaluation outputs into protected directory: {resolved_results}"
        )
    if resolved_models == paths.solnet_binary_groupkfold_eval_dir.resolve():
        raise ValueError(f"Invalid E1 models path: {resolved_models}")


def _orientation_from_dims(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in manifest: {width}x{height}")
    if width > height:
        return "landscape"
    if height > width:
        return "portrait"
    return "square"


def load_manifest_orientation_map(manifest_csv: Path) -> dict[str, dict[str, str]]:
    """Map normalized processed image paths to original manifest orientation metadata."""

    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")

    mapping: dict[str, dict[str, str]] = {}
    with manifest_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "included_in_processed",
            "processed_path",
            "orig_width",
            "orig_height",
            "macro_session_id",
            "class_label",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest CSV missing columns {sorted(missing)}: {manifest_csv}")

        for row in reader:
            if row["included_in_processed"] != "True":
                continue
            proc_key = str(Path(row["processed_path"]).resolve()).lower()
            orig_w = int(row["orig_width"])
            orig_h = int(row["orig_height"])
            mapping[proc_key] = {
                "orientation": _orientation_from_dims(orig_w, orig_h),
                "orig_width": str(orig_w),
                "orig_height": str(orig_h),
                "macro_session_id": row["macro_session_id"].strip(),
                "class_label": row["class_label"].strip(),
            }
    if not mapping:
        raise ValueError(f"No included images found in manifest: {manifest_csv}")
    return mapping


def evaluate_orientation_recall(
    eval_dir: Path,
    orientation_map: dict[str, dict[str, str]],
    fold_ids: list[int],
) -> list[dict[str, Any]]:
    """Compute pooled and fold-wise dirty/clean recall broken down by original orientation."""

    joined_by_fold: dict[int, list[dict[str, str]]] = {}
    pooled: list[dict[str, str]] = []

    for fold_id in fold_ids:
        pred_csv = eval_dir / f"fold_{fold_id:02d}" / f"fold_{fold_id:02d}_predictions.csv"
        if not pred_csv.exists():
            raise FileNotFoundError(f"Missing fold predictions CSV: {pred_csv}")
        fold_rows: list[dict[str, str]] = []
        with pred_csv.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                proc_key = str(Path(row["image_path"]).resolve()).lower()
                if proc_key not in orientation_map:
                    raise KeyError(
                        f"Prediction image missing from manifest orientation map: {row['image_path']}"
                    )
                meta = orientation_map[proc_key]
                joined = {
                    "true_label": row["true_label"],
                    "predicted_label": row["predicted_label"],
                    "orientation": meta["orientation"],
                }
                fold_rows.append(joined)
                pooled.append(joined)
        joined_by_fold[fold_id] = fold_rows

    def _calc_row(scope: str, orient: str, items: list[dict[str, str]]) -> dict[str, Any]:
        sub = [x for x in items if x["orientation"] == orient]
        dirty = [x for x in sub if x["true_label"] == "dirty"]
        clean = [x for x in sub if x["true_label"] == "clean"]
        tp = sum(1 for x in dirty if x["predicted_label"] == "dirty")
        fn = len(dirty) - tp
        tn = sum(1 for x in clean if x["predicted_label"] == "clean")
        fp = len(clean) - tn
        dirty_prec = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        dirty_rec = (100.0 * tp / len(dirty)) if dirty else 0.0
        clean_rec = (100.0 * tn / len(clean)) if clean else 0.0
        return {
            "scope": scope,
            "orientation": orient,
            "dirty_count": len(dirty),
            "dirty_TP": tp,
            "dirty_FN": fn,
            "dirty_precision_pct": round(dirty_prec, 2),
            "dirty_recall_pct": round(dirty_rec, 2),
            "clean_count": len(clean),
            "clean_TN": tn,
            "clean_FP": fp,
            "clean_recall_pct": round(clean_rec, 2),
        }

    results: list[dict[str, Any]] = []
    for scope, subset in [("ALL_FOLDS_POOLED", pooled)] + [
        (f"fold_{fid:02d}", joined_by_fold[fid]) for fid in fold_ids
    ]:
        for orient in ("landscape", "portrait"):
            results.append(_calc_row(scope, orient, subset))
    return results


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_e1_comparison_reports(
    manifest_csv: Path,
    e1_eval_dir: Path,
    e1_summary: dict[str, Any],
    baseline_eval_dir: Optional[Path] = None,
) -> dict[str, Path]:
    """Write E1 orientation recall tables and read-only baseline comparison reports."""

    orientation_map = load_manifest_orientation_map(manifest_csv)
    fold_ids = [int(f["fold_id"]) for f in e1_summary["folds"]]
    e1_orient = evaluate_orientation_recall(e1_eval_dir, orientation_map, fold_ids)

    base_summary: Optional[dict[str, Any]] = None
    base_orient_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    if baseline_eval_dir is not None and (baseline_eval_dir / "groupkfold_summary.json").exists():
        base_summary = json.loads(
            (baseline_eval_dir / "groupkfold_summary.json").read_text(encoding="utf-8")
        )
        base_fold_ids = [int(f["fold_id"]) for f in base_summary["folds"]]
        if set(fold_ids).issubset(set(base_fold_ids)):
            base_orient = evaluate_orientation_recall(baseline_eval_dir, orientation_map, fold_ids)
            base_orient_lookup = {(r["scope"], r["orientation"]): r for r in base_orient}

    orient_csv_rows: list[dict[str, Any]] = []
    for row in e1_orient:
        enriched = dict(row)
        b_row = base_orient_lookup.get((row["scope"], row["orientation"]))
        enriched["baseline_dirty_recall_pct"] = (
            b_row["dirty_recall_pct"] if b_row is not None else ""
        )
        enriched["delta_dirty_recall_pct"] = (
            round(row["dirty_recall_pct"] - b_row["dirty_recall_pct"], 2)
            if b_row is not None
            else ""
        )
        orient_csv_rows.append(enriched)

    orient_path = e1_eval_dir / "e1_orientation_recall.csv"
    _write_csv(orient_path, orient_csv_rows, list(orient_csv_rows[0].keys()))

    e1_pooled_land = next(
        r for r in e1_orient if r["scope"] == "ALL_FOLDS_POOLED" and r["orientation"] == "landscape"
    )
    e1_pooled_port = next(
        r for r in e1_orient if r["scope"] == "ALL_FOLDS_POOLED" and r["orientation"] == "portrait"
    )
    e1_gap = round(e1_pooled_land["dirty_recall_pct"] - e1_pooled_port["dirty_recall_pct"], 2)

    comparison_rows: list[dict[str, Any]] = []
    metric_specs = [
        ("Accuracy (%)", "accuracy", 100.0),
        ("Dirty Precision (%)", "precision_dirty", 100.0),
        ("Dirty Recall (%)", "recall_dirty", 100.0),
        ("Dirty F1 (%)", "f1_dirty", 100.0),
        ("Macro F1 (%)", "macro_f1", 100.0),
    ]
    for display, key, scale in metric_specs:
        e1_m = round(float(e1_summary["summary_metrics"][key]["mean"]) * scale, 2)
        e1_s = round(float(e1_summary["summary_metrics"][key]["std"]) * scale, 2)
        b_m = (
            round(float(base_summary["summary_metrics"][key]["mean"]) * scale, 2)
            if base_summary is not None
            else ""
        )
        b_s = (
            round(float(base_summary["summary_metrics"][key]["std"]) * scale, 2)
            if base_summary is not None
            else ""
        )
        comparison_rows.append(
            {
                "metric": display,
                "baseline_mean": b_m,
                "baseline_std": b_s,
                "e1_mean": e1_m,
                "e1_std": e1_s,
                "delta_mean": round(e1_m - b_m, 2) if isinstance(b_m, float) else "",
            }
        )

    b_pooled_land = base_orient_lookup.get(("ALL_FOLDS_POOLED", "landscape"))
    b_pooled_port = base_orient_lookup.get(("ALL_FOLDS_POOLED", "portrait"))
    b_gap = (
        round(b_pooled_land["dirty_recall_pct"] - b_pooled_port["dirty_recall_pct"], 2)
        if b_pooled_land and b_pooled_port
        else ""
    )

    for label, e1_val, b_val in [
        (
            "Pooled Landscape Dirty Recall (%)",
            e1_pooled_land["dirty_recall_pct"],
            b_pooled_land["dirty_recall_pct"] if b_pooled_land else "",
        ),
        (
            "Pooled Portrait Dirty Recall (%)",
            e1_pooled_port["dirty_recall_pct"],
            b_pooled_port["dirty_recall_pct"] if b_pooled_port else "",
        ),
        ("Landscape - Portrait Recall Gap (pp)", e1_gap, b_gap),
    ]:
        comparison_rows.append(
            {
                "metric": label,
                "baseline_mean": b_val,
                "baseline_std": "",
                "e1_mean": e1_val,
                "e1_std": "",
                "delta_mean": round(e1_val - b_val, 2) if isinstance(b_val, float) else "",
            }
        )

    comp_path = e1_eval_dir / "e1_vs_baseline_comparison.csv"
    _write_csv(comp_path, comparison_rows, list(comparison_rows[0].keys()))

    report_lines = [
        "SUPRA SolNet Binary Experiment E1 - Orientation Augmentation Report",
        "=" * 68,
        f"Experiment Name  : {e1_summary.get('experiment_name', E1_EXPERIMENT_NAME)}",
        f"Base Seed        : {e1_summary.get('base_seed')}",
        f"Train Augs       : {e1_summary.get('train_augmentations')}",
        f"Eval Augs        : {e1_summary.get('eval_augmentations')}",
        f"Hyperparameters  : {json.dumps(e1_summary.get('hyperparameters', {}))}",
        f"Pooled OOF CM    : {e1_summary.get('pooled_confusion_matrix')}",
        "",
        "--- E1 VS BASELINE COMPARISON ---",
    ]
    for crow in comparison_rows:
        b_str = f"{crow['baseline_mean']}" + (f" +/- {crow['baseline_std']}" if crow["baseline_std"] != "" else "")
        e_str = f"{crow['e1_mean']}" + (f" +/- {crow['e1_std']}" if crow["e1_std"] != "" else "")
        report_lines.append(
            f"  {crow['metric']:<38s} | Base={b_str:<16s} | E1={e_str:<16s} | Delta={crow['delta_mean']}"
        )

    report_lines.append("\n--- PER-FOLD ORIENTATION DIRTY RECALL (ORIGINAL METADATA) ---")
    for r in orient_csv_rows:
        if r["scope"] != "ALL_FOLDS_POOLED":
            report_lines.append(
                f"  {r['scope']} {r['orientation']:<9s}: E1={r['dirty_TP']:3d}/{r['dirty_count']:3d} "
                f"({r['dirty_recall_pct']:5.2f}%) | Base={r['baseline_dirty_recall_pct']}% "
                f"| Delta={r['delta_dirty_recall_pct']}"
            )

    report_path = e1_eval_dir / "e1_experiment_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "orientation_recall_csv": orient_path,
        "comparison_csv": comp_path,
        "report_txt": report_path,
    }


def run_e1_experiment(
    manifest_csv: Path,
    plan_csv: Path,
    models_dir: Path,
    results_dir: Path,
    baseline_eval_dir: Optional[Path] = None,
    fold_ids: Optional[list[int]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    patience: int = DEFAULT_PATIENCE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = DEFAULT_SEED,
    use_nested_val: bool = True,
    requested_device: Optional[str] = None,
    pretrained: bool = True,
    verbose: bool = True,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Run Experiment E1 end-to-end into isolated E1 directories."""

    validate_isolated_e1_paths(models_dir, results_dir)
    e1_summary = run_groupkfold_evaluation(
        manifest_csv=manifest_csv,
        plan_csv=plan_csv,
        models_dir=models_dir,
        results_dir=results_dir,
        fold_ids=fold_ids,
        batch_size=batch_size,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
        patience=patience,
        num_workers=num_workers,
        seed=seed,
        use_nested_val=use_nested_val,
        requested_device=requested_device,
        pretrained=pretrained,
        right_angle_rotation=True,
        experiment_name=E1_EXPERIMENT_NAME,
        verbose=verbose,
    )
    report_paths = generate_e1_comparison_reports(
        manifest_csv=manifest_csv,
        e1_eval_dir=results_dir,
        e1_summary=e1_summary,
        baseline_eval_dir=baseline_eval_dir,
    )
    return e1_summary, report_paths


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Experiment E1: Right-angle rotation (0/90/180/270) across 5-fold GroupKFold."
    )
    parser.add_argument("--manifest-csv", type=Path, default=paths.solnet_macro_manifest_path)
    parser.add_argument("--plan-csv", type=Path, default=paths.solnet_macro_groupkfold_plan_path)
    parser.add_argument(
        "--models-dir", type=Path, default=paths.solnet_binary_e1_groupkfold_models_dir
    )
    parser.add_argument(
        "--results-dir", type=Path, default=paths.solnet_binary_e1_groupkfold_eval_dir
    )
    parser.add_argument(
        "--baseline-eval-dir", type=Path, default=paths.solnet_binary_groupkfold_eval_dir
    )
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-nested-val", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    e1_summary, report_paths = run_e1_experiment(
        manifest_csv=args.manifest_csv,
        plan_csv=args.plan_csv,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        baseline_eval_dir=args.baseline_eval_dir,
        fold_ids=args.folds,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
        use_nested_val=not args.no_nested_val,
        requested_device=args.device,
        pretrained=True,
        verbose=True,
    )
    print(f"\nE1 summary saved to   : {args.results_dir / 'groupkfold_summary.json'}")
    print(f"E1 orientation recall : {report_paths['orientation_recall_csv']}")
    print(f"E1 vs Baseline CSV    : {report_paths['comparison_csv']}")
    print(f"E1 mean Macro F1      : {e1_summary['summary_metrics']['macro_f1']['mean']:.4f}")


if __name__ == "__main__":
    main()
