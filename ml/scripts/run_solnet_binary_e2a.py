"""Run Experiment E2A: lighting & colour augmentation on top of E1 (5-fold GroupKFold).

E2A keeps E1's right-angle rotation, fold plan, nested-validation selection, seeds and
hyperparameters, and replaces E1's mild ``ColorJitter(brightness=0.15, contrast=0.15)``
with ``RandomLightingColour`` (brightness, contrast, saturation, gamma, colour temperature).
Evaluation images are never augmented.

All outputs go to isolated ``e2a_lighting_colour_groupkfold`` directories. Baseline and E1
directories are only ever read (for comparison reports), never written.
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
from ml.scripts.run_solnet_binary_e1 import (
    _write_csv,
    evaluate_orientation_recall,
    load_manifest_orientation_map,
)
from ml.solnet_binary import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
)

E2A_EXPERIMENT_NAME = "solnet_binary_e2a_lighting_colour_groupkfold"
LOW_LIGHT_TAGS = {"LOW_LIGHT_DOMAIN", "BLUE_CAST_SKY_DOMAIN"}
LIGHTING_DOMAINS = ("low_light_or_blue_cast", "daytime")


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_isolated_e2a_paths(models_dir: Path, results_dir: Path) -> None:
    """Refuse any E2A write target that is, or lies inside, a baseline/E1/holdout/production dir."""

    paths = get_paths()
    # Parent directories: E2A may live *inside* them, but must never *be* them.
    exact_protected = {
        paths.models_dir.resolve(),
        paths.solnet_binary_models_dir.resolve(),
        paths.evaluation_dir.resolve(),
        paths.solnet_binary_evaluation_dir.resolve(),
    }
    # Experiment directories: E2A must be neither equal to nor nested inside them.
    tree_protected = {
        paths.solnet_binary_groupkfold_models_dir.resolve(),
        paths.solnet_binary_e1_groupkfold_models_dir.resolve(),
        paths.solnet_binary_holdout_eval_dir.resolve(),
        paths.solnet_binary_groupkfold_eval_dir.resolve(),
        paths.solnet_binary_e1_groupkfold_eval_dir.resolve(),
    }
    resolved_models = models_dir.resolve()
    resolved_results = results_dir.resolve()
    if resolved_models == resolved_results:
        raise ValueError(f"E2A models and results directories must differ: {resolved_models}")
    for label, target in (("models", resolved_models), ("evaluation outputs", resolved_results)):
        if target in exact_protected:
            raise ValueError(f"Refusing to write E2A {label} into protected directory: {target}")
        for protected in tree_protected:
            if _is_within(target, protected):
                raise ValueError(
                    f"Refusing to write E2A {label} into protected baseline/E1 directory: {target}"
                )


def ensure_no_existing_e2a_outputs(
    models_dir: Path,
    results_dir: Path,
    allow_overwrite: bool = False,
) -> None:
    """Stop a re-run from silently replacing an earlier E2A run's checkpoints or results."""

    if allow_overwrite:
        return
    existing: list[Path] = []
    summary = results_dir / "groupkfold_summary.json"
    if summary.exists():
        existing.append(summary)
    if models_dir.exists():
        existing.extend(sorted(models_dir.glob("fold_*/*.pth")))
    if existing:
        raise FileExistsError(
            "E2A outputs already exist (pass --allow-overwrite to replace them): "
            + ", ".join(str(p) for p in existing[:5])
        )


def classify_lighting_domain(domain_tags: str) -> str:
    tags = {tok.strip() for tok in domain_tags.split(";") if tok.strip()}
    return "low_light_or_blue_cast" if tags & LOW_LIGHT_TAGS else "daytime"


def load_session_domain_map(sessions_csv: Path) -> dict[str, dict[str, str]]:
    """Map macro_session_id -> domain tags, mean luminance and coarse lighting domain."""

    if not sessions_csv.exists():
        raise FileNotFoundError(f"Macro sessions CSV not found: {sessions_csv}")
    mapping: dict[str, dict[str, str]] = {}
    with sessions_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"macro_session_id", "domain_tags"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Sessions CSV missing columns {sorted(missing)}: {sessions_csv}")
        for row in reader:
            sid = row["macro_session_id"].strip()
            tags = row.get("domain_tags", "").strip()
            mapping[sid] = {
                "domain_tags": tags,
                "mean_luminance": row.get("mean_luminance", "").strip(),
                "lighting_domain": classify_lighting_domain(tags),
            }
    return mapping


def _load_joined_predictions(
    eval_dir: Path,
    sample_map: dict[str, dict[str, str]],
    domain_map: dict[str, dict[str, str]],
    fold_ids: list[int],
) -> dict[int, list[dict[str, str]]]:
    joined: dict[int, list[dict[str, str]]] = {}
    for fold_id in fold_ids:
        pred_csv = eval_dir / f"fold_{fold_id:02d}" / f"fold_{fold_id:02d}_predictions.csv"
        if not pred_csv.exists():
            raise FileNotFoundError(f"Missing fold predictions CSV: {pred_csv}")
        rows: list[dict[str, str]] = []
        with pred_csv.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key = str(Path(row["image_path"]).resolve()).lower()
                if key not in sample_map:
                    raise KeyError(f"Prediction image missing from manifest: {row['image_path']}")
                sid = sample_map[key]["macro_session_id"]
                dom = domain_map.get(sid, {})
                rows.append(
                    {
                        "true_label": row["true_label"],
                        "predicted_label": row["predicted_label"],
                        "macro_session_id": sid,
                        "lighting_domain": dom.get("lighting_domain", "unknown"),
                        "domain_tags": dom.get("domain_tags", ""),
                    }
                )
        joined[fold_id] = rows
    return joined


def evaluate_session_recall(
    eval_dir: Path,
    sample_map: dict[str, dict[str, str]],
    domain_map: dict[str, dict[str, str]],
    fold_ids: list[int],
) -> list[dict[str, Any]]:
    """Per-fold, per-held-out-session recall of that session's own class."""

    joined = _load_joined_predictions(eval_dir, sample_map, domain_map, fold_ids)
    results: list[dict[str, Any]] = []
    for fold_id in fold_ids:
        by_session: dict[str, list[dict[str, str]]] = {}
        for row in joined[fold_id]:
            by_session.setdefault(row["macro_session_id"], []).append(row)
        for sid in sorted(by_session):
            items = by_session[sid]
            correct = sum(1 for x in items if x["predicted_label"] == x["true_label"])
            results.append(
                {
                    "fold_id": fold_id,
                    "macro_session_id": sid,
                    "class_label": items[0]["true_label"],
                    "lighting_domain": items[0]["lighting_domain"],
                    "domain_tags": items[0]["domain_tags"],
                    "count": len(items),
                    "correct": correct,
                    "class_recall_pct": round(100.0 * correct / len(items), 2),
                }
            )
    return results


def evaluate_lighting_domain_recall(
    eval_dir: Path,
    sample_map: dict[str, dict[str, str]],
    domain_map: dict[str, dict[str, str]],
    fold_ids: list[int],
) -> list[dict[str, Any]]:
    """Pooled out-of-fold dirty/clean recall split by coarse lighting domain."""

    joined = _load_joined_predictions(eval_dir, sample_map, domain_map, fold_ids)
    pooled = [row for fid in fold_ids for row in joined[fid]]
    results: list[dict[str, Any]] = []
    for domain in LIGHTING_DOMAINS:
        sub = [x for x in pooled if x["lighting_domain"] == domain]
        dirty = [x for x in sub if x["true_label"] == "dirty"]
        clean = [x for x in sub if x["true_label"] == "clean"]
        tp = sum(1 for x in dirty if x["predicted_label"] == "dirty")
        tn = sum(1 for x in clean if x["predicted_label"] == "clean")
        results.append(
            {
                "lighting_domain": domain,
                "dirty_count": len(dirty),
                "dirty_TP": tp,
                "dirty_recall_pct": round(100.0 * tp / len(dirty), 2) if dirty else "",
                "clean_count": len(clean),
                "clean_TN": tn,
                "clean_recall_pct": round(100.0 * tn / len(clean), 2) if clean else "",
            }
        )
    return results


def _load_summary(eval_dir: Optional[Path]) -> Optional[dict[str, Any]]:
    if eval_dir is None:
        return None
    path = eval_dir / "groupkfold_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _num(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) else None


def _delta(new: Any, old: Any) -> Any:
    a, b = _num(new), _num(old)
    return round(a - b, 2) if a is not None and b is not None else ""


def generate_e2a_comparison_reports(
    manifest_csv: Path,
    sessions_csv: Path,
    e2a_eval_dir: Path,
    e2a_summary: dict[str, Any],
    baseline_eval_dir: Optional[Path] = None,
    e1_eval_dir: Optional[Path] = None,
) -> dict[str, Path]:
    """Write E2A vs E1 vs baseline comparison tables (baseline/E1 dirs are read-only)."""

    sample_map = load_manifest_orientation_map(manifest_csv)
    domain_map = load_session_domain_map(sessions_csv)
    fold_ids = [int(f["fold_id"]) for f in e2a_summary["folds"]]

    refs: dict[str, tuple[Optional[Path], Optional[dict[str, Any]]]] = {}
    for name, ref_dir in (("baseline", baseline_eval_dir), ("e1", e1_eval_dir)):
        summary = _load_summary(ref_dir)
        if summary is not None:
            ref_folds = {int(f["fold_id"]) for f in summary["folds"]}
            if not set(fold_ids).issubset(ref_folds):
                summary = None
        refs[name] = (ref_dir if summary is not None else None, summary)

    def _per_ref(fn) -> dict[str, Any]:
        out: dict[str, Any] = {"e2a": fn(e2a_eval_dir)}
        for name, (ref_dir, _summary) in refs.items():
            out[name] = fn(ref_dir) if ref_dir is not None else None
        return out

    orient = _per_ref(lambda d: evaluate_orientation_recall(d, sample_map, fold_ids))
    sessions = _per_ref(lambda d: evaluate_session_recall(d, sample_map, domain_map, fold_ids))
    lighting = _per_ref(lambda d: evaluate_lighting_domain_recall(d, sample_map, domain_map, fold_ids))

    def _lookup(rows: Optional[list[dict[str, Any]]], keys: tuple[str, ...]) -> dict[tuple, dict[str, Any]]:
        return {tuple(r[k] for k in keys): r for r in rows} if rows else {}

    # 1) Orientation recall (E2A rows enriched with E1/baseline dirty recall)
    o_keys = ("scope", "orientation")
    o_base, o_e1 = _lookup(orient["baseline"], o_keys), _lookup(orient["e1"], o_keys)
    orient_rows = []
    for row in orient["e2a"]:
        key = tuple(row[k] for k in o_keys)
        b = o_base.get(key, {}).get("dirty_recall_pct", "")
        e = o_e1.get(key, {}).get("dirty_recall_pct", "")
        orient_rows.append(
            {
                **row,
                "baseline_dirty_recall_pct": b,
                "e1_dirty_recall_pct": e,
                "delta_vs_e1_pp": _delta(row["dirty_recall_pct"], e),
                "delta_vs_baseline_pp": _delta(row["dirty_recall_pct"], b),
            }
        )
    orient_path = e2a_eval_dir / "e2a_orientation_recall.csv"
    _write_csv(orient_path, orient_rows, list(orient_rows[0].keys()))

    # 2) Per-session recall
    s_keys = ("fold_id", "macro_session_id")
    s_base, s_e1 = _lookup(sessions["baseline"], s_keys), _lookup(sessions["e1"], s_keys)
    session_rows = []
    for row in sessions["e2a"]:
        key = tuple(row[k] for k in s_keys)
        b = s_base.get(key, {}).get("class_recall_pct", "")
        e = s_e1.get(key, {}).get("class_recall_pct", "")
        session_rows.append(
            {
                **row,
                "baseline_class_recall_pct": b,
                "e1_class_recall_pct": e,
                "delta_vs_e1_pp": _delta(row["class_recall_pct"], e),
                "delta_vs_baseline_pp": _delta(row["class_recall_pct"], b),
            }
        )
    session_path = e2a_eval_dir / "e2a_session_recall.csv"
    _write_csv(session_path, session_rows, list(session_rows[0].keys()))

    # 3) Lighting-domain recall
    l_keys = ("lighting_domain",)
    l_base, l_e1 = _lookup(lighting["baseline"], l_keys), _lookup(lighting["e1"], l_keys)
    lighting_rows = []
    for row in lighting["e2a"]:
        key = (row["lighting_domain"],)
        lighting_rows.append(
            {
                **row,
                "baseline_dirty_recall_pct": l_base.get(key, {}).get("dirty_recall_pct", ""),
                "e1_dirty_recall_pct": l_e1.get(key, {}).get("dirty_recall_pct", ""),
                "baseline_clean_recall_pct": l_base.get(key, {}).get("clean_recall_pct", ""),
                "e1_clean_recall_pct": l_e1.get(key, {}).get("clean_recall_pct", ""),
            }
        )
    lighting_path = e2a_eval_dir / "e2a_lighting_domain_recall.csv"
    _write_csv(lighting_path, lighting_rows, list(lighting_rows[0].keys()))

    # 4) Per-fold comparison
    fold_metric_keys = ("accuracy", "recall_dirty", "precision_dirty", "macro_f1", "clean_recall")
    ref_folds = {
        name: ({int(f["fold_id"]): f for f in s["folds"]} if s is not None else {})
        for name, (_d, s) in refs.items()
    }
    per_fold_rows = []
    for fold in e2a_summary["folds"]:
        fid = int(fold["fold_id"])
        for key in fold_metric_keys:
            e2a_v = round(100.0 * float(fold[key]), 2)
            b_f, e_f = ref_folds["baseline"].get(fid), ref_folds["e1"].get(fid)
            b_v = round(100.0 * float(b_f[key]), 2) if b_f else ""
            e_v = round(100.0 * float(e_f[key]), 2) if e_f else ""
            per_fold_rows.append(
                {
                    "fold_id": fid,
                    "metric_pct": key,
                    "baseline": b_v,
                    "e1": e_v,
                    "e2a": e2a_v,
                    "delta_vs_e1_pp": _delta(e2a_v, e_v),
                    "delta_vs_baseline_pp": _delta(e2a_v, b_v),
                }
            )
    per_fold_path = e2a_eval_dir / "e2a_per_fold_comparison.csv"
    _write_csv(per_fold_path, per_fold_rows, list(per_fold_rows[0].keys()))

    # 5) Headline comparison
    comparison_rows: list[dict[str, Any]] = []
    for display, key in (
        ("Accuracy (%)", "accuracy"),
        ("Dirty Precision (%)", "precision_dirty"),
        ("Dirty Recall (%)", "recall_dirty"),
        ("Dirty F1 (%)", "f1_dirty"),
        ("Macro F1 (%)", "macro_f1"),
    ):
        vals: dict[str, Any] = {}
        for name, summary in (("baseline", refs["baseline"][1]), ("e1", refs["e1"][1]), ("e2a", e2a_summary)):
            if summary is None:
                vals[f"{name}_mean"], vals[f"{name}_std"] = "", ""
            else:
                vals[f"{name}_mean"] = round(100.0 * float(summary["summary_metrics"][key]["mean"]), 2)
                vals[f"{name}_std"] = round(100.0 * float(summary["summary_metrics"][key]["std"]), 2)
        comparison_rows.append(
            {
                "metric": display,
                **vals,
                "delta_vs_e1_pp": _delta(vals["e2a_mean"], vals["e1_mean"]),
                "delta_vs_baseline_pp": _delta(vals["e2a_mean"], vals["baseline_mean"]),
            }
        )

    def _extra(label: str, e2a_v: Any, e1_v: Any, b_v: Any) -> None:
        comparison_rows.append(
            {
                "metric": label,
                "baseline_mean": b_v,
                "baseline_std": "",
                "e1_mean": e1_v,
                "e1_std": "",
                "e2a_mean": e2a_v,
                "e2a_std": "",
                "delta_vs_e1_pp": _delta(e2a_v, e1_v),
                "delta_vs_baseline_pp": _delta(e2a_v, b_v),
            }
        )

    for orient_name in ("landscape", "portrait"):
        r = next(x for x in orient_rows if x["scope"] == "ALL_FOLDS_POOLED" and x["orientation"] == orient_name)
        _extra(
            f"Pooled {orient_name.capitalize()} Dirty Recall (%)",
            r["dirty_recall_pct"],
            r["e1_dirty_recall_pct"],
            r["baseline_dirty_recall_pct"],
        )
    for r in lighting_rows:
        _extra(
            f"Pooled Dirty Recall [{r['lighting_domain']}] (%)",
            r["dirty_recall_pct"],
            r["e1_dirty_recall_pct"],
            r["baseline_dirty_recall_pct"],
        )
        _extra(
            f"Pooled Clean Recall [{r['lighting_domain']}] (%)",
            r["clean_recall_pct"],
            r["e1_clean_recall_pct"],
            r["baseline_clean_recall_pct"],
        )
    comp_path = e2a_eval_dir / "e2a_vs_e1_vs_baseline_comparison.csv"
    _write_csv(comp_path, comparison_rows, list(comparison_rows[0].keys()))

    # 6) Text report
    lines = [
        "SUPRA SolNet Binary Experiment E2A - Lighting & Colour Augmentation Report",
        "=" * 74,
        f"Experiment Name  : {e2a_summary.get('experiment_name', E2A_EXPERIMENT_NAME)}",
        f"Base Seed        : {e2a_summary.get('base_seed')}",
        f"Train Augs       : {e2a_summary.get('train_augmentations')}",
        f"Eval Augs        : {e2a_summary.get('eval_augmentations')}",
        f"Hyperparameters  : {json.dumps(e2a_summary.get('hyperparameters', {}))}",
        f"Pooled OOF CM    : {e2a_summary.get('pooled_confusion_matrix')}",
        f"Baseline source  : {refs['baseline'][0] or 'not available'}",
        f"E1 source        : {refs['e1'][0] or 'not available'}",
        "",
        "--- E2A VS E1 VS BASELINE (mean +/- std across folds) ---",
    ]
    for c in comparison_rows:
        def _ms(name: str) -> str:
            m, s = c[f"{name}_mean"], c[f"{name}_std"]
            return f"{m}" + (f" +/- {s}" if s != "" else "")

        lines.append(
            f"  {c['metric']:<46s} | Base={_ms('baseline'):<15s} | E1={_ms('e1'):<15s} | "
            f"E2A={_ms('e2a'):<15s} | dE1={c['delta_vs_e1_pp']} | dBase={c['delta_vs_baseline_pp']}"
        )
    lines.append("\n--- PER-FOLD DIRTY RECALL (%) ---")
    for r in per_fold_rows:
        if r["metric_pct"] == "recall_dirty":
            lines.append(
                f"  fold_{r['fold_id']:02d}: Base={r['baseline']} | E1={r['e1']} | E2A={r['e2a']} | dE1={r['delta_vs_e1_pp']}"
            )
    lines.append("\n--- HELD-OUT SESSION RECALL (own class, %) ---")
    for r in session_rows:
        lines.append(
            f"  fold_{r['fold_id']:02d} {r['macro_session_id']:<12s} [{r['lighting_domain']:<22s}] "
            f"E2A={r['correct']:3d}/{r['count']:3d} ({r['class_recall_pct']:6.2f}%) | "
            f"E1={r['e1_class_recall_pct']} | Base={r['baseline_class_recall_pct']}"
        )
    lines.append(
        "\nNote: in folds 1-2 the dusk session dirty_MS_03 is the nested-validation (early-stopping)"
        " session, not training data; gains there may partly reflect model selection."
    )
    report_path = e2a_eval_dir / "e2a_experiment_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "comparison_csv": comp_path,
        "per_fold_csv": per_fold_path,
        "orientation_recall_csv": orient_path,
        "session_recall_csv": session_path,
        "lighting_domain_csv": lighting_path,
        "report_txt": report_path,
    }


def run_e2a_experiment(
    manifest_csv: Path,
    plan_csv: Path,
    sessions_csv: Path,
    models_dir: Path,
    results_dir: Path,
    baseline_eval_dir: Optional[Path] = None,
    e1_eval_dir: Optional[Path] = None,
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
    allow_overwrite: bool = False,
    verbose: bool = True,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Run Experiment E2A end-to-end into isolated E2A directories."""

    validate_isolated_e2a_paths(models_dir, results_dir)
    ensure_no_existing_e2a_outputs(models_dir, results_dir, allow_overwrite=allow_overwrite)
    if not sessions_csv.exists():
        raise FileNotFoundError(f"Macro sessions CSV not found: {sessions_csv}")
    e2a_summary = run_groupkfold_evaluation(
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
        experiment_name=E2A_EXPERIMENT_NAME,
        verbose=verbose,
        lighting_colour_augmentation=True,
    )
    report_paths = generate_e2a_comparison_reports(
        manifest_csv=manifest_csv,
        sessions_csv=sessions_csv,
        e2a_eval_dir=results_dir,
        e2a_summary=e2a_summary,
        baseline_eval_dir=baseline_eval_dir,
        e1_eval_dir=e1_eval_dir,
    )
    return e2a_summary, report_paths


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Experiment E2A: E1 rotation + lighting/colour augmentation, 5-fold GroupKFold."
    )
    parser.add_argument("--manifest-csv", type=Path, default=paths.solnet_macro_manifest_path)
    parser.add_argument("--plan-csv", type=Path, default=paths.solnet_macro_groupkfold_plan_path)
    parser.add_argument("--sessions-csv", type=Path, default=paths.solnet_macro_sessions_path)
    parser.add_argument("--models-dir", type=Path, default=paths.solnet_binary_e2a_groupkfold_models_dir)
    parser.add_argument("--results-dir", type=Path, default=paths.solnet_binary_e2a_groupkfold_eval_dir)
    parser.add_argument("--baseline-eval-dir", type=Path, default=paths.solnet_binary_groupkfold_eval_dir)
    parser.add_argument("--e1-eval-dir", type=Path, default=paths.solnet_binary_e1_groupkfold_eval_dir)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-nested-val", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    e2a_summary, report_paths = run_e2a_experiment(
        manifest_csv=args.manifest_csv,
        plan_csv=args.plan_csv,
        sessions_csv=args.sessions_csv,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        baseline_eval_dir=args.baseline_eval_dir,
        e1_eval_dir=args.e1_eval_dir,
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
        allow_overwrite=args.allow_overwrite,
        verbose=True,
    )
    print(f"\nE2A summary saved to : {args.results_dir / 'groupkfold_summary.json'}")
    for name, path in report_paths.items():
        print(f"  {name:<24s}: {path}")
    print(f"E2A mean dirty recall: {e2a_summary['summary_metrics']['recall_dirty']['mean']:.4f}")
    print(f"E2A mean Macro F1    : {e2a_summary['summary_metrics']['macro_f1']['mean']:.4f}")


if __name__ == "__main__":
    main()
