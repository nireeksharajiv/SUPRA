"""Run 5-fold macro-session GroupKFold training and evaluation isolated from holdout outputs.

Reads ``solnet_macro_manifest.csv`` and ``macro_session_groupkfold_plan.csv``, trains a
fresh MobileNetV3-Small binary baseline per fold without leaking any blind fold evaluation
sessions (early stopping optionally uses one nested validation session drawn strictly
from that fold's training sessions), and stores all checkpoints and metrics under dedicated
``groupkfold/`` directories separate from fixed holdout results.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths
from ml.solnet_binary import (
    ARCHITECTURE_NAME,
    BINARY_POSITIVE_CLASS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SOLNET_BINARY_CLASSES,
    SOLNET_BINARY_CLASS_TO_IDX,
    BinaryTrainingConfig,
    build_groupkfold_fold_datasets,
    build_solnet_binary_transforms,
    describe_binary_transforms,
    evaluate_binary_model,
    inspect_compute_device,
    load_groupkfold_fold_specs,
    load_solnet_binary_checkpoint,
    save_evaluation_artifacts,
    train_binary_model,
    validate_batch_size,
)


def run_groupkfold_evaluation(
    manifest_csv: Path,
    plan_csv: Path,
    models_dir: Path,
    results_dir: Path,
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
    right_angle_rotation: bool = False,
    experiment_name: str = "solnet_binary_baseline_groupkfold",
    verbose: bool = True,
    lighting_colour_augmentation: bool = False,
) -> dict[str, Any]:
    """Execute macro-session GroupKFold binary training and evaluation across selected folds."""

    validated_bs = validate_batch_size(batch_size)
    device, device_info = inspect_compute_device(requested_device)
    specs = load_groupkfold_fold_specs(plan_csv)
    target_folds = sorted(fold_ids) if fold_ids else [spec.fold_id for spec in specs]

    train_augs, eval_augs = describe_binary_transforms(
        right_angle_rotation=right_angle_rotation,
        lighting_colour_augmentation=lighting_colour_augmentation,
    )
    train_transform, eval_transform = build_solnet_binary_transforms(
        IMAGE_SIZE,
        right_angle_rotation=right_angle_rotation,
        lighting_colour_augmentation=lighting_colour_augmentation,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    fold_summaries: list[dict[str, Any]] = []
    pooled_cm = np.zeros((2, 2), dtype=np.int64)

    if verbose:
        print("\n========================================================")
        print(f" SUPRA SOLNET BINARY 5-FOLD GROUPKFOLD ({experiment_name})")
        print("========================================================")
        print(f"Manifest       : {manifest_csv}")
        print(f"Plan           : {plan_csv}")
        print(f"Models dir     : {models_dir}")
        print(f"Results dir    : {results_dir}")
        print(f"Folds          : {target_folds}")
        print(f"Nested val     : {use_nested_val}")
        print(f"Train augs     : {list(train_augs)}")
        print(f"Eval augs      : {list(eval_augs)}")
        print(f"Base seed      : {seed}")
        print(f"Device         : {device_info.device_type} ({device_info.device_name})")

    for fold_id in target_folds:
        fold_data = build_groupkfold_fold_datasets(
            manifest_csv=manifest_csv,
            plan_csv=plan_csv,
            fold_id=fold_id,
            train_transform=train_transform,
            eval_transform=eval_transform,
            use_nested_val=use_nested_val,
        )

        fold_model_dir = models_dir / f"fold_{fold_id:02d}"
        fold_ckpt_path = fold_model_dir / f"solnet_binary_fold_{fold_id:02d}_best.pth"
        fold_info_path = fold_model_dir / f"fold_{fold_id:02d}_model_info.json"
        fold_hist_path = fold_model_dir / f"fold_{fold_id:02d}_training_history.csv"

        if verbose:
            print(f"\n--- Fold {fold_id} ---")
            print(
                f"  Fit sessions ({len(fold_data.fit_dataset)} imgs) : {fold_data.fit_sessions}\n"
                f"  Nested val   ({len(fold_data.nested_val_dataset) if fold_data.nested_val_dataset else 0} imgs) : "
                f"{fold_data.nested_val_sessions}\n"
                f"  Blind eval   ({len(fold_data.eval_dataset)} imgs) : {fold_data.eval_sessions}"
            )

        config = BinaryTrainingConfig(
            architecture=ARCHITECTURE_NAME,
            classes=tuple(SOLNET_BINARY_CLASSES),
            class_to_idx=dict(SOLNET_BINARY_CLASS_TO_IDX),
            positive_class=BINARY_POSITIVE_CLASS,
            image_size=IMAGE_SIZE,
            imagenet_mean=tuple(IMAGENET_MEAN),
            imagenet_std=tuple(IMAGENET_STD),
            pretrained_weights="MobileNet_V3_Small_Weights.DEFAULT" if pretrained else "none",
            freeze_features=True,
            optimizer="Adam",
            loss_function="CrossEntropyLoss",
            batch_size=validated_bs,
            max_epochs=max_epochs,
            learning_rate=learning_rate,
            early_stopping_patience=patience,
            num_workers=num_workers,
            seed=seed + fold_id,
            dataset_root=str(manifest_csv.parent),
            split_strategy=f"{experiment_name}_fold_{fold_id:02d}",
            right_angle_rotation=right_angle_rotation,
            train_augmentations=train_augs,
            lighting_colour_augmentation=lighting_colour_augmentation,
        )

        train_result = train_binary_model(
            train_dataset=fold_data.fit_dataset,
            val_dataset=fold_data.nested_val_dataset,
            checkpoint_path=fold_ckpt_path,
            info_path=fold_info_path,
            history_path=fold_hist_path,
            config=config,
            device=device,
            pretrained=pretrained,
            verbose=verbose,
        )

        loaded_model, classes, _class_to_idx, _ckpt = load_solnet_binary_checkpoint(
            fold_ckpt_path, device=device
        )
        metrics, predictions_rows = evaluate_binary_model(
            model=loaded_model,
            dataset=fold_data.eval_dataset,
            device=device,
            batch_size=validated_bs,
            num_workers=num_workers,
            classes=classes,
        )

        pooled_cm += np.array(metrics["confusion_matrix"], dtype=np.int64)

        save_evaluation_artifacts(
            output_dir=results_dir / f"fold_{fold_id:02d}",
            metrics=metrics,
            predictions_rows=predictions_rows,
            prefix=f"fold_{fold_id:02d}_",
            title=f"SolNet Binary GroupKFold - Fold {fold_id}",
            extra_metadata={
                "evaluation_mode": "macro_session_groupkfold",
                "experiment_name": experiment_name,
                "fold_id": fold_id,
                "seed": seed + fold_id,
                "train_right_angle_rotation": right_angle_rotation,
                "train_lighting_colour_augmentation": lighting_colour_augmentation,
                "train_augmentations": list(train_augs),
                "eval_augmentations": list(eval_augs),
                "fit_sessions": list(fold_data.fit_sessions),
                "nested_val_sessions": list(fold_data.nested_val_sessions),
                "eval_sessions": list(fold_data.eval_sessions),
                "best_epoch": train_result.best_epoch,
                "epochs_completed": train_result.epochs_completed,
                "checkpoint_path": str(fold_ckpt_path),
            },
        )

        fold_summary = {
            "fold_id": fold_id,
            "eval_sessions": ";".join(fold_data.eval_sessions),
            "nested_val_sessions": ";".join(fold_data.nested_val_sessions),
            "fit_samples": len(fold_data.fit_dataset),
            "nested_val_samples": (
                len(fold_data.nested_val_dataset) if fold_data.nested_val_dataset else 0
            ),
            "eval_samples": metrics["num_samples"],
            "best_epoch": train_result.best_epoch,
            "epochs_completed": train_result.epochs_completed,
            "accuracy": metrics["accuracy"],
            "precision_dirty": metrics["precision"],
            "recall_dirty": metrics["recall"],
            "f1_dirty": metrics["f1_score"],
            "macro_f1": metrics["macro_avg"]["f1_score"],
            "clean_precision": metrics["per_class"]["clean"]["precision"],
            "clean_recall": metrics["per_class"]["clean"]["recall"],
            "clean_f1": metrics["per_class"]["clean"]["f1_score"],
            "clean_support": metrics["per_class"]["clean"]["support"],
            "dirty_support": metrics["per_class"]["dirty"]["support"],
        }
        fold_summaries.append(fold_summary)

        if verbose:
            print(
                f"  Fold {fold_id} blind eval -> acc={metrics['accuracy']:.4f}, "
                f"dirty F1={metrics['f1_score']:.4f}, macro F1={metrics['macro_avg']['f1_score']:.4f}"
            )

    fold_csv_path = results_dir / "fold_metrics.csv"
    with fold_csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(fold_summaries)

    def _agg(key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in fold_summaries]
        return {
            "mean": round(statistics.mean(vals), 6),
            "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
        }

    aggregate = {
        "evaluation_mode": "macro_session_groupkfold",
        "experiment_name": experiment_name,
        "base_seed": seed,
        "train_right_angle_rotation": right_angle_rotation,
        "train_lighting_colour_augmentation": lighting_colour_augmentation,
        "train_augmentations": list(train_augs),
        "eval_augmentations": list(eval_augs),
        "hyperparameters": {
            "architecture": ARCHITECTURE_NAME,
            "pretrained_weights": "MobileNet_V3_Small_Weights.DEFAULT" if pretrained else "none",
            "freeze_features": True,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
            "batch_size": validated_bs,
            "max_epochs": max_epochs,
            "learning_rate": learning_rate,
            "early_stopping_patience": patience,
            "use_nested_val": use_nested_val,
        },
        "num_folds_completed": len(fold_summaries),
        "manifest_csv": str(manifest_csv),
        "plan_csv": str(plan_csv),
        "results_isolated_from_holdout": True,
        "summary_metrics": {
            "accuracy": _agg("accuracy"),
            "precision_dirty": _agg("precision_dirty"),
            "recall_dirty": _agg("recall_dirty"),
            "f1_dirty": _agg("f1_dirty"),
            "macro_f1": _agg("macro_f1"),
        },
        "pooled_confusion_matrix": pooled_cm.tolist(),
        "folds": fold_summaries,
    }
    summary_path = results_dir / "groupkfold_summary.json"
    summary_path.write_text(json.dumps(aggregate, indent=4) + "\n", encoding="utf-8")
    return aggregate


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Run isolated 5-fold macro-session GroupKFold training and evaluation."
    )
    parser.add_argument("--manifest-csv", type=Path, default=paths.solnet_macro_manifest_path)
    parser.add_argument("--plan-csv", type=Path, default=paths.solnet_macro_groupkfold_plan_path)
    parser.add_argument(
        "--models-dir", type=Path, default=paths.solnet_binary_groupkfold_models_dir
    )
    parser.add_argument(
        "--results-dir", type=Path, default=paths.solnet_binary_groupkfold_eval_dir
    )
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-nested-val", action="store_true")
    parser.add_argument("--right-angle-rotation", action="store_true")
    parser.add_argument("--lighting-colour-augmentation", action="store_true")
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="solnet_binary_baseline_groupkfold",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    summary = run_groupkfold_evaluation(
        manifest_csv=args.manifest_csv,
        plan_csv=args.plan_csv,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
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
        right_angle_rotation=args.right_angle_rotation,
        experiment_name=args.experiment_name,
        verbose=True,
        lighting_colour_augmentation=args.lighting_colour_augmentation,
    )
    print(f"\nGroupKFold summary saved to: {args.results_dir / 'groupkfold_summary.json'}")
    print(f"Mean blind-fold accuracy: {summary['summary_metrics']['accuracy']['mean']:.4f}")


if __name__ == "__main__":
    main()
