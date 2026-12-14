"""Evaluate trained binary (clean vs. dirty) SolNet model on prepared group-aware splits.

Reads prepared splits from ``C:\\SUPRA_DATASET\\processed_solnet_macro\\{test,validation,train}``
without random resplitting, validates exact binary checkpoint mapping, and saves holdout
metrics (accuracy, precision, recall, F1, per-class metrics, confusion matrix) strictly
inside ``C:\\SUPRA_DATASET\\evaluation\\solnet_binary\\holdout``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.config import get_paths
from ml.solnet_binary import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    IMAGE_SIZE,
    build_solnet_binary_transforms,
    evaluate_binary_model,
    inspect_compute_device,
    load_holdout_split_dataset,
    load_solnet_binary_checkpoint,
    save_evaluation_artifacts,
    validate_batch_size,
    validate_binary_class_mapping,
)


def run_holdout_evaluation(
    data_dir: Path,
    checkpoint_path: Path,
    results_dir: Path,
    split: str = "test",
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    requested_device: Optional[str] = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Evaluate a saved binary checkpoint strictly on a prepared macro-session split."""

    if split not in {"test", "validation", "train"}:
        raise ValueError(f"Unsupported holdout split '{split}'. Expected test, validation, or train.")

    validated_bs = validate_batch_size(batch_size)
    device, device_info = inspect_compute_device(requested_device)
    model, classes, class_to_idx, checkpoint = load_solnet_binary_checkpoint(
        checkpoint_path, device=device
    )

    _train_tf, eval_transform = build_solnet_binary_transforms(IMAGE_SIZE)
    split_dataset = load_holdout_split_dataset(data_dir / split, eval_transform)
    validate_binary_class_mapping(split_dataset.classes, split_dataset.class_to_idx)
    if split_dataset.class_to_idx != class_to_idx:
        raise ValueError(
            f"Split mapping {split_dataset.class_to_idx} differs from checkpoint {class_to_idx}."
        )

    metrics, predictions_rows = evaluate_binary_model(
        model=model,
        dataset=split_dataset,
        device=device,
        batch_size=validated_bs,
        num_workers=num_workers,
        classes=classes,
    )

    artifacts = save_evaluation_artifacts(
        output_dir=results_dir,
        metrics=metrics,
        predictions_rows=predictions_rows,
        prefix=f"{split}_",
        title=f"SolNet Binary Holdout Evaluation ({split})",
        extra_metadata={
            "evaluation_mode": "fixed_holdout_split",
            "split": split,
            "data_dir": str(data_dir / split),
            "checkpoint_path": str(checkpoint_path),
            "best_epoch": checkpoint.get("best_epoch"),
            "device": device_info.device_type,
            "device_name": device_info.device_name,
            "batch_size": validated_bs,
        },
    )

    if verbose:
        print("\n================================================")
        print(f" SUPRA SOLNET BINARY HOLDOUT EVALUATION ({split})")
        print("================================================")
        print(f"Checkpoint     : {checkpoint_path}")
        print(f"Split dir      : {data_dir / split} ({metrics['num_samples']} images)")
        print(f"Classes        : {classes} ({class_to_idx})")
        print(f"Device         : {device_info.device_type} ({device_info.device_name})")
        print(f"Accuracy       : {metrics['accuracy'] * 100:.2f}%")
        print(
            f"Binary (dirty) : precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, f1={metrics['f1_score']:.4f}"
        )
        print(f"Confusion Mx   : {metrics['confusion_matrix']}")
        for cls_name in classes:
            c_m = metrics["per_class"][cls_name]
            print(
                f"  {cls_name:<6s} -> P={c_m['precision']:.4f}, R={c_m['recall']:.4f}, "
                f"F1={c_m['f1_score']:.4f} (n={c_m['support']})"
            )
        print(f"Saved metrics  : {artifacts['metrics_path']}")
        print(f"Confusion PNG  : {artifacts['confusion_matrix_path']}")

    return metrics, artifacts


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Evaluate binary SolNet classifier strictly on prepared holdout splits."
    )
    parser.add_argument("--data-dir", type=Path, default=paths.solnet_macro_processed_dir)
    parser.add_argument("--split", type=str, default="test", choices=["test", "validation", "train"])
    parser.add_argument("--model-path", type=Path, default=paths.solnet_binary_model_path)
    parser.add_argument("--results-dir", type=Path, default=paths.solnet_binary_holdout_eval_dir)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    run_holdout_evaluation(
        data_dir=args.data_dir,
        checkpoint_path=args.model_path,
        results_dir=args.results_dir,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        requested_device=args.device,
        verbose=True,
    )


if __name__ == "__main__":
    main()
