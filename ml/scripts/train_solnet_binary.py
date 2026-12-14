"""Train isolated binary (clean vs. dirty) MobileNetV3-Small baseline on C:\\SUPRA_DATASET\\processed_solnet_macro.

Uses prepared group-aware splits (train / validation) without random resplitting,
starts with a frozen ImageNet-pretrained feature extractor, trains the classifier head
with Adam and CrossEntropyLoss, and saves the best checkpoint, class mapping,
configuration, and training history into isolated SolNet binary paths.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable, Optional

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
    TrainingResult,
    build_solnet_binary_transforms,
    inspect_compute_device,
    load_holdout_split_dataset,
    train_binary_model,
    validate_batch_size,
)


def run_holdout_training(
    data_dir: Path,
    checkpoint_path: Path,
    info_path: Optional[Path] = None,
    history_path: Optional[Path] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    patience: int = DEFAULT_PATIENCE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = DEFAULT_SEED,
    requested_device: Optional[str] = None,
    pretrained: bool = True,
    verbose: bool = True,
) -> TrainingResult:
    """Run holdout binary training on prepared ``data_dir/train`` and ``data_dir/validation``."""

    validated_bs = validate_batch_size(batch_size)
    resolved_info = info_path if info_path is not None else checkpoint_path.parent / "model_info.json"
    resolved_hist = (
        history_path if history_path is not None else checkpoint_path.parent / "training_history.csv"
    )

    device, device_info = inspect_compute_device(requested_device)
    train_transform, eval_transform = build_solnet_binary_transforms(IMAGE_SIZE)

    train_dataset = load_holdout_split_dataset(data_dir / "train", train_transform)
    val_dataset = load_holdout_split_dataset(data_dir / "validation", eval_transform)

    if verbose:
        print("\n================================================")
        print(" SUPRA SOLNET BINARY BASELINE TRAINING (2-CLASS)")
        print("================================================")
        print(f"Dataset root   : {data_dir}")
        print(f"Device         : {device_info.device_type} ({device_info.device_name})")
        if device_info.total_vram_mib is not None:
            print(
                f"GPU VRAM       : total={device_info.total_vram_mib:.1f} MiB, "
                f"free={device_info.free_vram_mib:.1f} MiB"
            )
        print(f"Classes        : {train_dataset.classes} ({train_dataset.class_to_idx})")
        print(f"Train samples  : {len(train_dataset)} | Validation samples: {len(val_dataset)}")
        print(
            f"Config         : batch_size={validated_bs}, max_epochs={max_epochs}, "
            f"lr={learning_rate}, patience={patience}, freeze_features=True"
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
        seed=seed,
        dataset_root=str(data_dir),
        split_strategy="macro_session_holdout",
    )

    result = train_binary_model(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        checkpoint_path=checkpoint_path,
        info_path=resolved_info,
        history_path=resolved_hist,
        config=config,
        device=device,
        pretrained=pretrained,
        verbose=verbose,
    )

    if verbose:
        print("\nTraining finished:")
        print(f"  Best epoch         : {result.best_epoch}/{result.epochs_completed}")
        if result.best_validation_accuracy is not None:
            print(f"  Best val accuracy  : {result.best_validation_accuracy:.4f}")
        if result.best_validation_loss is not None:
            print(f"  Best val loss      : {result.best_validation_loss:.4f}")
        if result.peak_gpu_memory_mib is not None:
            print(f"  Peak GPU allocated : {result.peak_gpu_memory_mib:.2f} MiB")
        print(f"  Checkpoint saved   : {result.checkpoint_path}")
        print(f"  Metadata saved     : {result.info_path}")
        print(f"  History saved      : {result.history_path}")

    return result


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    paths = get_paths()
    parser = argparse.ArgumentParser(
        description="Train binary (clean/dirty) MobileNetV3-Small classifier on prepared macro-sessions."
    )
    parser.add_argument("--data-dir", type=Path, default=paths.solnet_macro_processed_dir)
    parser.add_argument("--output-model", type=Path, default=paths.solnet_binary_model_path)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    run_holdout_training(
        data_dir=args.data_dir,
        checkpoint_path=args.output_model,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
        requested_device=args.device,
        pretrained=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
