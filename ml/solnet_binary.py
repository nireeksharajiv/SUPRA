"""Isolated binary (clean vs. dirty) SolNet baseline training and evaluation utilities.

Preserves the existing 3-class production pipeline (`ml/inference.py`,
`ml/scripts/train_classifier.py`, `ml/scripts/evaluate_model.py`,
`ml/scripts/predict_image.py`) completely untouched while operating on
group-aware SolNet macro-session datasets and isolated artifacts.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V3_Small_Weights
import torchvision.transforms.functional as TF

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.inference import resolve_checkpoint_classes

SOLNET_BINARY_CLASSES = ["clean", "dirty"]
SOLNET_BINARY_CLASS_TO_IDX = {name: idx for idx, name in enumerate(SOLNET_BINARY_CLASSES)}
BINARY_POSITIVE_CLASS = "dirty"
BINARY_POSITIVE_IDX = SOLNET_BINARY_CLASS_TO_IDX[BINARY_POSITIVE_CLASS]

ARCHITECTURE_NAME = "mobilenet_v3_small"
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 15
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_PATIENCE = 5
DEFAULT_NUM_WORKERS = 0
DEFAULT_SEED = 42
LOSS_TIE_TOLERANCE = 1e-4

# Experiment E2A: controlled lighting & colour augmentation (training only).
# Brightness lower bound 0.60 ~= dusk session luminance (64) / daytime (~103).
E2A_APPLY_PROBABILITY = 0.8
E2A_BRIGHTNESS_RANGE = (0.60, 1.30)
E2A_CONTRAST_RANGE = (0.75, 1.25)
E2A_SATURATION_RANGE = (0.70, 1.30)
E2A_GAMMA_RANGE = (0.80, 1.25)
E2A_TEMPERATURE_RANGE = (-1.0, 1.0)
# Channel gains at the extremes of temperature t: t=-1 (cool / dusk) and t=+1 (warm).
E2A_COOL_RED_GAIN = 0.75
E2A_COOL_BLUE_GAIN = 1.15
E2A_WARM_RED_GAIN = 1.10
E2A_WARM_BLUE_GAIN = 0.90


@dataclass(frozen=True)
class DeviceMemoryInfo:
    """Compute device and GPU VRAM snapshot."""

    device_type: str
    device_name: str
    cuda_available: bool
    total_vram_mib: Optional[float]
    free_vram_mib: Optional[float]


@dataclass(frozen=True)
class BinaryTrainingConfig:
    """Serialised hyperparameter and dataset provenance metadata."""

    architecture: str
    classes: tuple[str, ...]
    class_to_idx: dict[str, int]
    positive_class: str
    image_size: int
    imagenet_mean: tuple[float, ...]
    imagenet_std: tuple[float, ...]
    pretrained_weights: str
    freeze_features: bool
    optimizer: str
    loss_function: str
    batch_size: int
    max_epochs: int
    learning_rate: float
    early_stopping_patience: int
    num_workers: int
    seed: int
    dataset_root: str
    split_strategy: str
    right_angle_rotation: bool = False
    train_augmentations: tuple[str, ...] = ()
    lighting_colour_augmentation: bool = False

    def to_serializable_dict(self) -> dict[str, Any]:
        """Return primitives-only dictionary compatible with torch.load(..., weights_only=True)."""

        raw = asdict(self)
        raw["classes"] = list(self.classes)
        raw["imagenet_mean"] = list(self.imagenet_mean)
        raw["imagenet_std"] = list(self.imagenet_std)
        raw["train_augmentations"] = list(self.train_augmentations)
        return raw


@dataclass(frozen=True)
class TrainingResult:
    """Outputs produced by ``train_binary_model``."""

    checkpoint_path: Path
    info_path: Path
    history_path: Path
    best_epoch: int
    best_validation_accuracy: Optional[float]
    best_validation_loss: Optional[float]
    epochs_completed: int
    early_stopped: bool
    training_seconds: float
    peak_gpu_memory_mib: Optional[float]
    history: list[dict[str, Any]]


@dataclass(frozen=True)
class ManifestSample:
    """Single included image entry loaded from ``solnet_macro_manifest.csv``."""

    processed_path: Path
    label: str
    label_idx: int
    macro_session_id: str
    duplicate_cluster_id: str
    holdout_split: str


@dataclass(frozen=True)
class GroupKFoldFoldSpec:
    """Session membership of one fold in ``macro_session_groupkfold_plan.csv``."""

    fold_id: int
    eval_clean_sessions: tuple[str, ...]
    eval_dirty_sessions: tuple[str, ...]
    train_clean_sessions: tuple[str, ...]
    train_dirty_sessions: tuple[str, ...]
    fold_notes: str


@dataclass
class GroupKFoldFoldDatasets:
    """Train, optional nested validation, and blind evaluation datasets for one CV fold."""

    fold_spec: GroupKFoldFoldSpec
    fit_dataset: ManifestImageDataset
    nested_val_dataset: Optional[ManifestImageDataset]
    eval_dataset: ManifestImageDataset
    fit_sessions: tuple[str, ...]
    nested_val_sessions: tuple[str, ...]
    eval_sessions: tuple[str, ...]


def _ensure_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


class RandomRightAngleRotate:
    """Losslessly rotate an image uniformly by 0, 90, 180, or 270 degrees."""

    ANGLES = (0, 90, 180, 270)

    def __call__(self, image: Image.Image) -> Image.Image:
        angle_idx = int(torch.randint(0, len(self.ANGLES), (1,)).item())
        angle = self.ANGLES[angle_idx]
        if angle == 90:
            return image.transpose(Image.Transpose.ROTATE_90)
        if angle == 180:
            return image.transpose(Image.Transpose.ROTATE_180)
        if angle == 270:
            return image.transpose(Image.Transpose.ROTATE_270)
        return image


def _validate_factor_range(name: str, value_range: tuple[float, float], positive: bool) -> tuple[float, float]:
    lo, hi = float(value_range[0]), float(value_range[1])
    if not lo <= hi:
        raise ValueError(f"{name} range must satisfy low <= high, got {value_range!r}")
    if positive and lo <= 0.0:
        raise ValueError(f"{name} range must be strictly positive, got {value_range!r}")
    return lo, hi


def _torch_uniform(lo: float, hi: float) -> float:
    """Draw U(lo, hi) from the global (seeded) PyTorch RNG."""

    return float(lo + (hi - lo) * torch.rand(1).item())


def colour_temperature_gains(
    temperature: float,
    cool_red_gain: float = E2A_COOL_RED_GAIN,
    cool_blue_gain: float = E2A_COOL_BLUE_GAIN,
    warm_red_gain: float = E2A_WARM_RED_GAIN,
    warm_blue_gain: float = E2A_WARM_BLUE_GAIN,
) -> tuple[float, float, float]:
    """Return linear ``(R, G, B)`` gains; t<0 cools (dusk/blue cast), t>0 warms, t=0 is identity."""

    if not -1.0 <= temperature <= 1.0:
        raise ValueError(f"temperature must lie in [-1, 1], got {temperature!r}")
    if temperature < 0.0:
        amount = -temperature
        return (1.0 + amount * (cool_red_gain - 1.0), 1.0, 1.0 + amount * (cool_blue_gain - 1.0))
    return (1.0 + temperature * (warm_red_gain - 1.0), 1.0, 1.0 + temperature * (warm_blue_gain - 1.0))


def adjust_colour_temperature(image: Image.Image, temperature: float) -> Image.Image:
    """Apply a white-balance shift to an RGB PIL image via per-channel gains (clipped to 0..255)."""

    gains = colour_temperature_gains(temperature)
    rgb = image.convert("RGB")
    if gains == (1.0, 1.0, 1.0):
        return rgb
    arr = np.asarray(rgb, dtype=np.float32) * np.asarray(gains, dtype=np.float32)
    return Image.fromarray(np.rint(np.clip(arr, 0.0, 255.0)).astype(np.uint8), mode="RGB")


class RandomGamma:
    """Apply gamma correction with gamma ~ U(gamma_range) on a PIL image (before ToTensor/Normalize)."""

    def __init__(self, gamma_range: tuple[float, float] = E2A_GAMMA_RANGE) -> None:
        self.gamma_range = _validate_factor_range("gamma", gamma_range, positive=True)

    def __call__(self, image: Image.Image) -> Image.Image:
        return TF.adjust_gamma(image, _torch_uniform(*self.gamma_range))

    def __repr__(self) -> str:
        return f"RandomGamma(gamma={self.gamma_range})"


class RandomColorTemperature:
    """Shift white balance with temperature t ~ U(temperature_range), t in [-1, 1]."""

    def __init__(self, temperature_range: tuple[float, float] = E2A_TEMPERATURE_RANGE) -> None:
        lo, hi = _validate_factor_range("temperature", temperature_range, positive=False)
        if lo < -1.0 or hi > 1.0:
            raise ValueError(f"temperature range must lie within [-1, 1], got {temperature_range!r}")
        self.temperature_range = (lo, hi)

    def __call__(self, image: Image.Image) -> Image.Image:
        return adjust_colour_temperature(image, _torch_uniform(*self.temperature_range))

    def __repr__(self) -> str:
        return f"RandomColorTemperature(t={self.temperature_range})"


class RandomLightingColour:
    """E2A photometric block: brightness, contrast, saturation, gamma, colour temperature.

    With probability ``p`` all five operations are applied in a random order with factors
    drawn uniformly from their ranges; otherwise the image is returned unchanged. All
    randomness uses the global PyTorch RNG so ``set_reproducible_seed`` makes it repeatable.
    Hue is intentionally never altered. Operates on PIL images, i.e. strictly before
    ``ToTensor`` and ImageNet ``Normalize``.
    """

    OPERATIONS = ("brightness", "contrast", "saturation", "gamma", "temperature")

    def __init__(
        self,
        p: float = E2A_APPLY_PROBABILITY,
        brightness: tuple[float, float] = E2A_BRIGHTNESS_RANGE,
        contrast: tuple[float, float] = E2A_CONTRAST_RANGE,
        saturation: tuple[float, float] = E2A_SATURATION_RANGE,
        gamma: tuple[float, float] = E2A_GAMMA_RANGE,
        temperature: tuple[float, float] = E2A_TEMPERATURE_RANGE,
        random_order: bool = True,
    ) -> None:
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"p must lie in [0, 1], got {p!r}")
        self.p = float(p)
        self.ranges: dict[str, tuple[float, float]] = {
            "brightness": _validate_factor_range("brightness", brightness, positive=True),
            "contrast": _validate_factor_range("contrast", contrast, positive=True),
            "saturation": _validate_factor_range("saturation", saturation, positive=True),
            "gamma": _validate_factor_range("gamma", gamma, positive=True),
            "temperature": RandomColorTemperature(temperature).temperature_range,
        }
        self.random_order = bool(random_order)

    def sample_params(self) -> Optional[dict[str, Any]]:
        """Draw one parameter set, or ``None`` when the block is skipped (prob. ``1 - p``)."""

        if torch.rand(1).item() >= self.p:
            return None
        params: dict[str, Any] = {op: _torch_uniform(*self.ranges[op]) for op in self.OPERATIONS}
        if self.random_order:
            params["order"] = tuple(self.OPERATIONS[i] for i in torch.randperm(len(self.OPERATIONS)).tolist())
        else:
            params["order"] = self.OPERATIONS
        return params

    @classmethod
    def apply(cls, image: Image.Image, params: dict[str, Any]) -> Image.Image:
        """Deterministically apply explicit parameters (used by tests and the preview tool)."""

        out = image.convert("RGB")
        for op in params.get("order", cls.OPERATIONS):
            if op not in params:
                continue
            value = float(params[op])
            if op == "brightness":
                out = TF.adjust_brightness(out, value)
            elif op == "contrast":
                out = TF.adjust_contrast(out, value)
            elif op == "saturation":
                out = TF.adjust_saturation(out, value)
            elif op == "gamma":
                out = TF.adjust_gamma(out, value)
            elif op == "temperature":
                out = adjust_colour_temperature(out, value)
            else:
                raise ValueError(f"Unknown photometric operation: {op!r}")
        return out

    def __call__(self, image: Image.Image) -> Image.Image:
        params = self.sample_params()
        return image if params is None else self.apply(image, params)

    def __repr__(self) -> str:
        def _fmt(rng: tuple[float, float]) -> str:
            return f"({rng[0]:g},{rng[1]:g})"

        return (
            f"RandomLightingColour(p={self.p:g},"
            f"brightness={_fmt(self.ranges['brightness'])},"
            f"contrast={_fmt(self.ranges['contrast'])},"
            f"saturation={_fmt(self.ranges['saturation'])},"
            f"gamma={_fmt(self.ranges['gamma'])},"
            f"temperature={_fmt(self.ranges['temperature'])},"
            f"cool_gains=R{E2A_COOL_RED_GAIN:g}/B{E2A_COOL_BLUE_GAIN:g},"
            f"warm_gains=R{E2A_WARM_RED_GAIN:g}/B{E2A_WARM_BLUE_GAIN:g},"
            f"hue=none,random_order={self.random_order})"
        )


def describe_binary_transforms(
    right_angle_rotation: bool = False,
    lighting_colour_augmentation: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return human-readable augmentation tuples for ``(train, eval)`` transforms."""

    train_augs: list[str] = []
    if right_angle_rotation:
        train_augs.append("RandomRightAngleRotate(0,90,180,270)")
    train_augs.extend(
        [
            "RandomHorizontalFlip(p=0.5)",
            "RandomRotation(8)",
            (
                repr(RandomLightingColour())
                if lighting_colour_augmentation
                else "ColorJitter(brightness=0.15,contrast=0.15)"
            ),
        ]
    )
    return tuple(train_augs), ()


def build_solnet_binary_transforms(
    image_size: int = IMAGE_SIZE,
    right_angle_rotation: bool = False,
    lighting_colour_augmentation: bool = False,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return ``(train_transform, eval_transform)`` using 224x224 RGB ImageNet normalization.

    ``lighting_colour_augmentation`` (E2A) replaces the mild ColorJitter with
    ``RandomLightingColour``; the eval transform is never augmented.
    """

    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    train_steps: list[Any] = [
        transforms.Lambda(_ensure_rgb),
        transforms.Resize((image_size, image_size)),
    ]
    if right_angle_rotation:
        train_steps.append(RandomRightAngleRotate())
    train_steps.extend(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            (
                RandomLightingColour()
                if lighting_colour_augmentation
                else transforms.ColorJitter(brightness=0.15, contrast=0.15)
            ),
            transforms.ToTensor(),
            normalize,
        ]
    )
    train_transform = transforms.Compose(train_steps)
    eval_transform = transforms.Compose(
        [
            transforms.Lambda(_ensure_rgb),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def validate_batch_size(batch_size: int) -> int:
    """Validate configurable training/evaluation batch size."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    return batch_size


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, CPU PyTorch, and CUDA RNGs deterministically."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inspect_compute_device(
    requested_device: Optional[str] = None,
) -> tuple[torch.device, DeviceMemoryInfo]:
    """Resolve compute device and inspect CUDA GPU memory availability."""

    cuda_ok = torch.cuda.is_available()
    if requested_device is None or requested_device == "auto":
        device = torch.device("cuda" if cuda_ok else "cpu")
    else:
        device = torch.device(requested_device)
        if device.type == "cuda" and not cuda_ok:
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")

    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        info = DeviceMemoryInfo(
            device_type="cuda",
            device_name=props.name,
            cuda_available=True,
            total_vram_mib=round(total_bytes / (1024 ** 2), 1),
            free_vram_mib=round(free_bytes / (1024 ** 2), 1),
        )
    else:
        info = DeviceMemoryInfo(
            device_type="cpu",
            device_name="CPU",
            cuda_available=cuda_ok,
            total_vram_mib=None,
            free_vram_mib=None,
        )
    return device, info


def validate_binary_class_mapping(
    classes: list[str],
    class_to_idx: dict[str, int],
) -> None:
    """Enforce exact alphabetical binary SolNet mapping: clean->0, dirty->1."""

    if list(classes) != SOLNET_BINARY_CLASSES or dict(class_to_idx) != SOLNET_BINARY_CLASS_TO_IDX:
        raise ValueError(
            f"Expected binary classes {SOLNET_BINARY_CLASSES} ({SOLNET_BINARY_CLASS_TO_IDX}), "
            f"got classes={classes!r}, class_to_idx={class_to_idx!r}"
        )


def load_holdout_split_dataset(
    split_dir: Path,
    transform: transforms.Compose,
) -> datasets.ImageFolder:
    """Load an existing prepared holdout directory without random resplitting."""

    if not split_dir.exists():
        raise FileNotFoundError(f"Prepared binary split directory not found: {split_dir}")

    dataset = datasets.ImageFolder(split_dir, transform=transform)
    validate_binary_class_mapping(dataset.classes, dataset.class_to_idx)
    if len(dataset) == 0:
        raise ValueError(f"Prepared binary split directory is empty: {split_dir}")
    return dataset


class ManifestImageDataset(Dataset):
    """Map-style dataset backed strictly by verified macro-session manifest rows."""

    def __init__(
        self,
        samples: list[ManifestSample],
        transform: transforms.Compose,
    ) -> None:
        if not samples:
            raise ValueError("ManifestImageDataset cannot be empty.")
        self.samples_meta = list(samples)
        self.samples = [(str(s.processed_path), s.label_idx) for s in samples]
        self.targets = [s.label_idx for s in samples]
        self.classes = list(SOLNET_BINARY_CLASSES)
        self.class_to_idx = dict(SOLNET_BINARY_CLASS_TO_IDX)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples_meta)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples_meta[index]
        with Image.open(sample.processed_path) as image:
            rgb = image.convert("RGB")
        tensor = self.transform(rgb)
        return tensor, sample.label_idx


def _parse_session_list(value: str) -> tuple[str, ...]:
    return tuple(tok.strip() for tok in value.split(";") if tok.strip())


def load_groupkfold_fold_specs(plan_csv: Path) -> list[GroupKFoldFoldSpec]:
    """Load 5-fold macro-session GroupKFold definitions from CSV."""

    if not plan_csv.exists():
        raise FileNotFoundError(f"GroupKFold plan CSV not found: {plan_csv}")

    specs: list[GroupKFoldFoldSpec] = []
    with plan_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "fold_id",
            "eval_clean_sessions",
            "eval_dirty_sessions",
            "train_clean_sessions",
            "train_dirty_sessions",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"GroupKFold CSV missing columns {sorted(missing)}: {plan_csv}")

        for row in reader:
            specs.append(
                GroupKFoldFoldSpec(
                    fold_id=int(row["fold_id"]),
                    eval_clean_sessions=_parse_session_list(row["eval_clean_sessions"]),
                    eval_dirty_sessions=_parse_session_list(row["eval_dirty_sessions"]),
                    train_clean_sessions=_parse_session_list(row["train_clean_sessions"]),
                    train_dirty_sessions=_parse_session_list(row["train_dirty_sessions"]),
                    fold_notes=row.get("fold_notes", ""),
                )
            )
    if not specs:
        raise ValueError(f"GroupKFold plan CSV contains no folds: {plan_csv}")
    return sorted(specs, key=lambda spec: spec.fold_id)


def load_manifest_samples(manifest_csv: Path) -> list[ManifestSample]:
    """Load all included 224x224 samples from ``solnet_macro_manifest.csv``."""

    if not manifest_csv.exists():
        raise FileNotFoundError(f"Macro manifest CSV not found: {manifest_csv}")

    samples: list[ManifestSample] = []
    with manifest_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "class_label",
            "included_in_processed",
            "macro_session_id",
            "processed_path",
            "duplicate_cluster_id",
            "split",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest CSV missing columns {sorted(missing)}: {manifest_csv}")

        for row in reader:
            if row["included_in_processed"] != "True":
                continue
            label = row["class_label"].strip()
            if label not in SOLNET_BINARY_CLASS_TO_IDX:
                raise ValueError(f"Unexpected SolNet label '{label}' in manifest: {manifest_csv}")
            proc_path = Path(row["processed_path"])
            if not proc_path.exists():
                raise FileNotFoundError(f"Processed image referenced by manifest missing: {proc_path}")
            samples.append(
                ManifestSample(
                    processed_path=proc_path,
                    label=label,
                    label_idx=SOLNET_BINARY_CLASS_TO_IDX[label],
                    macro_session_id=row["macro_session_id"].strip(),
                    duplicate_cluster_id=row["duplicate_cluster_id"].strip(),
                    holdout_split=row["split"].strip(),
                )
            )

    if not samples:
        raise ValueError(f"Manifest contains zero included samples: {manifest_csv}")
    return samples


def _pick_nested_val_session(
    session_ids: tuple[str, ...],
    samples_by_session: dict[str, list[ManifestSample]],
) -> str:
    """Deterministically choose the median-sized training session for leak-free early stopping."""

    ordered = sorted(
        session_ids,
        key=lambda sid: (len(samples_by_session.get(sid, ())), sid),
    )
    return ordered[len(ordered) // 2]


def build_groupkfold_fold_datasets(
    manifest_csv: Path,
    plan_csv: Path,
    fold_id: int,
    train_transform: transforms.Compose,
    eval_transform: transforms.Compose,
    use_nested_val: bool = True,
) -> GroupKFoldFoldDatasets:
    """Build leak-free train, optional inner-val, and blind eval datasets for ``fold_id``."""

    specs = {spec.fold_id: spec for spec in load_groupkfold_fold_specs(plan_csv)}
    if fold_id not in specs:
        raise ValueError(f"Fold {fold_id} not found in {plan_csv}; available={sorted(specs)}")
    spec = specs[fold_id]

    samples = load_manifest_samples(manifest_csv)
    samples_by_session: dict[str, list[ManifestSample]] = {}
    for sample in samples:
        samples_by_session.setdefault(sample.macro_session_id, []).append(sample)

    train_sessions = set(spec.train_clean_sessions) | set(spec.train_dirty_sessions)
    eval_sessions = set(spec.eval_clean_sessions) | set(spec.eval_dirty_sessions)
    overlap = train_sessions & eval_sessions
    if overlap:
        raise RuntimeError(f"Fold {fold_id} leaks macro-sessions between train and eval: {overlap}")

    eval_samples = [
        s
        for sid in (*spec.eval_clean_sessions, *spec.eval_dirty_sessions)
        for s in samples_by_session.get(sid, ())
    ]

    nested_val_ids: list[str] = []
    if use_nested_val and len(spec.train_clean_sessions) >= 2 and len(spec.train_dirty_sessions) >= 2:
        nested_val_ids.append(
            _pick_nested_val_session(spec.train_clean_sessions, samples_by_session)
        )
        nested_val_ids.append(
            _pick_nested_val_session(spec.train_dirty_sessions, samples_by_session)
        )

    nested_val_set = set(nested_val_ids)
    fit_sessions = tuple(
        sid
        for sid in (*spec.train_clean_sessions, *spec.train_dirty_sessions)
        if sid not in nested_val_set
    )

    fit_samples = [s for sid in fit_sessions for s in samples_by_session.get(sid, ())]
    nested_val_samples = [s for sid in nested_val_ids for s in samples_by_session.get(sid, ())]

    # Guard duplicate cluster unity between fold fit/nested-val and fold blind eval
    train_clusters = {s.duplicate_cluster_id for s in (*fit_samples, *nested_val_samples) if s.duplicate_cluster_id}
    eval_clusters = {s.duplicate_cluster_id for s in eval_samples if s.duplicate_cluster_id}
    cross_clusters = train_clusters & eval_clusters
    if cross_clusters:
        raise RuntimeError(f"Fold {fold_id} leaks duplicate clusters: {cross_clusters}")

    for part_name, part_samples in (("fit", fit_samples), ("eval", eval_samples)):
        present_labels = {s.label for s in part_samples}
        if present_labels != set(SOLNET_BINARY_CLASSES):
            raise ValueError(
                f"Fold {fold_id} {part_name} split missing required binary classes: {present_labels}"
            )

    fit_dataset = ManifestImageDataset(fit_samples, transform=train_transform)
    eval_dataset = ManifestImageDataset(eval_samples, transform=eval_transform)
    nested_val_dataset = (
        ManifestImageDataset(nested_val_samples, transform=eval_transform)
        if nested_val_samples
        else None
    )

    return GroupKFoldFoldDatasets(
        fold_spec=spec,
        fit_dataset=fit_dataset,
        nested_val_dataset=nested_val_dataset,
        eval_dataset=eval_dataset,
        fit_sessions=fit_sessions,
        nested_val_sessions=tuple(nested_val_ids),
        eval_sessions=tuple((*spec.eval_clean_sessions, *spec.eval_dirty_sessions)),
    )


def create_solnet_binary_model(
    pretrained: bool = True,
    freeze_features: bool = True,
) -> nn.Module:
    """Instantiate MobileNetV3-Small for binary classification (`clean`, `dirty`)."""

    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(SOLNET_BINARY_CLASSES))
    return model


def count_model_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_params, trainable_params)``."""

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_solnet_binary_checkpoint(
    checkpoint_path: Path,
    info_path: Path,
    history_path: Path,
    model_state: dict[str, torch.Tensor],
    config: BinaryTrainingConfig,
    best_epoch: int,
    best_validation_accuracy: Optional[float],
    best_validation_loss: Optional[float],
    early_stopped: bool,
    training_seconds: float,
    device_info: DeviceMemoryInfo,
    peak_gpu_memory_mib: Optional[float],
    history: list[dict[str, Any]],
) -> None:
    """Persist binary checkpoint, class mapping, training configuration, and history."""

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = config.to_serializable_dict()
    checkpoint_payload = {
        "model_state_dict": model_state,
        "classes": list(config.classes),
        "class_to_idx": dict(config.class_to_idx),
        "positive_class": config.positive_class,
        "image_size": config.image_size,
        "architecture": config.architecture,
        "pretrained_weights": config.pretrained_weights,
        "freeze_features": config.freeze_features,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "best_validation_loss": best_validation_loss,
        "early_stopped": early_stopped,
        "config": config_dict,
        "history": history,
    }
    torch.save(checkpoint_payload, checkpoint_path)

    info_payload = {
        "architecture": config.architecture,
        "classes": list(config.classes),
        "class_to_idx": dict(config.class_to_idx),
        "positive_class": config.positive_class,
        "image_size": config.image_size,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "best_validation_loss": best_validation_loss,
        "epochs_completed": len(history),
        "early_stopped": early_stopped,
        "training_seconds": round(training_seconds, 3),
        "device": device_info.device_type,
        "device_name": device_info.device_name,
        "gpu_total_vram_mib": device_info.total_vram_mib,
        "gpu_free_vram_before_mib": device_info.free_vram_mib,
        "peak_gpu_memory_mib": peak_gpu_memory_mib,
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "config": config_dict,
        "history": history,
    }
    info_path.write_text(json.dumps(info_payload, indent=4) + "\n", encoding="utf-8")

    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
        "is_best",
        "epoch_seconds",
    ]
    with history_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def load_solnet_binary_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> tuple[nn.Module, list[str], dict[str, int], dict[str, Any]]:
    """Safely load a saved binary SolNet checkpoint and verify exact `clean`/`dirty` mapping."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Binary SolNet checkpoint not found: {checkpoint_path}")

    resolved_device = (
        device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=resolved_device,
        weights_only=True,
    )
    classes, class_to_idx = resolve_checkpoint_classes(
        checkpoint,
        expected_classes=SOLNET_BINARY_CLASSES,
    )
    validate_binary_class_mapping(classes, class_to_idx)

    model = create_solnet_binary_model(pretrained=False, freeze_features=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return model, classes, class_to_idx, checkpoint


def _run_binary_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    freeze_features: bool = True,
) -> tuple[float, float]:
    training = optimizer is not None
    if training:
        model.train()
        if freeze_features:
            # Keep frozen BatchNorm statistics fixed to ImageNet values
            model.features.eval()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))

            if training and optimizer is not None:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training and optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_n = labels.size(0)
            total_loss += float(loss.item()) * batch_n
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_n

    if total == 0:
        raise ValueError("DataLoader produced zero samples.")
    return total_loss / total, correct / total


def train_binary_model(
    train_dataset: Dataset,
    val_dataset: Optional[Dataset],
    checkpoint_path: Path,
    info_path: Path,
    history_path: Path,
    config: BinaryTrainingConfig,
    device: Optional[torch.device] = None,
    pretrained: bool = True,
    verbose: bool = True,
) -> TrainingResult:
    """Train MobileNetV3-Small classifier head with Adam, CrossEntropyLoss, and early stopping."""

    batch_size = validate_batch_size(config.batch_size)
    set_reproducible_seed(config.seed)

    if device is None:
        resolved_device, device_info = inspect_compute_device()
    else:
        resolved_device, device_info = inspect_compute_device(str(device))

    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(config.seed)
    pin_mem = resolved_device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_mem,
        generator=loader_gen,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_mem,
        )
        if val_dataset is not None
        else None
    )

    model = create_solnet_binary_model(
        pretrained=pretrained,
        freeze_features=config.freeze_features,
    ).to(resolved_device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found in binary classifier model.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(trainable_params, lr=config.learning_rate)

    best_val_acc: Optional[float] = None
    best_val_loss: Optional[float] = None
    best_epoch = 0
    best_state: Optional[dict[str, torch.Tensor]] = None
    epochs_no_improve = 0
    early_stopped = False
    history: list[dict[str, Any]] = []

    start_time = time.perf_counter()

    for epoch_idx in range(1, config.max_epochs + 1):
        ep_start = time.perf_counter()
        train_loss, train_acc = _run_binary_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=resolved_device,
            optimizer=optimizer,
            freeze_features=config.freeze_features,
        )

        val_loss: Optional[float] = None
        val_acc: Optional[float] = None
        is_best = False

        if val_loader is not None:
            val_loss, val_acc = _run_binary_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=resolved_device,
                optimizer=None,
                freeze_features=config.freeze_features,
            )
            assert best_val_acc is None or best_val_loss is not None
            improved = (
                best_val_acc is None
                or val_acc > best_val_acc
                or (val_acc == best_val_acc and best_val_loss is not None and val_loss < best_val_loss - LOSS_TIE_TOLERANCE)
            )
            if improved:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch_idx
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
                is_best = True
            else:
                epochs_no_improve += 1
        else:
            best_epoch = epoch_idx
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            is_best = True

        ep_secs = time.perf_counter() - ep_start
        history.append(
            {
                "epoch": epoch_idx,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
                "validation_loss": round(val_loss, 6) if val_loss is not None else None,
                "validation_accuracy": round(val_acc, 6) if val_acc is not None else None,
                "is_best": is_best,
                "epoch_seconds": round(ep_secs, 3),
            }
        )

        if verbose:
            val_msg = (
                f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
                if val_loss is not None and val_acc is not None
                else ""
            )
            best_tag = " *" if is_best else ""
            print(
                f"Epoch {epoch_idx:02d}/{config.max_epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
                f"{val_msg}{best_tag}"
            )

        if val_loader is not None and epochs_no_improve >= config.early_stopping_patience:
            early_stopped = True
            if verbose:
                print(f"Early stopping triggered after epoch {epoch_idx} (patience={config.early_stopping_patience}).")
            break

    elapsed = time.perf_counter() - start_time
    if best_state is None:
        raise RuntimeError("Training completed without producing a valid checkpoint state.")

    peak_mem_mib: Optional[float] = None
    if resolved_device.type == "cuda":
        peak_mem_mib = round(torch.cuda.max_memory_allocated(resolved_device) / (1024 ** 2), 2)

    save_solnet_binary_checkpoint(
        checkpoint_path=checkpoint_path,
        info_path=info_path,
        history_path=history_path,
        model_state=copy.deepcopy(best_state),
        config=config,
        best_epoch=best_epoch,
        best_validation_accuracy=round(best_val_acc, 6) if best_val_acc is not None else None,
        best_validation_loss=round(best_val_loss, 6) if best_val_loss is not None else None,
        early_stopped=early_stopped,
        training_seconds=elapsed,
        device_info=device_info,
        peak_gpu_memory_mib=peak_mem_mib,
        history=history,
    )

    return TrainingResult(
        checkpoint_path=checkpoint_path,
        info_path=info_path,
        history_path=history_path,
        best_epoch=best_epoch,
        best_validation_accuracy=best_val_acc,
        best_validation_loss=best_val_loss,
        epochs_completed=len(history),
        early_stopped=early_stopped,
        training_seconds=elapsed,
        peak_gpu_memory_mib=peak_mem_mib,
        history=history,
    )


def _extract_sample_paths(dataset: Dataset) -> list[str]:
    if hasattr(dataset, "samples"):
        return [str(item[0]) for item in getattr(dataset, "samples")]
    return [f"sample_{idx:05d}" for idx in range(len(dataset))]  # type: ignore[arg-type]


def compute_binary_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    classes: list[str] = SOLNET_BINARY_CLASSES,
) -> dict[str, Any]:
    """Compute accuracy, binary precision/recall/F1 (`dirty`), macro/weighted avg, and per-class stats."""

    validate_binary_class_mapping(classes, {name: idx for idx, name in enumerate(classes)})
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have equal non-zero length.")

    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_val, p_val in zip(y_true, y_pred):
        if t_val not in (0, 1) or p_val not in (0, 1):
            raise ValueError(f"Expected binary labels 0/1, got true={t_val!r}, pred={p_val!r}")
        cm[t_val, p_val] += 1

    total_samples = int(cm.sum())
    acc = float(np.trace(cm) / total_samples) if total_samples > 0 else 0.0

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []

    for idx, cls_name in enumerate(classes):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)
        per_class[cls_name] = {
            "class_index": idx,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1_score": round(f1, 6),
            "support": support,
        }

    macro_p = sum(precisions) / num_classes
    macro_r = sum(recalls) / num_classes
    macro_f1 = sum(f1s) / num_classes

    denom = float(sum(supports)) if sum(supports) > 0 else 1.0
    weighted_p = sum(p * s for p, s in zip(precisions, supports)) / denom
    weighted_r = sum(r * s for r, s in zip(recalls, supports)) / denom
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / denom

    return {
        "classes": list(classes),
        "class_to_idx": {name: idx for idx, name in enumerate(classes)},
        "positive_class": BINARY_POSITIVE_CLASS,
        "positive_class_idx": BINARY_POSITIVE_IDX,
        "num_samples": len(y_true),
        "accuracy": round(acc, 6),
        "precision": round(precisions[BINARY_POSITIVE_IDX], 6),
        "recall": round(recalls[BINARY_POSITIVE_IDX], 6),
        "f1_score": round(f1s[BINARY_POSITIVE_IDX], 6),
        "macro_avg": {
            "precision": round(macro_p, 6),
            "recall": round(macro_r, 6),
            "f1_score": round(macro_f1, 6),
        },
        "weighted_avg": {
            "precision": round(weighted_p, 6),
            "recall": round(weighted_r, 6),
            "f1_score": round(weighted_f1, 6),
        },
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def evaluate_binary_model(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    classes: list[str] = SOLNET_BINARY_CLASSES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a loaded binary model on a prepared dataset without modifying/resplitting it."""

    validated_bs = validate_batch_size(batch_size)
    loader = DataLoader(
        dataset,
        batch_size=validated_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    probs_clean: list[float] = []
    probs_dirty: list[float] = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            probs_clean.extend(probs[:, 0].cpu().tolist())
            probs_dirty.extend(probs[:, 1].cpu().tolist())

    metrics = compute_binary_classification_metrics(y_true, y_pred, classes=classes)

    sample_paths = _extract_sample_paths(dataset)
    predictions_rows: list[dict[str, Any]] = []
    for path_str, t_idx, p_idx, p_clean, p_dirty in zip(
        sample_paths, y_true, y_pred, probs_clean, probs_dirty
    ):
        predictions_rows.append(
            {
                "image_path": path_str,
                "true_label": classes[t_idx],
                "predicted_label": classes[p_idx],
                "correct": t_idx == p_idx,
                "prob_clean": round(float(p_clean), 6),
                "prob_dirty": round(float(p_dirty), 6),
            }
        )

    return metrics, predictions_rows


def save_evaluation_artifacts(
    output_dir: Path,
    metrics: dict[str, Any],
    predictions_rows: list[dict[str, Any]],
    prefix: str = "",
    title: str = "SolNet Binary Classification (clean vs. dirty)",
    extra_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Path]:
    """Save metrics JSON, per-class CSV, predictions CSV, and confusion matrix PNG."""

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_payload = dict(metrics)
    if extra_metadata:
        metrics_payload.update(extra_metadata)

    metrics_path = output_dir / f"{prefix}evaluation_metrics.json"
    per_class_path = output_dir / f"{prefix}per_class_metrics.csv"
    cm_path = output_dir / f"{prefix}confusion_matrix.png"
    preds_path = output_dir / f"{prefix}predictions.csv"

    metrics_path.write_text(json.dumps(metrics_payload, indent=4) + "\n", encoding="utf-8")

    with per_class_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["class_label", "class_index", "precision", "recall", "f1_score", "support"],
        )
        writer.writeheader()
        for cls_name in metrics["classes"]:
            row = dict(metrics["per_class"][cls_name])
            row["class_label"] = cls_name
            writer.writerow(row)

    with preds_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_path",
                "true_label",
                "predicted_label",
                "correct",
                "prob_clean",
                "prob_dirty",
            ],
        )
        writer.writeheader()
        writer.writerows(predictions_rows)

    _render_confusion_matrix_png(
        cm=np.array(metrics["confusion_matrix"], dtype=np.int64),
        classes=metrics["classes"],
        accuracy=metrics["accuracy"],
        title=title,
        output_path=cm_path,
    )

    return {
        "metrics_path": metrics_path,
        "per_class_path": per_class_path,
        "confusion_matrix_path": cm_path,
        "predictions_path": preds_path,
    }


def _render_confusion_matrix_png(
    cm: np.ndarray,
    classes: list[str],
    accuracy: float,
    title: str,
    output_path: Path,
) -> None:
    """Render a clean 2x2 confusion matrix PNG with Pillow (no matplotlib dependency)."""

    width, height = 640, 540
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("arial.ttf", 20)
        font_label = ImageFont.truetype("arial.ttf", 16)
        font_cell = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()
        font_cell = ImageFont.load_default()

    draw.text((28, 22), title, fill=(20, 28, 40), font=font_title)
    draw.text((28, 52), f"Accuracy: {accuracy * 100:.2f}% | Samples: {int(cm.sum())}", fill=(60, 72, 90), font=font_label)
    draw.text((295, 92), "Predicted Label", fill=(20, 28, 40), font=font_label)
    draw.text((24, 290), "True", fill=(20, 28, 40), font=font_label)

    left, top, cell_w, cell_h = 175, 145, 200, 165
    max_val = max(int(cm.max()), 1)

    for col_idx, cls_name in enumerate(classes):
        cx = left + col_idx * cell_w + cell_w // 2 - 22
        draw.text((cx, top - 28), cls_name, fill=(20, 28, 40), font=font_label)

    for row_idx, cls_name in enumerate(classes):
        cy = top + row_idx * cell_h + cell_h // 2 - 10
        draw.text((left - 75, cy), cls_name, fill=(20, 28, 40), font=font_label)
        row_total = max(int(cm[row_idx].sum()), 1)

        for col_idx in range(len(classes)):
            val = int(cm[row_idx, col_idx])
            ratio = val / max_val
            # Clean white-to-navy blue scale
            r = int(240 - ratio * 205)
            g = int(246 - ratio * 165)
            b = int(255 - ratio * 95)
            x0 = left + col_idx * cell_w
            y0 = top + row_idx * cell_h
            draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(r, g, b), outline=(90, 105, 125), width=2)
            text_color = (255, 255, 255) if ratio > 0.55 else (20, 28, 40)
            draw.text((x0 + 78, y0 + 52), str(val), fill=text_color, font=font_cell)
            draw.text((x0 + 68, y0 + 92), f"({100.0 * val / row_total:.1f}%)", fill=text_color, font=font_label)

    img.save(output_path, format="PNG")
