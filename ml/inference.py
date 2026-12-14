
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from ml.config import get_model_path


# ==================================================
# CONFIGURATION
# ==================================================

_INITIAL_MODEL_PATH = get_model_path()
MODEL_PATH = _INITIAL_MODEL_PATH

# Alphabetical order matching torchvision.datasets.ImageFolder
CLASS_NAMES = ["clean", "damaged", "dusty"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

IMAGE_SIZE = 224

CONFIDENCE_THRESHOLD = 0.70

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def resolve_checkpoint_classes(checkpoint, expected_classes=CLASS_NAMES):
    """Extract and validate ordered class names and class_to_idx from a checkpoint."""

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary.")

    expected = list(expected_classes)
    class_to_idx = checkpoint.get("class_to_idx")
    checkpoint_classes = checkpoint.get("classes")

    if class_to_idx is not None:
        if not isinstance(class_to_idx, dict) or not class_to_idx:
            raise ValueError(f"Invalid checkpoint class_to_idx: {class_to_idx!r}")

        for name, idx in class_to_idx.items():
            if not isinstance(name, str) or isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError(f"Invalid class_to_idx entry: {name!r}: {idx!r}")

        if sorted(class_to_idx.values()) != list(range(len(class_to_idx))):
            raise ValueError(
                f"Checkpoint class_to_idx indices must be contiguous 0..N-1: {class_to_idx}"
            )

        ordered_classes = [
            name
            for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
        ]

        if checkpoint_classes is not None and list(checkpoint_classes) != ordered_classes:
            raise ValueError(
                f"Checkpoint 'classes' {list(checkpoint_classes)} does not match "
                f"'class_to_idx' {class_to_idx}"
            )

        if len(ordered_classes) != len(expected) or set(ordered_classes) != set(expected):
            raise ValueError(
                f"Unexpected classes: {ordered_classes} (expected {expected})"
            )

        return ordered_classes, dict(class_to_idx)

    if checkpoint_classes is None:
        raise ValueError("Checkpoint is missing both 'class_to_idx' and 'classes'.")

    ordered_classes = list(checkpoint_classes)
    if ordered_classes != expected:
        raise ValueError(
            f"Unexpected classes without class_to_idx: {ordered_classes} "
            f"(expected {expected})"
        )

    return ordered_classes, {name: idx for idx, name in enumerate(ordered_classes)}


# ==================================================
# SUPRA CLASSIFIER
# ==================================================

class SUPRAClassifier:

    def __init__(
        self,
        model_path=None,
        allow_untrained=False
    ):

        if model_path is not None:
            self.model_path = Path(model_path)
        elif Path(MODEL_PATH) != _INITIAL_MODEL_PATH:
            self.model_path = Path(MODEL_PATH)
        else:
            self.model_path = get_model_path()
        self.allow_untrained = allow_untrained

        self.device = DEVICE
        self.classes = list(CLASS_NAMES)
        self.class_to_idx = dict(CLASS_TO_IDX)

        self.model = None
        self.is_trained = False

        self.load_model()

    # ------------------------------------------------
    # LOAD MODEL
    # ------------------------------------------------

    def load_model(self):

        self.model = models.mobilenet_v3_small(
            weights=None
        )

        input_features = (
            self.model.classifier[-1].in_features
        )

        if self.model_path.exists():

            checkpoint = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True
            )

            self.classes, self.class_to_idx = resolve_checkpoint_classes(
                checkpoint,
                expected_classes=CLASS_NAMES
            )

            self.model.classifier[-1] = nn.Linear(
                input_features,
                len(self.classes)
            )

            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            self.is_trained = True

            print("Trained SUPRA model loaded.")

        elif self.allow_untrained:

            self.model.classifier[-1] = nn.Linear(
                input_features,
                len(self.classes)
            )

            print(
                "WARNING: No trained checkpoint found."
            )
            print(
                "Running in untrained DEMO mode."
            )

        else:

            raise FileNotFoundError(
                f"Model checkpoint not found: "
                f"{self.model_path}"
            )

        self.model.to(self.device)
        self.model.eval()

        print("Device:", self.device)

        if self.device.type == "cuda":
            print(
                "GPU:",
                torch.cuda.get_device_name(0)
            )

    # ------------------------------------------------
    # CLASSIFY OPENCV FRAME
    # ------------------------------------------------

    def classify_frame(self, frame):

        if frame is None:
            raise ValueError("Received an empty frame.")

        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "Expected an OpenCV NumPy frame."
            )

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "Expected a 3-channel BGR image."
            )

        # OpenCV BGR -> RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Apply the same preprocessing as training
        input_tensor = transform(
            rgb_frame
        ).unsqueeze(0).to(self.device)

        # Measure inference time
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        with torch.inference_mode():

            outputs = self.model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        scores = probabilities.cpu().tolist()

        predicted_index = int(np.argmax(scores))

        confidence = scores[predicted_index]

        raw_prediction = self.classes[predicted_index]

        # Never present untrained scores as predictions
        if not self.is_trained:

            predicted_class = None
            status = "untrained_demo"

        elif confidence >= CONFIDENCE_THRESHOLD:

            predicted_class = raw_prediction
            status = "classified"

        else:

            predicted_class = None
            status = "uncertain"

        return {
            "predicted_class": predicted_class,
            "raw_prediction": raw_prediction,
            "confidence": round(confidence * 100, 2),
            "status": status,
            "model_trained": self.is_trained,
            "inference_time_ms": round(inference_time, 2),
            "probabilities": {
                name: round(score * 100, 2)
                for name, score in zip(
                    self.classes,
                    scores
                )
            }
        }


# ==================================================
# BINARY SOLNET INFERENCE (clean vs dirty) - E2A, EXPERIMENTAL
# ==================================================
#
# Separate from the three-class path above, which is unchanged.
# * Binary only: "clean" or "dirty" soiling. It does NOT detect cracks or
#   damage and must never be presented as a three-class result.
# * Never runs untrained: a missing checkpoint raises FileNotFoundError.
# * Preprocessing reproduces E2A training/evaluation exactly: BGR -> RGB,
#   EXIF-free aspect-preserving LANCZOS resize with grey-114 letterboxing to
#   224x224 (the same letterbox_resize_image used to build the dataset), an
#   in-memory JPEG quality-95 4:4:4 encode/decode (as every dataset image was
#   saved and re-read), then the binary eval transform (ToTensor + ImageNet
#   normalization).
# * Numerics: the binary model and its input run in float64 (also on CUDA).
#   PyTorch's cuDNN TF32 mode (on by default, process-wide) made float32
#   single-frame results differ from batched evaluation by up to ~3.7
#   percentage points of P(dirty). TF32 never applies to float64, so this is
#   isolated to this model: no global backend setting is read or changed, and
#   the three-class path keeps float32. Preprocessing stays float32 exactly as
#   in training/evaluation; only the normalized tensor is cast to float64.
# * Confidence convention (both classifiers): "confidence" and
#   "probabilities" are percentages in [0, 100], rounded to 2 decimals.

SOLNET_BINARY_CLASS_NAMES = ["clean", "dirty"]
SOLNET_BINARY_POSITIVE_CLASS = "dirty"
SOLNET_BINARY_CONFIDENCE_THRESHOLD = 0.70   # not calibrated; below it the status is "uncertain"
SOLNET_BINARY_LIVE_FOLD = 5                 # E2A fold selected for temporary experimental inference
CONFIDENCE_SCALE = "percent"
SOLNET_BINARY_INFERENCE_DTYPE = torch.float64
SOLNET_BINARY_SCOPE = "binary soiling only (clean vs dirty); no crack/damage detection"


def get_solnet_binary_live_model_path():
    """Experimental live checkpoint: SUPRA_SOLNET_BINARY_MODEL_PATH if set, else E2A fold 5."""

    import os
    from ml.config import ENV_SOLNET_BINARY_MODEL_PATH, get_paths

    override = os.environ.get(ENV_SOLNET_BINARY_MODEL_PATH, "").strip()
    if override:
        return Path(override).expanduser()
    fold = SOLNET_BINARY_LIVE_FOLD
    return (
        get_paths().solnet_binary_e2a_groupkfold_models_dir
        / f"fold_{fold:02d}"
        / f"solnet_binary_fold_{fold:02d}_best.pth"
    )


def _validate_bgr_frame(frame):
    if frame is None:
        raise ValueError("Received an empty frame.")
    if not isinstance(frame, np.ndarray):
        raise TypeError("Expected an OpenCV NumPy frame.")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("Expected a 3-channel BGR image.")
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit frame, got {frame.dtype}.")


def letterbox_bgr_frame(frame, image_size=IMAGE_SIZE):
    """BGR OpenCV frame -> RGB PIL image, letterboxed exactly like the E2A dataset."""

    from PIL import Image
    from ml.scripts.prepare_solnet_dataset import LETTERBOX_PAD_RGB, letterbox_resize_image

    _validate_bgr_frame(frame)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    canvas, *_ = letterbox_resize_image(
        Image.fromarray(np.ascontiguousarray(rgb)),
        target_size=(image_size, image_size),
        pad_rgb=LETTERBOX_PAD_RGB,
    )
    return canvas


def jpeg_roundtrip_like_dataset(image):
    """In-memory JPEG encode + decode exactly as the E2A dataset files were produced and read.

    Dataset build: canvas.save(path, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    (4:4:4 chroma); training/evaluation read: Image.open(path).convert("RGB").
    Same Pillow calls on a BytesIO buffer - nothing is written to disk.
    """

    import io
    from PIL import Image
    from ml.scripts.prepare_solnet_dataset import JPEG_QUALITY

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def preprocess_bgr_frame_like_dataset(frame, image_size=IMAGE_SIZE):
    """BGR frame -> RGB PIL image identical to an E2A processed dataset image:
    BGR->RGB, aspect-preserving LANCZOS letterbox (grey 114), JPEG q95 4:4:4 round-trip."""

    return jpeg_roundtrip_like_dataset(letterbox_bgr_frame(frame, image_size))


class SolNetBinaryClassifier:
    """Experimental binary (clean / dirty) classifier for live frames."""

    model_type = "solnet_binary"

    def __init__(self, model_path=None, confidence_threshold=SOLNET_BINARY_CONFIDENCE_THRESHOLD,
                 device=None):
        # Imported here: ml.solnet_binary itself imports this module.
        from ml.solnet_binary import build_solnet_binary_transforms, load_solnet_binary_checkpoint

        threshold = float(confidence_threshold)
        if not 0.5 <= threshold <= 1.0:
            raise ValueError(f"confidence_threshold must lie in [0.5, 1.0], got {confidence_threshold!r}")
        self.confidence_threshold = threshold
        self.model_path = Path(model_path) if model_path is not None else get_solnet_binary_live_model_path()
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Binary SolNet checkpoint not found: {self.model_path} "
                "(no untrained fallback exists for the binary classifier)"
            )
        self.device = torch.device(device) if device is not None else DEVICE

        self.model, self.classes, self.class_to_idx, checkpoint = load_solnet_binary_checkpoint(
            self.model_path, device=self.device
        )
        # In-memory cast of this model instance only; the checkpoint file is untouched.
        self.dtype = SOLNET_BINARY_INFERENCE_DTYPE
        self.model = self.model.to(dtype=self.dtype).eval()
        if self.classes != SOLNET_BINARY_CLASS_NAMES:
            raise ValueError(f"Unexpected binary classes {self.classes}")
        self.positive_idx = self.class_to_idx[SOLNET_BINARY_POSITIVE_CLASS]
        self.is_trained = True
        image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
        if image_size != IMAGE_SIZE:
            raise ValueError(f"Checkpoint image_size {image_size} != {IMAGE_SIZE}")
        _train_tf, self._eval_transform = build_solnet_binary_transforms(IMAGE_SIZE)

        cfg = checkpoint.get("config") or {}
        import hashlib
        self.checkpoint_info = {
            "path": str(self.model_path),
            "sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            "architecture": checkpoint.get("architecture"),
            "split_strategy": cfg.get("split_strategy"),
            "right_angle_rotation": bool(cfg.get("right_angle_rotation", False)),
            "lighting_colour_augmentation": bool(cfg.get("lighting_colour_augmentation", False)),
            "best_epoch": checkpoint.get("best_epoch"),
            "seed": cfg.get("seed"),
            "inference_dtype": str(self.dtype).replace("torch.", ""),
        }

    def describe(self):
        info = self.checkpoint_info
        return (f"SolNet binary ({SOLNET_BINARY_SCOPE}) | {info['split_strategy']} | "
                f"sha256 {info['sha256'][:12]} | threshold {self.confidence_threshold:.2f} | {self.device} "
                f"{self.checkpoint_info['inference_dtype']}")

    def preprocess(self, frame):
        """BGR frame -> (1, 3, 224, 224) normalized float64 tensor on the classifier's device."""

        image = preprocess_bgr_frame_like_dataset(frame, IMAGE_SIZE)
        return self._eval_transform(image).unsqueeze(0).to(self.device, dtype=self.dtype)

    def warmup(self):
        """One dummy forward pass so the first live frame does not pay CUDA start-up cost."""

        self.classify_frame(np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 114, np.uint8))

    def classify_frame(self, frame):
        t0 = time.perf_counter()
        input_tensor = self.preprocess(frame)
        preprocess_ms = (time.perf_counter() - t0) * 1000

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(input_tensor), dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        inference_time = (time.perf_counter() - start_time) * 1000

        scores = probabilities.cpu().tolist()
        predicted_index = int(np.argmax(scores))
        confidence = scores[predicted_index]
        raw_prediction = self.classes[predicted_index]
        if confidence >= self.confidence_threshold:
            predicted_class, status = raw_prediction, "classified"
        else:
            predicted_class, status = None, "uncertain"

        return {
            "predicted_class": predicted_class,
            "raw_prediction": raw_prediction,
            "confidence": round(confidence * 100, 2),
            "status": status,
            "model_trained": True,
            "inference_time_ms": round(inference_time, 2),
            "probabilities": {
                name: round(score * 100, 2) for name, score in zip(self.classes, scores)
            },
            "model_type": self.model_type,
            "positive_class": SOLNET_BINARY_POSITIVE_CLASS,
            "dirty_probability": round(scores[self.positive_idx] * 100, 2),
            "confidence_threshold": round(self.confidence_threshold * 100, 2),
            "confidence_scale": CONFIDENCE_SCALE,
            "preprocess_ms": round(preprocess_ms, 2),
            "experimental": True,
            "scope": SOLNET_BINARY_SCOPE,
        }
