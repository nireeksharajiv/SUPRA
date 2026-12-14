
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
