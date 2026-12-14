
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms


# ==================================================
# CONFIGURATION
# ==================================================

MODEL_PATH = Path(
    r"D:\SUPRA_DATASET\supra_camera\models\supra_mobilenetv3_best.pth"
)

CLASS_NAMES = ["clean", "dusty", "damaged"]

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


# ==================================================
# SUPRA CLASSIFIER
# ==================================================

class SUPRAClassifier:

    def __init__(
        self,
        model_path=MODEL_PATH,
        allow_untrained=False
    ):

        self.model_path = Path(model_path)
        self.allow_untrained = allow_untrained

        self.device = DEVICE
        self.classes = CLASS_NAMES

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

        self.model.classifier[-1] = nn.Linear(
            input_features,
            len(self.classes)
        )

        if self.model_path.exists():

            checkpoint = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True
            )

            checkpoint_classes = checkpoint["classes"]

            if checkpoint_classes != self.classes:
                raise ValueError(
                    f"Unexpected classes: {checkpoint_classes}"
                )

            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            self.is_trained = True

            print("Trained SUPRA model loaded.")

        elif self.allow_untrained:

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
