
from pathlib import Path
import argparse
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from ml.config import get_model_path
from ml.inference import CLASS_NAMES, resolve_checkpoint_classes


# ==================================================
# CONFIGURATION
# ==================================================

_INITIAL_MODEL_PATH = get_model_path()
MODEL_PATH = _INITIAL_MODEL_PATH

IMAGE_SIZE = 224

CONFIDENCE_THRESHOLD = 0.70

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# LOAD MODEL
# ==================================================

def _active_model_path():
    if Path(MODEL_PATH) != _INITIAL_MODEL_PATH:
        return Path(MODEL_PATH)
    return get_model_path()


def load_model():
    model_path = _active_model_path()

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    classes, _ = resolve_checkpoint_classes(
        checkpoint,
        expected_classes=CLASS_NAMES
    )

    model = models.mobilenet_v3_small(
        weights=None
    )

    input_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        input_features,
        len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, classes


# ==================================================
# PREDICT IMAGE
# ==================================================

def predict_image(model, classes, image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = Image.open(
        image_path
    ).convert("RGB")

    input_tensor = transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    confidence, predicted_index = torch.max(
        probabilities,
        dim=0
    )

    confidence_value = confidence.item()

    predicted_class = classes[
        predicted_index.item()
    ]

    status = (
        "classified"
        if confidence_value >= CONFIDENCE_THRESHOLD
        else "uncertain"
    )

    result = {
        "predicted_class": (
            predicted_class
            if status == "classified"
            else "uncertain"
        ),
        "raw_prediction": predicted_class,
        "confidence": round(
            confidence_value * 100, 2
        ),
        "status": status,
        "probabilities": {
            class_name: round(
                probabilities[index].item() * 100,
                2
            )
            for index, class_name in enumerate(classes)
        }
    }

    return result


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="SUPRA Solar Panel Image Classifier"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to solar panel image"
    )

    args = parser.parse_args()

    print("\nLoading SUPRA model...")

    model, classes = load_model()

    print("Model loaded successfully.")
    print("Device:", DEVICE)

    result = predict_image(
        model,
        classes,
        args.image
    )

    print("\n========== PREDICTION ==========")

    print(
        "Predicted class:",
        result["predicted_class"]
    )

    print(
        "Raw prediction:",
        result["raw_prediction"]
    )

    print(
        "Confidence:",
        f"{result['confidence']}%"
    )

    print(
        "Status:",
        result["status"]
    )

    print("\nClass probabilities:")

    for class_name, probability in (
        result["probabilities"].items()
    ):

        print(
            f"{class_name}: {probability}%"
        )

    if result["status"] == "uncertain":

        print(
            "\nPlease capture another frame."
        )


if __name__ == "__main__":
    main()
