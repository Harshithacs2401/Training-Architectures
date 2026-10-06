from pathlib import Path

import torch
from PIL import Image

from src.models import create_model
from src.data.transforms import (
    get_eval_transforms,
)


CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_model(
    checkpoint_path,
    device,
):
    model = create_model(
        model_name="cnn",
        num_classes=10,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    return model


@torch.no_grad()
def predict(
    model,
    image,
    device,
):
    transform = get_eval_transforms()

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    # -------------------------
    # Forward Pass
    # -------------------------

    logits = model(image)

    # -------------------------
    # Probabilities
    # -------------------------

    probabilities = torch.softmax(
        logits,
        dim=1,
    )

    # -------------------------
    # Prediction
    # -------------------------

    confidence, class_index = (
        probabilities.max(dim=1)
    )

    return (
        class_index.item(),
        confidence.item(),
        probabilities.squeeze(0),
    )


def main():

    # -------------------------
    # Configuration
    # -------------------------

    image_path = "sample.jpg"

    checkpoint_path = (
        "checkpoints/best.pt"
    )

    # -------------------------
    # Device
    # -------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # -------------------------
    # Check image
    # -------------------------

    if not Path(image_path).exists():

        raise FileNotFoundError(
            f"Image not found: "
            f"{image_path}"
        )

    # -------------------------
    # Load image
    # -------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    # -------------------------
    # Load model
    # -------------------------

    model = load_model(
        checkpoint_path,
        device,
    )

    # -------------------------
    # Prediction
    # -------------------------

    class_index, confidence, probabilities = (
        predict(
            model,
            image,
            device,
        )
    )

    predicted_class = (
        CLASS_NAMES[class_index]
    )

    # -------------------------
    # Result
    # -------------------------

    print(
        f"\nPrediction: "
        f"{predicted_class}"
    )

    print(
        f"Confidence: "
        f"{confidence * 100:.2f}%"
    )

    print("\nClass probabilities:")

    for index, probability in enumerate(
        probabilities
    ):
        print(
            f"{CLASS_NAMES[index]:12s} "
            f"{probability.item() * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
