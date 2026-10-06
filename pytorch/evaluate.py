import torch

from src.data import (
    create_datasets,
    create_dataloaders,
)

from src.models import create_model
from src.losses import create_loss

from src.evaluation import Evaluator


def main():

    # -------------------------
    # Configuration
    # -------------------------

    batch_size = 64
    num_workers = 4
    num_classes = 10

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

    print(f"Device: {device}")

    # -------------------------
    # Data
    # -------------------------

    (
        train_dataset,
        validation_dataset,
        test_dataset,
    ) = create_datasets()

    (
        train_loader,
        validation_loader,
        test_loader,
    ) = create_dataloaders(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # -------------------------
    # Model
    # -------------------------

    model = create_model(
        model_name="cnn",
        num_classes=num_classes,
    )

    model = model.to(device)

    # -------------------------
    # Load checkpoint
    # -------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        f"Loaded checkpoint: "
        f"{checkpoint_path}"
    )

    # -------------------------
    # Loss
    # -------------------------

    loss_fn = create_loss(
        "cross_entropy"
    )

    # -------------------------
    # Evaluator
    # -------------------------

    evaluator = Evaluator(
        model=model,
        loss_fn=loss_fn,
        dataloader=test_loader,
        device=device,
        num_classes=num_classes,
    )

    # -------------------------
    # Evaluate
    # -------------------------

    results = evaluator.evaluate()

    # -------------------------
    # Results
    # -------------------------

    print("\n========== RESULTS ==========")

    print(
        f"Loss:      "
        f"{results['loss']:.4f}"
    )

    print(
        f"Accuracy:  "
        f"{results['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{results['precision']:.4f}"
    )

    print(
        f"Recall:    "
        f"{results['recall']:.4f}"
    )

    print(
        f"F1 Score:  "
        f"{results['f1']:.4f}"
    )

    print("\nConfusion Matrix:")

    print(
        results["confusion_matrix"]
    )


if __name__ == "__main__":
    main()
