import torch

from src.data import (
    create_datasets,
    create_dataloaders,
)

from src.models import create_model
from src.losses import create_loss

from src.optimizers import (
    create_optimizer,
    create_scheduler,
)

from src.training import Trainer


def main():

    # -------------------------
    # Configuration
    # -------------------------

    batch_size = 64
    num_workers = 4
    epochs = 10

    model_name = "cnn"
    loss_name = "cross_entropy"
    optimizer_name = "adamw"
    scheduler_name = "cosine"

    learning_rate = 0.001
    weight_decay = 0.0001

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
        model_name=model_name,
        num_classes=10,
    )

    model = model.to(device)

    # -------------------------
    # Loss
    # -------------------------

    loss_fn = create_loss(
        loss_name
    )

    # -------------------------
    # Optimizer
    # -------------------------

    optimizer = create_optimizer(
        optimizer_name=optimizer_name,
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    # -------------------------
    # Scheduler
    # -------------------------

    scheduler = create_scheduler(
        scheduler_name=scheduler_name,
        optimizer=optimizer,
        epochs=epochs,
        min_lr=1e-5,
    )

    # -------------------------
    # Trainer
    # -------------------------

    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        validation_loader=validation_loader,
        device=device,
        epochs=epochs,
        checkpoint_dir="checkpoints",
        grad_clip=1.0,
    )

    # -------------------------
    # Start Training
    # -------------------------

    trainer.train()


if __name__ == "__main__":
    main()
