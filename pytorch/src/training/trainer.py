from pathlib import Path

from .train_loop import train_one_epoch
from .validation import validate
from .checkpoint import save_checkpoint


class Trainer:

    def __init__(
        self,
        model,
        loss_fn,
        optimizer,
        scheduler,
        train_loader,
        validation_loader,
        device,
        epochs,
        checkpoint_dir="checkpoints",
        grad_clip=None,
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.train_loader = train_loader
        self.validation_loader = (
            validation_loader
        )

        self.device = device
        self.epochs = epochs

        self.checkpoint_dir = Path(
            checkpoint_dir
        )

        self.grad_clip = grad_clip

        self.best_val_loss = float("inf")

    def train(self):

        for epoch in range(
            1,
            self.epochs + 1,
        ):

            print(
                f"\nEpoch "
                f"{epoch}/{self.epochs}"
            )

            # -------------------------
            # Training
            # -------------------------

            train_loss = train_one_epoch(
                model=self.model,
                dataloader=self.train_loader,
                loss_fn=self.loss_fn,
                optimizer=self.optimizer,
                device=self.device,
                grad_clip=self.grad_clip,
            )

            # -------------------------
            # Validation
            # -------------------------

            validation_metrics = validate(
                model=self.model,
                dataloader=(
                    self.validation_loader
                ),
                loss_fn=self.loss_fn,
                device=self.device,
            )

            val_loss = (
                validation_metrics["loss"]
            )

            val_accuracy = (
                validation_metrics["accuracy"]
            )

            # -------------------------
            # Scheduler
            # -------------------------

            if self.scheduler is not None:
                self.scheduler.step()

            # -------------------------
            # Logging
            # -------------------------

            print(
                f"Train Loss: "
                f"{train_loss:.4f}"
            )

            print(
                f"Val Loss: "
                f"{val_loss:.4f}"
            )

            print(
                f"Val Accuracy: "
                f"{val_accuracy:.4f}"
            )

            # -------------------------
            # Save Last
            # -------------------------

            save_checkpoint(
                path=(
                    self.checkpoint_dir
                    / "last.pt"
                ),
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                best_metric=(
                    self.best_val_loss
                ),
            )

            # -------------------------
            # Save Best
            # -------------------------

            if val_loss < self.best_val_loss:

                self.best_val_loss = val_loss

                save_checkpoint(
                    path=(
                        self.checkpoint_dir
                        / "best.pt"
                    ),
                    epoch=epoch,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    best_metric=(
                        self.best_val_loss
                    ),
                )

                print(
                    "✓ Best model saved"
                )
