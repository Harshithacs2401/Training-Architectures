import torch

from .metrics import (
    accuracy,
    precision,
    recall,
    f1_score,
    confusion_matrix,
)


class Evaluator:

    def __init__(
        self,
        model,
        loss_fn,
        dataloader,
        device,
        num_classes,
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.dataloader = dataloader
        self.device = device
        self.num_classes = num_classes

    @torch.no_grad()
    def evaluate(self):

        self.model.eval()

        all_predictions = []
        all_targets = []

        total_loss = 0.0
        total_samples = 0

        for images, labels in self.dataloader:

            images = images.to(
                self.device,
                non_blocking=True,
            )

            labels = labels.to(
                self.device,
                non_blocking=True,
            )

            # -------------------------
            # Forward
            # -------------------------

            outputs = self.model(images)

            # -------------------------
            # Loss
            # -------------------------

            loss = self.loss_fn(
                outputs,
                labels,
            )

            # -------------------------
            # Predictions
            # -------------------------

            predictions = outputs.argmax(
                dim=1
            )

            all_predictions.append(
                predictions.cpu()
            )

            all_targets.append(
                labels.cpu()
            )

            batch_size = images.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

        # -------------------------
        # Combine batches
        # -------------------------

        predictions = torch.cat(
            all_predictions
        )

        targets = torch.cat(
            all_targets
        )

        average_loss = (
            total_loss / total_samples
        )

        # -------------------------
        # Metrics
        # -------------------------

        acc = accuracy(
            predictions,
            targets,
        )

        prec = precision(
            predictions,
            targets,
            self.num_classes,
        )

        rec = recall(
            predictions,
            targets,
            self.num_classes,
        )

        f1 = f1_score(
            prec,
            rec,
        )

        matrix = confusion_matrix(
            predictions,
            targets,
            self.num_classes,
        )

        return {
            "loss": average_loss,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": matrix,
        }
