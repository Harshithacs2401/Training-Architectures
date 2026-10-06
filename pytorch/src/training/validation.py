import torch


@torch.no_grad()
def validate(
    model,
    dataloader,
    loss_fn,
    device,
):
    model.eval()

    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in dataloader:

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        # Forward pass only
        outputs = model(images)

        loss = loss_fn(
            outputs,
            labels,
        )

        # Predictions
        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        batch_size = images.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    average_loss = (
        total_loss / total_samples
    )

    accuracy = (
        correct / total_samples
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
    }
