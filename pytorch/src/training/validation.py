import torch
# from pytorch.src.training.loader_process import data_loader_process
from .loader_process import data_loader_process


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
    total_pixels = 0  # ADD THIS LINE

    for batch in dataloader:

        # images = images.to(
        #     device,
        #     non_blocking=True,
        # )

        # labels = labels.to(
        #     device,
        #     non_blocking=True,
        # )

        images,labels = data_loader_process(batch,device)


        # Forward pass only
        outputs = model(images)

        batch_size, _, height, width = outputs.shape

        target_maps = torch.zeros(
            (batch_size, height, width),
            dtype=torch.long,
            device=device,
        )

        for i, target in enumerate(labels):
            masks = target["masks"].to(device)
            label = target["labels"].to(device)

            for mask, lab in zip(masks, label):
                target_maps[i][mask.bool()] = lab.long()


        loss = loss_fn(
            outputs,
            labels,
        )

        # Predictions
        # predictions = outputs.argmax(
        #     dim=1
        # )

        # correct += (
        #     predictions == labels
        # ).sum().item()


        predictions = outputs.argmax(dim=1)

        correct += (predictions == target_maps).sum().item()
        total_pixels += target_maps.numel()

        batch_size = images.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError(
            "Validation loader produced zero samples. "
            "Check validation_loader and its dataset."
        )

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
