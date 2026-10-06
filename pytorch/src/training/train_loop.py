import torch


def train_one_epoch(
    model,
    dataloader,
    loss_fn,
    optimizer,
    device,
    grad_clip=None,
):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for images, labels in dataloader:

        # Move batch to device
        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        # Clear previous gradients
        optimizer.zero_grad(
            set_to_none=True
        )

        # -------------------------
        # Forward Pass
        # -------------------------

        outputs = model(images)

        # -------------------------
        # Loss
        # -------------------------

        loss = loss_fn(
            outputs,
            labels,
        )

        # -------------------------
        # Backward Pass
        # -------------------------

        loss.backward()

        # -------------------------
        # Gradient Clipping
        # -------------------------

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip,
            )

        # -------------------------
        # Weight Update
        # -------------------------

        optimizer.step()

        # -------------------------
        # Statistics
        # -------------------------

        batch_size = images.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    average_loss = (
        total_loss / total_samples
    )

    return average_loss
