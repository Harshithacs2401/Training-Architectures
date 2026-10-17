import torch
from .loader_process import data_loader_process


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

    for batch in dataloader:

        images,labels = data_loader_process(batch,device)

        # print("Images:", images.shape)
        # print("Target example:", labels[0])

        for key, value in labels[0].items():
            if isinstance(value, torch.Tensor):
                # print(key, value.shape, value.dtype)
                continue

        # Clear previous gradients
        optimizer.zero_grad(
            set_to_none=True
        )

        # -------------------------
        # Forward Pass
        # -------------------------

        outputs = model(images)

        # print("Images shape:", images.shape)
        # print("Outputs shape:", outputs.shape)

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


