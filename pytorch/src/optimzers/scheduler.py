import torch


def create_scheduler(
    scheduler_name,
    optimizer,
    epochs,
    min_lr=1e-5,
):

    if scheduler_name == "cosine":

        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=min_lr,
        )

    if scheduler_name == "step":

        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.1,
        )

    if scheduler_name == "none":

        return None

    raise ValueError(
        f"Unknown scheduler: {scheduler_name}"
    )
