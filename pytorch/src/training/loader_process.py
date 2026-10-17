import torch
def data_loader_process(batch, device):
    images, targets = batch

    # Handle images
    if isinstance(images, (list, tuple)):
        images = torch.stack(images, dim=0)

    images = images.to(device, non_blocking=True)

    # Handle instance-segmentation targets
    targets = [
        {
            key: value.to(device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in target.items()
        }
        for target in targets
    ]

    return images, targets