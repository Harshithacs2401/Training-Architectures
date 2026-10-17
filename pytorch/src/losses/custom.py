import torch
import torch.nn as nn 


class FocalLoss(nn.Module):

    def __init__(
        self,
        gamma=2.0,
        alpha=None,
    ):
        super().__init__()

        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):

        ce_loss = nn.functional.cross_entropy(
            logits,
            targets,
            reduction="none",
        )

        probabilities = torch.exp(-ce_loss)

        focal_loss = (
            (1 - probabilities) ** self.gamma
            * ce_loss
        )

        if self.alpha is not None:
            focal_loss = self.alpha * focal_loss

        return focal_loss.mean()

def instance_segmentation_loss(outputs, targets):
    # outputs: [B, C, H, W]
    batch_size, _, height, width = outputs.shape

    target_maps = torch.zeros(
        (batch_size, height, width),
        dtype=torch.long,
        device=outputs.device
    )

    for i, target in enumerate(targets):
        masks = target["masks"].to(outputs.device)
        labels = target["labels"].to(outputs.device)

        for mask, label in zip(masks, labels):
            # target_maps[i][mask.bool()] = label.long()
            target_maps[i][mask.bool()] = 1

    return nn.functional.cross_entropy(outputs, target_maps)
