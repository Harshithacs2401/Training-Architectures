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
