import torch.nn as nn

from .classification import cross_entropy
from .classification import binary_cross_entropy
from .regression import mse
from .regression import mae
from .regression import huber
from .custom import FocalLoss,instance_segmentation_loss


def create_loss(loss_name):

    if loss_name == "cross_entropy":
        return cross_entropy()

    if loss_name == "binary_cross_entropy":
        return binary_cross_entropy()

    if loss_name == "mse":
        return mse()

    if loss_name == "mae":
        return mae()

    if loss_name == "huber":
        return huber()

    if loss_name == "focal":
        return FocalLoss()

    if loss_name == "instance_segmentation_loss":
            return instance_segmentation_loss

    raise ValueError(
        f"Unknown loss: {loss_name}"
    )


__all__ = [
    "create_loss",
    "FocalLoss",
]
