import torch.nn as nn


def cross_entropy():
    return nn.CrossEntropyLoss()


def dice():
    raise NotImplementedError(
        "Dice loss will be implemented later."
    )
