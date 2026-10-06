import torch.nn as nn


def cross_entropy():
    return nn.CrossEntropyLoss()


def binary_cross_entropy():
    return nn.BCEWithLogitsLoss()
