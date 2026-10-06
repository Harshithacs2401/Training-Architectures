import torch.nn as nn


def mse():
    return nn.MSELoss()


def mae():
    return nn.L1Loss()


def huber():
    return nn.HuberLoss()
