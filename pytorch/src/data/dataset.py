from torch.utils.data import random_split
from torchvision import datasets
import torch

from .transforms import (
    get_train_transforms,
    get_eval_transforms,
)


def create_datasets(
    data_dir="./data",
    val_ratio=0.1,
    seed=42,
):

    full_train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=get_train_transforms(),
    )

    val_dataset_full = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=get_eval_transforms(),
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=get_eval_transforms(),
    )

    total_size = len(full_train_dataset)

    val_size = int(total_size * val_ratio)

    train_size = total_size - val_size

    generator = torch.Generator().manual_seed(seed)

    train_indices, val_indices = random_split(
        range(total_size),
        [train_size, val_size],
        generator=generator,
    )

    train_dataset = torch.utils.data.Subset(
        full_train_dataset,
        train_indices.indices,
    )

    val_dataset = torch.utils.data.Subset(
        val_dataset_full,
        val_indices.indices,
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
    )
