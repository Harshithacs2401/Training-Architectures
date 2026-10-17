from torch.utils.data import DataLoader
from .transforms import TransformDataset
import torch

def create_dataloaders_all_in_one(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size=64,
    num_workers=4,
):

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader,val_loader, test_loader


def collate_fn(batch):
    images = torch.stack([item["image"] for item in batch])
    targets = [item["target"] for item in batch]
    return images, targets


def create_dataloaders(
    dataset,
    batch_size=64,
    num_workers=4,
):
    dataset = TransformDataset(dataset)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn = collate_fn
    )

    return loader