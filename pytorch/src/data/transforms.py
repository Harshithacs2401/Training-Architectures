from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF


class TransformDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

        self.normalize = transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        image = TF.resize(
            sample["image"], (32, 32),
            interpolation=InterpolationMode.BILINEAR
        )

        target = sample["target"].copy()
        masks = target["masks"]

        masks = F.interpolate(
            masks.unsqueeze(1).float(),
            size=(32, 32),
            mode="nearest"
        ).squeeze(1).to(torch.uint8)

        if torch.rand(()) < 0.5:
            image = TF.hflip(image)
            masks = TF.hflip(masks)

        image = self.normalize(image)
        target["masks"] = masks

        return {"image": image, "target": target}

    

class TransformDataset_2(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

        # self.transform = transforms.Compose([
        #     transforms.Grayscale(num_output_channels=3),
        #     transforms.Resize((432, 432)),
        #     transforms.ToTensor(),
        # ])
        self.transform = get_train_transforms()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        # Assumes each sample is a dictionary
        # containing an image under the "image" key
        sample["image"] = self.transform(sample["image"])

        return sample


def get_train_transforms():

    return transforms.Compose([
        transforms.Resize((32, 32),interpolation=InterpolationMode.BILINEAR),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),

        # transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ])


def get_eval_transforms():

    return transforms.Compose([
        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ])
