"""
src/dataset.py
Flowers102 dataset loading, augmentation strategies, and few-shot sampling.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, datasets
from torchvision.datasets import Flowers102
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image


# ── ImageNet normalisation stats ─────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def get_transforms(strategy: str, image_size: int = 224):
    """
    Returns (train_transform, val_transform) for the given augmentation strategy.
    AugMix uses albumentations; all others use torchvision transforms.
    """
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    if strategy in ("baseline", "mixup", "cutmix"):
        # MixUp and CutMix are applied in the training loop, not here
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                   saturation=0.4, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    elif strategy == "augmix":
        # AugMix via albumentations
        alb_train = A.Compose([
            A.RandomResizedCrop(height=image_size, width=image_size),
            A.HorizontalFlip(p=0.5),
            A.augmentations.transforms.Downscale(p=0.1),
            A.ColorJitter(brightness=0.4, contrast=0.4,
                          saturation=0.4, hue=0.1, p=0.8),
            A.ToGray(p=0.1),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ])
        train_transform = AlbumentationsWrapper(alb_train)

    else:
        raise ValueError(f"Unknown augmentation strategy: {strategy}")

    return train_transform, val_transform


class AlbumentationsWrapper:
    """Wraps an albumentations pipeline to accept PIL images."""
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        img = np.array(img)
        return self.transform(image=img)["image"]


class Flowers102Dataset(Dataset):
    """
    Thin wrapper around torchvision Flowers102 that exposes targets for
    few-shot sampling and works with custom transforms.
    """
    def __init__(self, root: str, split: str, transform=None, download: bool = True):
        self.dataset = Flowers102(root=root, split=split,
                                  transform=transform, download=download)
        # torchvision Flowers102 stores labels as _labels (list of ints, 0-indexed)
        self.targets = list(self.dataset._labels)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def get_fewshot_subset(dataset: Flowers102Dataset, shots: int, seed: int = 42):
    """
    Returns a Subset of `dataset` containing exactly `shots` images per class.
    Used for E8 few-shot analysis.
    """
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    num_classes = 102
    selected_indices = []

    for cls in range(num_classes):
        cls_indices = np.where(targets == cls)[0]
        n = min(shots, len(cls_indices))
        chosen = rng.choice(cls_indices, size=n, replace=False)
        selected_indices.extend(chosen.tolist())

    return Subset(dataset, selected_indices)


def build_dataloaders(cfg: dict, strategy: str, shots: int = None):
    """
    Builds train, val, and test DataLoaders from config.

    Args:
        cfg:      Full config dict
        strategy: Augmentation strategy string
        shots:    If not None, subsample training set to `shots` per class (E8)
    """
    image_size   = cfg["data"]["image_size"]
    root         = cfg["data"]["root"]
    batch_size   = cfg["training"]["batch_size"]
    num_workers  = cfg["data"]["num_workers"]

    train_tf, val_tf = get_transforms(strategy, image_size)

    train_ds = Flowers102Dataset(root, split="train", transform=train_tf)
    val_ds   = Flowers102Dataset(root, split="val",   transform=val_tf)
    test_ds  = Flowers102Dataset(root, split="test",  transform=val_tf)

    if shots is not None:
        train_ds = get_fewshot_subset(train_ds, shots=shots, seed=cfg["training"]["seed"])

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader
