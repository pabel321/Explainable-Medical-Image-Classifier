from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["Normal", "Pneumonia"]


@dataclass
class DataBundle:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    class_weights: torch.Tensor
    class_names: list[str]


def build_transforms(image_size: int = 128, training: bool = False) -> transforms.Compose:
    operations: list[object] = [transforms.Resize((image_size, image_size))]
    if training:
        operations.extend(
            [
                transforms.RandomRotation(degrees=7),
                transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
            ]
        )
    operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(operations)


def _class_weights(labels: np.ndarray, num_classes: int = 2) -> torch.Tensor:
    flat = labels.reshape(-1).astype(int)
    counts = np.bincount(flat, minlength=num_classes)
    weights = len(flat) / (num_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def get_data_bundle(
    root: str | Path = "data",
    image_size: int = 128,
    batch_size: int = 64,
    num_workers: int = 0,
    download: bool = True,
) -> DataBundle:
    """Download PneumoniaMNIST and create train/validation/test loaders."""
    from medmnist import PneumoniaMNIST

    root = str(Path(root))
    train_set = PneumoniaMNIST(
        split="train",
        root=root,
        transform=build_transforms(image_size, training=True),
        download=download,
        as_rgb=True,
        size=28,
    )
    validation_set = PneumoniaMNIST(
        split="val",
        root=root,
        transform=build_transforms(image_size, training=False),
        download=download,
        as_rgb=True,
        size=28,
    )
    test_set = PneumoniaMNIST(
        split="test",
        root=root,
        transform=build_transforms(image_size, training=False),
        download=download,
        as_rgb=True,
        size=28,
    )

    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    return DataBundle(
        train=DataLoader(train_set, shuffle=True, **common),
        validation=DataLoader(validation_set, shuffle=False, **common),
        test=DataLoader(test_set, shuffle=False, **common),
        class_weights=_class_weights(train_set.labels),
        class_names=CLASS_NAMES,
    )
