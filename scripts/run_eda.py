from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from medmnist import PneumoniaMNIST


def main() -> None:
    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = PneumoniaMNIST(split="train", root="data", download=True, size=28)
    labels = dataset.labels.reshape(-1)
    counts = np.bincount(labels, minlength=2)

    figure = plt.figure(figsize=(6, 4))
    plt.bar(["Normal", "Pneumonia"], counts)
    plt.ylabel("Number of training images")
    plt.title("PneumoniaMNIST class distribution")
    plt.tight_layout()
    figure.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close(figure)

    selected: list[tuple[object, int]] = []
    for class_id in (0, 1):
        indices = np.where(labels == class_id)[0][:5]
        selected.extend((dataset[int(index)][0], class_id) for index in indices)

    figure, axes = plt.subplots(2, 5, figsize=(10, 4))
    for axis, (image, class_id) in zip(axes.flat, selected, strict=True):
        axis.imshow(image, cmap="gray")
        axis.set_title("Normal" if class_id == 0 else "Pneumonia")
        axis.axis("off")
    plt.tight_layout()
    figure.savefig(output_dir / "sample_images.png", dpi=160)
    plt.close(figure)
    print(f"Class counts: Normal={counts[0]}, Pneumonia={counts[1]}")
    print(f"Figures saved in {output_dir}")


if __name__ == "__main__":
    main()
