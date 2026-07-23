from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from torch import nn

from .data import get_data_bundle
from .engine import run_epoch
from .inference import load_trained_model
from .utils import resolve_device, save_json


def evaluate(checkpoint_path: str, data_root: str, batch_size: int, device_name: str) -> dict:
    device = resolve_device(device_name)
    model, checkpoint = load_trained_model(checkpoint_path, device)
    bundle = get_data_bundle(
        root=data_root,
        image_size=int(checkpoint.get("image_size", 128)),
        batch_size=batch_size,
        download=True,
    )
    output = run_epoch(model, bundle.test, nn.CrossEntropyLoss(), device)

    report_dir = Path("reports")
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"test_loss": output.loss, **output.metrics}
    save_json(metrics, report_dir / "test_metrics.json")

    matrix = np.asarray(output.metrics["confusion_matrix"])
    figure = plt.figure(figsize=(5, 5))
    ConfusionMatrixDisplay(matrix, display_labels=bundle.class_names).plot(ax=plt.gca(), cmap="Blues")
    plt.title("Test confusion matrix")
    plt.tight_layout()
    figure.savefig(figure_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    if len(set(output.targets)) > 1:
        figure = plt.figure(figsize=(6, 5))
        RocCurveDisplay.from_predictions(output.targets, output.positive_probabilities, ax=plt.gca())
        plt.title("Test ROC curve")
        plt.tight_layout()
        figure.savefig(figure_dir / "roc_curve.png", dpi=160)
        plt.close(figure)

    print(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data_root, args.batch_size, args.device)


if __name__ == "__main__":
    main()
