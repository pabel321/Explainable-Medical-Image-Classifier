from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from torch import nn

from .data import get_data_bundle
from .engine import run_epoch
from .models import create_model
from .utils import load_yaml, resolve_device, save_json, seed_everything


def plot_history(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in history]
    figure = plt.figure(figsize=(9, 5))
    plt.plot(epochs, [row["train_loss"] for row in history], label="Train loss")
    plt.plot(epochs, [row["validation_loss"] for row in history], label="Validation loss")
    plt.plot(epochs, [row["validation_f1"] for row in history], label="Validation F1")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training history")
    plt.legend()
    plt.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def train(config: dict[str, Any], device_name: str | None = None) -> Path:
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(device_name)

    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]

    bundle = get_data_bundle(
        root=data_config.get("root", "data"),
        image_size=int(data_config.get("image_size", 128)),
        batch_size=int(data_config.get("batch_size", 64)),
        num_workers=int(data_config.get("num_workers", 0)),
        download=True,
    )
    model = create_model(
        model_config.get("name", "simple_cnn"),
        num_classes=len(bundle.class_names),
        pretrained=bool(model_config.get("pretrained", False)),
        freeze_backbone=bool(model_config.get("freeze_backbone", False)),
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=bundle.class_weights.to(device))
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(training_config.get("learning_rate", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    output_dir = Path(training_config.get("output_dir", "models"))
    report_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"

    best_score = -math.inf
    epochs_without_improvement = 0
    patience = int(training_config.get("patience", 4))
    history: list[dict[str, float]] = []

    for epoch in range(1, int(training_config.get("epochs", 12)) + 1):
        train_output = run_epoch(model, bundle.train, criterion, device, optimizer)
        validation_output = run_epoch(model, bundle.validation, criterion, device)
        score = float(validation_output.metrics["auroc"])
        if math.isnan(score):
            score = float(validation_output.metrics["f1"])
        scheduler.step(score)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_output.loss,
                "validation_loss": validation_output.loss,
                "validation_accuracy": float(validation_output.metrics["accuracy"]),
                "validation_f1": float(validation_output.metrics["f1"]),
                "validation_auroc": float(validation_output.metrics["auroc"]),
            }
        )
        print(
            f"Epoch {epoch:02d} | train loss={train_output.loss:.4f} | "
            f"val loss={validation_output.loss:.4f} | "
            f"val F1={float(validation_output.metrics['f1']):.4f} | "
            f"val AUROC={float(validation_output.metrics['auroc']):.4f}"
        )

        if score > best_score:
            best_score = score
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_config.get("name", "simple_cnn"),
                    "class_names": bundle.class_names,
                    "image_size": int(data_config.get("image_size", 128)),
                    "best_validation_score": best_score,
                    "seed": seed,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Early stopping triggered.")
                break

    save_json({"history": history, "best_validation_score": best_score}, output_dir / "history.json")
    plot_history(history, report_dir / "training_history.png")
    print(f"Best checkpoint saved to {checkpoint_path}")
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PneumoniaMNIST classifier.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--model", choices=["simple_cnn", "resnet18"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    if args.model:
        config["model"]["name"] = args.model
    if args.pretrained:
        config["model"]["pretrained"] = True
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.image_size:
        config["data"]["image_size"] = args.image_size
    train(config, args.device)


if __name__ == "__main__":
    main()
