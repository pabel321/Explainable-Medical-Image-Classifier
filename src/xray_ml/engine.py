from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import classification_metrics


@dataclass
class EpochOutput:
    loss: float
    metrics: dict[str, object]
    targets: list[int]
    predictions: list[int]
    positive_probabilities: list[float]


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochOutput:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    targets: list[int] = []
    predictions: list[int] = []
    positive_probabilities: list[float] = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.view(-1).long().to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            probabilities = torch.softmax(logits, dim=1)
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            targets.extend(labels.cpu().tolist())
            predictions.extend(probabilities.argmax(dim=1).cpu().tolist())
            positive_probabilities.extend(probabilities[:, 1].cpu().tolist())

    return EpochOutput(
        loss=total_loss / max(total_samples, 1),
        metrics=classification_metrics(targets, predictions, positive_probabilities),
        targets=targets,
        predictions=predictions,
        positive_probabilities=positive_probabilities,
    )
