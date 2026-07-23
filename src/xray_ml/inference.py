from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from .data import CLASS_NAMES, build_transforms
from .gradcam import GradCAM, overlay_heatmap
from .models import create_model, last_conv_layer
from .quality import assess_image_quality


@dataclass
class Prediction:
    predicted_class: str
    predicted_index: int
    confidence: float
    uncertainty: float
    probabilities: dict[str, float]
    quality: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _torch_load(path: str | Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_trained_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = _torch_load(checkpoint_path, device)
    model = create_model(
        checkpoint.get("model_name", "simple_cnn"),
        num_classes=len(checkpoint.get("class_names", CLASS_NAMES)),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def image_from_bytes(content: bytes) -> Image.Image:
    image = Image.open(BytesIO(content))
    image.load()
    return image.convert("RGB")


def predict_image(
    image: Image.Image,
    model: nn.Module,
    checkpoint: dict[str, Any],
    device: torch.device,
    with_gradcam: bool = True,
) -> tuple[Prediction, Image.Image | None]:
    class_names = checkpoint.get("class_names", CLASS_NAMES)
    image_size = int(checkpoint.get("image_size", 128))
    tensor = build_transforms(image_size=image_size, training=False)(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities_tensor = torch.softmax(logits, dim=1)[0]

    predicted_index = int(probabilities_tensor.argmax().item())
    confidence = float(probabilities_tensor[predicted_index].item())
    values = probabilities_tensor.detach().cpu().numpy()
    entropy = float(-(values * np.log(values + 1e-12)).sum())
    normalized_uncertainty = entropy / math.log(len(values)) if len(values) > 1 else 0.0

    quality = assess_image_quality(image).to_dict()
    prediction = Prediction(
        predicted_class=class_names[predicted_index],
        predicted_index=predicted_index,
        confidence=round(confidence, 4),
        uncertainty=round(normalized_uncertainty, 4),
        probabilities={name: round(float(value), 4) for name, value in zip(class_names, values, strict=True)},
        quality=quality,
    )

    overlay = None
    if with_gradcam:
        with GradCAM(model, last_conv_layer(model)) as gradcam:
            heatmap = gradcam.generate(tensor, class_index=predicted_index)
        overlay = overlay_heatmap(image, heatmap)

    return prediction, overlay
