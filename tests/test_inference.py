from pathlib import Path

import numpy as np
import torch
from PIL import Image

from xray_ml.inference import load_trained_model, predict_image
from xray_ml.models import create_model


def test_prediction_and_gradcam(tmp_path: Path) -> None:
    model = create_model("simple_cnn", num_classes=2)
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "simple_cnn",
            "class_names": ["Normal", "Pneumonia"],
            "image_size": 64,
        },
        checkpoint_path,
    )
    device = torch.device("cpu")
    loaded_model, checkpoint = load_trained_model(checkpoint_path, device)
    pixels = np.tile(np.arange(64, dtype=np.uint8), (64, 1)) * 4
    image = Image.fromarray(pixels).convert("RGB")
    prediction, overlay = predict_image(
        image, loaded_model, checkpoint, device, with_gradcam=True
    )
    assert prediction.predicted_class in {"Normal", "Pneumonia"}
    assert 0.0 <= prediction.confidence <= 1.0
    assert overlay is not None
    assert overlay.size == image.size
