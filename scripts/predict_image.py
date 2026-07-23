from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from xray_ml.inference import load_trained_model, predict_image
from xray_ml.utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one image and save its Grad-CAM overlay.")
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--output", default="reports/figures/gradcam_prediction.jpg")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, checkpoint = load_trained_model(args.checkpoint, device)
    image = Image.open(args.image).convert("RGB")
    prediction, overlay = predict_image(image, model, checkpoint, device, with_gradcam=True)
    print(prediction.to_dict())

    if overlay is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(output_path)
        print(f"Grad-CAM saved to {output_path}")


if __name__ == "__main__":
    main()
