from __future__ import annotations

import base64
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import UnidentifiedImageError

from .inference import image_from_bytes, load_trained_model, predict_image
from .utils import resolve_device

app = FastAPI(
    title="Explainable Chest X-ray Classifier API",
    version="1.0.0",
    description="Educational API prototype. It is not a medical device or diagnostic service.",
)


@lru_cache(maxsize=1)
def get_runtime() -> tuple[Any, dict[str, Any], Any]:
    model_path = Path(os.getenv("MODEL_PATH", "models/best_model.pt"))
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    device = resolve_device(os.getenv("DEVICE", "auto"))
    model, checkpoint = load_trained_model(model_path, device)
    return model, checkpoint, device


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Explainable chest X-ray classifier API",
        "docs": "/docs",
        "warning": "Educational use only; not for clinical decisions.",
    }


@app.get("/health")
def health() -> dict[str, str | bool]:
    model_path = Path(os.getenv("MODEL_PATH", "models/best_model.pt"))
    return {
        "status": "ok" if model_path.exists() else "model_missing",
        "model_ready": model_path.exists(),
        "model_path": str(model_path),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    include_gradcam: bool = Query(default=False),
) -> dict[str, Any]:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    try:
        model, checkpoint, device = get_runtime()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        image = image_from_bytes(content)
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The file is not a readable image.") from error

    prediction, overlay = predict_image(
        image=image,
        model=model,
        checkpoint=checkpoint,
        device=device,
        with_gradcam=include_gradcam,
    )
    response = prediction.to_dict()
    response["warning"] = "Educational prototype only; not for diagnosis or treatment."

    if overlay is not None:
        buffer = BytesIO()
        overlay.save(buffer, format="JPEG", quality=90)
        response["gradcam_jpeg_base64"] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return response
