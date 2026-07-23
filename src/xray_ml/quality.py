from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class QualityReport:
    brightness: float
    contrast: float
    sharpness: float
    warnings: list[str]

    def to_dict(self) -> dict[str, float | list[str]]:
        return asdict(self)


def assess_image_quality(image: Image.Image) -> QualityReport:
    """Apply simple, transparent technical checks; this is not clinical QA."""
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    warnings: list[str] = []
    if brightness < 15:
        warnings.append("Image appears extremely dark.")
    elif brightness > 240:
        warnings.append("Image appears extremely bright.")
    if contrast < 10:
        warnings.append("Image has very low contrast.")
    if sharpness < 8:
        warnings.append("Image may be blurry or very low resolution.")
    if min(gray.shape) < 28:
        warnings.append("Image resolution is unusually small.")

    return QualityReport(
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        sharpness=round(sharpness, 2),
        warnings=warnings,
    )
