import numpy as np
from PIL import Image

from xray_ml.quality import assess_image_quality


def test_quality_detects_flat_dark_image() -> None:
    image = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
    report = assess_image_quality(image)
    assert report.brightness == 0.0
    assert len(report.warnings) >= 2
