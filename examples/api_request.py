from pathlib import Path

import requests

image_path = Path("your_xray.png")
with image_path.open("rb") as image_file:
    response = requests.post(
        "http://localhost:8000/predict?include_gradcam=false",
        files={"file": (image_path.name, image_file, "image/png")},
        timeout=60,
    )
response.raise_for_status()
print(response.json())
