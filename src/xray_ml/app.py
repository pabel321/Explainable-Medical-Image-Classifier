from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from xray_ml.inference import load_trained_model, predict_image
from xray_ml.utils import resolve_device

st.set_page_config(page_title="Explainable X-ray Classifier", page_icon="🫁", layout="wide")

st.title("Explainable Chest X-ray Classification")
st.caption("Portfolio and educational prototype — not a medical device and not for clinical decisions.")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best_model.pt"))
DEVICE_NAME = os.getenv("DEVICE", "auto")


@st.cache_resource
def load_runtime(model_path: str, device_name: str):
    device = resolve_device(device_name)
    model, checkpoint = load_trained_model(model_path, device)
    return model, checkpoint, device


with st.sidebar:
    st.header("Project information")
    st.write("Dataset: PneumoniaMNIST")
    st.write("Classes: Normal / Pneumonia")
    st.write("Explanation: Grad-CAM")
    st.warning("A heatmap shows model attention, not a medically verified lesion location.")

if not MODEL_PATH.exists():
    st.error(f"No trained checkpoint found at `{MODEL_PATH}`.")
    st.code("python -m xray_ml.train --config config/default.yaml", language="bash")
    st.info("Train the model first, then reload this page.")
    st.stop()

try:
    model, checkpoint, device = load_runtime(str(MODEL_PATH), DEVICE_NAME)
except Exception as error:
    st.error(f"Could not load the checkpoint: {error}")
    st.stop()

uploaded = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.info("Upload an image to see prediction probabilities, quality checks, uncertainty, and Grad-CAM.")
    st.stop()

try:
    image = Image.open(uploaded).convert("RGB")
except Exception as error:
    st.error(f"The uploaded file could not be read: {error}")
    st.stop()

with st.spinner("Running the model..."):
    prediction, overlay = predict_image(image, model, checkpoint, device, with_gradcam=True)

left, middle, right = st.columns(3)
with left:
    st.subheader("Uploaded image")
    st.image(image, use_container_width=True)
with middle:
    st.subheader("Prediction")
    st.metric("Predicted class", prediction.predicted_class)
    st.metric("Confidence", f"{prediction.confidence:.1%}")
    st.metric("Uncertainty", f"{prediction.uncertainty:.1%}")
    st.write("Class probabilities")
    probability_frame = pd.DataFrame(
        {"Probability": prediction.probabilities.values()},
        index=prediction.probabilities.keys(),
    )
    st.bar_chart(probability_frame)
with right:
    st.subheader("Grad-CAM explanation")
    if overlay is not None:
        st.image(overlay, use_container_width=True)
    st.caption("Warmer regions contributed more strongly to this model output.")

st.subheader("Technical image-quality checks")
quality = prediction.quality
quality_columns = st.columns(3)
quality_columns[0].metric("Brightness", quality["brightness"])
quality_columns[1].metric("Contrast", quality["contrast"])
quality_columns[2].metric("Sharpness", quality["sharpness"])
if quality["warnings"]:
    for warning in quality["warnings"]:
        st.warning(warning)
else:
    st.success("No obvious technical quality warning was detected by the simple checks.")

st.error(
    "Do not use this result to diagnose, treat, or make a healthcare decision. "
    "The model is trained on a small benchmark dataset and requires external clinical validation."
)
