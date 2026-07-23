# Explainable Medical Image Classifier

An end-to-end machine-learning portfolio project that classifies chest X-ray images as **Normal** or **Pneumonia**, estimates prediction uncertainty, performs simple technical image-quality checks, and produces a **Grad-CAM** explanation.

> **Safety notice:** This repository is an educational and portfolio prototype. It is not a medical device, has not been clinically validated, and must not be used for diagnosis, treatment, triage, or any healthcare decision.

## Why this project is strong for a GitHub portfolio

This is more than a notebook. It demonstrates:

- Reproducible data loading and preprocessing
- Class-imbalance handling
- CNN training and optional ResNet18 transfer learning
- Validation, early stopping, test metrics, ROC curve, and confusion matrix
- Explainable AI with a local Grad-CAM implementation
- Prediction uncertainty using normalized entropy
- Transparent image brightness, contrast, and sharpness checks
- Streamlit user interface
- FastAPI prediction service
- Docker and Docker Compose
- Unit tests and GitHub Actions CI

## Project structure

```text
explainable-medical-image-classifier/
├── .github/workflows/ci.yml
├── config/default.yaml
├── data/                         # downloaded automatically; ignored by Git
├── models/                       # trained checkpoints; ignored by Git
├── notebooks/
│   └── 01_project_walkthrough.ipynb
├── reports/figures/              # generated evaluation figures
├── scripts/
│   ├── download_data.py
│   ├── predict_image.py
│   └── run_eda.py
├── src/xray_ml/
│   ├── api.py
│   ├── app.py
│   ├── data.py
│   ├── engine.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── inference.py
│   ├── metrics.py
│   ├── models.py
│   ├── quality.py
│   ├── train.py
│   └── utils.py
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Dataset

The project uses **PneumoniaMNIST**, a binary chest X-ray subset of MedMNIST. The MedMNIST package can download it automatically when `download=True` is used.

The dataset itself is not included in this repository. This keeps the GitHub repository small and respects the dataset distribution process.

## 1. Installation

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
cd explainable-medical-image-classifier
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e . -r requirements.txt
```

### Linux or macOS

```bash
cd explainable-medical-image-classifier
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e . -r requirements.txt
```

For a CUDA installation, install the correct PyTorch build for your CUDA version first, then install the remaining requirements.

## 2. Download and explore the data

```bash
python scripts/download_data.py
python scripts/run_eda.py
```

Generated figures:

- `reports/figures/class_distribution.png`
- `reports/figures/sample_images.png`

## 3. Train the model

The default configuration trains the compact `simple_cnn`, which is the easiest option for a normal laptop:

```bash
python -m xray_ml.train --config config/default.yaml
```

A shorter test run:

```bash
python -m xray_ml.train --config config/default.yaml --epochs 2 --batch-size 32
```

ResNet18 transfer learning:

```bash
python -m xray_ml.train \
  --config config/default.yaml \
  --model resnet18 \
  --pretrained \
  --image-size 224
```

The best model is saved as:

```text
models/best_model.pt
```

The checkpoint stores the model weights together with model name, image size, class names, validation score, and random seed.

## 4. Evaluate on the test split

```bash
python -m xray_ml.evaluate --checkpoint models/best_model.pt
```

Outputs:

- `reports/test_metrics.json`
- `reports/figures/confusion_matrix.png`
- `reports/figures/roc_curve.png`
- `reports/figures/training_history.png`

Important metrics include accuracy, precision, recall, F1 score, and AUROC. In a medical-imaging discussion, do not present accuracy alone; discuss false negatives, recall, dataset limitations, and external validation.

## 5. Run the Streamlit application

```bash
streamlit run src/xray_ml/app.py
```

Open the local URL shown by Streamlit. Upload a PNG or JPEG image. The application displays:

- Predicted class
- Class probabilities
- Confidence
- Normalized uncertainty
- Grad-CAM visualization
- Brightness, contrast, and sharpness checks

The application intentionally refuses to make a prediction when `models/best_model.pt` is missing. It never substitutes random or fake results.

## 6. Run the FastAPI service

```bash
uvicorn xray_ml.api:app --host 0.0.0.0 --port 8000 --reload
```

Open the interactive API documentation at:

```text
http://localhost:8000/docs
```

Health check:

```bash
curl http://localhost:8000/health
```

Prediction example:

```bash
curl -X POST \
  "http://localhost:8000/predict?include_gradcam=false" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_xray.png"
```

Set `include_gradcam=true` to receive the explanation image as a Base64-encoded JPEG.

## 7. Predict one local image

```bash
python scripts/predict_image.py your_xray.png
```

The command prints the prediction and saves a Grad-CAM overlay to:

```text
reports/figures/gradcam_prediction.jpg
```

## 8. Run with Docker

Train a model locally first so that `models/best_model.pt` exists. Then run:

```bash
docker compose up --build
```

Services:

- FastAPI: `http://localhost:8000`
- Streamlit: `http://localhost:8501`

## 9. Run tests

```bash
pip install -e . -r requirements-dev.txt
pytest
ruff check .
```

GitHub Actions runs linting and tests on each push and pull request.

## Configuration

Edit `config/default.yaml`:

```yaml
seed: 42
data:
  root: data
  image_size: 128
  batch_size: 64
  num_workers: 0
model:
  name: simple_cnn
  pretrained: false
training:
  epochs: 12
  learning_rate: 0.001
  weight_decay: 0.0001
  patience: 4
  output_dir: models
```

## Method summary

1. Convert each image to RGB for compatibility with both the compact CNN and ImageNet-pretrained ResNet18.
2. Resize and normalize the image.
3. Apply mild training augmentation.
4. Calculate class weights from the training labels.
5. Optimize weighted cross-entropy using AdamW.
6. Select the best checkpoint using validation AUROC, with F1 as a fallback.
7. Evaluate the final checkpoint on the held-out test split.
8. Generate Grad-CAM from the model's final convolutional layer.
9. Calculate uncertainty from the entropy of predicted class probabilities.
10. Report simple, non-clinical technical quality indicators.

## Honest limitations

- PneumoniaMNIST images are very small benchmark images.
- Performance on this dataset does not prove performance in a hospital.
- The data may differ from adult, multi-hospital, or real deployment populations.
- Grad-CAM shows model sensitivity, not a verified disease location.
- Confidence is not automatically calibrated probability.
- Brightness, contrast, and sharpness rules are only technical heuristics.
- External validation, subgroup analysis, calibration, monitoring, privacy review, and regulatory assessment would be needed before real healthcare use.

## Recommended GitHub results to add after training

After you run the project, commit selected lightweight outputs:

- Test metrics JSON
- Training-history chart
- Confusion matrix
- ROC curve
- One or two anonymized/example Grad-CAM images that you are permitted to share

Do not commit the downloaded dataset or large model files directly. Use a GitHub Release, cloud artifact storage, or Git LFS for a checkpoint when needed.

## CV description

**Explainable Medical Image Classifier — Python, PyTorch, FastAPI, Streamlit, Docker**  
Built an end-to-end chest X-ray classification pipeline using PneumoniaMNIST, weighted loss, model evaluation, uncertainty estimation, Grad-CAM explanations, image-quality checks, REST API deployment, Docker, automated testing, and CI.

## Possible extensions

- Probability calibration with temperature scaling
- MLflow experiment tracking
- Data-drift monitoring
- ONNX export and inference benchmarking
- Comparison with DenseNet121
- Subgroup and robustness analysis using a suitable dataset
- Model card and data sheet

## Citation and attribution

When publishing results, cite MedMNIST and the original source dataset as requested by the MedMNIST project. Review the current dataset documentation and license before redistributing data or examples.

## License

Project code: MIT License. Dataset and third-party components retain their own licenses and terms.
