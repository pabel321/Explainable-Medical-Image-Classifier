# Model Card

## Model overview

This repository trains a binary image classifier for the labels **Normal** and **Pneumonia** using PneumoniaMNIST. The default architecture is a compact convolutional neural network. An optional ResNet18 transfer-learning configuration is also provided.

## Intended use

- Learning machine-learning project structure
- Demonstrating model training, evaluation, explainability, APIs, testing, and containerization
- Portfolio presentation and technical discussion

## Out-of-scope use

This model must not be used for:

- Medical diagnosis or treatment
- Clinical triage
- Patient-specific recommendations
- Replacing a radiologist or healthcare professional
- Real-world deployment without extensive external validation and governance

## Training data

The repository downloads PneumoniaMNIST through the MedMNIST package. PneumoniaMNIST is derived from pediatric chest X-ray images and supplies predefined training, validation, and test splits. The repository does not redistribute the dataset.

## Inputs and outputs

**Input:** A chest X-ray-like PNG or JPEG image, converted to RGB and resized to the checkpoint's configured image size.

**Outputs:**

- Predicted class
- Probability for each class
- Confidence of the selected class
- Normalized entropy as an uncertainty indicator
- Grad-CAM heatmap
- Simple technical brightness, contrast, and sharpness indicators

## Evaluation

Run:

```bash
python -m xray_ml.evaluate --checkpoint models/best_model.pt
```

The script writes accuracy, precision, recall, F1, AUROC, and confusion matrix values to `reports/test_metrics.json`.

Do not report metrics before actually running training and evaluation. Do not claim clinical performance from benchmark results.

## Important limitations

- The source population and image distribution may not match a target hospital or country.
- Low-resolution benchmark images simplify the original data.
- Dataset labels can contain uncertainty or bias.
- Grad-CAM does not validate lesion localization.
- Softmax confidence can be overconfident and is not automatically calibrated.
- The quality rules are non-clinical heuristics.
- Performance may change under scanner, demographic, acquisition, or preprocessing shifts.

## Risk-reduction ideas for future work

- External multi-site validation
- Calibration and decision-curve analysis
- Subgroup performance analysis
- Out-of-distribution detection
- Human-factors testing
- Privacy and security review
- Data/model monitoring
- Medical-device regulatory assessment
