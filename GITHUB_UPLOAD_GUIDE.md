# Upload This Project to GitHub

## Create the repository

Use these values on GitHub:

- **Repository name:** `explainable-medical-image-classifier`
- **Description:** `End-to-end explainable chest X-ray classification with PyTorch, Grad-CAM, FastAPI, Streamlit, Docker, tests, and CI.`
- **Visibility:** Public
- Do not add another README, `.gitignore`, or license because they are already included.

## Upload with Git commands

Open PowerShell in the project folder:

```powershell
git init
git add .
git commit -m "Add explainable medical image classifier project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/explainable-medical-image-classifier.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

## Before pushing trained results

The dataset and model files are ignored automatically. Commit only small result files that improve the portfolio, such as:

```powershell
git add reports/test_metrics.json reports/figures/*.png
git commit -m "Add model evaluation results"
git push
```

Do not upload private patient images. Only share images you have permission to redistribute.
