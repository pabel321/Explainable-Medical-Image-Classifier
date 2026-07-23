# Quick Start on Windows

Use **PowerShell** inside the extracted project folder.

## 1. Create the virtual environment

```powershell
python -m venv .venv
```

## 2. Activate it

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the same window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 3. Install the project

```powershell
python -m pip install --upgrade pip
pip install -e . -r requirements.txt
```

## 4. Train a quick test model

```powershell
python -m xray_ml.train --config config/default.yaml --epochs 2 --batch-size 32
```

For your final GitHub results, train with the default number of epochs:

```powershell
python -m xray_ml.train --config config/default.yaml
```

## 5. Evaluate it

```powershell
python -m xray_ml.evaluate --checkpoint models/best_model.pt
```

## 6. Open the visual application

```powershell
streamlit run src/xray_ml/app.py
```

## 7. Start the API

Open a second PowerShell window, activate the same environment, and run:

```powershell
uvicorn xray_ml.api:app --reload
```

Then open `http://localhost:8000/docs` in your browser.
