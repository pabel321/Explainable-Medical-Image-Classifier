.PHONY: install download train evaluate app api test lint docker

install:
	python -m pip install --upgrade pip
	python -m pip install -e . -r requirements.txt

download:
	python scripts/download_data.py

train:
	python -m xray_ml.train --config config/default.yaml

evaluate:
	python -m xray_ml.evaluate --checkpoint models/best_model.pt

app:
	streamlit run src/xray_ml/app.py

api:
	uvicorn xray_ml.api:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest

lint:
	ruff check .

docker:
	docker compose up --build
