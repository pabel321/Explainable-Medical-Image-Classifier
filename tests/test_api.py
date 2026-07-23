from pathlib import Path

from fastapi.testclient import TestClient

from xray_ml.api import app, get_runtime


def test_health_reports_missing_model(monkeypatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing.pt"
    monkeypatch.setenv("MODEL_PATH", str(missing))
    get_runtime.cache_clear()
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "model_missing"
