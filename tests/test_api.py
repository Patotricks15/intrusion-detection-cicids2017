import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ids_cicids.api import create_app
from ids_cicids.train import fit_bundle

FEATURES = ["Flow Duration", "Flow Bytes/s", "Total Fwd Packets"]
CLASSES = {"Benign", "DDoS", "PortScan"}


@pytest.fixture
def model_path(tmp_path):
    rng = np.random.default_rng(0)
    n_rows = 300
    labels = rng.choice(sorted(CLASSES), size=n_rows)
    values = rng.normal(size=(n_rows, len(FEATURES))) + (labels != "Benign")[:, None] * 3
    df = pd.DataFrame(values, columns=FEATURES)
    df["Label"] = labels
    path = tmp_path / "model.joblib"
    joblib.dump(fit_bundle(df, FEATURES, params={"n_estimators": 20, "n_jobs": 1}), path)
    return path


def test_health_returns_ok(model_path):
    client = TestClient(create_app(model_path))

    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_expected_shape(model_path):
    client = TestClient(create_app(model_path))

    response = client.post(
        "/predict", json={"Flow Duration": 1.0, "Flow Bytes/s": 2.0, "Total Fwd Packets": 3.0}
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"attack", "attack_type", "probability_attack"}
    assert isinstance(body["attack"], bool)
    assert body["attack_type"] in CLASSES
    assert 0.0 <= body["probability_attack"] <= 1.0


def test_predict_rejects_malformed_input(model_path):
    client = TestClient(create_app(model_path))

    response = client.post("/predict", json={"Flow Duration": "not-a-number", "Flow Bytes/s": 2.0})

    assert response.status_code == 422


def test_missing_model_fails_with_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train it first"):
        create_app(tmp_path / "missing.joblib")
