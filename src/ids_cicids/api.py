import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, create_model

from ids_cicids.features import api_field_name
from ids_cicids.train import ATTACK_THRESHOLD, DEFAULT_MODEL_PATH, predict_attack

MODEL_PATH_ENV = "IDS_MODEL_PATH"


class PredictionResponse(BaseModel):
    attack: bool
    attack_type: str
    probability_attack: float


def load_bundle(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at {path}. Train it first with `python -m ids_cicids.train`.")
    return joblib.load(path)


def build_flow_model(features: list[str]) -> type[BaseModel]:
    fields = {api_field_name(feature): (float, Field(alias=feature)) for feature in features}
    if len(fields) != len(features):
        raise ValueError("Feature names collide after sanitising to Python identifiers.")
    return create_model("FlowFeatures", __config__=ConfigDict(extra="forbid"), **fields)


def create_app(model_path: Path | None = None) -> FastAPI:
    path = model_path or Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))
    bundle = load_bundle(path)
    FlowFeatures = build_flow_model(bundle["features"])

    app = FastAPI(title="CIC-IDS2017 intrusion detection", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(flow: FlowFeatures) -> PredictionResponse:
        row = pd.DataFrame([flow.model_dump(by_alias=True)])
        p_attack, attack_type = predict_attack(bundle, row)
        probability = float(p_attack[0])
        return PredictionResponse(
            attack=probability >= ATTACK_THRESHOLD,
            attack_type=str(attack_type[0]),
            probability_attack=probability,
        )

    return app
