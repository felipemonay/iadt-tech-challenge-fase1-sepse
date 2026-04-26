"""FastAPI service for sepsis prediction.

Exposes:
- GET  /health       — healthcheck
- POST /predict      — single-patient prediction from aggregated features
- POST /predict/psv  — single-patient prediction from raw PSV rows
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .inference import predict_from_aggregated, predict_from_psv

app = FastAPI(
    title="Sepsis Decision Support API",
    description=(
        "Protótipo educacional de suporte ao diagnóstico de sepse em UTI. "
        "NÃO usar para decisão clínica real sem validação prospectiva."
    ),
    version=__version__,
)


class AggregatedFeatures(BaseModel):
    """Dicionário de features já agregadas no nível paciente."""

    features: dict[str, float | int | None] = Field(
        ..., description="Mapa coluna→valor; missings podem ser omitidos ou null."
    )
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    explain: bool = Field(False, description="Se true, inclui top-K contribuições SHAP.")
    top_k: int = Field(5, ge=1, le=20)


class PSVRows(BaseModel):
    """Linhas horárias do paciente no formato do PhysioNet 2019."""

    rows: list[dict[str, float | int | None]] = Field(..., min_length=1)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    explain: bool = Field(False, description="Se true, inclui top-K contribuições SHAP.")
    top_k: int = Field(5, ge=1, le=20)


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float
    feature_value: float


class PredictionResponse(BaseModel):
    probability: float
    prediction: int
    threshold: float
    top_features: list[FeatureContribution] | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: AggregatedFeatures) -> dict[str, Any]:
    try:
        return predict_from_aggregated(
            payload.features,
            threshold=payload.threshold,
            explain=payload.explain,
            top_k=payload.top_k,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Inference error: {exc}") from exc


@app.post("/predict/psv", response_model=PredictionResponse)
def predict_psv(payload: PSVRows) -> dict[str, Any]:
    try:
        df = pd.DataFrame(payload.rows)
        return predict_from_psv(
            df,
            threshold=payload.threshold,
            explain=payload.explain,
            top_k=payload.top_k,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Inference error: {exc}") from exc
