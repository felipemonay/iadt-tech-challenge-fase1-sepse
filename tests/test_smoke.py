"""Smoke tests — garantem que o pipeline e a API carregam e respondem."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tc_sepse.features import (
    PHYSIO_COLS,
    aggregate_patient,
    expected_feature_columns,
)


MODEL_PATH = Path(__file__).resolve().parents[1] / "model_xgb_sepsis.joblib"


def _fake_psv(n_hours: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = PHYSIO_COLS + ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS", "SepsisLabel"]
    df = pd.DataFrame({c: rng.normal(size=n_hours) for c in cols})
    df["Age"] = 65
    df["Gender"] = 1
    df["Unit1"] = 1
    df["Unit2"] = 0
    df["HospAdmTime"] = -2.0
    df["ICULOS"] = np.arange(1, n_hours + 1)
    df["SepsisLabel"] = 0
    return df


def test_aggregate_returns_expected_columns():
    agg = aggregate_patient(_fake_psv())
    expected = set(expected_feature_columns()) | {"sepse"}
    assert expected.issubset(set(agg.keys()))


def test_expected_feature_columns_count():
    cols = expected_feature_columns()
    # 34 fisiológicas × 6 estatísticas + 6 demográficas
    assert len(cols) == 34 * 6 + 6


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modelo treinado ausente")
def test_inference_returns_probability():
    from tc_sepse.inference import predict_from_psv

    out = predict_from_psv(_fake_psv())
    assert 0.0 <= out["probability"] <= 1.0
    assert out["prediction"] in (0, 1)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modelo treinado ausente")
def test_api_health_and_predict():
    from fastapi.testclient import TestClient

    from tc_sepse.api import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

    rows = _fake_psv().to_dict(orient="records")
    r = client.post("/predict/psv", json={"rows": rows, "threshold": 0.5})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modelo treinado ausente")
def test_api_predict_with_explain():
    from fastapi.testclient import TestClient

    from tc_sepse.api import app

    client = TestClient(app)
    rows = _fake_psv().to_dict(orient="records")
    r = client.post(
        "/predict/psv",
        json={"rows": rows, "threshold": 0.5, "explain": True, "top_k": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["top_features"] is not None
    assert len(body["top_features"]) == 5
    for f in body["top_features"]:
        assert {"feature", "shap_value", "feature_value"} <= set(f.keys())
