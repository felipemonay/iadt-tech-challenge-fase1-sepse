"""Inference helpers for the trained sepsis model."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .features import aggregate_patient, expected_feature_columns

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "model_xgb_sepsis.joblib"


@lru_cache(maxsize=1)
def load_model(path: str | Path = DEFAULT_MODEL_PATH):
    """Carrega o pipeline treinado (cacheado)."""
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_explainer():
    """Cria (e cacheia) um shap.TreeExplainer sobre o classificador final."""
    import shap  # import tardio: shap é pesado

    model = load_model()
    # pipeline: preprocessor + classifier
    classifier = model.named_steps.get("classifier") or model.steps[-1][1]
    return shap.TreeExplainer(classifier)


def _build_row(features: dict[str, Any]) -> pd.DataFrame:
    cols = expected_feature_columns()
    row = {c: features.get(c, np.nan) for c in cols}
    return pd.DataFrame([row], columns=cols)


def _transform(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Aplica o preprocessor do pipeline e devolve matriz + nomes pós-transform."""
    model = load_model()
    pre = model.named_steps.get("preprocessor") or model.steps[0][1]
    X = pre.transform(df)
    if hasattr(X, "toarray"):
        X = X.toarray()
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = [f"f{i}" for i in range(X.shape[1])]
    return np.asarray(X), names


def predict_from_aggregated(
    features: dict[str, Any],
    threshold: float = 0.5,
    explain: bool = False,
    top_k: int = 5,
) -> dict[str, Any]:
    """Prediz a partir de um dict de features já agregadas (1 paciente)."""
    model = load_model()
    df = _build_row(features)
    proba = float(model.predict_proba(df)[0, 1])
    out: dict[str, Any] = {
        "probability": proba,
        "prediction": int(proba >= threshold),
        "threshold": threshold,
    }
    if explain:
        out["top_features"] = _explain_row(df, top_k=top_k)
    return out


def predict_from_psv(
    psv_df: pd.DataFrame,
    threshold: float = 0.5,
    explain: bool = False,
    top_k: int = 5,
) -> dict[str, Any]:
    """Prediz diretamente a partir de um DataFrame `.psv` cru do PhysioNet."""
    agg = aggregate_patient(psv_df)
    agg.pop("sepse", None)
    return predict_from_aggregated(agg, threshold=threshold, explain=explain, top_k=top_k)


def _explain_row(df: pd.DataFrame, top_k: int = 5) -> list[dict[str, Any]]:
    """Calcula contribuições SHAP para uma única linha já no formato do pipeline."""
    explainer = _load_explainer()
    X, names = _transform(df)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):  # multiclasses (não é o nosso caso)
        shap_values = shap_values[1]
    sv = np.asarray(shap_values)[0]
    order = np.argsort(-np.abs(sv))[:top_k]
    return [
        {
            "feature": names[i],
            "shap_value": float(sv[i]),
            "feature_value": float(X[0, i]),
        }
        for i in order
    ]
