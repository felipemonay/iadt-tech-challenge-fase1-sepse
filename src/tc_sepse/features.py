"""Feature engineering shared between training notebook and inference API.

Mantém a lista canônica das features esperadas pelo modelo serializado
(`model_xgb_sepsis.joblib`) e a função de agregação paciente-nível.
"""
from __future__ import annotations

from typing import Any, Dict, Literal

import numpy as np
import pandas as pd

PHYSIO_COLS: list[str] = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb",
    "PTT", "WBC", "Fibrinogen", "Platelets",
]

DEMO_COLS: list[str] = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
CATEGORICAL_FEATURES: list[str] = ["Gender", "Unit1", "Unit2"]
TARGET: str = "sepse"

WindowMode = Literal["all", "first6h", "pre_onset_6h"]


def _truncate_window(
    df: pd.DataFrame,
    window: WindowMode,
    lead_hours: int = 6,
) -> pd.DataFrame:
    """Trunca a janela horária do paciente conforme a estratégia escolhida.

    - "all": sem truncagem (comportamento histórico, sujeito a leakage temporal).
    - "first6h": mantém apenas as 6 primeiras horas de UTI.
    - "pre_onset_6h": para positivos, mantém somente horas anteriores a
      `t_sepsis - lead_hours`. Para negativos, mantém tudo.
      Modela a tarefa de "prever sepse com `lead_hours`h de antecedência"
      (setting do PhysioNet/CinC Challenge 2019).
    """
    if window == "all":
        return df
    if window == "first6h":
        return df.head(6)
    if window == "pre_onset_6h":
        if "SepsisLabel" not in df.columns:
            return df
        positives = df["SepsisLabel"].to_numpy() > 0
        if not positives.any():
            return df
        t_sepsis_idx = int(np.argmax(positives))  # primeira hora positiva
        cutoff = t_sepsis_idx - lead_hours
        if cutoff <= 0:
            # paciente cuja sepse ocorre cedo demais para janela útil: descartar
            return df.iloc[0:0]
        return df.iloc[:cutoff]
    raise ValueError(f"window inválido: {window!r}")


def aggregate_patient(
    df: pd.DataFrame,
    window: WindowMode = "all",
    lead_hours: int = 6,
) -> Dict[str, Any]:
    """Agrega séries temporais horárias em uma única linha (1 paciente).

    Recebe um DataFrame `.psv` cru do PhysioNet 2019 e retorna dict de features.
    O parâmetro `window` controla a mitigação de leakage temporal — ver
    `_truncate_window`. Para o modelo serializado atual, `window="all"` é o
    default e mantém compatibilidade.
    """
    df = _truncate_window(df, window=window, lead_hours=lead_hours)
    row: Dict[str, Any] = {}
    if len(df) == 0:
        # paciente descartado pela janela; retorna dict marcador
        for col in PHYSIO_COLS:
            for stat in ("mean", "min", "max", "std", "last", "pct_missing"):
                row[f"{col}_{stat}"] = np.nan
        for col in ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]:
            row[col] = np.nan
        row["ICULOS_max"] = np.nan
        row[TARGET] = np.nan  # sinaliza descarte
        return row

    for col in PHYSIO_COLS:
        s = df[col]
        row[f"{col}_mean"] = s.mean()
        row[f"{col}_min"] = s.min()
        row[f"{col}_max"] = s.max()
        row[f"{col}_std"] = s.std()
        last_valid = s.dropna()
        row[f"{col}_last"] = last_valid.iloc[-1] if len(last_valid) > 0 else np.nan
        row[f"{col}_pct_missing"] = s.isna().mean()
    for col in ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]:
        valid = df[col].dropna()
        row[col] = valid.iloc[0] if len(valid) > 0 else np.nan
    row["ICULOS_max"] = df["ICULOS"].max()
    if "SepsisLabel" in df.columns:
        # Em pre_onset_6h o label efetivo é "vai virar séptico"; para isso,
        # se truncamos antes do onset, o paciente continua sendo um caso positivo.
        # O caller (loader do dataset) é quem sabe a verdade: aqui retornamos o
        # max remanescente, mas o loader deve atribuir o label original.
        row[TARGET] = int(df["SepsisLabel"].max() > 0)
    return row


def expected_feature_columns() -> list[str]:
    """Retorna a lista ordenada de colunas esperadas pelo pipeline treinado."""
    cols: list[str] = []
    for c in PHYSIO_COLS:
        cols.extend([f"{c}_mean", f"{c}_min", f"{c}_max", f"{c}_std", f"{c}_last", f"{c}_pct_missing"])
    cols.extend(["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS_max"])
    return cols


def expected_feature_columns() -> list[str]:
    """Retorna a lista ordenada de colunas esperadas pelo pipeline treinado."""
    cols: list[str] = []
    for c in PHYSIO_COLS:
        cols.extend([f"{c}_mean", f"{c}_min", f"{c}_max", f"{c}_std", f"{c}_last", f"{c}_pct_missing"])
    cols.extend(["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS_max"])
    return cols
