"""
api.py — Transaction Labeling API | Lydia / Sumeria
----------------------------------------------------
FastAPI service exposing a single prediction endpoint.
Loads the serialized pipeline from model.joblib at startup.

Usage:
    uvicorn api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health   — liveness check
    POST /predict  — classify a single transaction
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn  # noqa: F401 — must load before lightgbm on Windows
import joblib
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

# ---------------------------------------------------------------------------
# Startup: load pipeline
# ---------------------------------------------------------------------------

MODEL_PATH = Path("model.joblib")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"{MODEL_PATH} not found. Run `python train.py` first."
    )

_pipeline = joblib.load(MODEL_PATH)

model     = _pipeline["model"]
tfidf     = _pipeline["tfidf"]
cat_enc   = _pipeline["cat_enc"]
le        = _pipeline["le"]
MAJOR_MAP = _pipeline["major_map"]
NUM_COLS  = _pipeline["num_cols"]
CAT_COLS  = _pipeline["cat_cols"]


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class TransactionRequest(BaseModel):
    merchant_name:             Optional[str]   = None
    title:                     Optional[str]   = None
    amount_value:              float
    created_at:                str             # ISO 8601
    merchant_pan_entry_method: Optional[str]   = None
    digitalization_type:       Optional[str]   = None

    @field_validator("amount_value")
    @classmethod
    def amount_must_be_finite(cls, v: float) -> float:
        if not np.isfinite(v):
            raise ValueError("amount_value must be a finite number")
        return v


class PredictionResponse(BaseModel):
    minor_category: str
    major_category: str
    confidence:     float


# ---------------------------------------------------------------------------
# Feature engineering (mirrors train.py exactly)
# ---------------------------------------------------------------------------

def _engineer_single(req: TransactionRequest) -> pd.DataFrame:
    """Build a one-row DataFrame with all required features."""
    try:
        dt = pd.to_datetime(req.created_at, utc=True)
    except Exception:
        raise HTTPException(
            status_code=422,
            detail=f"Cannot parse created_at: '{req.created_at}'. Use ISO 8601 format."
        )

    text = (
        (req.merchant_name or "") + " " + (req.title or "")
    ).upper().strip()

    amount_abs = abs(req.amount_value)

    row = {
        "text":           text,
        "log_abs_amount": float(np.log1p(amount_abs)),
        "is_positive":    int(req.amount_value > 0),
        "is_zero":        int(req.amount_value == 0),
        "is_round":       int(amount_abs % 10 == 0 and amount_abs >= 20),
        "hour":           int(dt.hour),
        "dow":            int(dt.dayofweek),
        "is_weekend":     int(dt.dayofweek in [5, 6]),
        "pan_method":     req.merchant_pan_entry_method or "unknown",
        "dig_type":       req.digitalization_type or "none",
    }
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Transaction Labeling API",
    description=(
        "Classifies a card transaction into a PFM category. "
        "Model: LightGBM + Char TF-IDF (Feature Set E). "
        f"Test Macro F1 = {_pipeline.get('test_macro_f1', 'N/A')}."
    ),
    version="1.0.0",
)


@app.get("/health")
def health():
    """Liveness check."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest):
    """
    Classify a single transaction.

    Returns minor_category, major_category, and the model's confidence
    (probability of the predicted class).
    """
    df = _engineer_single(transaction)

    # Build feature vector
    X_text = tfidf.transform(df["text"])
    X_num  = df[NUM_COLS].values
    X_cat  = cat_enc.transform(df[CAT_COLS])
    X      = sp.hstack([X_text, sp.csr_matrix(X_num), sp.csr_matrix(X_cat)])

    # Predict
    pred_enc = model.predict(X)[0]
    minor    = le.inverse_transform([pred_enc])[0]
    major    = MAJOR_MAP.get(minor, "unknown")

    # Confidence = probability of predicted class
    proba      = model.predict_proba(X)[0]
    confidence = float(round(proba[pred_enc], 4))

    return PredictionResponse(
        minor_category=minor,
        major_category=major,
        confidence=confidence,
    )
