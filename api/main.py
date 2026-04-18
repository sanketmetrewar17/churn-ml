"""
Churn prediction API.

Usage:
    uvicorn api.main:app --reload

Endpoints:
    GET  /health          — liveness + model info
    POST /predict         — single customer
    POST /predict/batch   — list of customers
"""
import logging
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR, DECISION_THRESHOLD, RAW_FEATURES

log = logging.getLogger(__name__)

MODEL_PATH = ARTIFACTS_DIR / 'churn_model.pkl'

# ---------------------------------------------------------------------------
# App state — pipeline loaded once at startup
# ---------------------------------------------------------------------------
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f'Model not found at {MODEL_PATH}. Run `python -m src.train` first.'
        )
    _state['pipeline'] = joblib.load(MODEL_PATH)
    log.info('Pipeline loaded from %s', MODEL_PATH)
    yield
    _state.clear()


app = FastAPI(
    title='Telco Churn Prediction API',
    version='1.0.0',
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class CustomerIn(BaseModel):
    SeniorCitizen:    int   = Field(..., ge=0, le=1, description='1 if senior citizen, else 0')
    gender:           str   = Field(..., description='"Male" or "Female"')
    Partner:          str   = Field(..., description='"Yes" or "No"')
    Dependents:       str   = Field(..., description='"Yes" or "No"')
    tenure:           int   = Field(..., ge=0, description='Months with the company')
    PhoneService:     str   = Field(..., description='"Yes" or "No"')
    MultipleLines:    str   = Field(..., description='"Yes", "No", or "No phone service"')
    InternetService:  str   = Field(..., description='"DSL", "Fiber optic", or "No"')
    OnlineSecurity:   str   = Field(..., description='"Yes", "No", or "No internet service"')
    OnlineBackup:     str   = Field(..., description='"Yes", "No", or "No internet service"')
    DeviceProtection: str   = Field(..., description='"Yes", "No", or "No internet service"')
    TechSupport:      str   = Field(..., description='"Yes", "No", or "No internet service"')
    StreamingTV:      str   = Field(..., description='"Yes", "No", or "No internet service"')
    StreamingMovies:  str   = Field(..., description='"Yes", "No", or "No internet service"')
    Contract:         str   = Field(..., description='"Month-to-month", "One year", or "Two year"')
    PaperlessBilling: str   = Field(..., description='"Yes" or "No"')
    PaymentMethod:    str   = Field(..., description='Payment method string')
    MonthlyCharges:   float = Field(..., ge=0)
    TotalCharges:     float = Field(..., ge=0)

    model_config = {'json_schema_extra': {'example': {
        'SeniorCitizen': 0, 'gender': 'Female', 'Partner': 'Yes',
        'Dependents': 'No', 'tenure': 12, 'PhoneService': 'Yes',
        'MultipleLines': 'No', 'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No', 'OnlineBackup': 'No',
        'DeviceProtection': 'No', 'TechSupport': 'No',
        'StreamingTV': 'Yes', 'StreamingMovies': 'Yes',
        'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 79.85, 'TotalCharges': 958.2,
    }}}


class PredictionOut(BaseModel):
    churn_probability: float
    churn_prediction:  bool
    risk_tier:         Literal['Low', 'Medium', 'High']


class BatchIn(BaseModel):
    customers: list[CustomerIn] = Field(..., min_length=1, max_length=10_000)


class BatchPredictionOut(BaseModel):
    predictions: list[PredictionOut]
    count:       int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_dataframe(customers: list[CustomerIn]) -> pd.DataFrame:
    return pd.DataFrame([c.model_dump() for c in customers])[RAW_FEATURES]


def _make_prediction(prob: float, threshold: float = DECISION_THRESHOLD) -> PredictionOut:
    if prob >= 0.7:
        tier = 'High'
    elif prob >= 0.4:
        tier = 'Medium'
    else:
        tier = 'Low'
    return PredictionOut(
        churn_probability=round(prob, 4),
        churn_prediction=prob >= threshold,
        risk_tier=tier,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get('/health', tags=['ops'])
def health():
    """Liveness check — confirms the model is loaded and ready."""
    pipeline = _state.get('pipeline')
    if pipeline is None:
        raise HTTPException(status_code=503, detail='Model not loaded')
    return {
        'status': 'ok',
        'model_path': str(MODEL_PATH),
        'decision_threshold': DECISION_THRESHOLD,
    }


@app.post('/predict', response_model=PredictionOut, tags=['inference'])
def predict(customer: CustomerIn):
    """Predict churn probability for a single customer."""
    pipeline = _state['pipeline']
    row = _to_dataframe([customer])
    try:
        prob = float(pipeline.predict_proba(row)[:, 1][0])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _make_prediction(prob)


@app.post('/predict/batch', response_model=BatchPredictionOut, tags=['inference'])
def predict_batch(body: BatchIn):
    """Predict churn probability for a batch of customers (up to 10,000)."""
    pipeline = _state['pipeline']
    df = _to_dataframe(body.customers)
    try:
        probs = pipeline.predict_proba(df)[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    predictions = [_make_prediction(float(p)) for p in probs]
    return BatchPredictionOut(predictions=predictions, count=len(predictions))
