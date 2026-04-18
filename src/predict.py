"""
Inference helper. Usable from any serving layer (FastAPI, Lambda, CLI).
"""
import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR, DECISION_THRESHOLD, RAW_FEATURES

_DEFAULT_MODEL_PATH = ARTIFACTS_DIR / 'churn_model.pkl'


def predict_churn(
    customer: dict,
    model_path=_DEFAULT_MODEL_PATH,
    threshold: float = DECISION_THRESHOLD,
) -> dict:
    """
    Predict churn probability for a single customer.

    Parameters
    ----------
    customer : dict
        Raw customer record with RAW_FEATURES columns.
        Feature engineering is handled internally by the pipeline.
    model_path : Path or str
        Path to a joblib-serialised sklearn Pipeline.
    threshold : float
        Decision threshold for the positive class.

    Returns
    -------
    dict
        churn_probability : float
        churn_prediction  : bool
        risk_tier         : str  ('Low' | 'Medium' | 'High')
    """
    pipeline = joblib.load(model_path)
    row = pd.DataFrame([customer])[RAW_FEATURES]
    prob = float(pipeline.predict_proba(row)[:, 1][0])
    return {
        'churn_probability': round(prob, 4),
        'churn_prediction':  prob >= threshold,
        'risk_tier':         'High' if prob >= 0.7 else ('Medium' if prob >= 0.4 else 'Low'),
    }


def predict_batch(
    customers: pd.DataFrame,
    model_path=_DEFAULT_MODEL_PATH,
    threshold: float = DECISION_THRESHOLD,
) -> pd.DataFrame:
    """
    Predict churn for a DataFrame of raw customer records.

    Returns the input DataFrame with three appended columns:
    churn_probability, prediction, risk_tier.
    """
    pipeline = joblib.load(model_path)
    probs = pipeline.predict_proba(customers[RAW_FEATURES])[:, 1]
    result = customers.copy()
    result['churn_probability'] = probs.round(4)
    result['prediction'] = (probs >= threshold).astype(int)
    result['risk_tier'] = pd.cut(
        probs,
        bins=[-0.001, 0.4, 0.7, 1.001],
        labels=['Low', 'Medium', 'High'],
    )
    return result
