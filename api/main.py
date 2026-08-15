from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from api.schemas import CustomerFeatures, PredictResponse
from src.clv import estimate_clv, risk_band
from src.config import CATEGORICAL_FEATURES, MODELS_DIR, NUMERIC_FEATURES
from src.features import engineer_features

APP_DIR = Path(__file__).resolve().parent


def _artifact_paths() -> dict[str, Path]:
    return {
        "model": MODELS_DIR / "best_model.joblib",
        "preprocessor": MODELS_DIR / "preprocessor.joblib",
        "metadata": MODELS_DIR / "metadata.json",
        "shap": MODELS_DIR / "shap_summary.json",
    }


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    paths = _artifact_paths()
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise RuntimeError(
            f"Missing model artifacts {missing}. Run `python -m src.train` first."
        )
    return {
        "model": joblib.load(paths["model"]),
        "preprocessor": joblib.load(paths["preprocessor"]),
        "metadata": json.loads(paths["metadata"].read_text()),
        "shap": json.loads(paths["shap"].read_text()),
    }


app = FastAPI(
    title="Telco Churn & CLV API",
    description="Predict churn probability and 12-month revenue at risk for IBM Telco customers.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    paths = _artifact_paths()
    ready = all(p.exists() for p in paths.values())
    return {"status": "ok" if ready else "model_missing", "ready": ready}


@app.get("/metrics")
def metrics() -> dict:
    try:
        artifacts = load_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return artifacts["metadata"]


@app.get("/feature-importance")
def feature_importance() -> dict:
    try:
        artifacts = load_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return artifacts["shap"]


def _row_from_payload(payload: CustomerFeatures) -> pd.DataFrame:
    data = payload.model_dump()
    return pd.DataFrame([data])


def _top_shap_for_row(x_row: np.ndarray, artifacts: dict, k: int = 5) -> list[dict]:
    shap_info = artifacts["shap"]
    mean_abs = np.array(shap_info["mean_abs_shap"])
    names = shap_info["feature_names"]
    order = np.argsort(mean_abs)[::-1][:k]
    return [
        {"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in order
    ]


@app.post("/predict", response_model=PredictResponse)
def predict(payload: CustomerFeatures) -> PredictResponse:
    try:
        artifacts = load_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw = _row_from_payload(payload)
    featured = engineer_features(raw)
    X = artifacts["preprocessor"].transform(featured[CATEGORICAL_FEATURES + NUMERIC_FEATURES])
    model = artifacts["model"]
    proba = float(model.predict_proba(X)[0, 1])
    threshold = float(artifacts["metadata"]["operating_threshold"])
    clv = estimate_clv(
        monthly_charges=float(featured["MonthlyCharges"].iloc[0]),
        tenure=int(featured["tenure"].iloc[0]),
        total_charges=float(featured["TotalCharges"].iloc[0]),
        contract=str(raw["Contract"].iloc[0]),
        churn_probability=proba,
    )
    return PredictResponse(
        customerID=payload.customerID,
        churn_probability=round(proba, 4),
        churn_prediction=int(proba >= threshold),
        risk_band=risk_band(proba),
        threshold=threshold,
        historical_clv=clv["historical_clv"],
        expected_12m_value=clv["expected_12m_value"],
        revenue_at_risk_12m=clv["revenue_at_risk_12m"],
        top_shap_drivers=_top_shap_for_row(X, artifacts),
        model_name=artifacts["metadata"]["best_model"],
        model_auc=artifacts["metadata"]["test_metrics"][artifacts["metadata"]["best_model"]]["roc_auc"],
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Telco Churn API</title>
<style>
body { font-family: ui-sans-serif, system-ui; max-width: 720px; margin: 40px auto; color: #111; }
code { background: #f3f4f6; padding: 2px 6px; border-radius: 4px; }
pre { background: #0b1020; color: #e5e7eb; padding: 16px; border-radius: 8px; overflow: auto; }
</style></head>
<body>
<h1>Telco Churn &amp; CLV API</h1>
<p>Live FastAPI wrapper around an XGBoost churn model trained on the IBM Telco dataset.</p>
<ul>
<li><a href="/docs">OpenAPI docs</a></li>
<li><a href="/health">/health</a></li>
<li><a href="/metrics">/metrics</a></li>
<li><a href="/feature-importance">/feature-importance</a> (SHAP)</li>
</ul>
<p>POST <code>/predict</code> with a customer JSON body. Example:</p>
<pre>curl -X POST /predict -H 'Content-Type: application/json' -d '{
  "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No",
  "tenure":1,"PhoneService":"No","MultipleLines":"No phone service",
  "InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes",
  "DeviceProtection":"No","TechSupport":"No","StreamingTV":"No",
  "StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes",
  "PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85
}'</pre>
</body></html>"""
