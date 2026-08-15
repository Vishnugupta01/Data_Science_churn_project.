# Telco Churn & CLV API

Production-style churn model on the IBM Telco Customer Churn dataset: feature engineering, imbalanced classification, SHAP explanations, FastAPI `/predict`, Docker, and free-tier deploy.

## Resume bullet

> Built a telco churn/CLV model (XGBoost, test ROC-AUC **0.841**, PR-AUC **0.656**) and deployed it as a live FastAPI `/predict` API that flags high-risk customers (F2 threshold recall **0.93**) and estimates 12-month revenue at risk — typically month-to-month fiber users in the first year, before long-tenure loyalty shows up.

## What the model does (business)

A telecom company loses money when a customer leaves. Accuracy is a bad score here because ~73% of customers stay. The useful output is:

- **Churn probability** — chance this customer leaves
- **Risk band** — low / medium / high for a retention queue
- **Revenue at risk (12m)** — `MonthlyCharges × 12 × P(churn)` so the team calls high-value, high-risk people first

Typical high-risk pattern in this data: **month-to-month + fiber + electronic check + short tenure + few add-on services**.

## Dataset

IBM Telco Customer Churn (`data/Telco-Customer-Churn.csv`, 7,043 customers).

- Target: `Churn` (Yes ≈ 26.5%)
- Leakage: `customerID` dropped; `Churn` never used as a feature
- Split: 80/20 **stratified** on churn so the test set keeps the same imbalance

## Feature engineering (not just clean data)

| Feature | Why |
| --- | --- |
| `tenure_bucket` | Churn is front-loaded in months 0–12 |
| `num_addon_services` | More add-ons → higher switching cost |
| `fiber_x_month_to_month` | Fiber customers on monthly contracts churn heavily |
| `senior_x_month_to_month` | Senior + flexible contract interaction |
| `electronic_check_x_month_to_month` | Payment friction + easy cancel |
| `contract_x_monthly` / `tenure_x_monthly` | Value locked into the contract |
| `avg_charge_per_month` | TotalCharges / tenure (blank TotalCharges → 0 for tenure 0) |

## Models and imbalance

| Model | Imbalance handling | Role |
| --- | --- | --- |
| Logistic Regression | SMOTE on **train only** + `class_weight=balanced` | Interpretable baseline |
| Random Forest | `class_weight=balanced` | Non-linear baseline |
| XGBoost | `scale_pos_weight = n_neg/n_pos` | Primary model |

Never SMOTE the test set. Compare **ROC-AUC, PR-AUC, precision, recall, F1** — not accuracy.

Operating threshold is chosen to maximize **F2** (recall-weighted) because missing a churner costs more than an extra retention call.

## SHAP

Tree SHAP on the winning model. Global ranking is served at `GET /feature-importance`. Each `/predict` response includes the top global drivers so you can explain the model in an interview without shipping a huge explainer pickle.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/metrics` | Saved test metrics |
| GET | `/feature-importance` | SHAP ranking |
| POST | `/predict` | Churn probability + CLV |

Example:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d @data/sample_payload.json
```

## Local run

```bash
python3 -m pip install -r requirements.txt
python3 -m src.train
python3 -m pytest -q
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker build -t telco-churn-api .
docker run -p 8000:8000 telco-churn-api
```

## Deploy (Render free tier)

`render.yaml` defines a Docker web service. Connect this GitHub repo in [Render](https://render.com) (Blueprint), or:

1. New Web Service → Docker
2. Root directory: repo root
3. Health check path: `/health`
4. Instance: Free

Railway: use the `Dockerfile` / `Procfile`. The platform injects `PORT`.

## Project layout

```
api/main.py          FastAPI app
src/features.py      Feature engineering
src/train.py         Split, SMOTE/weights, 3 models, SHAP
src/clv.py           Revenue-at-risk helpers
models/              Trained artifacts (committed so the API boots without retraining)
data/                IBM CSV + sample payload
tests/               Feature + API tests
Dockerfile           Production image
```

## Interview notes

See [INTERVIEW.md](INTERVIEW.md) for a full walkthrough and likely cross-questions.
