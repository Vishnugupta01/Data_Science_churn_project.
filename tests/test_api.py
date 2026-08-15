from fastapi.testclient import TestClient

from api.main import app

HIGH_RISK = {
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 95.0,
    "customerID": "test-high-risk",
}

LOW_RISK = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 72,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 85.0,
    "TotalCharges": 6000.0,
    "customerID": "test-low-risk",
}


def test_health():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] in {"ok", "model_missing"}


def test_predict_high_risk_higher_than_low_risk():
    client = TestClient(app)
    if not client.get("/health").json().get("ready"):
        return
    high = client.post("/predict", json=HIGH_RISK)
    low = client.post("/predict", json=LOW_RISK)
    assert high.status_code == 200
    assert low.status_code == 200
    assert high.json()["churn_probability"] > low.json()["churn_probability"]
    assert "revenue_at_risk_12m" in high.json()
    assert high.json()["risk_band"] in {"low", "medium", "high"}
