from src.clv import estimate_clv, risk_band
from src.features import engineer_features
import pandas as pd


def _row(**overrides):
    base = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": "70",
        "Churn": "Yes",
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_total_charges_blank_becomes_zero():
    df = engineer_features(_row(TotalCharges=" ", tenure=0))
    assert df["TotalCharges"].iloc[0] == 0.0


def test_tenure_bucket_and_service_count():
    df = engineer_features(_row(tenure=3, OnlineSecurity="Yes", TechSupport="Yes", StreamingTV="Yes"))
    assert df["tenure_bucket"].iloc[0] == "0-12"
    assert int(df["num_addon_services"].iloc[0]) == 4  # backup yes + 3 yes above


def test_fiber_month_to_month_interaction():
    df = engineer_features(_row())
    assert int(df["fiber_x_month_to_month"].iloc[0]) == 1
    assert int(df["is_month_to_month"].iloc[0]) == 1
    assert int(df["electronic_check_x_month_to_month"].iloc[0]) == 1


def test_two_year_contract_not_month_to_month():
    df = engineer_features(_row(Contract="Two year", InternetService="DSL"))
    assert int(df["is_month_to_month"].iloc[0]) == 0
    assert int(df["fiber_x_month_to_month"].iloc[0]) == 0
    assert int(df["is_two_year_contract"].iloc[0]) == 1


def test_clv_and_risk_band():
    clv = estimate_clv(100, 10, 1000, "Month-to-month", 0.8, horizon_months=12)
    assert clv["revenue_at_risk_12m"] == 960.0
    assert clv["expected_12m_value"] == 240.0
    assert risk_band(0.8) == "high"
    assert risk_band(0.2) == "low"
