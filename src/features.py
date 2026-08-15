from __future__ import annotations

import pandas as pd

from src.config import ADDON_SERVICES


def _yes_flag(series: pd.Series) -> pd.Series:
    return (series.astype(str).str.strip() == "Yes").astype(int)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature engineering used at train time and in the API.

    New features (interview talking points):
    - tenure_bucket: early-tenure customers churn far more than long-tenure ones
    - num_addon_services: customers with more stickier add-ons churn less
    - contract-type interactions: fiber + month-to-month is a classic high-risk combo
    """
    out = df.copy()

    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out["TotalCharges"] = out["TotalCharges"].fillna(0.0)
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0)
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0).astype(int)
    out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    out["tenure_bucket"] = pd.cut(
        out["tenure"],
        bins=[-0.1, 12, 24, 48, 60, 1000],
        labels=["0-12", "12-24", "24-48", "48-60", "60+"],
    ).astype(str)

    out["num_addon_services"] = sum(_yes_flag(out[col]) for col in ADDON_SERVICES)
    out["has_internet"] = (out["InternetService"].astype(str) != "No").astype(int)
    out["has_phone_and_internet"] = (
        _yes_flag(out["PhoneService"]) * out["has_internet"]
    ).astype(int)
    out["is_fiber"] = (out["InternetService"].astype(str) == "Fiber optic").astype(int)
    out["is_month_to_month"] = (out["Contract"].astype(str) == "Month-to-month").astype(int)
    out["is_two_year_contract"] = (out["Contract"].astype(str) == "Two year").astype(int)

    out["fiber_x_month_to_month"] = out["is_fiber"] * out["is_month_to_month"]
    out["senior_x_month_to_month"] = out["SeniorCitizen"] * out["is_month_to_month"]
    out["electronic_check_x_month_to_month"] = (
        (out["PaymentMethod"].astype(str) == "Electronic check") * out["is_month_to_month"]
    ).astype(int)

    contract_ordinal = out["Contract"].map(
        {"Month-to-month": 1, "One year": 12, "Two year": 24}
    ).fillna(1)
    out["contract_x_monthly"] = contract_ordinal * out["MonthlyCharges"]
    out["tenure_x_monthly"] = out["tenure"] * out["MonthlyCharges"]

    tenure_safe = out["tenure"].clip(lower=0)
    out["avg_charge_per_month"] = out["TotalCharges"] / tenure_safe.replace(0, 1)

    out["is_automatic_payment"] = (
        out["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False)
    ).astype(int)

    return out
