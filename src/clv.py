"""Simple CLV helpers for ranking who is worth saving."""

from __future__ import annotations


CONTRACT_HORIZON_MONTHS = {
    "Month-to-month": 1,
    "One year": 12,
    "Two year": 24,
}


def estimate_clv(
    monthly_charges: float,
    tenure: int,
    total_charges: float,
    contract: str,
    churn_probability: float,
    horizon_months: int = 12,
) -> dict:
    """Return historical value and 12-month revenue at risk.

    Expected remaining value uses (1 - p_churn) * monthly * horizon.
    Revenue at risk uses p_churn * monthly * horizon — the amount a retention
    team can try to protect.
    """
    monthly = float(monthly_charges or 0.0)
    p = max(0.0, min(1.0, float(churn_probability)))
    historical = float(total_charges) if total_charges not in (None, "") else monthly * int(tenure or 0)
    contract_horizon = CONTRACT_HORIZON_MONTHS.get(str(contract), horizon_months)
    horizon = max(int(horizon_months), int(contract_horizon))

    expected_remaining = monthly * horizon * (1.0 - p)
    revenue_at_risk = monthly * horizon * p
    return {
        "historical_clv": round(historical, 2),
        "expected_12m_value": round(expected_remaining, 2),
        "revenue_at_risk_12m": round(revenue_at_risk, 2),
        "horizon_months": horizon,
    }


def risk_band(churn_probability: float) -> str:
    if churn_probability >= 0.65:
        return "high"
    if churn_probability >= 0.35:
        return "medium"
    return "low"
