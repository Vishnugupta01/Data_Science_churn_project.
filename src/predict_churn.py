"""Score sample customers with the trained churn model."""

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

SAMPLE_CUSTOMERS = pd.DataFrame(
    [
        {
            "customer_id": "DEMO001",
            "tenure_months": 3,
            "monthly_charges": 95.0,
            "total_charges": 285.0,
            "contract_type": "Month-to-month",
            "internet_service": "Fiber optic",
        },
        {
            "customer_id": "DEMO002",
            "tenure_months": 48,
            "monthly_charges": 45.0,
            "total_charges": 2160.0,
            "contract_type": "Two year",
            "internet_service": "DSL",
        },
    ]
)


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model not found at {MODEL_PATH}. Run train_churn_model.py first.")

    pipeline = joblib.load(MODEL_PATH)
    feature_cols = ["tenure_months", "monthly_charges", "total_charges", "contract_type", "internet_service"]
    probabilities = pipeline.predict_proba(SAMPLE_CUSTOMERS[feature_cols])[:, 1]
    predictions = pipeline.predict(SAMPLE_CUSTOMERS[feature_cols])

    results = SAMPLE_CUSTOMERS[["customer_id"]].copy()
    results["churn_prediction"] = predictions
    results["churn_probability"] = probabilities.round(3)

    print("Churn predictions for sample customers:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
