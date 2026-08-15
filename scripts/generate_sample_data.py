"""Generate synthetic customer churn dataset if it does not already exist."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_PATH = DATA_DIR / "customer_churn.csv"


def main() -> None:
    if OUTPUT_PATH.exists():
        print(f"Sample data already exists at {OUTPUT_PATH}")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = 2000

    tenure = rng.integers(1, 72, size=n)
    monthly_charges = rng.uniform(20, 120, size=n)
    total_charges = tenure * monthly_charges + rng.normal(0, 50, size=n)
    contract_type = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.5, 0.3, 0.2])
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.4, 0.4, 0.2])

    churn_prob = np.clip(
        0.15
        + (contract_type == "Month-to-month") * 0.25
        + (internet_service == "Fiber optic") * 0.1
        - tenure / 200
        + (monthly_charges > 80) * 0.1,
        0.05,
        0.95,
    )
    churn = rng.random(n) < churn_prob

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "tenure_months": tenure,
            "monthly_charges": np.round(monthly_charges, 2),
            "total_charges": np.round(total_charges, 2),
            "contract_type": contract_type,
            "internet_service": internet_service,
            "churn": churn.astype(int),
        }
    )
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} rows at {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
