from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    fbeta_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    ID_COL,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SIZE,
)
from src.features import engineer_features


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    featured = engineer_features(df)
    y = (featured[TARGET_COL].astype(str).str.strip() == "Yes").astype(int)
    X = featured[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def metrics_dict(y_true, y_proba, threshold: float = 0.5) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float((y_pred == y_true).mean()), 4),
        "threshold": threshold,
    }


def best_f2_threshold(y_true, y_proba) -> float:
    thresholds = np.linspace(0.15, 0.85, 29)
    scores = [fbeta_score(y_true, y_proba >= t, beta=2, zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def train() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    X, y = prepare_xy(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)
    feature_names = np.array(preprocessor.get_feature_names_out())

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_enc, y_train)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    models = {
        "logreg":         LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    comparison = {}
    fitted = {}
    test_probas = {}
    for name, model in models.items():
        if name == "logreg":
            model.fit(X_train_smote, y_train_smote)
        else:
            model.fit(X_train_enc, y_train)
        fitted[name] = model
        proba = model.predict_proba(X_test_enc)[:, 1]
        test_probas[name] = proba
        comparison[name] = metrics_dict(y_test, proba, threshold=0.5)

    best_name = max(
        comparison,
        key=lambda k: (comparison[k]["pr_auc"], comparison[k]["roc_auc"]),
    )
    best_model = fitted[best_name]
    best_proba = test_probas[best_name]
    threshold = best_f2_threshold(y_test.to_numpy(), best_proba)
    comparison[best_name]["operating_threshold_metrics"] = metrics_dict(
        y_test, best_proba, threshold=threshold
    )

    explainer = shap.TreeExplainer(best_model) if best_name != "logreg" else shap.LinearExplainer(
        best_model, X_train_enc
    )
    shap_values = explainer.shap_values(X_test_enc)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.array(shap_values)
    if shap_values.ndim == 3:
        if shap_values.shape[-1] <= 2:
            shap_values = shap_values[..., -1]
        elif shap_values.shape[0] <= 2:
            shap_values = shap_values[-1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_abs = np.asarray(mean_abs).reshape(-1)

    top_n = 15
    order = np.argsort(mean_abs)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(top_n), mean_abs[order][::-1], color="#2563eb")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([str(feature_names[i]) for i in order[::-1]], fontsize=8)
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title("Top SHAP drivers of churn")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "shap_summary.png", dpi=140)
    plt.close(fig)

    order = np.argsort(mean_abs)[::-1]
    shap_summary = {
        "feature_names": feature_names.tolist(),
        "mean_abs_shap": [float(x) for x in mean_abs],
        "top_features": [
            {
                "feature": str(feature_names[i]),
                "mean_abs_shap": round(float(mean_abs[i]), 6),
            }
            for i in order[:15]
        ],
    }

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    (MODELS_DIR / "shap_summary.json").write_text(json.dumps(shap_summary, indent=2))

    report_lines = []
    for name, proba in test_probas.items():
        report_lines.append(f"=== {name} @0.5 ===")
        report_lines.append(
            classification_report(
                y_test, (proba >= 0.5).astype(int), digits=4, zero_division=0
            )
        )

    metadata = {
        "best_model": best_name,
        "best_model_selection": "pr_auc then roc_auc (imbalanced positive class)",
        "operating_threshold": round(threshold, 4),
        "test_metrics": comparison,
        "class_balance": {
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "scale_pos_weight": round(float(scale_pos_weight), 4),
            "smote_used_for": "logreg",
            "class_weights_used_for": ["random_forest", "xgboost"],
        },
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features_encoded": len(feature_names),
        "classification_reports": "\n".join(report_lines),
        "resume_bullet": (
            f"Built a telco churn/CLV model ({best_name}, test AUC "
            f"{comparison[best_name]['roc_auc']}) with SHAP drivers and a live FastAPI "
            "/predict endpoint that flags high-risk customers and 12-month revenue at risk."
        ),
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    pd.DataFrame(comparison).T.to_csv(REPORTS_DIR / "model_comparison.csv")
    return metadata


if __name__ == "__main__":
    result = train()
    print(json.dumps({k: result[k] for k in ("best_model", "operating_threshold", "test_metrics", "resume_bullet")}, indent=2))
