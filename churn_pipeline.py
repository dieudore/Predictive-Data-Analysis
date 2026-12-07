import os
import mysql.connector
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    RocCurveDisplay,
    ConfusionMatrixDisplay,
)


# 1. EXTRACT DATA FROM MYSQL (with synthetic fallback for standalone testing)
def load_data(sql_path: str = "extract_churn_features.sql") -> pd.DataFrame:
    try:
        conn = mysql.connector.connect(
            host=os.getenv("DB_HOST", "localhost"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "telecom_crm"),
        )
        with open(sql_path, "r", encoding="utf-8") as f:
            query = f.read()
        df = pd.read_sql(query, conn)
        conn.close()
        return df
    except Exception as exc:
        print(f"[Info] MySQL unavailable ({exc}). Generating synthetic demo data...")
        rng = np.random.default_rng(42)
        n = 1500
        tenure = rng.integers(30, 1200, size=n)
        sessions = rng.poisson(18, size=n)
        days_inactive = rng.integers(0, 90, size=n)
        late_pay = rng.poisson(0.6, size=n)
        avg_bill = rng.normal(65, 20, size=n).clip(15, 200)
        contract = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], p=[0.55, 0.25, 0.20], size=n)
        region = rng.choice(["Centre", "Littoral", "West", "North"], size=n)

        logit = (
            -1.4
            + 0.03 * days_inactive
            + 0.45 * late_pay
            - 0.04 * sessions
            - 0.001 * tenure
            + np.where(contract == "Month-to-Month", 0.9, -0.5)
        )
        prob = 1 / (1 + np.exp(-logit))
        churn = rng.binomial(1, prob)

        df = pd.DataFrame({
            "customer_id": np.arange(1, n + 1),
            "contract_type": contract,
            "region": region,
            "tenure_days": tenure,
            "total_invoices": np.maximum(1, tenure // 30),
            "total_spend": avg_bill * np.maximum(1, tenure // 30),
            "avg_monthly_bill": np.where(rng.random(n) < 0.05, np.nan, avg_bill),
            "late_payments": late_pay,
            "bill_delta": rng.normal(2, 10, size=n),
            "active_sessions_90d": sessions,
            "avg_session_minutes": np.where(rng.random(n) < 0.05, np.nan, rng.normal(24, 8, size=n).clip(2, 90)),
            "days_since_last_login": days_inactive,
            "target_churn": churn,
        })
        return df


# 2. FEATURE ENGINEERING
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["late_payment_rate"] = data["late_payments"] / np.maximum(data["total_invoices"], 1)
    data["spend_per_day"] = data["total_spend"] / np.maximum(data["tenure_days"], 1)
    data["engagement_ratio"] = data["active_sessions_90d"] / (data["days_since_last_login"] + 1)
    return data


def evaluate_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "F1": round(f1_score(y_test, preds, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
    }


def main():
    df = engineer_features(load_data())

    X = df.drop(columns=["customer_id", "target_churn"])
    y = df["target_churn"]

    # Stratified split BEFORE any imputation or scaling to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    categorical_cols = ["contract_type", "region"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 3. BASELINE: LOGISTIC REGRESSION
    lr_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr_pipeline.fit(X_train, y_train)

    # 4. CANDIDATE: TUNED RANDOM FOREST
    rf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(class_weight="balanced", random_state=42)),
    ])

    param_grid = {
        "classifier__n_estimators": [150, 300],
        "classifier__max_depth": [6, 10, None],
        "classifier__min_samples_split": [2, 10],
    }

    rf_search = GridSearchCV(
        rf_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_

    # 5. COMPARE METRICS
    results = pd.DataFrame([
        evaluate_model("Logistic Regression (Baseline)", lr_pipeline, X_test, y_test),
        evaluate_model("Random Forest (Tuned)", best_rf, X_test, y_test),
    ])
    print("\n=== Test Set Performance Comparison ===")
    print(results.to_string(index=False))
    print("\nBest RF Params:", rf_search.best_params_)
    print("\n=== Classification Report (Tuned Random Forest) ===")
    print(classification_report(y_test, best_rf.predict(X_test)))

    # 6. VISUALIZATIONS (ROC Curve + Confusion Matrix + Feature Importances)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    RocCurveDisplay.from_estimator(lr_pipeline, X_test, y_test, ax=axes[0], name="Logistic Regression")
    RocCurveDisplay.from_estimator(best_rf, X_test, y_test, ax=axes[0], name="Tuned Random Forest")
    axes[0].set_title("ROC Curve Comparison")

    ConfusionMatrixDisplay.from_estimator(best_rf, X_test, y_test, ax=axes[1], cmap="Blues")
    axes[1].set_title("Tuned RF Confusion Matrix")

    feature_names = best_rf.named_steps["preprocessor"].get_feature_names_out()
    importances = best_rf.named_steps["classifier"].feature_importances_
    top_idx = np.argsort(importances)[-10:]

    axes[2].barh(feature_names[top_idx], importances[top_idx], color="#2b6cb0")
    axes[2].set_title("Top 10 Churn Drivers (RF)")
    axes[2].set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig("churn_model_diagnostics.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()