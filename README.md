# Predictive Data Analysis & Customer Churn Classification Model

An end-to-end supervised machine learning pipeline designed to extract, clean, and analyze telecom customer data from a MySQL database (`telecom_crm`) to predict customer churn.

---

## Project Overview

This project implements a leakage-free machine learning workflow—from SQL-based feature extraction and behavioral feature engineering to model benchmarking and hyperparameter optimization—to identify at-risk telecom subscribers and surface key churn drivers.

If a live MySQL instance is unavailable, the pipeline automatically falls back to a built-in synthetic telecom dataset generator (`1,500` records) so the full training and evaluation workflow can be tested standalone.

---

## Key Features

- **SQL Feature Extraction (`extract_churn_features.sql`):** Uses Common Table Expressions (CTEs), `LEFT JOIN`s, conditional aggregations, and `FIRST_VALUE()` window functions across `customers`, `billing`, and `usage_logs` tables to compute tenure, billing deltas, late payment counts, and 90-day login/session activity.
- **Standalone Synthetic Fallback:** Automatically generates realistic synthetic telecom data (`Centre`, `Littoral`, `West`, `North` regions; `Month-to-Month`, `One-Year`, `Two-Year` contracts) if MySQL connection credentials are not configured.
- **Domain Feature Engineering:** Computes behavioral ratios including `late_payment_rate`, `spend_per_day`, and `engagement_ratio`.
- **Leakage-Free Preprocessing:** Performs a stratified 80/20 train-test split prior to applying a Scikit-learn `ColumnTransformer` (median imputation + `StandardScaler` for numerical features; most-frequent imputation + `OneHotEncoder` for categorical features).
- **Model Benchmarking & Tuning:** Compares a class-balanced **Logistic Regression** baseline against a **Random Forest** classifier tuned via 5-fold `StratifiedKFold` `GridSearchCV` optimizing for `ROC-AUC`.
- **Automated Diagnostic Visuals:** Generates and saves a 3-panel diagnostic figure (`churn_model_diagnostics.png`) comparing ROC curves, the tuned Random Forest confusion matrix, and the top 10 churn drivers.

---

## Repository Structure

```text
predictive-churn-classification/
├── extract_churn_features.sql      # MySQL CTE & window-function query for dataset extraction
├── churn_pipeline.py               # End-to-end extraction, preprocessing, tuning, and plotting script
├── churn_model_diagnostics.png     # Generated evaluation chart (ROC curve, confusion matrix, feature importances)
└── README.md                       # Project documentation

# Predictive Data Analysis & Customer Churn Classification Model

An end-to-end supervised machine learning pipeline designed to extract, clean, and analyze telecom customer data from a MySQL database (`telecom_crm`) to predict customer churn.

---

## Project Overview

This project implements a leakage-free machine learning workflow—from SQL-based feature extraction and behavioral feature engineering to model benchmarking and hyperparameter optimization—to identify at-risk telecom subscribers and surface key churn drivers.

If a live MySQL instance is unavailable, the pipeline automatically falls back to a built-in synthetic telecom dataset generator (`1,500` records) so the full training and evaluation workflow can be tested standalone.

---

## Key Features

- **SQL Feature Extraction (`extract_churn_features.sql`):** Uses Common Table Expressions (CTEs), `LEFT JOIN`s, conditional aggregations, and `FIRST_VALUE()` window functions across `customers`, `billing`, and `usage_logs` tables to compute tenure, billing deltas, late payment counts, and 90-day login/session activity.
- **Standalone Synthetic Fallback:** Automatically generates realistic synthetic telecom data (`Centre`, `Littoral`, `West`, `North` regions; `Month-to-Month`, `One-Year`, `Two-Year` contracts) if MySQL connection credentials are not configured.
- **Domain Feature Engineering:** Computes behavioral ratios including `late_payment_rate`, `spend_per_day`, and `engagement_ratio`.
- **Leakage-Free Preprocessing:** Performs a stratified 80/20 train-test split prior to applying a Scikit-learn `ColumnTransformer` (median imputation + `StandardScaler` for numerical features; most-frequent imputation + `OneHotEncoder` for categorical features).
- **Model Benchmarking & Tuning:** Compares a class-balanced **Logistic Regression** baseline against a **Random Forest** classifier tuned via 5-fold `StratifiedKFold` `GridSearchCV` optimizing for `ROC-AUC`.
- **Automated Diagnostic Visuals:** Generates and saves a 3-panel diagnostic figure (`churn_model_diagnostics.png`) comparing ROC curves, the tuned Random Forest confusion matrix, and the top 10 churn drivers.

---

## Repository Structure

```text
predictive-churn-classification/
├── extract_churn_features.sql      # MySQL CTE & window-function query for dataset extraction
├── churn_pipeline.py               # End-to-end extraction, preprocessing, tuning, and plotting script
├── churn_model_diagnostics.png     # Generated evaluation chart (ROC curve, confusion matrix, feature importances)
└── README.md                       # Project documentation

Tech Stack
Language: Python 3.9+

Database & Querying: MySQL (mysql-connector-python), SQL (CTEs, Window Functions, Joins)

Data Manipulation: Pandas, NumPy

Machine Learning: Scikit-learn (Pipeline, ColumnTransformer, LogisticRegression, RandomForestClassifier, GridSearchCV, StratifiedKFold)

Visualization: Matplotlib

Getting Started
1. Prerequisites
Python 3.9 or higher

(Optional) A running MySQL database (telecom_crm) containing the customers, billing, and usage_logs tables.

2. Installation
Clone the repository and install dependencies:
git clone [https://github.com/dieudore/predictive-churn-classification.git](https://github.com/dieudore/predictive-churn-classification.git)
cd predictive-churn-classification
pip install mysql-connector-python numpy pandas matplotlib scikit-learn

3. Database Configuration (Optional)
To connect to your live MySQL database, set the following environment variables (defaults are used if omitted):
export DB_HOST="localhost"
export DB_USER="root"
export DB_PASSWORD="your_password"
export DB_NAME="telecom_crm"

4. Run the Pipeline
python churn_pipeline.py

Outputs
Running churn_pipeline.py outputs:

Console Metrics Table: Side-by-side comparison of Accuracy, Precision, Recall, F1-Score, and ROC-AUC for Logistic Regression vs. Tuned Random Forest, plus best hyperparameters and a full classification report.

churn_model_diagnostics.png: A saved visualization showing:

ROC Curve Comparison (Logistic Regression vs. Tuned Random Forest)

Confusion Matrix for the Tuned Random Forest model

Top 10 Most Important Features driving customer churn

License
This project is open-source and available under the MIT License.
