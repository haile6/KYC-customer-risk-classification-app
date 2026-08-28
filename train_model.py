"""
train_model.py
---------------
Trains the real machine-learning model used by the KYC Customer Risk
Classification web app.

IMPORTANT (academic honesty, see README):
The UCI Bank Marketing dataset's target `y` records whether a customer
subscribed to a term deposit during a marketing campaign (yes/no). It was
NOT collected for KYC/AML/credit-risk purposes. For this academic exercise
we reuse the same binary target and relabel the two classes as a "risk
flag" (Flagged / Not Flagged) purely for demonstration of an end-to-end
ML classification pipeline. This mapping is disclosed everywhere in the
app's UI. It does not represent a real risk model.

This script:
  1. Loads data/bank-full.csv
  2. Uses ONLY the 8 fields collected on the intake form as features
     (age, balance, job, education, contact, default, housing, loan)
  3. Builds a preprocessing + RandomForestClassifier pipeline
  4. Evaluates it on a held-out test set
  5. Saves the fitted pipeline (model/pipeline.joblib)
  6. Saves the fitted classifier alone (model/classifier.joblib) so the
     app can build a SHAP TreeExplainer directly on it
  7. Saves model/metadata.json with everything the UI displays under
     "Model Information" -- all values below are computed from the
     actual trained model, nothing is hand-typed into the app.
"""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/bank-full.csv"
MODEL_DIR = "model"

NUMERIC_FEATURES = ["age", "balance"]
CATEGORICAL_FEATURES = ["job", "education", "contact", "default", "housing", "loan"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "y"

RANDOM_STATE = 42


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, sep=";")
    print(f"  {len(df):,} records loaded")

    X = df[FEATURES].copy()
    y = (df[TARGET].str.strip().str.lower() == "yes").astype(int)

    print(f"  Class balance -> no: {(y==0).sum():,}  yes: {(y==1).sum():,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])

    print("Training RandomForestClassifier...")
    pipeline.fit(X_train, y_train)

    # ---- Evaluate on held-out test set ----
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist()

    print(f"  Test accuracy : {acc:.4f}")
    print(f"  Test ROC AUC  : {auc:.4f}")
    print(f"  Test F1       : {f1:.4f}")
    print(f"  Precision     : {precision:.4f}")
    print(f"  Recall        : {recall:.4f}")
    print(f"  Confusion matrix: {cm}")

    # ---- Feature names after one-hot encoding (for SHAP labels) ----
    ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_feature_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_feature_names = NUMERIC_FEATURES + cat_feature_names

    # ---- Global feature importance (from the trained RF itself) ----
    importances = pipeline.named_steps["classifier"].feature_importances_
    importance_pairs = sorted(
        zip(all_feature_names, importances.tolist()), key=lambda p: -p[1]
    )

    print("\nTop global feature importances:")
    for name, imp in importance_pairs[:8]:
        print(f"  {name:30s} {imp:.4f}")

    # ---- Save artifacts ----
    joblib.dump(pipeline, f"{MODEL_DIR}/pipeline.joblib")
    joblib.dump(pipeline.named_steps["classifier"], f"{MODEL_DIR}/classifier.joblib")
    joblib.dump(pipeline.named_steps["preprocessor"], f"{MODEL_DIR}/preprocessor.joblib")

    metadata = {
        "dataset_name": "UCI Bank Marketing Dataset (bank-full.csv)",
        "dataset_records": int(len(df)),
        "original_target_meaning": (
            "Whether the customer subscribed to a term deposit during a "
            "phone marketing campaign (yes/no). This is NOT a KYC/AML/"
            "credit-risk label in the original dataset."
        ),
        "academic_relabeling": (
            "For this academic exercise, class 'yes' is displayed as "
            "'Flagged / Higher Risk' and class 'no' as 'Not Flagged / "
            "Lower Risk'. This is a naming convention chosen for the "
            "assignment, not a real risk determination."
        ),
        "model_type": "RandomForestClassifier (scikit-learn)",
        "model_params": {
            "n_estimators": classifier.n_estimators,
            "max_depth": classifier.max_depth,
            "min_samples_leaf": classifier.min_samples_leaf,
            "class_weight": "balanced",
        },
        "prediction_type": "binary",
        "positive_class_label": "yes",
        "negative_class_label": "no",
        "features_used": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "features_excluded_from_dataset": [
            "marital", "day", "month", "duration", "campaign", "pdays",
            "previous", "poutcome"
        ],
        "features_excluded_reason": (
            "Only the 8 fields collected on the intake form are used as "
            "model inputs, so the live prediction pipeline exactly matches "
            "the form. 'duration' (last call length) is additionally known "
            "to leak the outcome in this dataset, since it is only known "
            "after a call takes place -- it is standard practice to drop it."
        ),
        "preprocessing": {
            "numeric": "StandardScaler (zero mean, unit variance)",
            "categorical": "OneHotEncoder (handle_unknown='ignore')",
        },
        "transformed_feature_names": all_feature_names,
        "supports_predict_proba": True,
        "explainability_method": "SHAP TreeExplainer (exact, tree-based)",
        "test_set_size": int(len(X_test)),
        "metrics": {
            "accuracy": round(acc, 4),
            "roc_auc": round(auc, 4),
            "f1": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "confusion_matrix": cm,
            "confusion_matrix_labels": ["actual_no", "actual_yes"],
        },
        "global_feature_importance": [
            {"feature": name, "importance": round(imp, 5)}
            for name, imp in importance_pairs
        ],
        "random_state": RANDOM_STATE,
    }

    with open(f"{MODEL_DIR}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved pipeline.joblib, classifier.joblib, preprocessor.joblib, metadata.json to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
