"""
app.py — KYC Customer Risk Classification (academic demo)

Three systems, kept strictly separate end-to-end (never combined into one
number, never mislabeled as each other):

  A. MACHINE LEARNING PREDICTION
     Customer input -> preprocessing pipeline -> trained RandomForestClassifier
     -> predict_proba() -> the two real class probabilities (binary target).

  B. EXPLANATION
     SHAP TreeExplainer values computed directly on the trained classifier
     for this specific prediction (not invented, not the rule score).

  C. ACADEMIC RULE-BASED SCORE
     A hand-defined point rubric, computed independently of the model,
     shown in its own section with its own disclaimer.
"""

import json

import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the real trained artifacts once at startup
# ---------------------------------------------------------------------------
PIPELINE = joblib.load("model/pipeline.joblib")
CLASSIFIER = joblib.load("model/classifier.joblib")
PREPROCESSOR = joblib.load("model/preprocessor.joblib")
with open("model/metadata.json") as f:
    METADATA = json.load(f)

EXPLAINER = shap.TreeExplainer(CLASSIFIER)

NUMERIC_FEATURES = METADATA["numeric_features"]
CATEGORICAL_FEATURES = METADATA["categorical_features"]
TRANSFORMED_FEATURE_NAMES = METADATA["transformed_feature_names"]

JOB_LABELS = {
    "admin.": "Admin", "blue-collar": "Blue-collar", "entrepreneur": "Entrepreneur",
    "housemaid": "Housemaid", "management": "Management", "retired": "Retired",
    "self-employed": "Self-employed", "services": "Services", "student": "Student",
    "technician": "Technician", "unemployed": "Unemployed", "unknown": "Unknown",
}
EDUCATION_LABELS = {"primary": "Primary", "secondary": "Secondary", "tertiary": "Tertiary", "unknown": "Unknown"}
CONTACT_LABELS = {"cellular": "Cellular", "telephone": "Telephone", "unknown": "Unknown / Unverified"}
YESNO_LABELS = {"yes": "Yes", "no": "No"}

FRIENDLY_FACTOR_NAMES = {
    "age": "Age",
    "balance": "Account Balance",
}


def friendly_factor_name(transformed_name: str) -> str:
    """Turn e.g. 'job_technician' into 'Occupation = Technician'."""
    if transformed_name in FRIENDLY_FACTOR_NAMES:
        return FRIENDLY_FACTOR_NAMES[transformed_name]
    if transformed_name.startswith("job_"):
        val = transformed_name[len("job_"):]
        return f"Occupation = {JOB_LABELS.get(val, val.title())}"
    if transformed_name.startswith("education_"):
        val = transformed_name[len("education_"):]
        return f"Education = {EDUCATION_LABELS.get(val, val.title())}"
    if transformed_name.startswith("contact_"):
        val = transformed_name[len("contact_"):]
        return f"Contact Channel = {CONTACT_LABELS.get(val, val.title())}"
    if transformed_name.startswith("default_"):
        val = transformed_name[len("default_"):]
        return f"Credit Default = {YESNO_LABELS.get(val, val.title())}"
    if transformed_name.startswith("housing_"):
        val = transformed_name[len("housing_"):]
        return f"Housing Loan = {YESNO_LABELS.get(val, val.title())}"
    if transformed_name.startswith("loan_"):
        val = transformed_name[len("loan_"):]
        return f"Personal Loan = {YESNO_LABELS.get(val, val.title())}"
    return transformed_name


# ---------------------------------------------------------------------------
# SECTION A: real ML prediction
# ---------------------------------------------------------------------------
def run_ml_prediction(customer: dict):
    row = pd.DataFrame([{
        "age": customer["age"],
        "balance": customer["balance"],
        "job": customer["job"],
        "education": customer["education"],
        "contact": customer["contact"],
        "default": customer["default"],
        "housing": customer["housing"],
        "loan": customer["loan"],
    }])

    proba = PIPELINE.predict_proba(row)[0]  # [P(no), P(yes)] — classes_ order
    classes = PIPELINE.named_steps["classifier"].classes_.tolist()  # [0, 1]
    p_no = float(proba[classes.index(0)])
    p_yes = float(proba[classes.index(1)])

    predicted_class = "yes" if p_yes >= p_no else "no"
    predicted_label = "Flagged / Higher Risk" if predicted_class == "yes" else "Not Flagged / Lower Risk"
    confidence = p_yes if predicted_class == "yes" else p_no

    return {
        "row": row,
        "p_no": round(p_no * 100, 1),
        "p_yes": round(p_yes * 100, 1),
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "confidence_pct": round(confidence * 100, 1),
    }


# ---------------------------------------------------------------------------
# SECTION B: real SHAP explanation for this one prediction
# ---------------------------------------------------------------------------
def run_shap_explanation(row: pd.DataFrame, customer: dict, top_n: int = 5):
    X_trans = PREPROCESSOR.transform(row)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    X_trans = np.asarray(X_trans)

    shap_values = EXPLAINER.shap_values(X_trans)
    shap_values = np.array(shap_values)

    # shap_values shape can be (n_samples, n_features, n_classes) or a list
    # of per-class arrays depending on shap version — normalize to a single
    # 1D vector of per-feature contributions toward class "1" (yes).
    if shap_values.ndim == 3:
        contrib = shap_values[0, :, 1]
    elif shap_values.ndim == 2:
        contrib = shap_values[0]
    else:
        contrib = shap_values

    contributions = []
    for name, value, sv in zip(TRANSFORMED_FEATURE_NAMES, X_trans[0], contrib):
        is_numeric = name in NUMERIC_FEATURES
        # For one-hot categorical columns, only surface the category that is
        # actually true for this customer (value == 1) — showing every
        # possible dummy column would be noise, not explanation.
        if not is_numeric and value < 0.5:
            continue
        contributions.append({
            "feature": name,
            "label": friendly_factor_name(name),
            "shap_value": float(sv),
            "direction": "Increases risk" if sv > 0 else ("Decreases risk" if sv < 0 else "Neutral"),
        })

    contributions.sort(key=lambda c: -abs(c["shap_value"]))
    return contributions[:top_n]


# ---------------------------------------------------------------------------
# SECTION C: separate, independent academic rule-based score
# Rubric is fixed and disclosed in full on the results page — it is not
# derived from the model in any way.
# ---------------------------------------------------------------------------
RULE_MAX_SCORE = 11
RULE_BANDS = [(0, 1, "Low"), (2, 3, "Medium"), (4, 11, "High")]


def run_rule_based_score(customer: dict):
    rows = []

    age = customer["age"]
    age_pts = 1 if (age < 25 or age > 65) else 0
    rows.append(("Age", f"{age} yrs" + (" (outside 25\u201365 typical range)" if age_pts else " (within 25\u201365 typical range)"), age_pts))

    risky_jobs = {"unemployed", "student", "housemaid", "unknown"}
    job_pts = 1 if customer["job"] in risky_jobs else 0
    rows.append(("Occupation", JOB_LABELS.get(customer["job"], customer["job"].title()), job_pts))

    edu_pts = 1 if customer["education"] == "unknown" else 0
    rows.append(("Education", EDUCATION_LABELS.get(customer["education"], customer["education"].title()), edu_pts))

    default_pts = 3 if customer["default"] == "yes" else 0
    rows.append(("Credit Default", YESNO_LABELS.get(customer["default"]), default_pts))

    balance = customer["balance"]
    if balance < 0:
        bal_pts = 2
        bal_desc = f"\u20ac{balance:,} (negative)"
    elif balance < 100:
        bal_pts = 1
        bal_desc = f"\u20ac{balance:,} (very low)"
    else:
        bal_pts = 0
        bal_desc = f"\u20ac{balance:,} (adequate)"
    rows.append(("Account Balance", bal_desc, bal_pts))

    housing_pts = 1 if customer["housing"] == "yes" else 0
    rows.append(("Housing Loan", YESNO_LABELS.get(customer["housing"]), housing_pts))

    loan_pts = 1 if customer["loan"] == "yes" else 0
    rows.append(("Personal Loan", YESNO_LABELS.get(customer["loan"]), loan_pts))

    contact_pts = 1 if customer["contact"] == "unknown" else 0
    rows.append(("Contact Channel", CONTACT_LABELS.get(customer["contact"]), contact_pts))

    total = sum(r[2] for r in rows)
    band = next(label for lo, hi, label in RULE_BANDS if lo <= total <= hi)

    calc_str = " + ".join(str(r[2]) for r in rows) + f" = {total}"

    return {
        "rows": rows,
        "total": total,
        "max": RULE_MAX_SCORE,
        "band": band,
        "calc_str": calc_str,
    }


def parse_customer_form(form) -> dict:
    return {
        "age": int(form.get("age")),
        "balance": int(form.get("balance")),
        "job": form.get("job"),
        "education": form.get("education"),
        "contact": form.get("contact"),
        "default": form.get("default"),
        "housing": form.get("housing"),
        "loan": form.get("loan"),
    }


FORM_OPTIONS = {
    "job": list(JOB_LABELS.items()),
    "education": list(EDUCATION_LABELS.items()),
    "contact": list(CONTACT_LABELS.items()),
    "yesno": [("no", "No"), ("yes", "Yes")],
}


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", options=FORM_OPTIONS)


@app.route("/predict", methods=["POST"])
def predict():
    customer = parse_customer_form(request.form)

    ml_result = run_ml_prediction(customer)
    explanation = run_shap_explanation(ml_result["row"], customer)
    rule_result = run_rule_based_score(customer)

    display_customer = {
        "age": customer["age"],
        "occupation": JOB_LABELS.get(customer["job"], customer["job"].title()),
        "education": EDUCATION_LABELS.get(customer["education"], customer["education"].title()),
        "balance": customer["balance"],
        "default": YESNO_LABELS.get(customer["default"]),
        "housing": YESNO_LABELS.get(customer["housing"]),
        "loan": YESNO_LABELS.get(customer["loan"]),
        "contact": CONTACT_LABELS.get(customer["contact"]),
    }

    return render_template(
        "result.html",
        ml=ml_result,
        explanation=explanation,
        rule=rule_result,
        customer=display_customer,
        metadata=METADATA,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
