"""
Combine safety-survey data (+ optional detection counts from the YOLO model)
into a predictive accident-risk model. This is the "AI Engine" box in your
Section 3.4 architecture diagram, and the source of your Section 4.4 results.

Usage:
    python src/risk_prediction.py --survey data/survey_data.csv

Expected CSV columns (see data/sample_survey_data.csv for a template):
    hours_worked_week, near_miss_count_6mo, ppe_compliance_rate,
    hazard_reports_filed, years_experience, training_hours_year,
    incident_occurred   <- this is the label (0 = no incident, 1 = incident)

Produces:
    outputs/risk_model.pkl              <- trained model, load in the dashboard
    outputs/risk_model_metrics.json     <- Accuracy/Precision/Recall/F1/ROC-AUC
    outputs/figures/risk_confusion_matrix.png
    outputs/figures/risk_roc_curve.png
"""
import argparse
import json
import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(__file__))
from evaluate_utils import compute_metrics, plot_confusion_matrix, plot_roc_curve

FEATURE_COLUMNS = [
    "hours_worked_week",
    "near_miss_count_6mo",
    "ppe_compliance_rate",
    "hazard_reports_filed",
    "years_experience",
    "training_hours_year",
]
LABEL_COLUMN = "incident_occurred"


def risk_score_from_probability(prob):
    """Turn a 0-1 model probability into a 0-100 risk score + category,
    matching the 'Risk Score' output in your Section 3.4 architecture."""
    score = round(prob * 100, 1)
    if score < 33:
        category = "Low"
    elif score < 66:
        category = "Medium"
    else:
        category = "High"
    return score, category


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--survey", required=True, help="Path to survey CSV")
    parser.add_argument("--detections", default=None,
                         help="Optional path to outputs/yolo_metrics.json to log alongside")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--test_size", type=float, default=0.25)
    args = parser.parse_args()

    df = pd.read_csv(args.survey)
    missing = [c for c in FEATURE_COLUMNS + [LABEL_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Survey CSV is missing columns: {missing}. "
            f"See data/sample_survey_data.csv for the expected format."
        )

    X = df[FEATURE_COLUMNS]
    y = df[LABEL_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42,
        stratify=y if y.nunique() > 1 else None,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    metrics = compute_metrics(y_test.tolist(), y_pred.tolist(), y_prob.tolist())

    os.makedirs(args.outputs, exist_ok=True)
    os.makedirs(os.path.join(args.outputs, "figures"), exist_ok=True)

    joblib.dump({"model": model, "scaler": scaler, "features": FEATURE_COLUMNS},
                os.path.join(args.outputs, "risk_model.pkl"))

    with open(os.path.join(args.outputs, "risk_model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(
        y_test.tolist(), y_pred.tolist(), ["No Incident", "Incident"],
        "Risk Prediction Confusion Matrix",
        os.path.join(args.outputs, "figures", "risk_confusion_matrix.png"),
    )
    plot_roc_curve(
        y_test.tolist(), y_prob.tolist(), "Risk Prediction ROC Curve",
        os.path.join(args.outputs, "figures", "risk_roc_curve.png"),
    )

    # Feature importance -- useful for your Discussion section
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    importances = importances.sort_values(ascending=False)

    print("\n=== Risk Prediction Results (Section 4.4) ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    print("\n=== Feature importance (for your Discussion section) ===")
    print(importances.round(3).to_string())

    print(f"\nModel saved to {args.outputs}/risk_model.pkl")
    print(f"Metrics saved to {args.outputs}/risk_model_metrics.json")

    # Demo: score every employee in the sheet
    all_scaled = scaler.transform(X)
    all_probs = model.predict_proba(all_scaled)[:, 1]
    demo = df.copy()
    demo["risk_score"], demo["risk_category"] = zip(*[risk_score_from_probability(p) for p in all_probs])
    demo_path = os.path.join(args.outputs, "risk_scores_demo.csv")
    demo.to_csv(demo_path, index=False)
    print(f"Per-employee risk scores written to {demo_path}")


if __name__ == "__main__":
    main()
