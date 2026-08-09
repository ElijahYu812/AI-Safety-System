"""
Shared evaluation helpers used by train_classifiers.py and risk_prediction.py,
plus a standalone mode that assembles every figure/table your Results
section (Section 4) needs.

Standalone usage (after you've run the other three training scripts):
    python src/evaluate_utils.py --all
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def compute_metrics(y_true, y_pred, y_prob=None, average="binary"):
    """
    Standard 5-metric bundle: Accuracy, Precision, Recall, F1, ROC-AUC.
    Matches Section 3.5 of the paper exactly.

    y_true, y_pred: array-like of class labels (0/1 for binary)
    y_prob: array-like of positive-class probabilities, needed for ROC-AUC.
            If you only have hard predictions, pass y_prob=y_pred and know
            the AUC number will be a rough approximation, not a true ROC-AUC.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["roc_auc"] = float("nan")
    return metrics


def plot_confusion_matrix(y_true, y_pred, labels, title, out_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_roc_curve(y_true, y_prob, title, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_table_image(df, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 0.6 * (len(df) + 1)))
    ax.axis("off")
    tbl = ax.table(cellText=df.round(3).values,
                    colLabels=df.columns,
                    rowLabels=df.index if df.index.name else None,
                    loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.5)
    plt.title(title, pad=20)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def assemble_all(outputs_dir="outputs"):
    """Pulls together everything the other scripts produced and writes
    figures/tables ready to paste into the paper's Results section."""
    fig_dir = os.path.join(outputs_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    rows = []

    yolo_path = os.path.join(outputs_dir, "yolo_metrics.json")
    if os.path.exists(yolo_path):
        with open(yolo_path) as f:
            yolo = json.load(f)
        rows.append({
            "Model": "YOLOv8 (detection)",
            "Precision": yolo.get("precision"),
            "Recall": yolo.get("recall"),
            "F1/mAP50": yolo.get("mAP50"),
            "AUC/mAP50-95": yolo.get("mAP50-95"),
        })
    else:
        print(f"[skip] {yolo_path} not found yet — run train_yolo.py first.")

    clf_path = os.path.join(outputs_dir, "classifier_comparison.csv")
    if os.path.exists(clf_path):
        clf_df = pd.read_csv(clf_path)
        for _, r in clf_df.iterrows():
            rows.append({
                "Model": r["model"],
                "Precision": r.get("precision"),
                "Recall": r.get("recall"),
                "F1/mAP50": r.get("f1_score"),
                "AUC/mAP50-95": r.get("roc_auc"),
            })
    else:
        print(f"[skip] {clf_path} not found yet — run train_classifiers.py first.")

    risk_path = os.path.join(outputs_dir, "risk_model_metrics.json")
    if os.path.exists(risk_path):
        with open(risk_path) as f:
            risk = json.load(f)
        rows.append({
            "Model": "Risk Prediction (Random Forest)",
            "Precision": risk.get("precision"),
            "Recall": risk.get("recall"),
            "F1/mAP50": risk.get("f1_score"),
            "AUC/mAP50-95": risk.get("roc_auc"),
        })
    else:
        print(f"[skip] {risk_path} not found yet — run risk_prediction.py first.")

    if not rows:
        print("Nothing to assemble yet. Run the training scripts first, then re-run this.")
        return

    combined = pd.DataFrame(rows).set_index("Model")
    combined_path = os.path.join(outputs_dir, "combined_results_table.csv")
    combined.to_csv(combined_path)
    save_table_image(combined, "Model Performance Comparison (Section 4.1)",
                      os.path.join(fig_dir, "combined_results_table.png"))

    print(f"\nSaved combined results table to {combined_path}")
    print(f"Saved table image to {fig_dir}/combined_results_table.png")
    print("\n" + combined.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true",
                         help="Assemble every figure/table from prior training runs")
    parser.add_argument("--outputs", default="outputs")
    args = parser.parse_args()

    if args.all:
        assemble_all(args.outputs)
    else:
        print("Nothing to do standalone — pass --all, or import these functions "
              "from train_classifiers.py / risk_prediction.py.")
