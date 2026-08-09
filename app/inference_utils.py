"""
Loads trained models and runs inference on a single frame.
Used by app/dashboard.py — keeps the Streamlit file focused on UI.
"""
import os

import joblib
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class SafetyInferenceEngine:
    def __init__(self, yolo_weights=None, risk_model_path=None):
        self.yolo_model = None
        if yolo_weights and os.path.exists(yolo_weights) and YOLO is not None:
            self.yolo_model = YOLO(yolo_weights)

        self.risk_bundle = None
        if risk_model_path and os.path.exists(risk_model_path):
            self.risk_bundle = joblib.load(risk_model_path)

    def detect(self, frame, conf=0.4):
        """Run PPE/hazard detection on a single BGR frame (numpy array).
        Returns (annotated_frame, list_of_detections)."""
        if self.yolo_model is None:
            return frame, []

        results = self.yolo_model.predict(frame, conf=conf, verbose=False)
        r = results[0]
        annotated = r.plot()  # numpy array with boxes drawn

        detections = []
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = r.names[cls_id]
            confidence = float(box.conf[0])
            detections.append({"label": label, "confidence": confidence})

        return annotated, detections

    def compute_risk(self, features_dict):
        """features_dict must contain the same keys used at training time.
        Returns (risk_score_0_100, category_str)."""
        if self.risk_bundle is None:
            return None, None

        model = self.risk_bundle["model"]
        scaler = self.risk_bundle["scaler"]
        feature_order = self.risk_bundle["features"]

        x = np.array([[features_dict[f] for f in feature_order]])
        x_scaled = scaler.transform(x)
        prob = model.predict_proba(x_scaled)[0, 1]

        score = round(prob * 100, 1)
        if score < 33:
            category = "Low"
        elif score < 66:
            category = "Medium"
        else:
            category = "High"
        return score, category

    def violation_labels(self):
        """Labels that count as a PPE violation / hazard for the alert logic.
        Edit this list to match your actual dataset's class names."""
        return {"no-helmet", "no-vest", "no-gloves", "hazard", "unsafe"}
