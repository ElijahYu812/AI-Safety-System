"""
Real-time monitoring dashboard — this is the literal Section 3.4 system
architecture running: Camera Feed + Survey Data -> AI Engine -> Risk Score,
Alert Notification, Dashboard.

Run locally (not on Colab, since Colab can't see your webcam):
    streamlit run app/dashboard.py

Use a video file instead of a webcam:
    streamlit run app/dashboard.py -- --video path/to/clip.mp4
"""
import argparse
import os
import sys
import time

import cv2
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from app.inference_utils import SafetyInferenceEngine


def parse_args():
    # Streamlit passes its own args first; anything after "--" is ours.
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None, help="Path to a video file instead of webcam")
    parser.add_argument("--yolo_weights", default="outputs/yolo_ppe/weights/best.pt")
    parser.add_argument("--risk_model", default="outputs/risk_model.pkl")
    return parser.parse_args(argv)


def main():
    args = parse_args()

    st.set_page_config(page_title="AI Occupational Safety Monitor", layout="wide")
    st.title("AI-Powered Occupational Safety Risk Prediction — Live Dashboard")

    engine = SafetyInferenceEngine(
        yolo_weights=args.yolo_weights,
        risk_model_path=args.risk_model,
    )

    if engine.yolo_model is None:
        st.warning(
            f"No detector loaded from `{args.yolo_weights}`. "
            f"Run `python src/train_yolo.py` first, or point --yolo_weights "
            f"at your trained weights. Showing raw feed only."
        )
    if engine.risk_bundle is None:
        st.warning(
            f"No risk model loaded from `{args.risk_model}`. "
            f"Run `python src/risk_prediction.py` first to enable the risk score panel."
        )

    st.sidebar.header("Simulated survey inputs")
    st.sidebar.caption("In production these come from your safety-survey system; "
                        "here you can move the sliders live to see the risk score react.")
    hours = st.sidebar.slider("Hours worked this week", 20, 70, 45)
    near_miss = st.sidebar.slider("Near-miss count (6 mo)", 0, 10, 1)
    ppe_rate = st.sidebar.slider("PPE compliance rate", 0.0, 1.0, 0.85)
    hazard_reports = st.sidebar.slider("Hazard reports filed", 0, 10, 1)
    experience = st.sidebar.slider("Years of experience", 0.0, 20.0, 4.0)
    training_hours = st.sidebar.slider("Training hours/year", 0, 30, 10)

    col1, col2 = st.columns([2, 1])
    frame_placeholder = col1.empty()
    risk_placeholder = col2.empty()
    alert_placeholder = col2.empty()
    log_placeholder = col2.empty()

    source = args.video if args.video else 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        st.error(f"Could not open video source: {source}. "
                 f"If running locally with no webcam, pass --video path/to/clip.mp4")
        return

    recent_detections = []

    run = st.sidebar.checkbox("Run live feed", value=True)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.info("End of video / no frame available.")
            break

        annotated, detections = engine.detect(frame)
        frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                 channels="RGB", use_container_width=True)

        violation_set = engine.violation_labels()
        violations_now = [d for d in detections if d["label"].lower() in violation_set]

        features = {
            "hours_worked_week": hours,
            "near_miss_count_6mo": near_miss,
            "ppe_compliance_rate": ppe_rate,
            "hazard_reports_filed": hazard_reports + len(violations_now),
            "years_experience": experience,
            "training_hours_year": training_hours,
        }
        score, category = engine.compute_risk(features)

        with risk_placeholder.container():
            st.subheader("Risk Score")
            if score is not None:
                st.metric("Predicted risk", f"{score}/100", category)
            else:
                st.write("Risk model not loaded.")

        with alert_placeholder.container():
            if violations_now:
                st.error(f"ALERT: {len(violations_now)} PPE/hazard violation(s) detected: "
                          + ", ".join(d['label'] for d in violations_now))
            elif score is not None and category == "High":
                st.error("ALERT: High predicted accident risk for current shift conditions.")
            else:
                st.success("No active alerts.")

        recent_detections = (recent_detections + detections)[-10:]
        with log_placeholder.container():
            st.subheader("Recent detections")
            if recent_detections:
                for d in reversed(recent_detections):
                    st.write(f"- {d['label']} ({d['confidence']:.2f})")
            else:
                st.write("None yet.")

        time.sleep(0.03)

    cap.release()


if __name__ == "__main__":
    main()
