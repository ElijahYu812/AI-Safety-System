# AI-Powered Occupational Safety Risk Prediction System

Full codebase for the OCHESAF journal paper: hazard detection, PPE-violation
detection, risk-score prediction, and a live monitoring dashboard.

This matches your outline exactly:
- **3.3 AI Model Development** → `src/train_yolo.py` (YOLOv8 detector) and
  `src/train_classifiers.py` (CNN vs ResNet50 vs EfficientNet comparison —
  gives you the Section 4.1 table).
- **3.4 System Architecture** → `app/dashboard.py` (camera feed + survey data
  in, risk score + alerts + dashboard out).
- **3.5 Evaluation Metrics** → `src/evaluate_utils.py` (Accuracy, Precision,
  Recall, F1, ROC-AUC — used everywhere so your numbers are consistent).

---

## 0. The one decision you need to make first

Training YOLOv8 / ResNet50 / EfficientNet needs a GPU. Your laptop almost
certainly doesn't have one it can use for this. **Use Google Colab (free)** —
it gives you a free GPU and nothing to install. Everything below is written
assuming Colab, with local-machine notes where it differs.

---

## 1. Get the project onto Colab

1. Go to https://colab.research.google.com → New Notebook.
2. Runtime → Change runtime type → **T4 GPU** → Save.
3. Download this whole folder (I'll give you the zip at the end of this
   chat) and upload it, OR just re-create the files by copy-pasting — either
   works. Easiest: zip it, upload the zip to Colab's file panel, then:
   ```python
   !unzip ai_safety_system.zip -d /content/
   %cd /content/ai_safety_system
   ```

## 2. Install dependencies (Colab cell)

```python
!pip install -q ultralytics torch torchvision scikit-learn pandas matplotlib seaborn streamlit opencv-python-headless
```

(Colab already has torch/opencv, so this is mostly `ultralytics` + `seaborn`.)

## 3. Get your dataset ("Obtain the data from readily available online
   sources" — this satisfies that requirement)

You need three things per your Section 3.2. Use these free, public sources:

| Need | Where to get it | Format you'll download |
|---|---|---|
| PPE images (hard hats, vests, gloves, no-PPE) | Roboflow Universe: search **"PPE detection"** or **"Hard Hat Workers Dataset"** (https://universe.roboflow.com) | Export as **YOLOv8** format — Roboflow gives you a ready-made `data.yaml` + train/val folders |
| Hazard images (spills, blocked exits, unsafe stacking, exposed wiring) | Roboflow Universe: search **"construction site hazard"** or Kaggle: search **"workplace hazard images"** | YOLOv8 format if possible, otherwise plain folders of images sorted safe/unsafe |
| Unsafe behavior videos | Kaggle: search **"construction safety video dataset"**, or YouTube clips of safety-training footage (public domain / CC-licensed only) | mp4 — used only for the live-demo part of your dashboard, not for training |

**Practical shortcut:** the "Hard Hat Workers Dataset" and "PPE Detection"
sets on Roboflow Universe are exactly what most published papers in this
space use, they're already labeled, and Roboflow lets you export directly
in YOLOv8 format with one click — that's the fastest path to a working
system tonight.

Expected folder layout after download:

```
data/
  ppe_yolo/            <- Roboflow YOLOv8 export (has data.yaml, train/, valid/, test/)
  hazard_classification/
    train/safe/...
    train/unsafe/...
    val/safe/...
    val/unsafe/...
  survey_data.csv       <- see sample_survey_data.csv (template included)
```

A synthetic `sample_survey_data.csv` template is included so you can test
the risk-prediction pipeline immediately, before your real survey data is
ready. **Replace it with real data before you submit** — your guidelines
require submitting the raw data.

## 4. Train the PPE / hazard detector (YOLOv8)

```python
!python src/train_yolo.py --data data/ppe_yolo/data.yaml --epochs 50 --imgsz 640
```

This fine-tunes YOLOv8n on your PPE dataset and saves the best weights to
`outputs/yolo_ppe/weights/best.pt`. It also writes `outputs/yolo_metrics.json`
with precision/recall/mAP — this is your **95% (YOLOv8)** row in Section 4.1.

## 5. Train and compare CNN vs ResNet50 vs EfficientNet

```python
!python src/train_classifiers.py --data data/hazard_classification --epochs 15
```

Trains all three models on the same hazard-classification data, evaluates
each with Accuracy/Precision/Recall/F1/ROC-AUC, and writes
`outputs/classifier_comparison.csv` — this is your entire Section 4.1 table,
formatted and ready to paste into the paper.

## 6. Train the risk-prediction model

```python
!python src/risk_prediction.py --survey data/survey_data.csv --detections outputs/yolo_metrics.json
```

Combines survey/environmental features (near-misses, PPE compliance rate,
hours worked, hazard counts from the detector) into a Random Forest that
outputs a 0–100 risk score plus Low/Medium/High category. Saves
`outputs/risk_model.pkl` and prints the same 5 metrics for Section 4.4.

## 7. Generate every plot/table for the paper in one go

```python
!python src/evaluate_utils.py --all
```

Writes confusion matrices, ROC curves, and a combined results table PNG to
`outputs/figures/` — drop these straight into your Results section.

## 8. Run the live dashboard (Section 3.4 architecture, demoable)

Locally (not Colab, since Colab can't see your webcam):
```bash
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Opens a browser dashboard: live camera feed with PPE-violation boxes drawn
in real time, a running risk score, and red alert banners when risk crosses
your threshold. Great for a screenshot/screen-recording in your paper or
defense.

---

## Files in this project

```
ai_safety_system/
├── README.md                     <- you are here
├── requirements.txt
├── data/
│   └── sample_survey_data.csv    <- template, replace with real data
├── src/
│   ├── train_yolo.py             <- PPE/hazard object detector (YOLOv8)
│   ├── train_classifiers.py      <- CNN vs ResNet50 vs EfficientNet comparison
│   ├── risk_prediction.py        <- combines detections + survey -> risk score
│   └── evaluate_utils.py         <- shared metrics + all paper figures
└── app/
    ├── inference_utils.py        <- loads trained models, runs one frame
    └── dashboard.py               <- Streamlit real-time dashboard
```

## Common problems

- **"CUDA out of memory" in Colab** → lower `--imgsz` to 416 or batch size
  in `train_yolo.py` (`--batch 8`).
- **Roboflow export doesn't match folder layout above** → open `data.yaml`,
  it tells you the actual train/valid paths; pass that path directly to
  `--data`.
- **No webcam on your machine for the dashboard** → `dashboard.py` also
  accepts a video file: `streamlit run app/dashboard.py -- --video path/to/clip.mp4`.
- **Similarity/AI-content score requirement** → this code is a starting
  scaffold, not paper text. Write your Introduction/Discussion/Conclusion
  in your own words describing *your* results from these scripts — that's
  what keeps both scores low, since the numbers and figures will be
  genuinely yours.
