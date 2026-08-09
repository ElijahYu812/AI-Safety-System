"""
Train a YOLOv8 object detector for PPE-violation / hazard detection.

Usage:
    python src/train_yolo.py --data data/ppe_yolo/data.yaml --epochs 50 --imgsz 640

Expects a YOLOv8-format dataset (the kind Roboflow exports directly):
    data/ppe_yolo/
        data.yaml
        train/images, train/labels
        valid/images, valid/labels
        test/images,  test/labels   (optional)

Produces:
    outputs/yolo_ppe/weights/best.pt   <- trained model
    outputs/yolo_metrics.json          <- precision/recall/mAP for your Section 4 table
"""
import argparse
import json
import os

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n.pt",
                         help="Base checkpoint to fine-tune (n=fastest, s/m=more accurate)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="outputs")
    parser.add_argument("--name", default="yolo_ppe")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(
            f"Could not find {args.data}. Make sure you've downloaded and unzipped "
            f"your Roboflow PPE dataset export into data/ppe_yolo/ first."
        )

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    # Run validation to get clean precision/recall/mAP numbers for the paper
    metrics = model.val()

    summary = {
        "precision": float(metrics.box.mp),       # mean precision across classes
        "recall": float(metrics.box.mr),           # mean recall across classes
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "classes": metrics.names if hasattr(metrics, "names") else None,
    }

    os.makedirs(args.project, exist_ok=True)
    out_path = os.path.join(args.project, "yolo_metrics.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== YOLOv8 Detection Results (use these in Section 4.2/4.3) ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nBest weights saved to: {args.project}/{args.name}/weights/best.pt")
    print(f"Metrics summary saved to: {out_path}")


if __name__ == "__main__":
    main()
