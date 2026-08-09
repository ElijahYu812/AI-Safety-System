"""
Train and compare three architectures on hazard-image classification
(safe vs unsafe), reproducing the Section 3.3 / Section 4.1 comparison
table: CNN vs ResNet50 vs EfficientNet.

Usage:
    python src/train_classifiers.py --data data/hazard_classification --epochs 15

Expects an ImageFolder-style dataset:
    data/hazard_classification/
        train/safe/*.jpg
        train/unsafe/*.jpg
        val/safe/*.jpg
        val/unsafe/*.jpg

Produces:
    outputs/classifier_comparison.csv   <- your Section 4.1 table
    outputs/figures/<model>_confusion_matrix.png
    outputs/figures/<model>_roc_curve.png
    outputs/models/<model>.pt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

sys.path.append(os.path.dirname(__file__))
from evaluate_utils import compute_metrics, plot_confusion_matrix, plot_roc_curve


class SimpleCNN(nn.Module):
    """A small from-scratch CNN — the 'CNN' baseline in your comparison table."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, num_classes=2):
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "efficientnet":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unknown model: {name}")


def get_loaders(data_dir, batch_size=32, img_size=224):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, train_ds.classes


def train_one_model(name, train_loader, val_loader, classes, epochs, device, lr=1e-4):
    print(f"\n===== Training {name} =====")
    model = build_model(name, num_classes=len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        avg_loss = running_loss / len(train_loader.dataset)
        print(f"  epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")

    # Evaluate
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1]  # prob of "unsafe"/positive class
            preds = torch.argmax(logits, dim=1)
            y_true.extend(y.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(probs.cpu().numpy().tolist())

    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["model"] = name
    return model, metrics, (y_true, y_pred, y_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to hazard_classification folder")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--models", nargs="+", default=["cnn", "resnet50", "efficientnet"])
    parser.add_argument("--outputs", default="outputs")
    args = parser.parse_args()

    if not os.path.isdir(os.path.join(args.data, "train")):
        raise FileNotFoundError(
            f"Expected {args.data}/train/<class_folders>. "
            f"Organize your hazard dataset as safe/ and unsafe/ subfolders under train/ and val/."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, classes = get_loaders(args.data, args.batch_size)
    print(f"Classes: {classes}")

    os.makedirs(os.path.join(args.outputs, "models"), exist_ok=True)
    os.makedirs(os.path.join(args.outputs, "figures"), exist_ok=True)

    results = []
    for name in args.models:
        model, metrics, (y_true, y_pred, y_prob) = train_one_model(
            name, train_loader, val_loader, classes, args.epochs, device
        )
        results.append(metrics)

        torch.save(model.state_dict(), os.path.join(args.outputs, "models", f"{name}.pt"))
        plot_confusion_matrix(
            y_true, y_pred, classes, f"{name} Confusion Matrix",
            os.path.join(args.outputs, "figures", f"{name}_confusion_matrix.png"),
        )
        plot_roc_curve(
            y_true, y_prob, f"{name} ROC Curve",
            os.path.join(args.outputs, "figures", f"{name}_roc_curve.png"),
        )

    df = pd.DataFrame(results).set_index("model")
    out_csv = os.path.join(args.outputs, "classifier_comparison.csv")
    df.to_csv(out_csv)

    print("\n=== Classifier Comparison (Section 4.1) ===")
    print(df.round(4).to_string())
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
