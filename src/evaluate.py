from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    balanced_accuracy_score,
)
import matplotlib.pyplot as plt
import seaborn as sns


# Đánh giá mô hình trên tập test
@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
) -> Dict[str, float]:
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y_hat = model(x).argmax(1).cpu().numpy()
        preds.extend(y_hat)
        trues.extend(y.numpy())

    preds = np.array(preds)
    trues = np.array(trues)

    acc = (preds == trues).mean()
    f1 = f1_score(trues, preds, average="weighted")
    bal_acc = balanced_accuracy_score(trues, preds)

    print("\nClassification Report:\n")
    print(classification_report(trues, preds, target_names=class_names, digits=4))

    return {"accuracy": acc, "f1_weighted": f1, "balanced_acc": bal_acc}


# Vẽ confusion matrix
def plot_confusion_matrix(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    out_path: str | Path = "outputs/confusion_matrix.png",
):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device)
        y_hat = model(x).argmax(1).cpu().numpy()
        preds.extend(y_hat)
        trues.extend(y.numpy())

    cm = confusion_matrix(trues, preds)
    cmn = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cmn,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (normalized)")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Confusion matrix saved → {out_path}")


# Hàm đánh giá tổng hợp (test loader + lưu hình)
def run_evaluation(
    model_path: str | Path,
    model_builder,
    loader: DataLoader,
    class_names: List[str],
    device: torch.device,
    out_path: str | Path = "outputs/confusion_matrix.png",
) -> Dict[str, float]:
    model = model_builder()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    results = evaluate_model(model, loader, device, class_names)
    plot_confusion_matrix(model, loader, device, class_names, out_path)
    return results
