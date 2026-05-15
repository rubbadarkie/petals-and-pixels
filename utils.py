"""
src/utils.py
Utility functions: config loading, reproducibility seeding, metrics, plotting.
"""

import os
import json
import random
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


# ── Config ───────────────────────────────────────────────────────────────────

def load_config(base_path: str, override: dict = None) -> dict:
    """
    Loads base.yaml and applies any override dict on top.
    Supports nested keys via recursive merge.
    """
    with open(base_path) as f:
        cfg = yaml.safe_load(f)
    if override:
        cfg = _deep_merge(cfg, override)
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merges override into base."""
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and k in result and isinstance(result[k], dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Sets all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False   # Slower but reproducible
    print(f"[Seed] Set to {seed}")


# ── Device ───────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return device


# ── Evaluation metrics ───────────────────────────────────────────────────────

@torch.no_grad()
def compute_full_metrics(model, loader, device, num_classes: int = 102):
    """
    Runs inference on `loader` and returns:
      - top1_acc, top5_acc (floats)
      - all_preds, all_labels (numpy arrays) for confusion matrix
    """
    model.eval()
    all_preds  = []
    all_labels = []
    correct1 = correct5 = total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, _ = model(images)

        _, pred1 = logits.max(dim=1)
        correct1 += pred1.eq(labels).sum().item()

        _, pred5 = logits.topk(5, dim=1)
        correct5 += pred5.eq(labels.unsqueeze(1)).any(dim=1).sum().item()
        total    += labels.size(0)

        all_preds.extend(pred1.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc1 = 100.0 * correct1 / total
    acc5 = 100.0 * correct5 / total
    return acc1, acc5, np.array(all_preds), np.array(all_labels)


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_training_history(history: dict, save_path: str, title: str = ""):
    """Plots training loss and validation accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14)

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], color="#2E75B6", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Loss Curve")
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["val_acc1"], label="Top-1",
             color="#2E75B6", linewidth=2)
    ax2.plot(epochs, history["val_acc5"], label="Top-5",
             color="#ED7D31", linewidth=2, linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Validation Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved training history → {save_path}")


def plot_confusion_matrix(preds, labels, save_path: str,
                           num_classes: int = 102, title: str = ""):
    """Saves a 102x102 normalised confusion matrix heatmap."""
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)),
                           normalize="true")
    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(cm, ax=ax, cmap="Blues", square=True,
                xticklabels=False, yticklabels=False,
                cbar_kws={"label": "Proportion"})
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title or "Confusion Matrix (102 classes)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved confusion matrix → {save_path}")


def plot_fewshot_curve(shots: list, acc1_list: list, acc5_list: list,
                        save_path: str):
    """Plots Top-1 and Top-5 accuracy vs. number of shots per class (E8)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(shots, acc1_list, "o-", color="#2E75B6", linewidth=2,
            markersize=8, label="Top-1 Accuracy")
    ax.plot(shots, acc5_list, "s--", color="#ED7D31", linewidth=2,
            markersize=8, label="Top-5 Accuracy")
    ax.set_xlabel("Shots per Class")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Few-Shot Analysis: Accuracy vs. Training Images per Class")
    ax.set_xticks(shots)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved few-shot curve → {save_path}")


def save_results(results: dict, path: str):
    """Saves experiment results dict to JSON."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Results] Saved → {path}")
