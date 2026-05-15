"""
compare_results.py
Reads all experiment result JSONs from outputs/logs/ and prints a
summary table, then saves a bar chart comparing Top-1 accuracy across E1-E7.

Usage:
    python compare_results.py
    python compare_results.py --save_dir ./outputs
"""

import argparse
import os
import json
import matplotlib.pyplot as plt
import numpy as np


EXPERIMENT_ORDER = [
    "E1_resnet50_baseline",
    "E2_efficientnetv2m_baseline",
    "E3_convnext_dilated_baseline",
    "E4_resnet50_mixup",
    "E5_resnet50_cutmix",
    "E6_resnet50_augmix",
    "E7_dual_loss",
]

LABELS = {
    "E1_resnet50_baseline":        "E1\nResNet-50\nBaseline",
    "E2_efficientnetv2m_baseline": "E2\nEffNetV2-M\nBaseline",
    "E3_convnext_dilated_baseline":"E3\nConvNeXt\nDilated",
    "E4_resnet50_mixup":           "E4\nResNet-50\nMixUp",
    "E5_resnet50_cutmix":          "E5\nResNet-50\nCutMix",
    "E6_resnet50_augmix":          "E6\nResNet-50\nAugMix",
    "E7_dual_loss":                "E7\nDual Loss\n(Ours)",
}

COLORS = {
    "E1_resnet50_baseline":        "#A9C4E0",
    "E2_efficientnetv2m_baseline": "#A9C4E0",
    "E3_convnext_dilated_baseline":"#6FA8D0",
    "E4_resnet50_mixup":           "#A9C4E0",
    "E5_resnet50_cutmix":          "#A9C4E0",
    "E6_resnet50_augmix":          "#A9C4E0",
    "E7_dual_loss":                "#1F3864",   # Highlight our method
}


def load_results(log_dir: str) -> dict:
    results = {}
    for fname in os.listdir(log_dir):
        if fname.endswith("_results.json") and not fname.startswith("E8"):
            path = os.path.join(log_dir, fname)
            with open(path) as f:
                data = json.load(f)
            exp = data.get("experiment", fname.replace("_results.json", ""))
            results[exp] = data
    return results


def print_table(results: dict):
    print(f"\n{'='*70}")
    print(f"{'Experiment':<35} {'Top-1 (val)':>12} {'Top-1 (test)':>13} {'Top-5 (test)':>13}")
    print(f"{'='*70}")
    for exp in EXPERIMENT_ORDER:
        if exp in results:
            d = results[exp]
            print(f"{exp:<35} {d.get('best_val_acc1', 0):>11.2f}% "
                  f"{d.get('test_acc1', 0):>12.2f}% "
                  f"{d.get('test_acc5', 0):>12.2f}%")
    print(f"{'='*70}\n")


def plot_comparison(results: dict, save_path: str):
    exps    = [e for e in EXPERIMENT_ORDER if e in results]
    acc1s   = [results[e].get("test_acc1", 0) for e in exps]
    acc5s   = [results[e].get("test_acc5", 0) for e in exps]
    x_labels = [LABELS.get(e, e) for e in exps]
    colors   = [COLORS.get(e, "#A9C4E0") for e in exps]

    x = np.arange(len(exps))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width/2, acc1s, width, label="Top-1 Accuracy",
                   color=colors, edgecolor="white", linewidth=0.5)
    bars5 = ax.bar(x + width/2, acc5s, width, label="Top-5 Accuracy",
                   color=[c + "88" for c in colors],  # Lighter shade
                   edgecolor="white", linewidth=0.5)

    # Value labels on bars
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar in bars5:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8, color="#555555")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Experiment Comparison: Test Accuracy (Flowers 102)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_ylim(0, max(acc5s) * 1.12 if acc5s else 100)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Highlight E7 as our method
    if "E7_dual_loss" in exps:
        idx = exps.index("E7_dual_loss")
        ax.axvspan(idx - 0.5, idx + 0.5, alpha=0.08, color="#1F3864",
                   label="Our method")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Comparison chart saved → {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", type=str, default="./outputs")
    args = parser.parse_args()

    log_dir  = os.path.join(args.save_dir, "logs")
    plot_dir = os.path.join(args.save_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    if not os.path.exists(log_dir):
        print(f"No logs found at {log_dir}. Run some experiments first.")
        return

    results = load_results(log_dir)
    if not results:
        print("No completed experiment results found yet.")
        return

    print_table(results)
    plot_comparison(results,
                    save_path=os.path.join(plot_dir, "experiment_comparison.png"))


if __name__ == "__main__":
    main()
