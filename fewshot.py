"""
fewshot.py
Experiment E8: Few-shot analysis.
Trains the best configuration with 1, 3, 5, and 10 shots per class,
then plots accuracy vs. shots curve.

Usage:
    python fewshot.py
    python fewshot.py --backbone efficientnetv2_m --augmentation mixup --use_triplet
"""

import argparse
import os
import json

import torch

from src.dataset import build_dataloaders
from src.models import build_model
from src.trainer import Trainer
from src.utils import (load_config, set_seed, get_device,
                       compute_full_metrics, plot_fewshot_curve, save_results)


def parse_args():
    parser = argparse.ArgumentParser(description="E8: Few-shot analysis")
    parser.add_argument("--backbone", type=str, default="efficientnetv2_m",
                        choices=["resnet50", "efficientnetv2_m", "convnext_base_dilated"])
    parser.add_argument("--augmentation", type=str, default="mixup",
                        choices=["baseline", "mixup", "cutmix", "augmix"])
    parser.add_argument("--use_triplet", action="store_true", default=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5, 10],
                        help="Number of training images per class to test")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--save_dir", type=str, default="./outputs")
    return parser.parse_args()


def run_fewshot(cfg, shots, device, args):
    """Trains one model with `shots` images per class, returns test metrics."""
    exp_name = f"E8_fewshot_{shots}shot"
    print(f"\n{'='*60}")
    print(f"Few-shot run: {shots} shot(s) per class")
    print(f"{'='*60}")

    set_seed(cfg["training"]["seed"])

    # Build loaders with few-shot subsampling on train set
    train_loader, val_loader, test_loader = build_dataloaders(
        cfg, strategy=args.augmentation, shots=shots)

    print(f"  Train batches: {len(train_loader)} | "
          f"Val batches: {len(val_loader)} | "
          f"Test batches: {len(test_loader)}")

    model = build_model(cfg)
    trainer = Trainer(model, cfg, device, exp_name)
    trainer.fit(train_loader, val_loader)

    # Load best checkpoint for test eval
    ckpt_path = os.path.join(cfg["output"]["save_dir"],
                              "checkpoints", exp_name, "checkpoint_best.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])

    test_acc1, test_acc5, _, _ = compute_full_metrics(model, test_loader, device)
    print(f"  [{shots}-shot] Test Top-1: {test_acc1:.2f}% | Top-5: {test_acc5:.2f}%")
    return test_acc1, test_acc5


def main():
    args = parse_args()

    cfg = load_config(args.config, override={
        "model": {
            "backbone": args.backbone,
        },
        "augmentation": {
            "strategy": args.augmentation,
        },
        "loss": {
            "use_triplet": args.use_triplet,
        },
        "data": {
            "root": args.data_root,
        },
        "output": {
            "save_dir": args.save_dir,
        },
    })

    device = get_device()

    acc1_list = []
    acc5_list = []

    for shots in args.shots:
        acc1, acc5 = run_fewshot(cfg, shots, device, args)
        acc1_list.append(acc1)
        acc5_list.append(acc5)

    # Save summary
    summary = {
        "experiment": "E8_fewshot",
        "backbone":   args.backbone,
        "shots":      args.shots,
        "top1_accs":  acc1_list,
        "top5_accs":  acc5_list,
    }
    log_dir = os.path.join(args.save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    save_results(summary, os.path.join(log_dir, "E8_fewshot_results.json"))

    # Plot curve
    plot_dir = os.path.join(args.save_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_fewshot_curve(
        args.shots, acc1_list, acc5_list,
        save_path=os.path.join(plot_dir, "E8_fewshot_curve.png")
    )

    print(f"\n{'='*60}")
    print("Few-shot Analysis Summary")
    print(f"{'='*60}")
    for shots, acc1, acc5 in zip(args.shots, acc1_list, acc5_list):
        print(f"  {shots:2d} shot(s): Top-1 = {acc1:.2f}%  |  Top-5 = {acc5:.2f}%")


if __name__ == "__main__":
    main()
