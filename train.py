"""
train.py
Main entry point for running a single experiment.

Usage:
    python train.py --experiment E1   # Run experiment E1 (ResNet-50 baseline)
    python train.py --experiment E7   # Run dual-loss experiment
    python train.py --experiment E8   # Run few-shot analysis
    python train.py --backbone resnet50 --augmentation mixup --use_triplet  # Custom

Run `python train.py --help` for all options.
"""

import argparse
import os
import json

import torch

from src.dataset import build_dataloaders
from src.models import build_model
from src.trainer import Trainer
from src.utils import (load_config, set_seed, get_device,
                       compute_full_metrics, plot_training_history,
                       plot_confusion_matrix, save_results)


# ── Experiment presets ───────────────────────────────────────────────────────
EXPERIMENT_PRESETS = {
    "E1": {
        "model": {"backbone": "resnet50"},
        "augmentation": {"strategy": "baseline"},
        "loss": {"use_triplet": False},
        "output": {"experiment_name": "E1_resnet50_baseline"},
    },
    "E2": {
        "model": {"backbone": "efficientnetv2_m"},
        "augmentation": {"strategy": "baseline"},
        "loss": {"use_triplet": False},
        "output": {"experiment_name": "E2_efficientnetv2m_baseline"},
    },
    "E3": {
        "model": {"backbone": "convnext_base_dilated"},
        "augmentation": {"strategy": "baseline"},
        "loss": {"use_triplet": False},
        "output": {"experiment_name": "E3_convnext_dilated_baseline"},
    },
    "E4": {
        "model": {"backbone": "resnet50"},
        "augmentation": {"strategy": "mixup"},
        "loss": {"use_triplet": False},
        "output": {"experiment_name": "E4_resnet50_mixup"},
    },
    "E5": {
        "model": {"backbone": "resnet50"},
        "augmentation": {"strategy": "cutmix"},
        "loss": {"use_triplet": False},
        "output": {"experiment_name": "E5_resnet50_cutmix"},
    },
    "E6": {
        "model": {"backbone": "resnet50"},
        "augmentation": {"strategy": "augmix"},
        "loss": {"use_triplet": False},
        "output": {"experiment_name": "E6_resnet50_augmix"},
    },
    "E7": {
        "model": {"backbone": "efficientnetv2_m"},
        "augmentation": {"strategy": "mixup"},
        "loss": {"use_triplet": True},
        "output": {"experiment_name": "E7_dual_loss"},
    },
    # E8 (few-shot) is handled separately in fewshot.py
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="SC4001 Flowers102 Training Script")
    parser.add_argument("--experiment", type=str, choices=list(EXPERIMENT_PRESETS.keys()),
                        help="Use a preset experiment config (E1–E7)")
    parser.add_argument("--backbone", type=str,
                        choices=["resnet50", "efficientnetv2_m", "convnext_base_dilated"],
                        help="Override backbone")
    parser.add_argument("--augmentation", type=str,
                        choices=["baseline", "mixup", "cutmix", "augmix"],
                        help="Override augmentation strategy")
    parser.add_argument("--use_triplet", action="store_true",
                        help="Enable triplet loss")
    parser.add_argument("--triplet_lambda", type=float, default=0.5)
    parser.add_argument("--config", type=str, default="configs/base.yaml",
                        help="Path to base config YAML")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--save_dir", type=str, default="./outputs")
    parser.add_argument("--epochs_stage1", type=int, default=None)
    parser.add_argument("--epochs_stage2", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    cfg = load_config(args.config)

    # Apply experiment preset
    if args.experiment:
        preset = EXPERIMENT_PRESETS[args.experiment]
        from src.utils import _deep_merge
        cfg = _deep_merge(cfg, preset)
        print(f"[Config] Loaded preset: {args.experiment}")

    # Apply CLI overrides
    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    if args.augmentation:
        cfg["augmentation"]["strategy"] = args.augmentation
    if args.use_triplet:
        cfg["loss"]["use_triplet"] = True
        cfg["loss"]["triplet_lambda"] = args.triplet_lambda
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.save_dir:
        cfg["output"]["save_dir"] = args.save_dir
    if args.epochs_stage1:
        cfg["training"]["epochs_stage1"] = args.epochs_stage1
    if args.epochs_stage2:
        cfg["training"]["epochs_stage2"] = args.epochs_stage2
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size

    exp_name = cfg["output"].get("experiment_name",
                                  f"{cfg['model']['backbone']}_{cfg['augmentation']['strategy']}")

    print(f"\n{'='*60}")
    print(f"Experiment: {exp_name}")
    print(f"Backbone:   {cfg['model']['backbone']}")
    print(f"Aug:        {cfg['augmentation']['strategy']}")
    print(f"Triplet:    {cfg['loss']['use_triplet']}")
    print(f"{'='*60}\n")

    # ── Setup ────────────────────────────────────────────────────────────────
    set_seed(cfg["training"]["seed"])
    device = get_device()

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = build_dataloaders(
        cfg, strategy=cfg["augmentation"]["strategy"])

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Model] Parameters: {n_params:.1f}M")

    # ── Train ────────────────────────────────────────────────────────────────
    trainer = Trainer(model, cfg, device, exp_name)
    best_val_acc1 = trainer.fit(train_loader, val_loader)

    # ── Final test evaluation ─────────────────────────────────────────────────
    print("\n[Final Test Evaluation]")
    # Load best checkpoint
    ckpt_path = os.path.join(cfg["output"]["save_dir"],
                              "checkpoints", exp_name, "checkpoint_best.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        print(f"  Loaded best checkpoint (epoch {ckpt['epoch']})")

    test_acc1, test_acc5, preds, labels = compute_full_metrics(
        model, test_loader, device)
    print(f"  Test Top-1: {test_acc1:.2f}% | Top-5: {test_acc5:.2f}%")

    # ── Save outputs ─────────────────────────────────────────────────────────
    plot_dir = os.path.join(cfg["output"]["save_dir"], "plots")
    os.makedirs(plot_dir, exist_ok=True)

    plot_training_history(
        trainer.history,
        save_path=os.path.join(plot_dir, f"{exp_name}_history.png"),
        title=exp_name
    )
    plot_confusion_matrix(
        preds, labels,
        save_path=os.path.join(plot_dir, f"{exp_name}_confusion.png"),
        title=exp_name
    )

    results = {
        "experiment":   exp_name,
        "backbone":     cfg["model"]["backbone"],
        "augmentation": cfg["augmentation"]["strategy"],
        "use_triplet":  cfg["loss"]["use_triplet"],
        "best_val_acc1": best_val_acc1,
        "test_acc1":    test_acc1,
        "test_acc5":    test_acc5,
    }
    save_results(results,
                 os.path.join(cfg["output"]["save_dir"],
                              "logs", f"{exp_name}_results.json"))
    print(f"\nDone! Results saved to outputs/logs/{exp_name}_results.json")


if __name__ == "__main__":
    main()
