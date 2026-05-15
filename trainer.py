"""
src/trainer.py
Two-stage training loop with support for MixUp, CutMix, and dual loss.
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.losses import (DualLoss, mixup_data, mixup_criterion,
                        cutmix_data)


class Trainer:
    """
    Handles two-stage fine-tuning:
      Stage 1 — backbone frozen, only head trained (fast convergence)
      Stage 2 — end-to-end fine-tuning with low LR

    Supports augmentation strategies: baseline, mixup, cutmix, augmix.
    """

    def __init__(self, model, cfg: dict, device: torch.device, exp_name: str):
        self.model    = model.to(device)
        self.cfg      = cfg
        self.device   = device
        self.exp_name = exp_name

        self.save_dir = os.path.join(cfg["output"]["save_dir"],
                                     "checkpoints", exp_name)
        self.log_dir  = os.path.join(cfg["output"]["save_dir"], "logs")
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir,  exist_ok=True)

        self.aug_strategy   = cfg["augmentation"]["strategy"]
        self.mixup_alpha    = cfg["augmentation"]["mixup_alpha"]
        self.cutmix_alpha   = cfg["augmentation"]["cutmix_alpha"]
        self.label_smoothing = cfg["training"]["label_smoothing"]
        self.grad_clip      = cfg["training"]["grad_clip"]
        self.log_interval   = cfg["output"]["log_interval"]

        self.loss_fn = DualLoss(
            num_classes     = cfg["data"]["num_classes"],
            label_smoothing = self.label_smoothing,
            use_triplet     = cfg["loss"]["use_triplet"],
            triplet_lambda  = cfg["loss"]["triplet_lambda"],
            triplet_margin  = cfg["loss"]["triplet_margin"],
        )

        self.scaler = GradScaler()   # Mixed precision for faster training
        self.history = {"train_loss": [], "val_acc1": [], "val_acc5": []}
        self.best_acc1 = 0.0

    # ── Stage setup ──────────────────────────────────────────────────────────

    def _make_optimizer(self, stage: int):
        params = self.model.get_params(stage)
        lr = (self.cfg["training"]["lr_stage1"] if stage == 1
              else self.cfg["training"]["lr_stage2"])
        return torch.optim.AdamW(params, lr=lr,
                                 weight_decay=self.cfg["training"]["weight_decay"])

    def _freeze_backbone(self):
        for param in self.model.backbone.parameters():
            param.requires_grad = False

    def _unfreeze_backbone(self):
        for param in self.model.backbone.parameters():
            param.requires_grad = True

    # ── Training ─────────────────────────────────────────────────────────────

    def _train_one_epoch(self, loader, optimizer, epoch: int):
        self.model.train()
        total_loss = 0.0
        ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

        for batch_idx, (images, labels) in enumerate(
                tqdm(loader, desc=f"  Train Epoch {epoch}", leave=False)):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # ── Apply batch-level augmentation ────────────────────────────
            if self.aug_strategy == "mixup":
                images, y_a, y_b, lam = mixup_data(
                    images, labels, self.mixup_alpha)
                with autocast():
                    logits, embeddings = self.model(images)
                    loss = mixup_criterion(ce_loss_fn, logits, y_a, y_b, lam)

            elif self.aug_strategy == "cutmix":
                images, y_a, y_b, lam = cutmix_data(
                    images, labels, self.cutmix_alpha)
                with autocast():
                    logits, embeddings = self.model(images)
                    loss = mixup_criterion(ce_loss_fn, logits, y_a, y_b, lam)

            else:
                # baseline or augmix — standard loss
                with autocast():
                    logits, embeddings = self.model(images)
                    loss, _, _ = self.loss_fn(logits, embeddings, labels)

            optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(optimizer)
            self.scaler.update()

            total_loss += loss.item()

            if (batch_idx + 1) % self.log_interval == 0:
                avg = total_loss / (batch_idx + 1)
                tqdm.write(f"    [Epoch {epoch} | Batch {batch_idx+1}] "
                           f"Loss: {avg:.4f}")

        return total_loss / len(loader)

    # ── Evaluation ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, loader, split: str = "val"):
        self.model.eval()
        correct1 = correct5 = total = 0

        for images, labels in tqdm(loader, desc=f"  Eval [{split}]", leave=False):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast():
                logits, _ = self.model(images)

            # Top-1
            _, pred1 = logits.max(dim=1)
            correct1 += pred1.eq(labels).sum().item()

            # Top-5
            _, pred5 = logits.topk(5, dim=1, largest=True, sorted=True)
            correct5 += pred5.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

            total += labels.size(0)

        acc1 = 100.0 * correct1 / total
        acc5 = 100.0 * correct5 / total
        return acc1, acc5

    # ── Checkpoint ───────────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, acc1: float, tag: str = ""):
        path = os.path.join(self.save_dir, f"checkpoint_{tag}.pth")
        torch.save({
            "epoch":      epoch,
            "state_dict": self.model.state_dict(),
            "acc1":       acc1,
        }, path)
        print(f"  [Checkpoint] Saved to {path} (Top-1: {acc1:.2f}%)")

    def _save_history(self):
        path = os.path.join(self.log_dir, f"{self.exp_name}_history.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

    # ── Main training loop ───────────────────────────────────────────────────

    def fit(self, train_loader, val_loader):
        tcfg = self.cfg["training"]

        # ── Stage 1: freeze backbone, train head ──────────────────────────
        print(f"\n{'='*60}")
        print(f"Stage 1: Training head only ({tcfg['epochs_stage1']} epochs)")
        print(f"{'='*60}")
        self._freeze_backbone()
        opt1  = self._make_optimizer(stage=1)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1, T_max=tcfg["epochs_stage1"])

        for epoch in range(1, tcfg["epochs_stage1"] + 1):
            t0 = time.time()
            train_loss = self._train_one_epoch(train_loader, opt1, epoch)
            acc1, acc5 = self.evaluate(val_loader, split="val")
            sched1.step()

            print(f"[S1 Ep {epoch:03d}/{tcfg['epochs_stage1']}] "
                  f"Loss: {train_loss:.4f} | "
                  f"Val Top-1: {acc1:.2f}% | Top-5: {acc5:.2f}% | "
                  f"Time: {time.time()-t0:.1f}s")

            self.history["train_loss"].append(train_loss)
            self.history["val_acc1"].append(acc1)
            self.history["val_acc5"].append(acc5)

            if acc1 > self.best_acc1:
                self.best_acc1 = acc1
                self._save_checkpoint(epoch, acc1, tag="best_stage1")

        # ── Stage 2: unfreeze, fine-tune end-to-end ───────────────────────
        print(f"\n{'='*60}")
        print(f"Stage 2: Full fine-tuning ({tcfg['epochs_stage2']} epochs)")
        print(f"{'='*60}")
        self._unfreeze_backbone()
        opt2   = self._make_optimizer(stage=2)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=tcfg["epochs_stage2"])

        for epoch in range(1, tcfg["epochs_stage2"] + 1):
            t0 = time.time()
            train_loss = self._train_one_epoch(train_loader, opt2, epoch)
            acc1, acc5 = self.evaluate(val_loader, split="val")
            sched2.step()

            print(f"[S2 Ep {epoch:03d}/{tcfg['epochs_stage2']}] "
                  f"Loss: {train_loss:.4f} | "
                  f"Val Top-1: {acc1:.2f}% | Top-5: {acc5:.2f}% | "
                  f"Time: {time.time()-t0:.1f}s")

            self.history["train_loss"].append(train_loss)
            self.history["val_acc1"].append(acc1)
            self.history["val_acc5"].append(acc5)

            if acc1 > self.best_acc1:
                self.best_acc1 = acc1
                self._save_checkpoint(epoch, acc1, tag="best")

        self._save_history()
        print(f"\nTraining complete. Best Val Top-1: {self.best_acc1:.2f}%")
        return self.best_acc1
