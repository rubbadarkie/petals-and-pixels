"""
src/losses.py
Loss functions: Label-Smoothed Cross Entropy + Online Hard Triplet Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_metric_learning import losses as pml_losses
from pytorch_metric_learning import miners


class DualLoss(nn.Module):
    """
    Combined Cross Entropy (with label smoothing) + Triplet Loss.

    Total loss = CE_loss + lambda_triplet * triplet_loss

    When use_triplet=False, only CE loss is computed (faster, used in E1-E6).
    """
    def __init__(self, num_classes: int, label_smoothing: float = 0.1,
                 use_triplet: bool = False, triplet_lambda: float = 0.5,
                 triplet_margin: float = 0.3):
        super().__init__()
        self.use_triplet      = use_triplet
        self.triplet_lambda   = triplet_lambda

        # Label-smoothed CE — built into PyTorch since 1.10
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        if use_triplet:
            # Online hard mining: finds hardest positive and hardest negative
            # per anchor within the batch — more informative than random triplets
            self.miner        = miners.MultiSimilarityMiner(epsilon=0.1)
            self.triplet_loss = pml_losses.TripletMarginLoss(
                margin=triplet_margin,
                swap=True,                      # Use distance swap trick
                smooth_loss=False,
            )

    def forward(self, logits: torch.Tensor, embeddings: torch.Tensor,
                targets: torch.Tensor):
        """
        Args:
            logits:     (B, num_classes) — raw class scores
            embeddings: (B, embedding_dim) — L2-normalised embedding vectors
            targets:    (B,) — integer class labels (not one-hot)

        Returns:
            total_loss, ce_loss_val, triplet_loss_val
        """
        ce = self.ce_loss(logits, targets)

        if self.use_triplet:
            # L2-normalise embeddings before metric learning
            emb_norm = F.normalize(embeddings, p=2, dim=1)
            hard_pairs = self.miner(emb_norm, targets)
            tri = self.triplet_loss(emb_norm, targets, hard_pairs)
            total = ce + self.triplet_lambda * tri
            return total, ce.detach(), tri.detach()
        else:
            return ce, ce.detach(), torch.tensor(0.0)


# ── MixUp and CutMix utilities ────────────────────────────────────────────────

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """
    Applies MixUp augmentation to a batch.
    Returns mixed inputs, pair of targets, and mixing coefficient lambda.
    Reference: Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018
    """
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, logits, y_a, y_b, lam):
    """Cross entropy loss for MixUp: λ·CE(y_a) + (1-λ)·CE(y_b)."""
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    """
    Applies CutMix augmentation to a batch.
    Reference: Yun et al., "CutMix: Training Strategy using...", ICCV 2019
    """
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1.0

    batch_size, _, H, W = x.size()
    index = torch.randperm(batch_size, device=x.device)

    # Sample bounding box
    cut_ratio = (1.0 - lam) ** 0.5
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)
    cx = torch.randint(W, (1,)).item()
    cy = torch.randint(H, (1,)).item()
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, W)
    y2 = min(cy + cut_h // 2, H)

    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    # Recompute lambda based on actual patch size
    lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam
