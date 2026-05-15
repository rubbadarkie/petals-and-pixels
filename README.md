# SC4001 — Flowers 102 Classification
## Project F: Oxford Flowers 102 | Group Project

---

## Project Structure

```
flowers102/
├── configs/
│   ├── base.yaml              # Base hyperparameters (edit here)
│   └── experiments.yaml       # Reference configs for each experiment
├── src/
│   ├── dataset.py             # Data loading, augmentation, few-shot sampling
│   ├── models.py              # ResNet-50, EfficientNetV2-M, ConvNeXt-dilated
│   ├── losses.py              # CE + Triplet loss, MixUp, CutMix utilities
│   ├── trainer.py             # Two-stage training loop
│   └── utils.py               # Config, seeding, plotting, metrics
├── train.py                   # Main training script (E1–E7)
├── fewshot.py                 # Few-shot analysis script (E8)
├── compare_results.py         # Aggregates results and plots comparison chart
├── requirements.txt
└── outputs/
    ├── checkpoints/           # Saved model weights (auto-created)
    ├── logs/                  # JSON result files (auto-created)
    └── plots/                 # Training curves, confusion matrices (auto-created)
```

---

## Setup

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU note:** Make sure you have CUDA-compatible PyTorch installed.
> Visit https://pytorch.org/get-started/locally/ and select your CUDA version.
> Replace the torch line in requirements.txt if needed, e.g.:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

### 3. Dataset
The Oxford Flowers 102 dataset is downloaded automatically by torchvision
on first run into `./data/`. No manual download needed.

---

## Running Experiments

### Quick start — run a preset experiment
```bash
# E1: ResNet-50, baseline augmentation (your first baseline)
python train.py --experiment E1

# E2: EfficientNetV2-M
python train.py --experiment E2

# E3: ConvNeXt-Base with dilated convolutions (novel arch)
python train.py --experiment E3

# E4–E6: Augmentation ablations (MixUp, CutMix, AugMix)
python train.py --experiment E4
python train.py --experiment E5
python train.py --experiment E6

# E7: Best backbone + dual loss (CE + Triplet) — main contribution
python train.py --experiment E7

# E8: Few-shot analysis (1, 3, 5, 10 shots per class)
python fewshot.py
```

### Custom run (override any setting)
```bash
python train.py \
    --backbone efficientnetv2_m \
    --augmentation mixup \
    --use_triplet \
    --triplet_lambda 0.5 \
    --epochs_stage1 5 \
    --epochs_stage2 20 \
    --batch_size 16          # Use 16 if GPU VRAM < 8GB
```

### Aggregate and compare all results
```bash
python compare_results.py
```
Prints a summary table and saves `outputs/plots/experiment_comparison.png`.

---

## Outputs

After each experiment, you get:
- `outputs/checkpoints/<exp_name>/checkpoint_best.pth` — best model weights
- `outputs/logs/<exp_name>_history.json` — per-epoch loss and accuracy
- `outputs/logs/<exp_name>_results.json` — final test Top-1/Top-5
- `outputs/plots/<exp_name>_history.png` — training curves
- `outputs/plots/<exp_name>_confusion.png` — 102x102 confusion matrix

---

## Adjusting for Your Hardware

| GPU VRAM | Recommended batch_size | Notes |
|----------|------------------------|-------|
| 4GB      | 8                      | May need `--backbone resnet50` only |
| 8GB      | 16                     | All backbones work |
| 16GB+    | 32 (default)           | Full speed |

Edit `configs/base.yaml` to change defaults, or pass `--batch_size` as CLI arg.

### Google Colab tips
- Mount Google Drive and set `--data_root /content/drive/MyDrive/flowers102_data`
  to avoid re-downloading 330MB each session.
- Set `--save_dir /content/drive/MyDrive/flowers102_outputs` so checkpoints
  survive session resets.

---

## Spec Requirements Fulfilled

| Task (Spec) | Where in Code |
|---|---|
| Task 1: Modified architecture (dilated conv) | `src/models.py` → `build_convnext_base_dilated()` |
| Task 2: Few-shot analysis | `fewshot.py` |
| Task 3: MixUp augmentation | `src/losses.py` → `mixup_data()`, `src/trainer.py` |
| Task 4: Triplet loss | `src/losses.py` → `DualLoss` |

---

## Citation / References

- Nilsback & Zisserman (2008), "Automated flower classification over a large number of classes"
- Zhang et al. (2018), "mixup: Beyond Empirical Risk Minimization"
- Yun et al. (2019), "CutMix: Training Strategy that Suppresses Information over-reliance"
- Schroff et al. (2015), "FaceNet: A Unified Embedding for Face Recognition and Clustering"
