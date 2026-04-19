# ResNet Replication — CIFAR-10

Reproduction of the CIFAR-10 experiments from:

> He *et al.*, "Deep Residual Learning for Image Recognition," CVPR 2016 ([arXiv:1512.03385](https://arxiv.org/abs/1512.03385))

This repository trains **PlainNet** (stacked convolutions, no shortcuts) and **ResNet** (identical topology with residual shortcuts) on CIFAR-10, using the paper's **6n + 2** depth family (depths 20, 32, …). See `REPORT.md` for the full replication writeup.
https://github.com/Chelsea-Owusu-Pokuaah/resnet-replication.git
---

## Repository Layout

```
resnet-replication/
├── model/
│   ├── net.config           # Single source of truth for all hyperparameters
│   ├── BasicBlock.py        # BasicBlock and Bottleneck (plain/residual flag)
│   ├── cifar_models.py      # CifarPlainNet / CifarResNet  (backbone_preset: cifar10)
│   ├── PlainNet.py          # ImageNet-style PlainNet      (backbone_preset: imagenet)
│   └── Resnet.py            # ImageNet-style ResNet        (backbone_preset: imagenet)
├── scripts/data/
│   ├── train_plainnet.py    # Train one PlainNet depth
│   ├── train_resnet.py      # Train one ResNet depth
│   ├── plainnet_experiment.py  # Train depths 20 & 32 in sequence
│   ├── resnet_experiment.py
│   ├── evaluate.py          # Evaluate a checkpoint on CIFAR-10 test set
│   ├── plot_curves.py       # (stub) matplotlib entry point
│   ├── cifar_trainer.py     # Core training loop
│   ├── training_utils.py    # Augmentation, normalization, plotting helpers
│   ├── modal_plainnet_app.py   # Modal app — one depth per request
│   ├── modal_resnet_app.py
│   └── modal_all_app.py     # Modal app — all depths in one job
├── modal_results/           # Pre-computed metadata + curves from our runs
│   ├── plainnet-results/
│   └── resnet-results/
├── REPORT.md                # Replication report (ICS 555)
├── EXPERIMENTS.md           # Supplementary experiment notes
└── requirements.txt
```

---

## 1  Setup

### 1.1  Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install PyTorch with your hardware target from [pytorch.org](https://pytorch.org) (CUDA recommended; CPU works but is slow for 164 epochs).

### 1.2  CIFAR-10 data

CIFAR-10 downloads automatically on first training run. To download in advance:

```bash
python scripts/data/download_cifar10.py          # saves to ./data/ by default
# or set a custom root:
export CIFAR10_DATA_ROOT=/path/to/cifar10
```

### 1.3  (Optional) Modal setup

[Modal](https://modal.com) is used to run training on cloud GPUs (A10G). If you want to reproduce the remote runs:

```bash
pip install modal
modal setup          # authenticate with your Modal account
```

---

## 2  Training

All hyperparameters are read from `model/net.config`. Do not pass `--epochs`, `--learning-rate`, or `--batch-size` unless you want to override the paper defaults (164 epochs, LR 0.1, batch 128, MultiStepLR at epochs 81 & 122).

### 2.1  Local training (single depth)

```bash
# PlainNet depth 20
python scripts/data/train_plainnet.py --layers 20 --local

# ResNet depth 20
python scripts/data/train_resnet.py --layers 20 --local

# PlainNet depth 32
python scripts/data/train_plainnet.py --layers 32 --local

# ResNet depth 32
python scripts/data/train_resnet.py --layers 32 --local
```

Checkpoints and curves are written to `results/plainnet/` or `results/resnet/`.

### 2.2  Local training (depths 20 and 32 in sequence)

```bash
python scripts/data/plainnet_experiment.py --all --local
python scripts/data/resnet_experiment.py   --all --local
```

### 2.3  Remote training on Modal (recommended for full 164-epoch runs)

```bash
# Deploy the all-in-one app
modal deploy scripts/data/modal_all_app.py

# Train all CIFAR depths (20, 32, 44, 56, 110) — skips depths already trained
modal run scripts/data/modal_all_app.py::main

# Force retrain even if checkpoints exist
modal run scripts/data/modal_all_app.py::main --force-retrain
```

Results land in the Modal volume and are exported to `modal_results/`.

### 2.4  Resume an interrupted run

```bash
python scripts/data/train_plainnet.py --layers 32 --local \
  --resume results/plainnet/plainnet32_checkpoint_last.pt
```

---

## 3  Evaluation

Evaluate any trained checkpoint on the CIFAR-10 test set. The architecture and `backbone_preset` must match what was used during training (controlled by `model/net.config`).

```bash
# Evaluate the best checkpoint (last epoch under paper defaults)
python scripts/data/evaluate.py --architecture plainnet --layers 20
python scripts/data/evaluate.py --architecture resnet   --layers 20
python scripts/data/evaluate.py --architecture plainnet --layers 32
python scripts/data/evaluate.py --architecture resnet   --layers 32

# Evaluate a specific checkpoint file
python scripts/data/evaluate.py --architecture resnet --layers 20 \
  --checkpoint results/resnet/resnet20_checkpoint_best.pt

# Write results to JSON
python scripts/data/evaluate.py --architecture resnet --layers 32 \
  --json-out eval_out/resnet32_eval.json
```

Output printed to stdout:

```
[Eval] resnet20 test accuracy: 91.57% | test top-1 error: 8.43% | test loss: 0.3442
```

---

## 4  Generating Report Tables and Figures

The report (`REPORT.md`) contains one table and references training curves. This section explains exactly how to reproduce each.

### 4.1  Table 1 — CIFAR-10 test error (paper vs. ours)

The "Ours" column values come directly from the `final_top1_error_pct` field in each model's `*_metadata.json`. To print all four values at once:

```bash
python - <<'EOF'
import json, pathlib

models = [
    ("plainnet", 20, "modal_results/plainnet-results/plainnet20_metadata.json"),
    ("plainnet", 32, "modal_results/plainnet-results/plainnet32_metadata.json"),
    ("resnet",   20, "modal_results/resnet-results/resnet20_metadata.json"),
    ("resnet",   32, "modal_results/resnet-results/resnet32_metadata.json"),
]

print(f"{'Architecture':<12} {'Depth':>5} {'Params':>8} {'Error (%)':>10}")
print("-" * 42)
for arch, depth, path in models:
    m = json.loads(pathlib.Path(path).read_text())
    print(f"{arch:<12} {depth:>5} {m['total_parameters']:>8,}  {m['final_top1_error_pct']:>9.2f}")
EOF
```

Expected output (matches Table 1 in `REPORT.md`):

```
Architecture  Depth   Params  Error (%)
------------------------------------------
plainnet         20  273,242       9.70
plainnet         32  468,122       9.89
resnet           20  273,242       8.43
resnet           32  468,122       7.68
```

### 4.2  Training curves (loss, error, learning rate)

Curves are written automatically at the end of each training run alongside the checkpoints. The pre-computed curves from our runs are in `modal_results/`:

```
modal_results/plainnet-results/plainnet20_loss_curve.png
modal_results/plainnet-results/plainnet20_error_curve.png
modal_results/plainnet-results/plainnet20_lr_curve.png
modal_results/plainnet-results/plainnet32_loss_curve.png
modal_results/plainnet-results/plainnet32_error_curve.png
...
modal_results/resnet-results/resnet20_loss_curve.png
modal_results/resnet-results/resnet20_error_curve.png
...
```

If you retrain locally, equivalent PNGs are written to `results/plainnet/` and `results/resnet/` with the same naming scheme.

To regenerate all four sets of curves from scratch after training locally:

```bash
# Each train invocation writes its own curves; run all four models:
python scripts/data/plainnet_experiment.py --all --local
python scripts/data/resnet_experiment.py   --all --local
# Curves appear in results/plainnet/ and results/resnet/
```

---

## 5  Training Recipe (paper defaults)

| Setting | Value |
|:--------|:------|
| Dataset | CIFAR-10, all 50,000 train images |
| Augmentation | RandomCrop(32, pad=4), RandomHorizontalFlip |
| Normalization | mean (0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010) |
| Optimizer | SGD, momentum 0.9, Nesterov |
| Weight decay | 1 × 10⁻⁴ |
| Initial LR | 0.1 |
| LR schedule | ÷10 at epochs 81 and 122 |
| Epochs | 164 |
| Batch size | 128 |
| Initialization | Kaiming normal (conv), 1/0 (BN) |
| Checkpoint saved | Last epoch (no early stopping) |

All values live in `model/net.config` and are the single source of truth for both training and evaluation.

---

## 6  Paper vs. This Repo

| Topic | He et al. (CIFAR) | This repo |
|:------|:-----------------:|:---------:|
| Architecture | 3×3 stem, 3 stages, 6n+2 depths | `CifarResNet` / `CifarPlainNet` — identical |
| Training schedule | ~164 epochs, same LR milestones | Matches (`model/net.config`) |
| Optimizer | SGD + momentum + WD | Matches; **Nesterov added** (unspecified in paper) |
| Data split | Full 50k train, test reported once | Full 50k train; test monitored each epoch for curves |
| Shortcut type | Option A or B (ambiguous) | 1×1 projection (Option B) |
| Seeds | Multiple (mean ± std) | Single seed (42) |
| CIFAR-100 / ImageNet | In paper | Not implemented |

---

## 7  Key Results (Report Table 1)

| Architecture | Depth | Paper error (%) | Ours error (%) |
|:-------------|:-----:|:---------------:|:--------------:|
| PlainNet | 20 | ≈ 8.82 (Fig. 6) | 9.70 |
| PlainNet | 32 | N/R | 9.89 |
| ResNet | 20 | 8.75 | **8.43** |
| ResNet | 32 | 7.51 | **7.68** |

PlainNet-32 is worse than PlainNet-20 (degradation confirmed). ResNet-32 is better than ResNet-20 (residual scaling confirmed).

---

## References

K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
