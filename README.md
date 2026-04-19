# ResNet replication (CIFAR-10)

This repository trains **PlainNet** (stacked convolutional blocks **without** residual shortcuts) and **ResNet** (same topology **with** shortcuts) on **CIFAR-10**, so you can compare depth scaling and optimization behavior. The main scientific reference is:

> He *et al.*, “Deep Residual Learning for Image Recognition,” CVPR 2016 ([arXiv:1512.03385](https://arxiv.org/abs/1512.03385)).

Use this document to see **which experiments the code is built to run** and **what differs from the paper’s CIFAR experiments**, so you can spot gaps before drawing “we reproduced Table X” conclusions.

---

## Backbone presets (`model/net.config`)

Training and evaluation choose the network **stem and stage layout** from **`backbone_preset`**:

| `backbone_preset` | Use case | Depths (`--layers`) | Implementation |
| --- | --- | --- | --- |
| **`cifar10`** (default) | CIFAR-10/100-style small images, matches the paper’s **thin** ResNet story | **6n + 2** (e.g. **20, 32, 44, 56, 110**) | `model/cifar_models.py` — 3×3 stem, **three** stages, BasicBlock only |
| **`imagenet`** | ImageNet-style macro (for future ImageNet training or ablations on CIFAR with a large stem) | **18, 34, 50, 101, 152** | `model/PlainNet.py`, `model/Resnet.py` — 7×7 stem, max pool, **four** stages |

- **Switching for ImageNet later:** set `"backbone_preset": "imagenet"` and keep per-depth stage counts under keys `imagenet_plainnet18`, `imagenet_resnet34`, … (legacy keys `plainnet18` / `resnet34` still work as fallbacks). Add an ImageNet **data loader** and input size **224×224** in a new script; the backbone modules are already isolated under the **`imagenet`** preset.

- **`num_classes`:** read from `net.config` (default **10**). The CIFAR-10 training loop currently requires `num_classes=10` until CIFAR-100 loading is wired.

---

## Experiments this repo is set up to run

### Core comparison (paper theme)

| Idea | In code |
| --- | --- |
| Same depth, same training pipeline, **plain vs residual** | Plain blocks use `residual=False`; ResNet blocks use `residual=True` (`BasicBlock` / `Bottleneck` in `model/BasicBlock.py`). |
| CIFAR depths (default preset) | **6n + 2** layers (e.g. 20 = n=3 per stage, 110 = n=18), selected via `--layers`. |
| Both families at each depth | Run `train_plainnet.py` and `train_resnet.py` with the same `--layers` (and same hyperparameters) for a controlled comparison. |

### Suggested experiment matrix (default **cifar10** preset)

| Architecture | Depths to train | Purpose |
| --- | --- | --- |
| PlainNet | e.g. **20, 32, 44, 56, 110** | Plain nets degrading with depth; compare to ResNet at the same **6n+2** depth. |
| ResNet | same | Residuals scaling more reliably. |

**Note:** `plainnet_experiment.py` / `resnet_experiment.py` with **`--all`** runs **20 and 32** by default. For more depths, pass `--layers 44 56 110`, or use Modal **`modal_all_app.py`**, which defaults to **20, 32, 44, 56, 110** when `backbone_preset` is CIFAR-style.

### Modal / automation endpoints (optional)

After `modal deploy scripts/data/modal_plainnet_app.py` (and similarly `modal_resnet_app.py`, `modal_all_app.py`):

| App | Role |
| --- | --- |
| `modal_plainnet_app.py` | Train / evaluate one PlainNet depth per request. |
| `modal_resnet_app.py` | Train / evaluate one ResNet depth per request. |
| `modal_all_app.py` | **Train-all** or **evaluate-all** over depths (defaults follow `net.config`); train-all can **skip** depths that already have `*_metadata.json` unless `force_retrain` is set. |

---

## Training recipe (defaults from `model/net.config`)

CLI flags **omit** `epochs` / `--batch-size` / `--learning-rate` to use **`net.config`** (single source of truth). With **`paper_cifar10_replication`**-style defaults (current `net.config`):

| Item | Default (paper-style CIFAR-10) |
| --- | --- |
| Train data | **All 50,000** CIFAR-10 training images (no random train/val split). |
| Per-epoch curves | **Test-set** loss / accuracy / top-1 error **each epoch** (matches common **Figure**-style plots in the paper; for strict “no test peeking” you would only evaluate test once—change `per_epoch_monitor` / `holdout_val_fraction` in `net.config`). |
| Optimizer | SGD, **momentum 0.9**, **Nesterov** (`sgd_nesterov`), weight decay **1e-4**. |
| Learning rate | Initial **0.1**; `MultiStepLR` multiply by **0.1** at epochs **81** and **122**. |
| Epochs | **164**; batch size **128**. |
| `checkpoint_best.pt` | Same weights as **last epoch** (`checkpoint_best_mode: last_epoch`)—**no** early stopping on test accuracy. |
| Final report | **`final_test_*`** in metadata = one more full pass on the test set after training (should match the last epoch’s monitored test metrics up to numerical noise). |

**Quick dev runs:** lower **`epochs`** (and matching **`scheduler_milestones`**) in `net.config`, or pass `--epochs 20` etc. on the CLI. You can set **`paper_cifar10_replication`** to `false` as a reminder that you are not in the long paper schedule; hyperparameters are still whatever you set explicitly in `net.config` / CLI (that flag is not auto-magic).

---

## Outputs (artifacts per run)

Under `results/plainnet/` or `results/resnet/` (or Modal `/results` on the volume), each `{plainnet|resnet}{N}` run typically produces:

| File | Contents |
| --- | --- |
| `{name}_checkpoint_last.pt` | Full training state for resume. |
| `{name}_checkpoint_best.pt` | Under paper defaults: **final epoch** (same as last). With a val split + `best_monitor`, best val epoch. |
| `{name}_metadata.json` | `per_epoch_monitor`, `checkpoint_best_mode`, `best_monitor_*`, `final_test_*`, `train_config`, etc. |
| `{name}_loss_curve.png` | Train vs **monitor** split loss (test under paper defaults). |
| `{name}_error_curve.png` | **Monitor** split top-1 error (%). |
| `{name}_lr_curve.png` | Learning rate per epoch. |

---

## How to run (short)

```bash
# PlainNet, CIFAR-style depth 20 (default backbone_preset in net.config)
python scripts/data/train_plainnet.py --layers 20 --local

# ResNet, same depth
python scripts/data/train_resnet.py --layers 20 --local

# Helper: runs depths 20 and 32
python scripts/data/plainnet_experiment.py --all --local

# Evaluate (must match net.config backbone_preset and trained depth)
python scripts/data/evaluate.py --architecture plainnet --layers 20
```

Modal: deploy `scripts/data/modal_plainnet_app.py` / `modal_resnet_app.py` and `POST` to their HTTPS train/eval URLs if you use those apps. For **all depths in one job** (no extra web endpoints), use `modal deploy scripts/data/modal_all_app.py` then `modal run scripts/data/modal_all_app.py::main` (see that file’s docstring).

---

## Paper (He et al.) vs this repo — what matches, what’s missing

The ResNet paper reports **ImageNet** and **CIFAR-10/100** results. For **CIFAR**, the paper uses **thin** networks with a **3×3** first layer and **three** stages; total depth is **6n + 2** (e.g. **20 … 110**). **This repo’s default** (`backbone_preset: "cifar10"`) follows that **CIFAR macro**, implemented in `model/cifar_models.py`.

| Topic | Paper (CIFAR-focused) | This repo (default) |
| --- | --- | --- |
| CIFAR macro | 3×3 stem, three stages, **6n+2** depths | **`CifarResNet` / `CifarPlainNet`**, same depth formula |
| ImageNet macro | 7×7 stem, four stages, ResNet-18/34/50/… | Available via **`backbone_preset: "imagenet"`** (`model/Resnet.py`, `PlainNet.py`) |
| Training length | CIFAR often **~164 epochs** | **`model/net.config`** sets **164** by default (see `epochs`); override via CLI or config |
| Weight decay / LR | Tuned in paper | Defaults in `net.config` — not claimed to match every table |
| Data protocol | Train only on train; report test without tuning on test | With **`holdout_val_fraction: 0`** (current default): **full 50k train**, **test** monitored each epoch per `per_epoch_monitor`; optional val split if you raise `holdout_val_fraction` |
| CIFAR-100, ImageNet datasets | In paper | **ImageNet training** not wired; use **imagenet** preset + new loader when you add it |

### Practical “missing” checklist if your goal is “like the paper’s CIFAR figures”

1. **Long schedule** (e.g. 164 epochs) and LR schedule matched to that length.  
2. **Full training-set protocol** (no 80/20 sub-split) if you want to match some published protocols exactly.  
3. **CIFAR-100** and/or **ImageNet** data pipelines if you need those rows.  
4. **Multiple seeds** for mean ± std.

---

## See also

- `EXPERIMENTS.md` — supplementary notes.  
- `model/net.config` — `backbone_preset`, `num_classes`, scheduler, and ImageNet stage keys.

If you change presets or datasets, update this README so it stays the single place you compare against the paper.
