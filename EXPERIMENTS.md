# Experiments

## Goal (paper alignment)

Alignment target: **He et al., “Deep Residual Learning for Image Recognition” (CVPR 2016)**. The core comparison is **same depth, same training recipe**: **plain (stacked) nets vs residual nets**, with deeper plain nets often **worse** on error, while ResNets scale better.

## Architecture presets (`model/net.config`)

- **`backbone_preset": "cifar10"`** (default): **CIFAR-style** thin nets — 3×3 stem, three stages, depth **6n+2** (e.g. 20, 32, 110). Implemented in `model/cifar_models.py`.
- **`backbone_preset": "imagenet"`**: **ImageNet-style** stem (7×7 + max pool, four stages), depths **18 / 34 / 50 / 101 / 152**. Implemented in `model/PlainNet.py` and `model/Resnet.py`. Use this when you add ImageNet training (new dataloader, 224×224 inputs).

## What you asked for in this repo

1. Compare **plain vs residual** at **matching depths** — train `train_plainnet.py` / `train_resnet.py` with the same `--layers` and settings from `net.config`.

## How to run the core comparison

- **PlainNet (local):** `python scripts/data/plainnet_experiment.py --all` (runs depths **20** and **32** by default for the CIFAR preset).
- **PlainNet (Modal — deploy):** `python scripts/data/plainnet_experiment.py --deploy` then POST to the train URL, or `python scripts/data/train_plainnet.py --layers 20` without `--local`.
- **ResNet:** `python scripts/data/resnet_experiment.py --all`
- **Evaluate:** `python scripts/data/evaluate.py --architecture plainnet --layers 20` (must match `backbone_preset` and trained checkpoint).

## Checkpoints and resume

Each training run writes:

- **`{model_name}_checkpoint_last.pt`** — full training state.
- **`{model_name}_checkpoint_best.pt`** — depends on **`checkpoint_best_mode`** in `net.config` (e.g. **`last_epoch`** = final epoch for paper-style defaults; **`best_monitor`** = best monitored split when using a val holdout).
- **`{model_name}_metadata.json`** — summary metrics (includes `backbone_preset`).

Resume:

```bash
python scripts/data/train_plainnet.py --layers 32 --epochs 40 --local \
  --resume results/plainnet/plainnet32_checkpoint_last.pt
```

On Modal (single-depth apps), checkpoints live at the volume root **`/results/`** (e.g. `plainnet32_checkpoint_last.pt`), not under a `plainnet/` subfolder—use that path in `"resume_path"`.

Optional: `--checkpoint-every-epoch` saves extra `*_weights_epoch{N}.pt` files.

## Side-by-side curves

Training writes **`{model}_loss_curve.png`**, **`{model}_error_curve.png`** (validation top-1 error %), **`{model}_lr_curve.png`** under `results/plainnet/` or `results/resnet/`.

See **README.md** for the full experiment matrix and paper comparison.
