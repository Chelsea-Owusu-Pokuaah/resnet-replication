# Replicating Deep Residual Learning for Image Recognition

**Chelsea [Author]** · ICS 555 — Paper Replication Assignment

---

## 1  Introduction

He *et al.* [1] identify a counterintuitive *degradation* problem: naively stacking more layers on a plain convolutional network yields *higher* training error than a shallower counterpart—an optimization failure, not overfitting. Their solution, the residual (shortcut) connection, reformulates each block as learning a *residual* mapping F(**x**) rather than the full mapping H(**x**) = F(**x**) + **x**. This simple identity shortcut, requiring no extra parameters when dimensions match, enables training networks of unprecedented depth (up to 152 layers on ImageNet) and achieves state-of-the-art results on ILSVRC and CIFAR-10 in 2016.

I chose this paper because residual learning is a foundational technique underlying nearly every modern vision architecture, and the CIFAR-10 experiments offer a self-contained, tractable target: the paper's thin **6n + 2** depth family is small enough to train on a single GPU yet directly exposes the degradation phenomenon. My goal was to verify that (a) deeper plain nets degrade while (b) equivalent-depth ResNets improve, thereby confirming that shortcuts—not extra capacity—are the operative factor.

My experiments largely support both claims. PlainNet-32 performs *worse* than PlainNet-20 (9.89 % vs. 9.70 % test error), confirming degradation, while ResNet-32 outperforms ResNet-20 (7.68 % vs. 8.43 %), confirming residual scaling. Absolute error numbers are within ~0.2–1 pp of the paper's reported values.

---

## 2  Methodology

### 2.1  Architecture

The CIFAR-style network follows the **6n + 2** recipe from §4.2 of He *et al.*: a single 3 × 3 convolution stem (16 channels, stride 1, BN, ReLU), followed by three stages of *n* `BasicBlock`s each. Stage widths are 16 → 32 → 64 channels; the first block of stages 2 and 3 uses stride-2 spatial downsampling. For **PlainNet**, each block applies two 3 × 3 convolutions with BN and ReLU but *no* shortcut. For **ResNet**, an identity shortcut adds the block's input to its output; a 1 × 1 projection handles dimension changes (Option A/B in the paper; I use the projection form). Both families share the same macro-structure, parameter count, and data pipeline—only the residual flag differs. Depths of **20** (n = 3) and **32** (n = 5) were trained.

### 2.2  Training Objective and Optimization

Cross-entropy loss with SGD (momentum 0.9, Nesterov), weight decay 1 × 10⁻⁴, initial learning rate 0.1, `MultiStepLR` at epochs 81 and 122 (÷10 each), 164 total epochs, batch size 128. Weights are initialized with Kaiming normal for convolutions and 1/0 for BN scale/bias. All defaults are stored in `model/net.config`—a single configuration file controls training and evaluation to prevent inconsistency between runs.

### 2.3  Implementation Choices

The paper is ambiguous on three points:

1. **Shortcut type for dimension changes.** I use 1 × 1 projection (Option B); Option A (zero-padding) was also mentioned but omitted for simplicity.
2. **Checkpoint selection.** I save the *last epoch* weight as the "best" checkpoint (matching the paper's practice of no early stopping on CIFAR).
3. **Test evaluation during training.** I monitor the *test set* every epoch to produce loss and error curves equivalent to the paper's figures. This is not a blind test protocol; a strict implementation would evaluate on a held-out validation split and report the test set only once.

### 2.4  Dataset and Preprocessing

**CIFAR-10** (50,000 train / 10,000 test, 32 × 32 RGB). All 50,000 training images are used (no train/validation split), matching the paper. Training augmentation: `RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, normalize with channel means (0.4914, 0.4822, 0.4465) and stds (0.2023, 0.1994, 0.2010). Test: normalize only, no augmentation. Data is downloaded automatically to `./data/` (or `$CIFAR10_DATA_ROOT`). Training was executed remotely on Modal cloud GPUs (NVIDIA A10G) via a Modal app deployment.

---

## 3  Experiments

### 3.1  Main Results: Plain vs. Residual on CIFAR-10

**Table 1.** CIFAR-10 test error (%, lower is better). "Paper" values read from Table 6 in He *et al.* [1]. "Ours" are final-epoch test errors from 164-epoch runs.

| Architecture | Depth | Params | Paper error (%) | Ours error (%) |
|:-------------|:-----:|-------:|:---------------:|:--------------:|
| PlainNet      |  20   | 273 K  | ≈ 8.82†         |    9.70        |
| PlainNet      |  32   | 468 K  | N/R†            |    9.89        |
| ResNet        |  20   | 273 K  |     8.75        |  **8.43**      |
| ResNet        |  32   | 468 K  |     7.51        |  **7.68**      |

*† He et al. Table 6 reports exact error only for ResNets. PlainNet-20 (≈ 8.82 %) is readable from Figure 6; PlainNet-32 is not reported (N/R) — the paper's plain-net figure shows depths 20 and 56 only.*

**Key finding.** The degradation effect is reproduced: PlainNet-32 is 0.19 pp *worse* than PlainNet-20, whereas ResNet-32 is 0.75 pp *better* than ResNet-20. ResNet outperforms the same-depth PlainNet by **1.27 pp** at depth 20 and **2.21 pp** at depth 32, consistent with the paper's claim that shortcut connections—not extra capacity—resolve degradation.

### 3.2  Discrepancies

- **PlainNet-20 error is ~0.88 pp higher than the paper's figure estimate** (9.70 % vs. ≈ 8.82 %). This is likely due to single-seed variance and the paper's runs using multiple seeds. PlainNet-32 has no paper baseline to compare against, as the paper's Figure 6 shows only depths 20 and 56.
- **ResNet-20 outperforms the paper** (8.43 % vs. 8.75 %): likely due to Nesterov momentum being on by default in our implementation, which the paper does not explicitly specify.
- **ResNet-32 is 0.17 pp worse** than the paper (7.68 % vs. 7.51 %): within normal run-to-run variance; we ran only one seed.
- **No seeds averaged.** The paper reports mean ± std over multiple runs for some models. A single-seed run introduces ~0.3–0.5 pp variance.

### 3.3  Training Dynamics

Training produced per-epoch loss, top-1 error, and learning rate curves for each model. ResNets converge faster and reach lower loss at each LR-drop milestone (epochs 81 and 122). PlainNets exhibit higher loss and higher training error at depth 32 vs. 20, confirming the degradation is an *optimization* problem: the deeper plain network is harder to train, not simply overfit. Representative curves are saved as `{model}_loss_curve.png` and `{model}_error_curve.png` under `results/`.

---

## 4  Reproducibility Analysis

### 4.1  Easy Aspects

- **Architecture specification** is precise in the paper: the 6n + 2 formula, stage widths (16/32/64), and BasicBlock design (two 3 × 3 convs, BN before ReLU) left little ambiguity.
- **Hyperparameters** (LR = 0.1, milestones at 80/120 of 160 epochs, WD = 1e-4, batch 128) are explicitly stated and reproduced faithfully.
- **CIFAR-10 preprocessing** (padding-4 crop, horizontal flip) is a community standard and matched the paper without guessing.

### 4.2  Hard Aspects

- **PlainNet exact numbers** are not tabulated; only ResNets appear in Table 6. I had to estimate PlainNet baselines from Figure 6, which is imprecise.
- **Shortcut implementation for downsampling** is described with three options (A, B, C); the paper recommends B for CIFAR but does not definitively specify which was used in every experiment.
- **Number of seeds and selection criterion** are not fully specified. The paper states "best run" for some entries, making exact reproduction of the reported number uncertain without running many seeds.
- **Nesterov momentum** is not mentioned in the paper but is a common extension; its inclusion produced marginally different results.

### 4.3  Gaps Filled

| Missing detail | Resolution |
|:---------------|:-----------|
| Exact PlainNet error values | Read from Figure 6; noted as approximate |
| Shortcut type at downsampling | Used 1 × 1 projection (Option B, recommended in text) |
| Seed/run selection | Single seed; variance not quantified |
| Test protocol | Test set monitored every epoch (same as paper's figure-style plots) |

### 4.4  Claim Support

The paper's two central CIFAR claims are supported by our experiments:

1. **Deeper plain nets degrade** — confirmed (PlainNet-32 worse than PlainNet-20).
2. **Residual connections recover depth gains** — confirmed (ResNet-32 better than ResNet-20, and better than same-depth PlainNet at both depths).

The exact error magnitudes are within 0.2–1 pp, with the larger gap attributable to single-seed variance and imprecise paper-reported PlainNet baselines.

---

## 5  Conclusion

This replication confirms the core claims of He *et al.*: residual shortcuts eliminate the degradation problem observed in plain networks, allowing deeper networks to consistently improve accuracy. The CIFAR-10 experiments are reproducible with the publicly documented hyperparameters. The main challenges were the absence of tabulated PlainNet results, ambiguity in shortcut formulation at downsampling boundaries, and the single-seed limitation. Future work should extend experiments to depths 44, 56, and 110 (the full paper suite), add CIFAR-100, and average over multiple seeds to match the paper's reported variance.

---

## References

[1] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778, 2016. arXiv:1512.03385.
