"""Generate two overlaid comparison plots from trained checkpoints.

Plot 1: PlainNet-20 vs PlainNet-32  (test error + train loss, side by side)
Plot 2: ResNet-20   vs ResNet-32    (test error + train loss, side by side)

Outputs are saved to  <repo>/figures/  by default.

Usage
-----
  python scripts/data/plot_comparison.py                     # auto-locate checkpoints
  python scripts/data/plot_comparison.py --out-dir my_figs   # custom output directory
  python scripts/data/plot_comparison.py --results-dir modal_results  # custom results root
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# LR drop epochs (milestones from net.config)
_LR_MILESTONES = [81, 122]

# Colour palette: depth-20 is darker, depth-32 is lighter
_COLOURS = {
    "plainnet20": "#1f77b4",   # blue
    "plainnet32": "#aec7e8",   # light blue
    "resnet20":   "#d62728",   # red
    "resnet32":   "#f7b6b6",   # light red / salmon
}
_LABELS = {
    "plainnet20": "PlainNet-20",
    "plainnet32": "PlainNet-32",
    "resnet20":   "ResNet-20",
    "resnet32":   "ResNet-32",
}


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def _find_checkpoint(results_dir: Path, arch: str, depth: int) -> Path:
    """Search results_dir for {arch}{depth}_checkpoint_best.pt."""
    name = f"{arch}{depth}"
    subdir_names = [f"{arch}-results", arch, ""]
    for sub in subdir_names:
        candidate = results_dir / sub / f"{name}_checkpoint_best.pt"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find checkpoint for {name} under {results_dir}. "
        "Pass --results-dir pointing at the directory that contains "
        "'{plainnet,resnet}-results/' or the checkpoint files directly."
    )


def _load_curves(ckpt_path: Path) -> dict:
    """Load a checkpoint and return the curve lists it contains."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_loss = ckpt.get("training_loss_curve", [])
    test_loss  = ckpt.get("val_loss_curve", [])
    test_err   = ckpt.get("val_top1_error_pct_curve")
    val_acc    = ckpt.get("val_acc_curve", [])

    # Reconstruct error from accuracy if the dedicated list is absent
    if not test_err and val_acc:
        test_err = [100.0 * (1.0 - a) for a in val_acc]

    return {
        "train_loss": train_loss,
        "test_loss":  test_loss,
        "test_err":   test_err or [],
        "epochs":     len(train_loss),
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _add_milestones(ax: plt.Axes, n_epochs: int) -> None:
    for m in _LR_MILESTONES:
        if m < n_epochs:
            ax.axvline(m, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)


def _style_ax(ax: plt.Axes, ylabel: str, title: str, n_epochs: int) -> None:
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlim(1, n_epochs)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())


def _plot_group(
    curves: dict[str, dict],
    keys: list[str],
    out_path: Path,
    fig_title: str,
) -> None:
    """
    Two-panel figure: left = test top-1 error, right = train loss.
    Each panel overlays all models in `keys`.
    """
    n_epochs = max(curves[k]["epochs"] for k in keys)
    fig, (ax_err, ax_loss) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(fig_title, fontsize=13, fontweight="bold", y=1.01)

    for key in keys:
        c   = curves[key]
        col = _COLOURS[key]
        lbl = _LABELS[key]
        ep  = range(1, c["epochs"] + 1)

        if c["test_err"]:
            ax_err.plot(ep, c["test_err"], color=col, label=lbl, linewidth=1.8)
        if c["train_loss"]:
            ax_loss.plot(ep, c["train_loss"], color=col, label=lbl, linewidth=1.8)

    _add_milestones(ax_err,  n_epochs)
    _add_milestones(ax_loss, n_epochs)

    # Annotate milestone lines on the first panel only
    for m in _LR_MILESTONES:
        if m < n_epochs:
            ax_err.text(m + 1, ax_err.get_ylim()[1], f"LR÷10\n@{m}",
                        fontsize=7, color="grey", va="top")

    _style_ax(ax_err,  "Test top-1 error (%)", "Test Error vs. Epoch", n_epochs)
    _style_ax(ax_loss, "Train loss",            "Train Loss vs. Epoch",  n_epochs)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_REPO_ROOT / "modal_results",
        help="Root directory containing {plainnet,resnet}-results/ sub-folders "
             "(default: <repo>/modal_results)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "figures",
        help="Directory to write output PNGs (default: <repo>/figures)",
    )
    args = parser.parse_args()

    # Locate checkpoints
    specs = [
        ("plainnet", 20),
        ("plainnet", 32),
        ("resnet",   20),
        ("resnet",   32),
    ]
    curves: dict[str, dict] = {}
    for arch, depth in specs:
        key = f"{arch}{depth}"
        ckpt = _find_checkpoint(args.results_dir, arch, depth)
        print(f"Loading {key} from {ckpt.relative_to(_REPO_ROOT)} …")
        curves[key] = _load_curves(ckpt)

    # Plot 1: PlainNet comparison
    _plot_group(
        curves,
        keys=["plainnet20", "plainnet32"],
        out_path=args.out_dir / "plainnet_comparison.png",
        fig_title="PlainNet: Depth-20 vs Depth-32 on CIFAR-10",
    )

    # Plot 2: ResNet comparison
    _plot_group(
        curves,
        keys=["resnet20", "resnet32"],
        out_path=args.out_dir / "resnet_comparison.png",
        fig_title="ResNet: Depth-20 vs Depth-32 on CIFAR-10",
    )

    print("\nDone. Both figures written to:", args.out_dir)


if __name__ == "__main__":
    main()
