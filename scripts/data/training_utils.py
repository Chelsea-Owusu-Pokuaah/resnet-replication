"""Shared checkpointing, plotting, and RNG helpers for CIFAR-10 training."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: Path,
    *,
    model_name: str,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    scheduler_state: dict[str, Any],
    completed_epochs: int,
    training_loss_curve: list[float],
    val_loss_curve: list[float],
    val_acc_curve: list[float],
    val_top1_error_pct_curve: list[float],
    lr_curve: list[float],
    best_val_acc: float,
    best_epoch: int,
    train_config: dict[str, Any],
) -> None:
    import torch

    payload: dict[str, Any] = {
        "model_name": model_name,
        "completed_epochs": completed_epochs,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer_state,
        "scheduler_state_dict": scheduler_state,
        "training_loss_curve": training_loss_curve,
        "val_loss_curve": val_loss_curve,
        "val_acc_curve": val_acc_curve,
        "val_top1_error_pct_curve": val_top1_error_pct_curve,
        "lr_curve": lr_curve,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "train_config": train_config,
        "torch_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
    }
    try:
        import numpy as np

        payload["numpy_rng_state"] = np.random.get_state()
    except ImportError:
        payload["numpy_rng_state"] = None
    payload["python_rng_state"] = random.getstate()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | None = None) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def restore_rng_state(ckpt: dict[str, Any]) -> None:
    import torch

    if "torch_rng_state" in ckpt and ckpt["torch_rng_state"] is not None:
        torch.set_rng_state(ckpt["torch_rng_state"])
    if (
        torch.cuda.is_available()
        and ckpt.get("torch_cuda_rng_state") is not None
    ):
        torch.cuda.set_rng_state_all(ckpt["torch_cuda_rng_state"])
    if ckpt.get("numpy_rng_state") is not None:
        try:
            import numpy as np

            np.random.set_state(ckpt["numpy_rng_state"])
        except ImportError:
            pass
    if ckpt.get("python_rng_state") is not None:
        random.setstate(ckpt["python_rng_state"])


def plot_training_curves(
    out_dir: Path,
    model_name: str,
    training_loss_curve: list[float],
    val_loss_curve: list[float],
    val_acc_curve: list[float],
    val_top1_error_pct_curve: list[float] | None,
    lr_curve: list[float] | None,
    *,
    monitor_plot_name: str = "Validation",
) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(training_loss_curve)
    if n == 0:
        return
    epochs_range = range(1, n + 1)
    if val_top1_error_pct_curve is None or len(val_top1_error_pct_curve) != n:
        val_top1_error_pct_curve = [100.0 * (1.0 - a) for a in val_acc_curve]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, training_loss_curve, label="Train loss")
    plt.plot(epochs_range, val_loss_curve, label=f"{monitor_plot_name} loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} — train vs {monitor_plot_name} loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(
        epochs_range,
        val_top1_error_pct_curve,
        label=f"{monitor_plot_name} top-1 error",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Top-1 error (%)")
    plt.title(f"{model_name} — {monitor_plot_name} top-1 error")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_error_curve.png", dpi=150)
    plt.close()

    if lr_curve is not None and len(lr_curve) == n:
        plt.figure(figsize=(10, 4))
        plt.plot(epochs_range, lr_curve, label="Learning rate")
        plt.xlabel("Epoch")
        plt.ylabel("LR")
        plt.title(f"{model_name} — learning rate schedule")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f"{model_name}_lr_curve.png", dpi=150)
        plt.close()
