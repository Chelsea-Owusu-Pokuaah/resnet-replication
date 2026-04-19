"""Evaluate a trained PlainNet or ResNet checkpoint on CIFAR-10 test set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, transforms

from cifar_trainer import (
    is_cifar_preset,
    load_net_config,
    resolve_plainnet_resnet_depth,
    validate_layers_for_preset,
)
from training_utils import CIFAR10_MEAN, CIFAR10_STD

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
_DEFAULT_MODEL_DIR = _REPO_ROOT / "model"
_CONTAINER_MODEL = Path("/modal_model")


def _model_dir() -> Path:
    return _CONTAINER_MODEL if _CONTAINER_MODEL.is_dir() else _DEFAULT_MODEL_DIR


def _build_model(architecture: str, layers: int, net_cfg: dict) -> nn.Module:
    models_dir = str(_model_dir())
    if models_dir not in sys.path:
        sys.path.insert(0, models_dir)

    num_classes = int(net_cfg.get("num_classes", 10))
    layer_cfg, block_cls, _ = resolve_plainnet_resnet_depth(
        architecture, layers, net_cfg
    )

    if is_cifar_preset(net_cfg):
        from BasicBlock import BasicBlock
        from cifar_models import CifarPlainNet, CifarResNet, cifar_depth_to_blocks_per_stage

        n = cifar_depth_to_blocks_per_stage(layers)
        if architecture == "plainnet":
            return CifarPlainNet(BasicBlock, n, num_classes=num_classes)
        if architecture == "resnet":
            return CifarResNet(BasicBlock, n, num_classes=num_classes)
        raise ValueError("architecture must be 'plainnet' or 'resnet'")

    if architecture == "plainnet":
        from PlainNet import PlainNet

        return PlainNet(block_cls, layer_cfg, num_classes=num_classes)

    if architecture == "resnet":
        from Resnet import ResNet

        return ResNet(block_cls, layer_cfg, num_classes=num_classes)

    raise ValueError("architecture must be 'plainnet' or 'resnet'")


def _default_checkpoint(
    architecture: str, layers: int, results_subdir: str, use_best: bool
) -> Path:
    name = f"{architecture}{layers}"
    kind = "checkpoint_best" if use_best else "checkpoint_last"
    return _REPO_ROOT / "results" / results_subdir / f"{name}_{kind}.pt"


def evaluate_model(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    data_root: Path,
) -> tuple[float, float, float]:
    test_transforms = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_dataset = datasets.CIFAR10(
        root=str(data_root),
        train=False,
        download=True,
        transform=test_transforms,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    criterion = nn.CrossEntropyLoss()
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0
    with torch.no_grad():
        for images, targets in test_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)
    acc = correct / total
    avg_loss = running_loss / total
    top1_error_pct = 100.0 * (1.0 - acc)
    return acc, avg_loss, top1_error_pct


def _resolve_eval_data_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    if Path("/data").is_dir():
        return Path("/data")
    return _REPO_ROOT / "data"


def evaluate_architecture_impl(
    architecture: str,
    layers: int,
    batch_size: int = 128,
    checkpoint_path: Path | None = None,
    data_root: Path | None = None,
    results_dir: Path | None = None,
) -> dict:
    """Evaluate PlainNet or ResNet on CIFAR-10 test (Modal and scripts)."""
    if architecture not in ("plainnet", "resnet"):
        raise ValueError("architecture must be 'plainnet' or 'resnet'")
    net_cfg = load_net_config()
    validate_layers_for_preset(layers, net_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(architecture, layers, net_cfg).to(device)

    subdir = architecture
    name = f"{architecture}{layers}"
    if checkpoint_path is not None:
        ckpt_path = checkpoint_path
    else:
        base = Path("/results") if results_dir is None else Path(results_dir)
        modal_root_best = base / f"{name}_checkpoint_best.pt"
        modal_root_last = base / f"{name}_checkpoint_last.pt"
        nested_best = base / subdir / f"{name}_checkpoint_best.pt"
        nested_last = base / subdir / f"{name}_checkpoint_last.pt"
        local_best = _REPO_ROOT / "results" / subdir / f"{name}_checkpoint_best.pt"
        local_last = _REPO_ROOT / "results" / subdir / f"{name}_checkpoint_last.pt"
        for candidate in (
            modal_root_best,
            modal_root_last,
            nested_best,
            nested_last,
            local_best,
            local_last,
        ):
            if candidate.is_file():
                ckpt_path = candidate
                break
        else:
            raise FileNotFoundError(
                f"No checkpoint for {name}. Tried Modal paths {modal_root_best}, "
                f"{nested_best}, and {local_best.parent}"
            )

    load_weights(model, ckpt_path, device)
    root = _resolve_eval_data_root(data_root)
    acc, test_loss, top1_error_pct = evaluate_model(model, device, batch_size, root)
    return {
        "architecture": architecture,
        "layers": layers,
        "test_accuracy": acc,
        "test_loss": test_loss,
        "test_top1_error_pct": top1_error_pct,
        "checkpoint": str(ckpt_path),
        "data_root": str(root),
    }


def evaluate_plainnet_impl(
    layers: int,
    batch_size: int = 128,
    checkpoint_path: Path | None = None,
    data_root: Path | None = None,
    results_dir: Path | None = None,
) -> dict:
    return evaluate_architecture_impl(
        "plainnet",
        layers,
        batch_size,
        checkpoint_path,
        data_root,
        results_dir,
    )


def evaluate_resnet_impl(
    layers: int,
    batch_size: int = 128,
    checkpoint_path: Path | None = None,
    data_root: Path | None = None,
    results_dir: Path | None = None,
) -> dict:
    return evaluate_architecture_impl(
        "resnet",
        layers,
        batch_size,
        checkpoint_path,
        data_root,
        results_dir,
    )


def load_weights(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    try:
        ckpt = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate PlainNet or ResNet on CIFAR-10 test set"
    )
    parser.add_argument(
        "--architecture",
        choices=("plainnet", "resnet"),
        default="plainnet",
    )
    parser.add_argument(
        "--layers",
        type=int,
        required=True,
        help="Total depth: CIFAR-style 6n+2 (e.g. 20, 110) if backbone_preset is "
        "cifar10, else ImageNet-style 18/34/50/101/152.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to *_checkpoint_best.pt / *_checkpoint_last.pt or raw state_dict",
    )
    parser.add_argument(
        "--use-last",
        action="store_true",
        help="If --checkpoint omitted, load checkpoint_last instead of checkpoint_best",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    net_cfg = load_net_config()
    validate_layers_for_preset(args.layers, net_cfg)
    device = torch.device(args.device)
    model = _build_model(args.architecture, args.layers, net_cfg).to(device)

    subdir = "plainnet" if args.architecture == "plainnet" else "resnet"
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        ckpt_path = _default_checkpoint(
            args.architecture, args.layers, subdir, use_best=not args.use_last
        )
    if not ckpt_path.is_file():
        raise SystemExit(
            f"Checkpoint not found: {ckpt_path}. Pass --checkpoint or train first."
        )
    load_weights(model, ckpt_path, device)

    data_root = _resolve_eval_data_root(None)
    acc, test_loss, top1_error_pct = evaluate_model(
        model, device, args.batch_size, data_root
    )
    tag = f"{args.architecture}{args.layers}"
    print(
        f"[Eval] {tag} test accuracy: {100.0 * acc:.2f}% | "
        f"test top-1 error: {top1_error_pct:.2f}% | test loss: {test_loss:.4f}"
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(
                {
                    "architecture": args.architecture,
                    "layers": args.layers,
                    "test_accuracy": acc,
                    "test_loss": test_loss,
                    "test_top1_error_pct": top1_error_pct,
                    "checkpoint": str(ckpt_path),
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
