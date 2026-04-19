"""Shared CIFAR-10 training loop: checkpoints, resume, train/val metrics, held-out test at end."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from training_utils import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    load_checkpoint,
    plot_training_curves,
    restore_rng_state,
    save_checkpoint,
    set_seed,
)

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
_DEFAULT_MODEL_DIR = _REPO_ROOT / "model"
_CONTAINER_MODEL = Path("/modal_model")


def resolve_cifar10_data_root(explicit: Path | None = None) -> str:
    """Prefer explicit path, then CIFAR10_DATA_ROOT, then /data if mounted, else <repo>/data."""
    if explicit is not None:
        p = Path(explicit)
        p.mkdir(parents=True, exist_ok=True)
        return str(p.resolve())
    env = os.environ.get("CIFAR10_DATA_ROOT")
    if env:
        Path(env).mkdir(parents=True, exist_ok=True)
        return env
    if Path("/data").is_dir():
        return "/data"
    root = _REPO_ROOT / "data"
    root.mkdir(parents=True, exist_ok=True)
    return str(root)


def _model_dir() -> Path:
    return _CONTAINER_MODEL if _CONTAINER_MODEL.is_dir() else _DEFAULT_MODEL_DIR


def backbone_preset(net_cfg: dict) -> str:
    """``cifar10`` / ``cifar100`` = CIFAR-style 3x3 stem (depth ``6n+2``); ``imagenet`` = 7x7 stem."""
    return str(net_cfg.get("backbone_preset", "cifar10")).lower()


def is_cifar_preset(net_cfg: dict) -> bool:
    return backbone_preset(net_cfg) in ("cifar10", "cifar100", "cifar")


def resolve_imagenet_style_depth(
    architecture: str, layers: int, net_cfg: dict
) -> tuple[list[int], type, str]:
    """ImageNet-style four-stage layout; depths 18 / 34 / 50 / 101 / 152."""
    from BasicBlock import BasicBlock, Bottleneck

    supported = (18, 34, 50, 101, 152)
    if layers not in supported:
        raise ValueError(
            f"ImageNet-style {architecture}: layers must be one of {supported}, got {layers}"
        )
    block_cls = BasicBlock if layers in (18, 34) else Bottleneck
    primary = f"imagenet_{architecture}{layers}"
    legacy = f"{architecture}{layers}"
    defaults: dict[int, list[int]] = {
        18: [2, 2, 2, 2],
        34: [3, 4, 6, 3],
        50: [3, 4, 6, 3],
        101: [3, 4, 23, 3],
        152: [3, 8, 36, 3],
    }
    layer_cfg = net_cfg.get(primary)
    if layer_cfg is None:
        layer_cfg = net_cfg.get(legacy)
    if layer_cfg is None:
        layer_cfg = defaults[layers]
    layer_cfg = list(layer_cfg)
    model_name = f"{architecture}{layers}"
    return layer_cfg, block_cls, model_name


def resolve_cifar_style_depth(
    architecture: str, layers: int
) -> tuple[list[int], type, str]:
    """CIFAR-style three stages, ``n`` blocks each; total depth ``6n+2`` (BasicBlock only)."""
    models_dir = str(_model_dir())
    if models_dir not in sys.path:
        sys.path.insert(0, models_dir)
    from BasicBlock import BasicBlock
    from cifar_models import cifar_depth_to_blocks_per_stage

    n = cifar_depth_to_blocks_per_stage(layers)
    layer_cfg = [n, n, n]
    model_name = f"{architecture}{layers}"
    return layer_cfg, BasicBlock, model_name


def resolve_plainnet_resnet_depth(
    architecture: str, layers: int, net_cfg: dict
) -> tuple[list[int], type, str]:
    """Return (per-stage block counts, block class, model name) for checkpoint filenames."""
    if is_cifar_preset(net_cfg):
        return resolve_cifar_style_depth(architecture, layers)
    return resolve_imagenet_style_depth(architecture, layers, net_cfg)


def validate_layers_for_preset(layers: int, net_cfg: dict) -> None:
    """Raise ValueError if ``layers`` is invalid for ``backbone_preset``."""
    if is_cifar_preset(net_cfg):
        models_dir = str(_model_dir())
        if models_dir not in sys.path:
            sys.path.insert(0, models_dir)
        from cifar_models import cifar_depth_to_blocks_per_stage

        cifar_depth_to_blocks_per_stage(layers)
    elif layers not in (18, 34, 50, 101, 152):
        raise ValueError(
            "ImageNet-style backbone: layers must be one of "
            f"(18, 34, 50, 101, 152), got {layers}"
        )


def load_net_config() -> dict:
    net_config_path = _model_dir() / "net.config"
    if not net_config_path.is_file():
        raise FileNotFoundError(f"net.config not found at {net_config_path}")
    text = net_config_path.read_text().strip()
    if text.startswith("{"):
        return json.loads(text)
    return eval(text)


def train_cifar10(
    *,
    build_model: Callable[[], Any],
    model_name: str,
    layer_cfg: list[int],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    milestones: list[int],
    scheduler_gamma: float,
    results_dir: Path | None,
    resume_path: Path | None,
    seed: int,
    checkpoint_every_epoch: bool = False,
    data_root: Path | None = None,
    backbone_preset_name: str = "cifar10",
    num_classes: int = 10,
    holdout_val_fraction: float = 0.2,
    per_epoch_monitor: str = "val",
    checkpoint_best_mode: str = "best_monitor",
    sgd_nesterov: bool = False,
) -> None:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torchvision import datasets, transforms

    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    data_root_str = resolve_cifar10_data_root(data_root)

    if num_classes != 10:
        raise NotImplementedError(
            "Training loader is CIFAR-10 only; set num_classes to 10 in net.config "
            "(or extend train_cifar10 to load CIFAR-100 when num_classes is 100)."
        )
    train_full = datasets.CIFAR10(
        root=data_root_str, train=True, download=True, transform=transform_train
    )
    test_set = datasets.CIFAR10(
        root=data_root_str, train=False, download=True, transform=transform_test
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    if holdout_val_fraction > 0.0:
        val_len = max(1, int(len(train_full) * holdout_val_fraction))
        train_len = len(train_full) - val_len
        train_set, val_set = torch.utils.data.random_split(
            train_full,
            [train_len, val_len],
            generator=torch.Generator().manual_seed(seed),
        )
        train_loader = torch.utils.data.DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = torch.utils.data.DataLoader(
            val_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        )
        if per_epoch_monitor == "val":
            monitor_loader = val_loader
            monitor_label = "val"
            monitor_plot_name = "Validation"
        elif per_epoch_monitor == "test":
            monitor_loader = test_loader
            monitor_label = "test"
            monitor_plot_name = "Test (CIFAR-10)"
        elif per_epoch_monitor == "train":
            monitor_loader = torch.utils.data.DataLoader(
                train_set,
                batch_size=batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=torch.cuda.is_available(),
            )
            monitor_label = "train"
            monitor_plot_name = "Train (eval)"
        else:
            raise ValueError(
                "per_epoch_monitor must be 'val', 'test', or 'train' "
                f"(got {per_epoch_monitor!r})"
            )
    else:
        train_set = train_full
        train_loader = torch.utils.data.DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        )
        if per_epoch_monitor == "test":
            monitor_loader = test_loader
            monitor_label = "test"
            monitor_plot_name = "Test (CIFAR-10)"
        elif per_epoch_monitor == "train":
            monitor_loader = torch.utils.data.DataLoader(
                train_set,
                batch_size=batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=torch.cuda.is_available(),
            )
            monitor_label = "train"
            monitor_plot_name = "Train (eval)"
        else:
            raise ValueError(
                "With holdout_val_fraction=0, per_epoch_monitor must be 'test' or 'train' "
                f"(got {per_epoch_monitor!r})"
            )

    subdir = "resnet" if model_name.startswith("resnet") else "plainnet"
    out_dir = (
        results_dir
        if results_dir is not None
        else (_REPO_ROOT / "results" / subdir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt_path = out_dir / f"{model_name}_checkpoint_last.pt"
    best_ckpt_path = out_dir / f"{model_name}_checkpoint_best.pt"

    train_config = {
        "model_name": model_name,
        "backbone_preset": backbone_preset_name,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "milestones": milestones,
        "scheduler_gamma": scheduler_gamma,
        "seed": seed,
        "layer_cfg": layer_cfg,
        "cifar10_data_root": data_root_str,
        "holdout_val_fraction": holdout_val_fraction,
        "per_epoch_monitor": per_epoch_monitor,
        "checkpoint_best_mode": checkpoint_best_mode,
        "sgd_nesterov": sgd_nesterov,
        "monitor_plot_name": monitor_plot_name,
    }

    start_epoch_idx = 0
    training_loss_curve: list[float] = []
    val_loss_curve: list[float] = []
    val_acc_curve: list[float] = []
    val_top1_error_pct_curve: list[float] = []
    lr_curve: list[float] = []
    best_val_acc = -1.0
    best_epoch = 0

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
        weight_decay=weight_decay,
        nesterov=sgd_nesterov,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(milestones),
        gamma=scheduler_gamma,
    )

    if resume_path is not None and resume_path.is_file():
        ckpt = load_checkpoint(resume_path, map_location=str(device))
        if ckpt.get("model_name") != model_name:
            raise ValueError(
                f"Checkpoint model_name {ckpt.get('model_name')} != {model_name}"
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        training_loss_curve = list(ckpt.get("training_loss_curve", []))
        val_loss_curve = list(
            ckpt.get("val_loss_curve", ckpt.get("test_loss_curve", []))
        )
        val_acc_curve = list(
            ckpt.get("val_acc_curve", ckpt.get("test_acc_curve", []))
        )
        val_top1_error_pct_curve = list(
            ckpt.get(
                "val_top1_error_pct_curve",
                ckpt.get("test_top1_error_pct_curve", []),
            )
        )
        if len(val_top1_error_pct_curve) != len(val_acc_curve):
            val_top1_error_pct_curve = [
                100.0 * (1.0 - a) for a in val_acc_curve
            ]
        lr_curve = list(ckpt.get("lr_curve", []))
        best_val_acc = float(
            ckpt.get("best_val_acc", ckpt.get("best_test_acc", -1.0))
        )
        best_epoch = int(ckpt.get("best_epoch", 0))
        start_epoch_idx = int(ckpt.get("completed_epochs", len(training_loss_curve)))
        restore_rng_state(ckpt)
        print(
            f"Resumed from {resume_path} at completed_epochs={start_epoch_idx} "
            f"(target total epochs={epochs})."
        )
        if start_epoch_idx >= epochs:
            print(
                "Checkpoint already reached or exceeded target epochs; "
                "skipping training (plots and metadata unchanged)."
            )
            _mname = (
                ckpt.get("train_config", {}).get("monitor_plot_name", "Validation")
            )
            plot_training_curves(
                out_dir,
                model_name,
                training_loss_curve,
                val_loss_curve,
                val_acc_curve,
                val_top1_error_pct_curve,
                lr_curve,
                monitor_plot_name=_mname,
            )
            return
    else:
        if resume_path is not None:
            print(f"No checkpoint at {resume_path}; training from scratch.")

    def evaluate_epoch(model_nn: Any, loader: Any) -> tuple[float, float]:
        model_nn.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model_nn(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return running_loss / total, correct / total

    for epoch in range(start_epoch_idx, epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        scheduler.step()

        avg_train_loss = running_loss / len(train_loader.dataset)
        avg_mon_loss, mon_acc = evaluate_epoch(model, monitor_loader)
        current_lr = float(optimizer.param_groups[0]["lr"])

        training_loss_curve.append(avg_train_loss)
        val_loss_curve.append(avg_mon_loss)
        val_acc_curve.append(mon_acc)
        val_top1_error_pct_curve.append(100.0 * (1.0 - mon_acc))
        lr_curve.append(current_lr)

        ep = epoch + 1
        if mon_acc > best_val_acc:
            best_val_acc = mon_acc
            best_epoch = ep

        print(
            f"Epoch {ep}/{epochs} | train loss: {avg_train_loss:.4f} | "
            f"{monitor_label} loss: {avg_mon_loss:.4f} | {monitor_label} acc: {100 * mon_acc:.2f}% | "
            f"{monitor_label} top-1 err: {100.0 * (1.0 - mon_acc):.2f}% | "
            f"lr: {current_lr:.6g}"
        )

        completed = ep
        save_checkpoint(
            last_ckpt_path,
            model_name=model_name,
            model_state=model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),
            completed_epochs=completed,
            training_loss_curve=training_loss_curve,
            val_loss_curve=val_loss_curve,
            val_acc_curve=val_acc_curve,
            val_top1_error_pct_curve=val_top1_error_pct_curve,
            lr_curve=lr_curve,
            best_val_acc=best_val_acc,
            best_epoch=best_epoch,
            train_config=train_config,
        )
        save_best = False
        if checkpoint_best_mode == "best_monitor" and ep == best_epoch:
            save_best = True
        elif checkpoint_best_mode == "last_epoch":
            save_best = True
        if save_best:
            save_checkpoint(
                best_ckpt_path,
                model_name=model_name,
                model_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(),
                completed_epochs=completed,
                training_loss_curve=training_loss_curve,
                val_loss_curve=val_loss_curve,
                val_acc_curve=val_acc_curve,
                val_top1_error_pct_curve=val_top1_error_pct_curve,
                lr_curve=lr_curve,
                best_val_acc=best_val_acc,
                best_epoch=best_epoch,
                train_config=train_config,
            )
        if checkpoint_every_epoch:
            torch.save(
                model.state_dict(),
                out_dir / f"{model_name}_weights_epoch{ep}.pt",
            )

    final_test_loss, final_test_acc = evaluate_epoch(model, test_loader)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Final (held-out test) | loss: {final_test_loss:.4f} | "
        f"acc: {100 * final_test_acc:.2f}% | "
        f"top-1 err: {100.0 * (1.0 - final_test_acc):.2f}%"
    )

    if checkpoint_best_mode == "last_epoch":
        best_epoch = epochs
        if val_acc_curve:
            best_val_acc = val_acc_curve[-1]

    meta_path = out_dir / f"{model_name}_metadata.json"
    meta = {
        "model_name": model_name,
        "layers": layer_cfg,
        "total_layer_blocks": sum(layer_cfg),
        "total_parameters": total_params,
        "per_epoch_monitor": per_epoch_monitor,
        "checkpoint_best_mode": checkpoint_best_mode,
        "best_monitor_accuracy": best_val_acc,
        "best_monitor_top1_error_pct": 100.0 * (1.0 - best_val_acc),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_val_top1_error_pct": 100.0 * (1.0 - best_val_acc),
        "final_test_loss": final_test_loss,
        "final_test_accuracy": final_test_acc,
        "final_top1_error_pct": 100.0 * (1.0 - final_test_acc),
        "train_config": train_config,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    plot_training_curves(
        out_dir,
        model_name,
        training_loss_curve,
        val_loss_curve,
        val_acc_curve,
        val_top1_error_pct_curve,
        lr_curve,
        monitor_plot_name=monitor_plot_name,
    )


def train_from_net_config_key(
    *,
    architecture: str,
    layers: int,
    epochs: int | None,
    batch_size: int | None,
    learning_rate: float | None,
    results_dir: Path | None,
    resume_path: Path | None,
    seed: int,
    checkpoint_every_epoch: bool,
    data_root: Path | None = None,
) -> None:
    """Train PlainNet / ResNet; depth depends on ``backbone_preset`` in ``net.config`` (CIFAR vs ImageNet)."""
    models_dir = str(_model_dir())
    if models_dir not in sys.path:
        sys.path.insert(0, models_dir)

    def he_init(m):
        import torch.nn as nn

        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    net_cfg = load_net_config()
    _e = int(net_cfg.get("epochs", 164))
    _bs = int(net_cfg.get("batch_size", 128))
    _lr = float(net_cfg.get("learning_rate", 0.1))
    epochs = _e if epochs is None else int(epochs)
    batch_size = _bs if batch_size is None else int(batch_size)
    learning_rate = _lr if learning_rate is None else float(learning_rate)

    validate_layers_for_preset(layers, net_cfg)
    layer_cfg, block_cls, model_name = resolve_plainnet_resnet_depth(
        architecture, layers, net_cfg
    )
    preset_name = backbone_preset(net_cfg)
    num_classes = int(net_cfg.get("num_classes", 10))

    if is_cifar_preset(net_cfg):
        from BasicBlock import BasicBlock
        from cifar_models import CifarPlainNet, CifarResNet, cifar_depth_to_blocks_per_stage

        n = cifar_depth_to_blocks_per_stage(layers)

        if architecture == "plainnet":

            def build_model():
                m = CifarPlainNet(BasicBlock, n, num_classes=num_classes)
                if resume_path is None or not Path(resume_path).is_file():
                    m.apply(he_init)
                return m

        elif architecture == "resnet":

            def build_model():
                m = CifarResNet(BasicBlock, n, num_classes=num_classes)
                if resume_path is None or not Path(resume_path).is_file():
                    m.apply(he_init)
                return m

        else:
            raise ValueError("architecture must be 'plainnet' or 'resnet'")

    else:
        if architecture == "plainnet":
            from PlainNet import PlainNet

            def build_model():
                m = PlainNet(block_cls, layer_cfg, num_classes=num_classes)
                if resume_path is None or not Path(resume_path).is_file():
                    m.apply(he_init)
                return m

        elif architecture == "resnet":
            from Resnet import ResNet

            def build_model():
                m = ResNet(block_cls, layer_cfg, num_classes=num_classes)
                if resume_path is None or not Path(resume_path).is_file():
                    m.apply(he_init)
                return m

        else:
            raise ValueError("architecture must be 'plainnet' or 'resnet'")

    weight_decay = float(net_cfg.get("weight_decay", 1e-4))
    milestones = net_cfg.get(
        "scheduler_milestones", [int(epochs * 0.5), int(epochs * 0.75)]
    )
    scheduler_gamma = float(net_cfg.get("scheduler_gamma", 0.1))

    holdout_val_fraction = float(net_cfg.get("holdout_val_fraction", 0.2))
    per_epoch_monitor = str(net_cfg.get("per_epoch_monitor", "val"))
    checkpoint_best_mode = str(net_cfg.get("checkpoint_best_mode", "best_monitor"))
    sgd_nesterov = bool(net_cfg.get("sgd_nesterov", False))
    if checkpoint_best_mode not in ("best_monitor", "last_epoch"):
        raise ValueError(
            "checkpoint_best_mode must be 'best_monitor' or 'last_epoch'"
        )
    if per_epoch_monitor not in ("val", "test", "train"):
        raise ValueError("per_epoch_monitor must be 'val', 'test', or 'train'")

    train_cifar10(
        build_model=build_model,
        model_name=model_name,
        layer_cfg=layer_cfg,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        milestones=list(milestones),
        scheduler_gamma=scheduler_gamma,
        results_dir=results_dir,
        resume_path=resume_path,
        seed=seed,
        checkpoint_every_epoch=checkpoint_every_epoch,
        data_root=data_root,
        backbone_preset_name=preset_name,
        num_classes=num_classes,
        holdout_val_fraction=holdout_val_fraction,
        per_epoch_monitor=per_epoch_monitor,
        checkpoint_best_mode=checkpoint_best_mode,
        sgd_nesterov=sgd_nesterov,
    )
