"""Train ResNet on CIFAR-10. Defaults from ``model/net.config`` (paper replication)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from cifar_trainer import train_from_net_config_key


def train_resnet_impl(
    layers: int,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    results_dir: Path | None = None,
    resume_path: Path | None = None,
    seed: int = 42,
    checkpoint_every_epoch: bool = False,
    data_root: Path | None = None,
) -> None:
    train_from_net_config_key(
        architecture="resnet",
        layers=layers,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        results_dir=results_dir,
        resume_path=resume_path,
        seed=seed,
        checkpoint_every_epoch=checkpoint_every_epoch,
        data_root=data_root,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ResNet on CIFAR-10 (defaults: net.config; --local for this machine).",
    )
    parser.add_argument(
        "--layers",
        type=int,
        required=True,
        help="Total depth: CIFAR 6n+2 or ImageNet depths per net.config.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a *_checkpoint_last.pt from a previous run",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-every-epoch",
        action="store_true",
        help="Also save raw weights each epoch",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="CIFAR-10 root (default: env or ./data under the repo)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run training on this machine instead of submitting to Modal",
    )
    parser.add_argument(
        "--attach",
        action="store_true",
        help="Modal only: stream logs in the foreground (detach=False).",
    )
    args = parser.parse_args()

    if args.local:
        train_resnet_impl(
            layers=args.layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            resume_path=args.resume,
            seed=args.seed,
            checkpoint_every_epoch=args.checkpoint_every_epoch,
            data_root=args.data_dir,
        )
    else:
        import modal
        from modal_resnet_app import app, train_resnet_modal

        detach = not args.attach
        payload: dict = {
            "layers": args.layers,
            "seed": args.seed,
            "checkpoint_every_epoch": args.checkpoint_every_epoch,
        }
        if args.epochs is not None:
            payload["epochs"] = args.epochs
        if args.batch_size is not None:
            payload["batch_size"] = args.batch_size
        if args.learning_rate is not None:
            payload["learning_rate"] = args.learning_rate
        if args.resume is not None:
            payload["resume_path"] = str(args.resume)
        if args.data_dir is not None:
            payload["data_root"] = str(args.data_dir)

        with modal.enable_output():
            with app.run(detach=detach):
                train_resnet_modal.remote(payload)
