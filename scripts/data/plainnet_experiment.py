import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_experiment(
    layers,
    epochs=None,
    batch_size=None,
    learning_rate=None,
    local=True,
    resume=None,
    seed=42,
):
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/data/train_plainnet.py"),
        "--layers",
        str(layers),
        "--seed",
        str(seed),
    ]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    if batch_size is not None:
        cmd.extend(["--batch-size", str(batch_size)])
    if learning_rate is not None:
        cmd.extend(["--learning-rate", str(learning_rate)])
    if resume:
        cmd.extend(["--resume", str(resume)])
    if local:
        cmd.append("--local")
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run PlainNet experiments on CIFAR-10.",
        epilog=(
            "Deploy the Modal app (persistent HTTPS train endpoint): "
            "python scripts/data/plainnet_experiment.py --deploy"
        ),
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Run: modal deploy scripts/data/modal_plainnet_app.py (exits; deploy before using --modal)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run predefined CIFAR-style depths 20 and 32 (see net.config backbone_preset)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="CIFAR-style depths 6n+2 (e.g. 20, 32) or --all for [20, 32]",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override net.config (default 164 for paper replication).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint to resume from (same as train_plainnet --resume)",
    )
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Train on Modal via train_plainnet.py (ephemeral modal run; deploy first with --deploy)",
    )
    args = parser.parse_args()

    if args.deploy:
        app_py = REPO_ROOT / "scripts/data/modal_plainnet_app.py"
        cmd = ["modal", "deploy", str(app_py)]
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        sys.exit(0)

    if args.all:
        to_run = [20, 32]
    elif args.layers is not None:
        to_run = args.layers
    else:
        print("Specify --layers (e.g. 20 32) or --all.")
        sys.exit(1)

    for layer_num in to_run:
        run_experiment(
            layers=layer_num,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            local=not args.modal,
            resume=args.resume,
            seed=args.seed,
        )
