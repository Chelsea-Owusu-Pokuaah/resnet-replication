"""Modal app for PlainNet CIFAR-10 training. Training logic lives in train_plainnet.py."""

from pathlib import Path

import modal

from cifar_trainer import load_net_config
from evaluate import evaluate_plainnet_impl
from train_plainnet import train_plainnet_impl



_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
_DEFAULT_MODEL_DIR = _REPO_ROOT / "model"

_SCRIPTS_DATA = _SCRIPT_DIR

# Modal requires all `add_local_*` steps last; no `.env()`, `.run_commands()`, etc. after them.
_MODAL_IMAGE = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install(
        "torch",
        "torchvision",
        "numpy",
        "matplotlib",
        "fastapi[standard]",
    )
    .env(
        {
            "PYTHONPATH": "/app/scripts_data:/modal_model",
            "CIFAR10_DATA_ROOT": "/data",
        }
    )
    .add_local_dir(str(_DEFAULT_MODEL_DIR), remote_path="/modal_model")
    .add_local_dir(str(_SCRIPTS_DATA), remote_path="/app/scripts_data")
)

_MODAL_RESULTS_VOLUME = modal.Volume.from_name("plainnet-results", create_if_missing=True)
_MODAL_DATA_VOLUME = modal.Volume.from_name("cifar10-data", create_if_missing=True)

app = modal.App(name="plainnet-cifar10-training")


@app.function(
    image=_MODAL_IMAGE,
    gpu="A10G",
    volumes={
        "/results": _MODAL_RESULTS_VOLUME,
        "/data": _MODAL_DATA_VOLUME,
    },
    timeout=60 * 60 * 12,
)
@modal.fastapi_endpoint(method="POST", docs=True, label="plainnet-train")
def train_plainnet_modal(data: dict) -> dict:
    """Train PlainNet on CIFAR-10.

    POST JSON: layers (required). Optional: epochs, batch_size, learning_rate (else ``net.config``),
    resume_path, seed, checkpoint_every_epoch, data_root (default /data).
    """
    layers = int(data["layers"])
    epochs = data.get("epochs")
    epochs = int(epochs) if epochs is not None else None
    bs = data.get("batch_size")
    batch_size = int(bs) if bs is not None else None
    lr = data.get("learning_rate")
    learning_rate = float(lr) if lr is not None else None
    seed = int(data.get("seed", 42))
    checkpoint_every_epoch = bool(data.get("checkpoint_every_epoch", False))
    resume_path = data.get("resume_path")
    resume = Path(resume_path) if resume_path else None
    data_root_str = data.get("data_root", "/data")
    data_root = Path(data_root_str)

    train_plainnet_impl(
        layers=layers,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        results_dir=Path("/results"),
        resume_path=resume,
        seed=seed,
        checkpoint_every_epoch=checkpoint_every_epoch,
        data_root=data_root,
    )
    _MODAL_RESULTS_VOLUME.commit()
    _MODAL_DATA_VOLUME.commit()
    nc = load_net_config()
    return {
        "status": "ok",
        "layers": layers,
        "epochs": epochs if epochs is not None else nc.get("epochs"),
        "batch_size": batch_size if batch_size is not None else nc.get("batch_size"),
        "learning_rate": learning_rate
        if learning_rate is not None
        else nc.get("learning_rate"),
        "seed": seed,
        "resume_path": str(resume) if resume else None,
        "data_root": str(data_root),
        "results_dir": "/results",
    }


@app.function(
    image=_MODAL_IMAGE,
    volumes={
        "/results": _MODAL_RESULTS_VOLUME,
        "/data": _MODAL_DATA_VOLUME,
    },
    timeout=60 * 30,
)
@modal.fastapi_endpoint(method="POST", docs=True, label="plainnet-evaluate")
def evaluate_plainnet_modal(data: dict) -> dict:
    """Evaluate PlainNet on CIFAR-10 test set.

    POST JSON: layers (required), batch_size, optional checkpoint_path, data_root (default /data).
    """
    layers = int(data["layers"])
    batch_size = int(data.get("batch_size", 128))
    checkpoint_path = data.get("checkpoint_path")
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    data_root_str = data.get("data_root", "/data")
    data_root = Path(data_root_str)
    metrics = evaluate_plainnet_impl(
        layers=layers,
        batch_size=batch_size,
        checkpoint_path=checkpoint,
        data_root=data_root,
    )
    return {"status": "ok", **metrics}