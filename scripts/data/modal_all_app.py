"""Modal app: train or evaluate multiple depths in one call (defaults depend on net.config).

This file intentionally uses **only** ``@app.function`` (no ``@modal.fastapi_endpoint``) so deploys
do not count against Modal's per-workspace web-endpoint limit. Invoke with ``modal run`` or
``.remote()`` from Python.

Deploy: ``modal deploy scripts/data/modal_all_app.py``

Run everything (PlainNet train-all → ResNet train-all → optional eval-all) in one GPU job::

    modal deploy scripts/data/modal_all_app.py \\
      && modal run scripts/data/modal_all_app.py::main

Or use ``scripts/run_modal_full_suite.sh`` (same commands with ``set -e``).

Uses the same ``plainnet-results`` / ``resnet-results`` volumes as the single-depth apps.
Train-all: by default, skips a depth if ``{architecture}{layers}_metadata.json`` already exists
under ``/results`` so existing checkpoints and plots are not overwritten. Pass
``"force_retrain": true`` to train anyway.

Evaluate-all: runs test-set evaluation for each depth (checkpoint resolution matches
``evaluate.py`` / single-depth Modal evaluate: prefers ``*_checkpoint_best.pt`` on ``/results``).
"""

from __future__ import annotations

from pathlib import Path

import modal

from evaluate import evaluate_plainnet_impl, evaluate_resnet_impl
from cifar_trainer import is_cifar_preset, load_net_config, validate_layers_for_preset
from train_plainnet import train_plainnet_impl
from train_resnet import train_resnet_impl

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
_DEFAULT_MODEL_DIR = _REPO_ROOT / "model"
_SCRIPTS_DATA = _SCRIPT_DIR

_DEFAULT_CIFAR_DEPTHS = (20, 32, 44, 56, 110)
_DEFAULT_IMAGENET_DEPTHS = (18, 34, 50, 101, 152)

_MODAL_IMAGE = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install(
        "torch",
        "torchvision",
        "numpy",
        "matplotlib",
    )
    .env(
        {
            # Scripts live under scripts_data; model code (cifar_models, BasicBlock, …) under /modal_model
            "PYTHONPATH": "/app/scripts_data:/modal_model",
            "CIFAR10_DATA_ROOT": "/data",
        }
    )
    .add_local_dir(str(_DEFAULT_MODEL_DIR), remote_path="/modal_model")
    .add_local_dir(str(_SCRIPTS_DATA), remote_path="/app/scripts_data")
)

_PLAINNET_RESULTS_VOLUME = modal.Volume.from_name("plainnet-results", create_if_missing=True)
_RESNET_RESULTS_VOLUME = modal.Volume.from_name("resnet-results", create_if_missing=True)
_MODAL_DATA_VOLUME = modal.Volume.from_name("cifar10-data", create_if_missing=True)

app = modal.App(name="cifar10-all-depths-training")


def _parse_depths(data: dict, net_cfg: dict) -> list[int]:
    raw = data.get("layers")
    if raw is None:
        defaults = (
            _DEFAULT_CIFAR_DEPTHS
            if is_cifar_preset(net_cfg)
            else _DEFAULT_IMAGENET_DEPTHS
        )
        return list(defaults)
    if not isinstance(raw, list):
        raise ValueError('"layers" must be a list of integers or omitted for all depths')
    out = [int(x) for x in raw]
    for d in out:
        validate_layers_for_preset(d, net_cfg)
    return out


def _metadata_path(architecture: str, layers: int, results_dir: Path) -> Path:
    return results_dir / f"{architecture}{layers}_metadata.json"


def _should_skip(
    architecture: str,
    layers: int,
    results_dir: Path,
    *,
    force_retrain: bool,
) -> bool:
    if force_retrain:
        return False
    return _metadata_path(architecture, layers, results_dir).is_file()


def _run_train_all_plainnet(data: dict, *, results_dir: Path | None = None) -> dict:
    net_cfg = load_net_config()
    results_dir = Path("/results") if results_dir is None else Path(results_dir)
    depths = _parse_depths(data, net_cfg)
    _e = data.get("epochs")
    epochs = int(_e) if _e is not None else int(net_cfg.get("epochs", 164))
    _b = data.get("batch_size")
    batch_size = int(_b) if _b is not None else int(net_cfg.get("batch_size", 128))
    _l = data.get("learning_rate")
    learning_rate = (
        float(_l) if _l is not None else float(net_cfg.get("learning_rate", 0.1))
    )
    seed = int(data.get("seed", 42))
    checkpoint_every_epoch = bool(data.get("checkpoint_every_epoch", False))
    force_retrain = bool(data.get("force_retrain", False))
    data_root_str = data.get("data_root", "/data")
    data_root = Path(data_root_str)

    entries: list[dict] = []

    for layers in depths:
        if _should_skip("plainnet", layers, results_dir, force_retrain=force_retrain):
            meta = _metadata_path("plainnet", layers, results_dir)
            entries.append(
                {
                    "layers": layers,
                    "status": "skipped",
                    "reason": f"metadata already exists: {meta.name} (set force_retrain to overwrite)",
                }
            )
            continue
        train_plainnet_impl(
            layers=layers,
            epochs=int(epochs),
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            results_dir=results_dir,
            resume_path=None,
            seed=seed,
            checkpoint_every_epoch=checkpoint_every_epoch,
            data_root=data_root,
        )
        _PLAINNET_RESULTS_VOLUME.commit()
        _MODAL_DATA_VOLUME.commit()
        entries.append({"layers": layers, "status": "trained"})

    return {
        "status": "ok",
        "architecture": "plainnet",
        "depths_requested": depths,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "checkpoint_every_epoch": checkpoint_every_epoch,
        "force_retrain": force_retrain,
        "data_root": str(data_root),
        "results_dir": str(results_dir),
        "runs": entries,
    }


def _run_train_all_resnet(data: dict, *, results_dir: Path | None = None) -> dict:
    net_cfg = load_net_config()
    results_dir = Path("/results") if results_dir is None else Path(results_dir)
    depths = _parse_depths(data, net_cfg)
    _e = data.get("epochs")
    epochs = int(_e) if _e is not None else int(net_cfg.get("epochs", 164))
    _b = data.get("batch_size")
    batch_size = int(_b) if _b is not None else int(net_cfg.get("batch_size", 128))
    _l = data.get("learning_rate")
    learning_rate = (
        float(_l) if _l is not None else float(net_cfg.get("learning_rate", 0.1))
    )
    seed = int(data.get("seed", 42))
    checkpoint_every_epoch = bool(data.get("checkpoint_every_epoch", False))
    force_retrain = bool(data.get("force_retrain", False))
    data_root_str = data.get("data_root", "/data")
    data_root = Path(data_root_str)

    entries: list[dict] = []

    for layers in depths:
        if _should_skip("resnet", layers, results_dir, force_retrain=force_retrain):
            meta = _metadata_path("resnet", layers, results_dir)
            entries.append(
                {
                    "layers": layers,
                    "status": "skipped",
                    "reason": f"metadata already exists: {meta.name} (set force_retrain to overwrite)",
                }
            )
            continue
        train_resnet_impl(
            layers=layers,
            epochs=int(epochs),
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            results_dir=results_dir,
            resume_path=None,
            seed=seed,
            checkpoint_every_epoch=checkpoint_every_epoch,
            data_root=data_root,
        )
        _RESNET_RESULTS_VOLUME.commit()
        _MODAL_DATA_VOLUME.commit()
        entries.append({"layers": layers, "status": "trained"})

    return {
        "status": "ok",
        "architecture": "resnet",
        "depths_requested": depths,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "checkpoint_every_epoch": checkpoint_every_epoch,
        "force_retrain": force_retrain,
        "data_root": str(data_root),
        "results_dir": str(results_dir),
        "runs": entries,
    }


def _run_eval_all_plainnet(
    data: dict, *, results_dir: Path | None = None
) -> dict:
    net_cfg = load_net_config()
    depths = _parse_depths(data, net_cfg)
    batch_size = int(data.get("batch_size", 128))
    data_root_str = data.get("data_root", "/data")
    data_root = Path(data_root_str)
    rd = Path("/results") if results_dir is None else Path(results_dir)

    entries: list[dict] = []
    for layers in depths:
        try:
            metrics = evaluate_plainnet_impl(
                layers=layers,
                batch_size=batch_size,
                checkpoint_path=None,
                data_root=data_root,
                results_dir=rd,
            )
            entries.append({"status": "ok", **metrics})
        except (FileNotFoundError, OSError, ValueError) as e:
            entries.append(
                {
                    "layers": layers,
                    "status": "error",
                    "error": str(e),
                }
            )

    ok = sum(1 for r in entries if r.get("status") == "ok")
    return {
        "status": "ok" if ok == len(depths) else "partial",
        "architecture": "plainnet",
        "depths_requested": depths,
        "batch_size": batch_size,
        "data_root": str(data_root),
        "results_dir": str(rd),
        "runs": entries,
        "evaluations_succeeded": ok,
        "evaluations_failed": len(depths) - ok,
    }


def _run_eval_all_resnet(
    data: dict, *, results_dir: Path | None = None
) -> dict:
    net_cfg = load_net_config()
    depths = _parse_depths(data, net_cfg)
    batch_size = int(data.get("batch_size", 128))
    data_root_str = data.get("data_root", "/data")
    data_root = Path(data_root_str)
    rd = Path("/results") if results_dir is None else Path(results_dir)

    entries: list[dict] = []
    for layers in depths:
        try:
            metrics = evaluate_resnet_impl(
                layers=layers,
                batch_size=batch_size,
                checkpoint_path=None,
                data_root=data_root,
                results_dir=rd,
            )
            entries.append({"status": "ok", **metrics})
        except (FileNotFoundError, OSError, ValueError) as e:
            entries.append(
                {
                    "layers": layers,
                    "status": "error",
                    "error": str(e),
                }
            )

    ok = sum(1 for r in entries if r.get("status") == "ok")
    return {
        "status": "ok" if ok == len(depths) else "partial",
        "architecture": "resnet",
        "depths_requested": depths,
        "batch_size": batch_size,
        "data_root": str(data_root),
        "results_dir": str(rd),
        "runs": entries,
        "evaluations_succeeded": ok,
        "evaluations_failed": len(depths) - ok,
    }


@app.function(
    image=_MODAL_IMAGE,
    gpu="A10G",
    volumes={
        "/results_plainnet": _PLAINNET_RESULTS_VOLUME,
        "/results_resnet": _RESNET_RESULTS_VOLUME,
        "/data": _MODAL_DATA_VOLUME,
    },
    timeout=60 * 60 * 24,
)
def run_full_cifar10_suite_modal(data: dict | None = None) -> dict:
    """Train all requested PlainNet depths, then ResNet depths, then optional eval-all.

    Mounts ``plainnet-results`` at ``/results_plainnet`` and ``resnet-results`` at
    ``/results_resnet`` so both phases run in one container without path clashes.

    Request body (when calling ``.remote``): same fields as train-all, plus optional
    ``include_eval`` (default ``true``). If true, runs test-set evaluation for both
    architectures after training completes.

    Modal allows at most **86400s (24h)** per function; if the suite would exceed that, use
    smaller ``layers`` lists or run ``train_all_plainnet_modal`` / ``train_all_resnet_modal``
    separately.
    """
    raw = dict(data or {})
    include_eval = bool(raw.pop("include_eval", True))
    payload = raw

    pn_root = Path("/results_plainnet")
    rn_root = Path("/results_resnet")

    out_pn = _run_train_all_plainnet(payload, results_dir=pn_root)
    _PLAINNET_RESULTS_VOLUME.commit()
    _MODAL_DATA_VOLUME.commit()

    out_rn = _run_train_all_resnet(payload, results_dir=rn_root)
    _RESNET_RESULTS_VOLUME.commit()
    _MODAL_DATA_VOLUME.commit()

    result: dict = {
        "status": "ok",
        "include_eval": include_eval,
        "train_plainnet": out_pn,
        "train_resnet": out_rn,
    }
    if include_eval:
        result["eval_plainnet"] = _run_eval_all_plainnet(payload, results_dir=pn_root)
        _PLAINNET_RESULTS_VOLUME.commit()
        result["eval_resnet"] = _run_eval_all_resnet(payload, results_dir=rn_root)
        _RESNET_RESULTS_VOLUME.commit()
        _MODAL_DATA_VOLUME.commit()
    return result


@app.function(
    image=_MODAL_IMAGE,
    gpu="A10G",
    volumes={
        "/results": _PLAINNET_RESULTS_VOLUME,
        "/data": _MODAL_DATA_VOLUME,
    },
    timeout=60 * 60 * 12,
)
def train_all_plainnet_modal(data: dict) -> dict:
    """Train PlainNet for each requested depth (defaults from net.config / backbone_preset).

    Args (dict): optional ``layers`` (list of depths), ``epochs``, ``batch_size``,
    ``learning_rate``, ``seed``, ``checkpoint_every_epoch``, ``data_root``,
    ``force_retrain`` (default false: skip depths that already have ``*_metadata.json``).
    """
    return _run_train_all_plainnet(data)


@app.function(
    image=_MODAL_IMAGE,
    gpu="A10G",
    volumes={
        "/results": _RESNET_RESULTS_VOLUME,
        "/data": _MODAL_DATA_VOLUME,
    },
    timeout=60 * 60 * 12,
)
def train_all_resnet_modal(data: dict) -> dict:
    """Train ResNet for each requested depth (defaults per backbone_preset in net.config).

    Same fields as ``train_all_plainnet_modal``; writes to the ``resnet-results`` volume.
    """
    return _run_train_all_resnet(data)


@app.function(
    image=_MODAL_IMAGE,
    volumes={
        "/results": _PLAINNET_RESULTS_VOLUME,
        "/data": _MODAL_DATA_VOLUME,
    },
    timeout=60 * 60 * 2,
)
def evaluate_all_plainnet_modal(data: dict) -> dict:
    """Evaluate PlainNet on CIFAR-10 test for each requested depth (defaults per net.config).

    Args (dict): optional ``layers`` (list of depths), ``batch_size``, ``data_root``.
    Checkpoint search matches ``evaluate.py`` (best under ``/results``, then last).
    Per-depth failures return ``status: \"error\"`` in ``runs`` without aborting the batch.
    """
    return _run_eval_all_plainnet(data)


@app.function(
    image=_MODAL_IMAGE,
    volumes={
        "/results": _RESNET_RESULTS_VOLUME,
        "/data": _MODAL_DATA_VOLUME,
    },
    timeout=60 * 60 * 2,
)
def evaluate_all_resnet_modal(data: dict) -> dict:
    """Evaluate ResNet on CIFAR-10 test for each requested depth.

    Same fields as ``evaluate_all_plainnet_modal``; reads from the ``resnet-results`` volume.
    """
    return _run_eval_all_resnet(data)


@app.local_entrypoint()
def main(suite_json: str = "{}") -> None:
    """Invoke ``run_full_cifar10_suite_modal`` from the CLI (after ``modal deploy``).

    Examples::

        modal run scripts/data/modal_all_app.py::main
        modal run scripts/data/modal_all_app.py::main --suite-json '{"layers": [20, 32], "include_eval": false}'

    Full default depths (``net.config`` CIFAR-10) at 164 epochs × two architectures can exceed
    Modal’s **24h** function cap—use a small ``layers`` list, train-only (``include_eval: false``),
    or run ``train_all_plainnet_modal`` / ``train_all_resnet_modal`` in separate jobs if needed.
    """
    import json

    suite_json = (suite_json or "").strip() or "{}"
    try:
        payload = json.loads(suite_json)
    except json.JSONDecodeError as e:
        raise SystemExit(f"Invalid JSON for suite_json: {e}") from e
    if not isinstance(payload, dict):
        raise SystemExit("suite_json must decode to a JSON object")
    out = run_full_cifar10_suite_modal.remote(payload)
    print(json.dumps(out, indent=2, default=str))
