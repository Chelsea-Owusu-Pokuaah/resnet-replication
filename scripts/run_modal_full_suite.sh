#!/usr/bin/env bash
# Deploy the Modal app, then run the full CIFAR-10 suite (PlainNet → ResNet → eval) in one GPU job.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if ! command -v modal >/dev/null 2>&1; then
  echo "modal CLI not found. Install with: pip install modal" >&2
  exit 1
fi
APP="scripts/data/modal_all_app.py"
modal deploy "$APP"
# Optional JSON object as first argument (default: train+eval all default depths from net.config).
# Smoke test: ./scripts/run_modal_full_suite.sh '{"layers":[20],"include_eval":false}'
modal run "$APP"::main --suite-json "${1:-{}}"
