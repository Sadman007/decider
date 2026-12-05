#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODEL_URL="https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/resolve/main/embeddinggemma-2-text-270m.litertlm"
MODEL_DIR="$ROOT_DIR/models"
MODEL_PATH="$MODEL_DIR/embeddinggemma-2-text-270m.litertlm"
VENV_DIR="$ROOT_DIR/.venv"

RUN_AFTER=false
FORCE_CPU=false
WITH_VISION=false
HOST="127.0.0.1"
PORT="8000"

usage() {
  cat <<EOF
Usage: ./setup.sh [options]

Options:
  --run          Start the web workbench right after setup
  --vision       Also install optional PyTorch + sentence-transformers for image classification (google/embeddinggemma-2)
  --cpu          Force CPU-only mode (skip GPU probe)
  --host HOST    Bind host for --run (default: 127.0.0.1)
  --port PORT    Bind port for --run (default: 8000)
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run) RUN_AFTER=true; shift ;;
    --vision) WITH_VISION=true; shift ;;
    --cpu) FORCE_CPU=true; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

echo "==> Checking Python 3..."
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required (Python 3.10+)." >&2
  exit 1
fi

PY_OK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 10)))')"
if [[ "$PY_OK" != "1" ]]; then
  echo "Error: Python 3.10+ is required (found $(python3 --version))." >&2
  exit 1
fi
echo "    Found $(python3 --version)"

echo "==> Setting up virtual environment (.venv)..."
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  if ! python3 -m venv "$VENV_DIR" 2>/dev/null; then
    echo "Error: failed to create venv. On Debian/Ubuntu run:" >&2
    echo "  sudo apt install python3-venv" >&2
    exit 1
  fi
fi

echo "==> Checking Python dependencies..."
if "$VENV_DIR/bin/python" -c "import mediapipe, fastapi, uvicorn, pydantic" >/dev/null 2>&1; then
  echo "    Core dependencies already installed."
else
  echo "    Installing core dependencies..."
  "$VENV_DIR/bin/pip" install --upgrade pip --quiet
  "$VENV_DIR/bin/pip" install --quiet -r "$ROOT_DIR/requirements.txt"
fi

if [[ "$WITH_VISION" == "true" ]]; then
  if "$VENV_DIR/bin/python" -c "import torch, sentence_transformers, PIL" >/dev/null 2>&1; then
    echo "    Vision dependencies already installed."
  else
    echo "==> Installing optional Vision dependencies (PyTorch + sentence-transformers)..."
    "$VENV_DIR/bin/pip" install -r "$ROOT_DIR/requirements-vision.txt"
  fi
fi

echo "==> Checking EmbeddingGemma 2 model (~157 MB, Apache 2.0)..."
mkdir -p "$MODEL_DIR"
if [[ -s "$MODEL_PATH" ]]; then
  echo "    Already present: $MODEL_PATH"
else
  TMP_PATH="${MODEL_PATH}.part"
  rm -f "$TMP_PATH"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --progress-bar "$MODEL_URL" -o "$TMP_PATH"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$TMP_PATH" "$MODEL_URL"
  else
    echo "Error: curl or wget is required to download the model." >&2
    exit 1
  fi
  mv "$TMP_PATH" "$MODEL_PATH"
  echo "    Saved to $MODEL_PATH"
fi

echo "==> Probing MediaPipe DecisionMaker delegates..."
if [[ "$FORCE_CPU" == "true" ]]; then
  echo "    Skipping GPU probe (--cpu specified)."
  GPU_OK=0
else
  if "$VENV_DIR/bin/python" -c "
from mediapipe.tasks.python import BaseOptions, decision
opts = decision.DecisionMakerOptions(
    base_options=BaseOptions(model_asset_path='$MODEL_PATH', delegate=BaseOptions.Delegate.GPU)
)
dm = decision.DecisionMaker.create_from_options(opts)
dm.close()
" >/dev/null 2>&1; then
    GPU_OK=1
    echo "    GPU delegate: AVAILABLE (WebGPU / Vulkan)"
  else
    GPU_OK=0
    echo "    GPU delegate: unavailable on this machine (will run cleanly in CPU-only mode)"
  fi
fi

"$VENV_DIR/bin/python" -c "
from mediapipe.tasks.python import BaseOptions, decision
opts = decision.DecisionMakerOptions(
    base_options=BaseOptions(model_asset_path='$MODEL_PATH', delegate=BaseOptions.Delegate.CPU)
)
dm = decision.DecisionMaker.create_from_options(opts)
dm.close()
" >/dev/null 2>&1
echo "    CPU delegate: AVAILABLE (XNNPACK)"

echo ""
echo "Setup complete!"
if [[ "$RUN_AFTER" == "true" ]]; then
  if [[ "$FORCE_CPU" == "true" || "$GPU_OK" == "0" ]]; then
    export DECISION_DELEGATE="cpu"
  fi
  echo "Starting EG2 Decision Workbench at http://${HOST}:${PORT}"
  exec "$VENV_DIR/bin/python" -m uvicorn server:app --host "$HOST" --port "$PORT"
else
  if [[ "$FORCE_CPU" == "true" || "$GPU_OK" == "0" ]]; then
    echo "Run the workbench (CPU-only mode):"
    echo "  DECISION_DELEGATE=cpu .venv/bin/python -m uvicorn server:app --host $HOST --port $PORT"
    echo ""
    echo "Or launch directly with:"
    echo "  ./setup.sh --run --cpu"
  else
    echo "Run the workbench (GPU + CPU toggle):"
    echo "  .venv/bin/python -m uvicorn server:app --host $HOST --port $PORT"
    echo ""
    echo "Or launch directly with:"
    echo "  ./setup.sh --run"
  fi
fi
