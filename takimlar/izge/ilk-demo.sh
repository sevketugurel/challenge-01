#!/usr/bin/env bash
# İzge — T3 Gemstone O1 tek komutluk çevrimdışı ve ekransız tek kare demosu.
# Hem göreceli hem mutlak yolları mevcut çalışma dizininden güvenle çözer.
set -eo pipefail

if [[ -r /opt/t3-edgeai-env ]]; then
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
fi

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${IZGE_MODEL_PATH:-$SCRIPT_DIR/model/rfdetr_large_cow.onnx}"
IMAGE_PATH="${1:-$SCRIPT_DIR/test-seti/goruntuler/barncam-01-02_frame_43.jpg}"
OUT_DIR="${IZGE_DEMO_OUT:-$HOME/izge-o1-sonuc}"
PROVIDER="${IZGE_PROVIDER:-cpu}"
THRESHOLD="${IZGE_THRESHOLD:-0.3}"
INPUT_SIZE="${IZGE_INPUT_SIZE:-704}"
THREADS="${IZGE_THREADS:-3}"
WARMUP="${IZGE_WARMUP:-1}"
RUNS="${IZGE_RUNS:-3}"
CLASS_INDEX="${IZGE_CLASS_INDEX:-0}"
EXPECTED_SHA256="${IZGE_EXPECTED_SHA256-510495a5c92a5559ff57cb2473773d2b76ba20775572dde3485ff3bf39d0fb48}"

mkdir -p "$OUT_DIR"

CMD=(
    "$PYTHON_BIN"
    "$SCRIPT_DIR/src/izge_demo.py"
    predict
    --model "$MODEL_PATH"
    --image "$IMAGE_PATH"
    --output-json "$OUT_DIR/kare.json"
    --output-image "$OUT_DIR/kare.jpg"
    --provider "$PROVIDER"
    --class-index "$CLASS_INDEX"
    --threshold "$THRESHOLD"
    --input-size "$INPUT_SIZE"
    --threads "$THREADS"
    --warmup "$WARMUP"
    --runs "$RUNS"
)

if [[ -n "$EXPECTED_SHA256" ]]; then
    CMD+=(--expected-sha256 "$EXPECTED_SHA256")
fi

TIDL_DIR="${IZGE_TIDL_ARTIFACTS:-$SCRIPT_DIR/model/tidl_artifacts}"
if [[ -d "$TIDL_DIR" ]]; then
    CMD+=(--tidl-artifacts "$TIDL_DIR")
fi

exec "${CMD[@]}"
