#!/usr/bin/env bash
# İzge — T3 Gemstone Challenge Edge AI değerlendirme betiği.
# olcum/calistir.py bu betiği internet bağlantısı olmadan, TAKIM_DIZINI içinde çalıştırır.
# Aynı tek girişli çıkarım motorunu (src/izge_demo.py evaluate) kullanır ve
# gerçek etiketli TEST_SETI üzerinde sayım MAE hesaplayıp $CIKTI_DIZINI/sonuc.json yazar.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAKIM_DIZINI="${TAKIM_DIZINI:-$SCRIPT_DIR}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/.local-cikti}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$CIKTI_DIZINI"

MODEL_PATH="${IZGE_MODEL_PATH:-$TAKIM_DIZINI/model/rfdetr_large_cow.onnx}"

PROVIDER="${IZGE_PROVIDER:-auto}"
THRESHOLD="${IZGE_THRESHOLD:-0.3}"
INPUT_SIZE="${IZGE_INPUT_SIZE:-704}"
WARMUP="${IZGE_WARMUP:-1}"
THREADS="${IZGE_THREADS:-3}"

CMD=(
    "$PYTHON_BIN"
    "$TAKIM_DIZINI/src/izge_demo.py"
    evaluate
    --model "$MODEL_PATH"
    --test-set "$TEST_SETI"
    --output-dir "$CIKTI_DIZINI"
    --provider "$PROVIDER"
    --threshold "$THRESHOLD"
    --input-size "$INPUT_SIZE"
    --warmup "$WARMUP"
    --threads "$THREADS"
)

TIDL_DIR="${IZGE_TIDL_ARTIFACTS:-$TAKIM_DIZINI/model/tidl_artifacts}"
if [ -d "$TIDL_DIR" ]; then
    CMD+=(--tidl-artifacts "$TIDL_DIR")
fi

EXPECTED_SHA256="${IZGE_EXPECTED_SHA256-510495a5c92a5559ff57cb2473773d2b76ba20775572dde3485ff3bf39d0fb48}"
CLASS_INDEX="${IZGE_CLASS_INDEX:-0}"

if [ -n "$EXPECTED_SHA256" ]; then
    CMD+=(--expected-sha256 "$EXPECTED_SHA256")
fi
CMD+=(--class-index "$CLASS_INDEX")

if [ -n "${IZGE_GT_CLASS_ID:-}" ]; then
    CMD+=(--gt-class-id "$IZGE_GT_CLASS_ID")
fi

if [ "${IZGE_SAVE_ANNOTATED:-0}" = "1" ]; then
    CMD+=(--save-annotated)
fi

exec "${CMD[@]}"
