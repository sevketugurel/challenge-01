#!/usr/bin/env bash
# Jüri protokolü. Model ve test görüntüleri kurulumda hazır olmalıdır.
set -euo pipefail
: "${TAKIM_DIZINI:?}" "${TEST_SETI:?}" "${CIKTI_DIZINI:?}"
set -- --model "$TAKIM_DIZINI/model/durus.onnx" --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
if [[ -d "$TAKIM_DIZINI/model/tidl" ]]; then
  set -- "$@" --tidl "$TAKIM_DIZINI/model/tidl"
fi
exec python3 "$TAKIM_DIZINI/src/degerlendir.py" "$@"
