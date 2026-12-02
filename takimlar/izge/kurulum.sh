#!/usr/bin/env bash
# İzge — isteğe bağlı kurulum ve ortam doğrulama betiği.
# olcum/calistir.py tarafından requirements.txt ve model/indir.txt sonrasında çalıştırılır.
# İnternet erişimine ihtiyaç duymaz; yerel ONNX/TIDL yerleşimini ve Python çalışma ortamını denetler.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAKIM_DIZINI="${TAKIM_DIZINI:-$SCRIPT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[izge/kurulum] Python ve çalışma ortamı denetleniyor..."
"$PYTHON_BIN" - <<'PY'
import sys
print(f"[izge/kurulum] python={sys.version.split()[0]}")
for mod in ("numpy", "onnxruntime", "cv2", "PIL"):
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "ok")
        print(f"[izge/kurulum] {mod}={ver}")
        if mod == "onnxruntime":
            print(f"[izge/kurulum] ort_providers={m.get_available_providers()}")
    except ImportError:
        print(f"[izge/kurulum] {mod}=yok")
PY

MODEL_PATH="${IZGE_MODEL_PATH:-$TAKIM_DIZINI/model/rfdetr_large_cow.onnx}"
if [ -f "$MODEL_PATH" ]; then
    echo "[izge/kurulum] ONNX modeli hazır: $MODEL_PATH"
else
    echo "[izge/kurulum] UYARI: ONNX modeli bulunamadı: $MODEL_PATH (özel ağırlık operatördedir veya IZGE_MODEL_PATH ile verilmelidir)."
fi

TIDL_DIR="${IZGE_TIDL_ARTIFACTS:-$TAKIM_DIZINI/model/tidl_artifacts}"
SUBGRAPH_COUNT=0
if [ -d "$TIDL_DIR" ]; then
    SUBGRAPH_COUNT="$(find "$TIDL_DIR" -type f \( -name '*_net.bin' -o -name '*tidl_net*.bin' \) 2>/dev/null | wc -l | tr -d ' ')"
fi

if [ "$SUBGRAPH_COUNT" -gt 0 ]; then
    echo "[izge/kurulum] TIDL derlenmiş alt graf sayısı: $SUBGRAPH_COUNT ($TIDL_DIR)"
else
    echo "[izge/kurulum] Bilgi: derlenmiş TIDL alt graf dosyası (*_net.bin) yok; değerlendirme CPUExecutionProvider ile çalışacaktır."
fi
