#!/bin/bash
# Ölçümlerin üstüne yazmaz. Her çalıştırmada ayrı bir dizin kullanın.
set -eu
umask 077
T=takimlar/izge
X="$T/training/alan02"
N="$T/training/inceleme"
P=.yerel/env/vision/bin/python
A=.yerel/alan02
B="$A/kart/final3/IZGE-ACIK-PROVA-02-A6"
OUT="${1:?Yeni bir çalışma klasörü gerekli}"
mkdir "$OUT"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
export PYTHONPATH="$X:$N:$T/training/o1:$T/src:$T/training"
check_run() {
  label="$1"
  expected="$2"
  shift 2
  status_code=0
  "$@" > "$OUT/$label.txt" 2>&1 || status_code=$?
  echo "$label exit=$status_code expected=$expected" | tee -a "$OUT/exit.txt"
  test "$status_code" -eq "$expected"
}
source_code=0
python3 -B olcum/kontrol.py --takim izge > "$OUT/kaynak.txt" 2>&1 || source_code=$?
echo "kaynak exit=$source_code" | tee "$OUT/exit.txt"
check_run resmi 0 "$P" -B "$X/prova02.py" ../IZGE-HUMAN-REVIEW-01 "$OUT/sonuc" --staging "$OUT/teslim"
check_run eski 0 env -u PYTHONPATH python3.11 -B -W error -m unittest discover -s "$T/src/tests"
check_run onceki 0 env IZGE_REVIEW=.yerel/insan-01/rapor "$P" "$N/test_inceleme.py"
check_run saha 0 env IZGE_FIELD="$A" "$P" "$X/test_alan02.py"
check_run hareket 0 env IZGE_ZAMAN="$A/zaman/kayit/akis.json" "$P" "$X/zaman_test.py"
check_run seri 0 python3 -B "$X/zaman_denetim.py" "$A/zaman/rapor"
for tag in kart_test kart_bolge_test kart_bir_test; do
  check_run "$tag" 0 env -u PYTHONPATH IZGE_KART_CPU=.yerel/o1-1212/zoo/8220-embedded.onnx "$P" -B "$B/$tag.py" -v
done
check_run kutu 0 "$P" "$X/arayuz02.py" "$A/denetim"
check_run yapisal 0 git diff --quiet 4b76cf77bb9aae4140ffec2facc717f4a0ac3b27 -- olcum sablon

