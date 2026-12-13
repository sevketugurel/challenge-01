#!/usr/bin/env bash
# Açık veri alt deneyi. Aktarım ve haricî servis yoktur.
set -euo pipefail
umask 077
T=takimlar/izge
G="$T/training"
L=${IZGE_ROOT:-.yerel}
P=${IZGE_PYTHON:-.yerel/env/vision/bin/python}
D=${IZGE_DEVICE:-mps}
E="$L/envanter"
V="$L/veri"
R="$L/sonuclar"
M="$V/acik/zenodo-v1.json"
export PYTHONPATH="$T/src:$G" PYTHONHASHSEED=17
[[ -f "$T/README.md" && -x "$P" ]] || { echo 'Repo kökü ve Python ortamı gerekli.' >&2; exit 2; }
[[ "$L" == .yerel || "$L" == .yerel/* ]] && [[ "$L" != *..* ]] || exit 2
git check-ignore -q "$L/ozel/gizli" || exit 2
case "${1:-}" in
  veri)
    "$P" "$G/hazirla.py" "$M" "$E/paths.json" "$V/egitim"
    "$P" "$G/hazirla.py" "$M" "$E/paths.json" "$V/test" --test
    ;;
  egit)
    if [[ ! -f "$R/durus/last.pt" ]]; then
      "$P" "$G/egit.py" "$V/egitim" "$R/durus" --device "$D" --limit 2
    fi
    "$P" "$G/egit.py" "$V/egitim" "$R/durus" --device "$D" --resume
    "$P" "$G/disari.py" "$R/durus/best.pt" "$V/egitim" "$R/model"
    ;;
  test)
    "$P" "$G/sina.py" "$V/test" "$R/model/durus.onnx" "$R/durus/track.json" "$R/test.json" "$V/egitim/manifest.json"
    "$P" "$G/int8_kontrol.py" "$R/model/durus.onnx" "$V/egitim" "$R/int8"
    "$P" "$G/tidl.py" "$R/model/durus.onnx" "$V/egitim"
    ;;
  aktarim)
    for width in 496 1113; do
      opt=()
      if [[ -f "$R/alan_$width/last.pt" ]]; then opt=(--resume); fi
      "$P" "$G/egit.py" "$V/egitim" "$R/alan_$width" --device "$D" --exclude-width "$width" ${opt[@]+"${opt[@]}"}
    done
    ;;
  tespit)
    "$P" "$G/kucuk_tespit.py" "$M" "$E/paths.json" "$R/kucuk" --device "$D"
    ;;
  ozel_karsilastirma)
    "$P" "$G/alan.py" "$V" "$R/kucuk/best.pt" "$L/ozel/alan" --device "$D"
    ;;
  kaggle)
    "$P" "$G/kaggle_paketi.py" "$V/egitim" "$L/kaggle/girdi"
    ;;
  prova)
    [[ "${2:-prova}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
    "$P" "$G/paketle.py" "$V/test" "$R/model" "$L/${2:-prova}/takimlar"
    ;;
  *) echo 'Aşamalar: veri egit test aktarim tespit ozel_karsilastirma kaggle prova' >&2;exit 2;;
esac
