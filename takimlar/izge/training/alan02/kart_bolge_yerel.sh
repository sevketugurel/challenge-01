#!/bin/bash
# Yeni ve ayrı çıktı dizini kullan. Sadece izinli açık provayı oku.
set -eu
umask 077
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
A=takimlar/izge/training/alan02
P=.yerel/env/vision/bin/python
MODEL=.yerel/o1-1212/zoo/8220-embedded.onnx
mkdir -p .yerel/alan02/kart
H="$(mktemp -d .yerel/alan02/kart/bolge-tekrar.XXXXXXXX)"
Q="$H/final2/IZGE-ACIK-PROVA-02-A5"
"$P" "$A/kart_paket.py" ../IZGE-ACIK-PROVA-01.zip "$H/final"
"$P" "$A/kart_bolge_paket.py" "$H/final/IZGE-ACIK-PROVA-02.zip" "$H/final2"
{
    for t in kart_test kart_bolge_test; do
        rc=0
        IZGE_KART_CPU="$MODEL" "$P" -B "$Q/$t.py" -v >"$H/a5-$t.log" 2>&1 || rc=$?
        echo "$t exit=$rc"
        test "$rc" -eq 0
    done
    for req in deneme devam; do
        rc=0
        "$P" -B "$Q/oturum.py" "$H/bolge" --host-ti "$MODEL" --phases density >"$H/a5-$req.log" 2>&1 || rc=$?
        echo "$req exit=$rc"
        test "$rc" -eq 0
    done
    rc=0
    "$P" -B "$Q/oturum.py" "$H/engelli" --authorized-until 2000-01-01T00:00:00+03:00 --phases density >"$H/a5-sure.log" 2>&1 || rc=$?
    echo "süre exit=$rc expected=1"
    test "$rc" -eq 1
    test ! -e "$H/engelli"
} >"$H/a5-kod.txt"
"$P" "$A/kart_yuk.py" "$H"
echo "Bölgesel maliyet $H/rapor"
