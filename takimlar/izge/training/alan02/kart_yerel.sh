#!/bin/bash
# Yalnız ana makinede, açık prova girdileriyle ölç. Ağ ve aktarım yok.
set -euo pipefail
umask 077
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
A="takimlar/izge/training/alan02"
P=".yerel/env/vision/bin/python"
mkdir -p .yerel/alan02/kart
H="$(mktemp -d .yerel/alan02/kart/tekrar.XXXXXXXX)"
Q="$H/final/IZGE-ACIK-PROVA-02"
MODEL=".yerel/o1-1212/zoo/8220-embedded.onnx"
"$P" "$A/kart_paket.py" ../IZGE-ACIK-PROVA-01.zip "$H/final"

denetim_calistir() {
    local name="$1" expected="$2" rc=0
    shift 2
    "$@" >"$H/$name.log" 2>&1 || rc=$?
    echo "$name exit=$rc expected=$expected"
    if [[ "$rc" -ne "$expected" ]]; then
        echo "Denetim başarısız $name" >&2
        exit 5
    fi
}
"$P" -B "$Q/oturum.py" "$H/kosu2" --host-ti "$MODEL" --phases recall-val
{
    denetim_calistir test 0 env IZGE_KART_CPU="$MODEL" "$P" -B "$Q/kart_test.py" -v
    denetim_calistir profil 0 "$P" -B "$Q/kart_profil.py" "$H/yerlesim.json" --host-ti "$MODEL"
    denetim_calistir kosu 0 "$P" -B "$Q/oturum.py" "$H/son" --host-ti "$MODEL" --phases flow,recall-val
    denetim_calistir tekrar 0 "$P" -B "$Q/oturum.py" "$H/son" --host-ti "$MODEL" --phases flow,recall-val
    denetim_calistir bes 2 "$P" -B "$Q/oturum.py" "$H/son" --host-ti "$MODEL" --phases five
    denetim_calistir zaman 1 "$P" -B "$Q/oturum.py" "$H/yasak" --authorized-until 2000-01-01T00:00:00+03:00 --phases flow
    test ! -e "$H/yasak"
} > "$H/dogrulama.txt"
"$P" "$A/kart_ozet.py" "$H" ../IZGE-HUMAN-REVIEW-01
echo "Yeni yerel kanıtlar $H/rapor"
