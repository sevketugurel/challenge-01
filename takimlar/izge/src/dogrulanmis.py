"""Otomatik adayları yalnız doğrulanmış gözlemlerle olay metriğine bağlar."""

import argparse
import json
from pathlib import Path

from olay_metrigi import hesapla


def degerlendir(etiket, adaylar):
    if etiket.get("origin") != "human_verified" or not etiket.get("kayitlar"):
        raise ValueError("Bağımsız, doğrulanmış olay penceresi ve görünürlük gerekli")
    mapping = etiket["bolgeler"]
    kayitlar = {r["id"]: r for r in etiket["kayitlar"]}
    for k, r in kayitlar.items():
        if not r.get("zaman_dogrulandi") or not mapping.get(k):
            raise ValueError("Kayıt ve bölge eşlemesi doğrulanmadı")
        if r["tur"] == "kesintisiz" and not r.get("eksiksiz_tarandi"):
            raise ValueError("Eksik incelenmiş kayıtta yanlış alarm ölçülemez")
    if not etiket["olaylar"] and not all(r.get("eksiksiz_tarandi") for r in kayitlar.values()):
        raise ValueError("Boş etiket, negatif örnek kabul edilemez")
    for e in etiket["olaylar"]:
        if e["durak"] not in mapping[e["kayit"]].values():
            raise ValueError("İnsan etiketinin durak eşlemesi yok")
    alarmlar = []
    for a in adaylar:
        if a.get("origin") != "auto_unverified":
            raise ValueError("Karşılaştırma veya not otomatik alarm olarak puanlanamaz")
        k = a["record"]
        if k not in kayitlar:
            continue
        if a["zone"] not in mapping[k]:
            raise ValueError("Bölge-durak eşlemesi eksik")
        r = kayitlar[k]
        if not r["bas"] <= a["emitted"] < r["son"]:
            continue
        alarmlar.append(dict(id=a["id"], kayit=k, durak=mapping[k][a["zone"]], t=a["emitted"]))
    return hesapla(dict(kayitlar=etiket["kayitlar"], olaylar=etiket["olaylar"], alarmlar=alarmlar))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("etiket", type=Path)
    p.add_argument("aday", type=Path)
    p.add_argument("sonuc", type=Path)
    a = p.parse_args()
    sonuc = degerlendir(json.loads(a.etiket.read_text()), json.loads(a.aday.read_text())["events"])
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, allow_nan=False))
