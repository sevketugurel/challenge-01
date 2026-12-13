#!/usr/bin/env python3
"""Deney 1 zinciri: gözlemler -> üretilen alarmlar -> mevcut olay metriği -> Türkçe özet.

Dedektör yalnız gözlem dosyasını ve ayarları okur. Etiket dosyası SADECE değerlendirme adımında kullanılır.
Kullanım:  python3 src/deney1.py --gozlem G.csv --etiket E.json --esik SN --maks-bosluk SN [--mod ornek|gecis]
"""
import argparse
import csv
import json
import sys

from olay_metrigi import hesapla
from tasma_dedektoru import alarmla


def gozlem_oku(yol):
    satirlar = []
    with open(yol, encoding="utf-8", newline="") as f:
        okuyucu = csv.reader(s for s in f if s.strip() and not s.lstrip().startswith("#"))
        baslik = next(okuyucu, None)
        if baslik is None or [h.strip() for h in baslik] != ["kayit", "durak", "t", "durum"]:
            raise ValueError("gözlem başlığı 'kayit,durak,t,durum' olmalı")
        for no, r in enumerate(okuyucu, 2):
            if len(r) != 4:
                raise ValueError(f"gözlem satırı {no}: 4 alan beklenir")
            try:
                t = float(r[2])
            except ValueError:
                raise ValueError(f"gözlem satırı {no}: t sayı değil: {r[2]!r}") from None
            satirlar.append((r[0].strip(), r[1].strip(), t, r[3].strip()))
    return satirlar


def _bos_var(x, yol="etiket"):
    if x is None:
        raise ValueError(f"{yol}: doldurulmamış (null) alan var")
    if isinstance(x, dict):
        for k, v in x.items():
            _bos_var(v, f"{yol}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            _bos_var(v, f"{yol}[{i}]")


def etiket_oku(yol):
    with open(yol, encoding="utf-8") as f:
        e = json.load(f)
    _bos_var(e)
    return e


def canli_dogrula(gozlem, alarm, esik, mod, maks_bosluk):
    """Geriye uyumlu çevrimdışı ufuk kontrolü. Girdi tüketilir, canlı çalışma kanıtı değildir."""
    kayit, durak, t = alarm
    onceki = alarmla([g for g in gozlem if g[0] == kayit and g[1] == durak], esik, mod, maks_bosluk, ufuk=t)
    return alarm in onceki and all(a[2] <= t for a in onceki) and \
        alarm not in alarmla([g for g in gozlem if g[0] == kayit and g[1] == durak], esik, mod, maks_bosluk, ufuk=t - 1e-6)


def calistir(gozlem, etiket, esik, maks_bosluk, mod):
    """Zinciri çalıştırır; (alarmlar, metrik, atlanan_kayitlar) döndürür."""
    atlanan = sorted(k["id"] for k in etiket["kayitlar"] if k.get("durak_siniri", "gorunur") == "gorunmuyor")
    kayitlar = [k for k in etiket["kayitlar"] if k["id"] not in atlanan]
    gozlem = [g for g in gozlem if g[0] not in atlanan]
    alarmlar = alarmla(gozlem, esik, mod, maks_bosluk)  # etiket verilmez
    olaylar = [o for o in etiket["olaylar"] if o["kayit"] not in atlanan]
    veri = {"kayitlar": kayitlar, "olaylar": olaylar,
            "alarmlar": [{"id": f"a{i}", "kayit": k, "durak": d, "t": t} for i, (k, d, t) in enumerate(alarmlar, 1)]}
    metrik = hesapla(veri)
    insan = {(o["kayit"], o["id"]): o.get("insan") for o in olaylar}
    for o in metrik["ayrinti"]["olaylar"]:
        o["insan"] = insan[(o["kayit"], o["id"])]
    metrik["canli"] = {a: canli_dogrula(gozlem, a, esik, mod, maks_bosluk) for a in alarmlar}
    return alarmlar, metrik, atlanan


def _say(x, nd=2):
    return "tanımsız" if x is None else (f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x))


def ozet(alarmlar, m, atlanan, esik, maks_bosluk, mod):
    s = ["DENEY 1 ÖZETİ — taşma süresi eşiği (zamansal referans). HİPOTEZ saha kanıtı bekliyor.",
         f"Ayarlar: eşik={esik:g} sn, " + (f"maks_bosluk={_say(maks_bosluk)} sn, " if mod == "ornek" else "") + f"mod={mod}. Bu ayarlar bir saha önerisi değildir."]
    for k in atlanan:
        s.append(f"Kayıt {k}: durak sınırı seçilemiyor → hipotez bu kamera için DEĞERLENDİRİLEMEDİ (gözlem ve olaylar dışarıda).")
    s.append("Bu tekrar, alarmın canlı üretilebilir olduğunu kanıtlamaz. Akış ölçümü için akis.TasmaAkisi kullanın.")
    s.append(f"Üretilen alarm: {len(alarmlar)}")
    for a in m["ayrinti"]["alarmlar"]:
        ok = m["canli"].get((a["kayit"], a["durak"], a["t"]))
        s.append(f"  - {a['kayit']}/{a['durak']} t={_say(a['t'])} sn → {a['sinif']}; çevrimdışı ufuk uyumu: "
                 + ("evet" if ok else "HAYIR (yalnız geriye dönük hesap)"))
    s.append(f"Etiketli olay: {m['etiketli_olay']}, yakalanan: {m['yakalanan']}, kaçırılan: {m['kacirilan']}")
    s.append(f"Olay yakalama oranı: {_say(m['olay_yakalama'], 4)} ({m['yakalanan']}/{m['etiketli_olay']})")
    s.append(f"Yanlış alarm: {m['yanlis_alarm']}; gözlenebilir kesintisiz süre: {_say(m['gozlenebilir_kesintisiz_sure_sn'])} sn; "
             f"yanlış alarm/kamera-saat: {_say(m['yanlis_alarm_kamera_saat'], 4)}")
    s.append(f"Tekrar bildirim: {m['tekrar_bildirim']}; medyan gecikme (ilk işaretten alarma): {_say(m['medyan_gecikme_sn'])} sn")
    for o in m["ayrinti"]["olaylar"]:
        if not o["uygun"]:
            s.append(f"  Olay {o['kayit']}/{o['id']}: tamamen gözlenemez → değerlendirme dışı")
        elif o["alarm_t"] is None:
            s.append(f"  Olay {o['kayit']}/{o['id']} ({o['durak']}): KAÇIRILDI")
        elif o["insan"] is None:
            s.append(f"  Olay {o['kayit']}/{o['id']} ({o['durak']}): alarm t={_say(o['alarm_t'])} sn; insan zamanı girilmedi → insandan önce mi: ölçülemedi")
        else:
            k = o["insan"] - o["alarm_t"]
            s.append(f"  Olay {o['kayit']}/{o['id']} ({o['durak']}): alarm t={_say(o['alarm_t'])} sn, insan t={_say(o['insan'])} sn → "
                     + (f"[çevrimdışı varsayım, alarm üretim anı t={_say(o['alarm_t'])}] insandan {_say(k)} sn ÖNCE" if k > 0 else f"insandan ÖNCE DEĞİL ({_say(-k)} sn sonra/aynı an)"))
    s.append("Not: kurgusal/yerel gözlemlerle bu sayılar yalnız hattı doğrular; saha başarımı, alarm iş yükü ve cihaz gecikmesi ölçülmedi.")
    return "\n".join(s)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gozlem", required=True); p.add_argument("--etiket", required=True)
    p.add_argument("--esik", type=float, required=True, help="kesintisiz taşma eşiği (sn); varsayılan yok")
    p.add_argument("--maks-bosluk", type=float, help="ornek modunda bir gözlemin geçerli kaldığı en uzun süre (sn)")
    p.add_argument("--mod", choices=("ornek", "gecis"), default="ornek")
    p.add_argument("--json-cikti", help="ham sonucu JSON olarak yaz")
    a = p.parse_args(argv)
    try:
        alarmlar, m, atlanan = calistir(gozlem_oku(a.gozlem), etiket_oku(a.etiket), a.esik, a.maks_bosluk, a.mod)
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as h:
        print(f"HATA: {h}", file=sys.stderr)
        return 2
    print(ozet(alarmlar, m, atlanan, a.esik, a.maks_bosluk, a.mod))
    if a.json_cikti:
        with open(a.json_cikti, "w", encoding="utf-8") as f:
            json.dump({"alarmlar": alarmlar, "metrik": m}, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
