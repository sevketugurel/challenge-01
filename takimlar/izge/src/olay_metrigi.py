"""Olay düzeyi metrik (yalnızca standart kütüphane). Yalnızca PUANLAMA mantığını sınar; görsel başarım ölçmez.

Terimler: kamera = görüntü kaynağı, durak = tek hayvan yeri. Tüm aralıklar yarı açık [bas, son).
Kimlik kapsamları: kayıt id'si global benzersiz; olay id'si KAYIT içinde benzersiz (anahtar: (kayit, id));
alarm id'si kayıt içinde benzersiz (yalnızca bilgi amaçlı).
Ön koşul (doğrulanamaz): aynı kameranın kesintisiz kayıtları zamanda çakışmaz. Kayıt-göreli zamanlar
ayrı klipler için bunu kanıtlamaz; çağıran sorumludur.
"""
import json
import math
from statistics import median

TURLER = ("kesintisiz", "secilmis_pozitif")


def _sayi(x, ad):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"sonlu sayı değil: {ad}={x!r}")
    return x


def _aralik(a, b, ad):
    _sayi(a, ad + ".bas"); _sayi(b, ad + ".son")
    if not a < b:
        raise ValueError(f"süre pozitif değil: {ad} [{a},{b})")


def _birlestir(araliklar):
    cikti = []
    for a, b in sorted(araliklar):
        if cikti and a <= cikti[-1][1]:
            cikti[-1][1] = max(cikti[-1][1], b)
        else:
            cikti.append([a, b])
    return cikti


def _kapsama(araliklar, a, b):
    return sum(max(0, min(b, y) - max(a, x)) for x, y in _birlestir(araliklar))


def dogrula(veri):
    kayit = {}
    for k in veri["kayitlar"]:
        if k["id"] in kayit:
            raise ValueError(f"yinelenen kayıt id: {k['id']}")
        if k["tur"] not in TURLER:
            raise ValueError(f"bilinmeyen tür: {k['tur']}")
        _aralik(k["bas"], k["son"], f"kayit {k['id']}")
        for g in k["gozlenemeyen"]:
            _aralik(g[0], g[1], f"gozlenemeyen {k['id']}")
            if g[0] < k["bas"] or g[1] > k["son"]:
                raise ValueError(f"gözlenemeyen aralık kayıt dışında: {k['id']}")
        kayit[k["id"]] = k
    anahtarlar = set()
    for o in veri["olaylar"]:
        if o["kayit"] not in kayit:
            raise ValueError(f"olay bilinmeyen kayda bağlı: {o['id']}")
        _aralik(o["bas"], o["son"], f"olay {o['id']}")
        k = kayit[o["kayit"]]
        if o["bas"] < k["bas"] or o["son"] > k["son"]:
            raise ValueError(f"olay kayıt dışında: {o['id']}")
        if (o["kayit"], o["id"]) in anahtarlar:
            raise ValueError(f"kayıt içinde yinelenen olay id: {o['kayit']}/{o['id']}")
        anahtarlar.add((o["kayit"], o["id"]))
    olaylar = veri["olaylar"]
    for i, o in enumerate(olaylar):
        for p in olaylar[i + 1:]:
            if (o["kayit"], o["durak"]) == (p["kayit"], p["durak"]) and max(o["bas"], p["bas"]) < min(o["son"], p["son"]):
                raise ValueError(f"çakışan olaylar {o['id']} {p['id']}")
    gorulen = set()
    for a in veri["alarmlar"]:
        if a["kayit"] not in kayit:
            raise ValueError(f"alarm bilinmeyen kayda bağlı: {a['id']}")
        _sayi(a["t"], f"alarm {a['id']}.t")
        k = kayit[a["kayit"]]
        if not k["bas"] <= a["t"] < k["son"]:
            raise ValueError(f"alarm kayıt dışında: {a['id']} t={a['t']}")
        if (a["kayit"], a["id"]) in gorulen:
            raise ValueError(f"kayıt içinde yinelenen alarm id: {a['kayit']}/{a['id']}")
        gorulen.add((a["kayit"], a["id"]))
    return kayit


def hesapla(veri):
    kayit = dogrula(veri)
    olaylar, alarmlar = veri["olaylar"], veri["alarmlar"]

    def gozlenemez(k, t):
        return any(a <= t < b for a, b in kayit[k]["gozlenemeyen"])

    def uygun(o):  # tamamen gözlenemeyen olay payda dışı
        return _kapsama(kayit[o["kayit"]]["gozlenemeyen"], o["bas"], o["son"]) < o["son"] - o["bas"]

    uygun_olaylar = [o for o in olaylar if uygun(o)]
    eslesen, tekrar, disi, yanlis, gecikme = {}, 0, 0, 0, []
    siniflar = []
    for a in sorted(alarmlar, key=lambda x: (x["t"], x["kayit"], x["id"])):
        k = a["kayit"]
        if gozlenemez(k, a["t"]):
            disi += 1
            siniflar.append((a, "degerlendirme_disi"))
            continue
        hedef = next((o for o in olaylar if o["kayit"] == k and o["durak"] == a["durak"] and o["bas"] <= a["t"] < o["son"]), None)
        if hedef is not None:
            anahtar = (hedef["kayit"], hedef["id"])
            if anahtar in eslesen:
                tekrar += 1
                siniflar.append((a, "tekrar"))
            else:
                eslesen[anahtar] = a["t"]
                gecikme.append(a["t"] - hedef["bas"])
                siniflar.append((a, "eslesen"))
        elif kayit[k]["tur"] == "kesintisiz":
            yanlis += 1
            siniflar.append((a, "yanlis"))
        else:
            siniflar.append((a, "klipte_eslesmeyen"))
    yakalanan = sum(1 for o in uygun_olaylar if (o["kayit"], o["id"]) in eslesen)
    gozlenebilir = 0
    for k in kayit.values():
        if k["tur"] == "kesintisiz":
            gozlenebilir += (k["son"] - k["bas"]) - _kapsama(k["gozlenemeyen"], k["bas"], k["son"])
    n = len(uygun_olaylar)
    return {
        "etiketli_olay": n, "yakalanan": yakalanan, "kacirilan": n - yakalanan,
        "olay_yakalama": yakalanan / n if n else None,
        "tekrar_bildirim": tekrar, "degerlendirme_disi_alarm": disi, "yanlis_alarm": yanlis,
        "gozlenebilir_kesintisiz_sure_sn": gozlenebilir,
        "yanlis_alarm_kamera_saat": yanlis / (gozlenebilir / 3600) if gozlenebilir > 0 else None,
        "medyan_gecikme_sn": median(gecikme) if gecikme else None,
        "degerlendirme_disi_olay": len(olaylar) - n,
        "ayrinti": {
            "olaylar": [{"kayit": o["kayit"], "id": o["id"], "durak": o["durak"], "bas": o["bas"],
                         "alarm_t": eslesen.get((o["kayit"], o["id"])), "uygun": uygun(o)} for o in olaylar],
            "alarmlar": [{"kayit": a["kayit"], "durak": a["durak"], "t": a["t"], "sinif": c} for a, c in siniflar],
        },
    }


if __name__ == "__main__":
    import sys
    with open(sys.argv[1], encoding="utf-8") as f:
        veri = json.load(f)
    print(json.dumps(hesapla(veri), indent=1, ensure_ascii=False))
