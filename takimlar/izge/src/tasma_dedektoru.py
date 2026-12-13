"""Zamansal referans yöntem: durak sınırı taşmasının KESİNTİSİZ süresi eşiği aşınca TEK alarm.

HİPOTEZ (saha kanıtı bekleyen varsayım): "Bir hayvanın kendi durak sınırını aşması kısa sürede düzelebilir.
Kesintisiz taşma süresi, kısa geçiş ile incelemeye değer uzamış taşmayı ayıran bir ilk işaret olabilir."

Bu modül YALNIZ gözlemleri ve ayarları okur; olay etiketlerini görmez.

Girdi: satırlar (kayit, durak, t, durum); durum ∈ {ici, disi, gozlenemiyor}; t = klip başına göre saniye.
Durum modeli — her (kayit, durak) çifti için bağımsız. Gözlemler zaman damgasından, kare sayısından DEĞİL, parçalara çevrilir:
  mod "ornek": örnek i, [t_i, min(t_{i+1}, t_i + maks_bosluk)) aralığını kapsar (son değer en çok maks_bosluk tutulur;
               sonraki örnek bundan uzaksa aradaki zaman KAPSAMSIZ = gözlenmedi).
  mod "gecis": satır, bir sonraki satıra kadar geçerli durum geçişidir. Son satır yalnız bitişi işaretler (süresiz).
Kurallar:
  * ici: taşma sayacı sıfırlanır VE alarm yeniden silahlanır.
  * disi: bitişik "disi" parçaları birleşir; kesintisiz süre = parça başlangıcından t0'a göre. Kesintisiz süre eşiğe
    ulaştığı an (t0+esik), o an hâlâ "disi" kapsamındaysa TEK alarm üretilir. Eşiği tam parça sonunda dolduran süre sayılmaz.
  * gozlenemiyor veya kapsamsız boşluk: süreklilik kopar, sayaç sıfırlanır; sonrasında taşma yeni t0 ile başlar.
    "Alarm verildi" işareti KORUNUR; yeniden alarm için önce "ici" gözlenmelidir (aynı taşmanın boşluk sonrası tekrar bildirimini önler).
Eşik komuttan verilir; varsayılan yoktur.

ZAMAN: alarmın "hesaplanan zamanı" t0+esik'tir. ufuk=T çevrimdışı tekrar filtresidir. Girdiyi tüketir.
Gerçek zamanlı, ölçüm geldiğinde üretim için akis.TasmaAkisi kullanın. Kapalı ufuk kuralı: T anında durum hâlâ "disi" ise T dahil.
"""
import math

DURUMLAR = ("ici", "disi", "gozlenemiyor")


def parcala(satirlar, mod, maks_bosluk=None, ufuk=None):
    """satirlar -> {(kayit,durak): [(a, b, durum, kapali), ...]} zaman sıralı.
    ufuk verilirse: yalnız t<=ufuk satırları hesaba katılır (girdi tüketilir) ve son satırın durumu ufka kadar tutulur
    (ornek modunda en çok maks_bosluk). kapali=True: parça ucu dahil (ufuktaki an)."""
    if mod not in ("ornek", "gecis"):
        raise ValueError(f"bilinmeyen mod: {mod}")
    if mod == "ornek" and (maks_bosluk is None or not (math.isfinite(maks_bosluk) and maks_bosluk > 0)):
        raise ValueError("ornek modunda pozitif maks_bosluk gerekli")
    gruplar = {}
    for kayit, durak, t, durum in satirlar:
        if ufuk is not None and isinstance(t, (int, float)) and not isinstance(t, bool) and t > ufuk:
            continue  # gelecek gözlem okunmaz
        if durum not in DURUMLAR:
            raise ValueError(f"bilinmeyen durum: {durum!r}")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError(f"geçersiz zaman: {t!r}")
        gruplar.setdefault((kayit, durak), []).append((t, durum))
    sonuc = {}
    for anahtar, g in gruplar.items():
        g.sort(key=lambda x: x[0])
        for (t1, _), (t2, _) in zip(g, g[1:]):
            if t1 == t2:
                raise ValueError(f"aynı zamanda iki gözlem: {anahtar} t={t1}")
        parcalar = []
        for i, (t, durum) in enumerate(g):
            if i + 1 < len(g):
                b = g[i + 1][0]
                if mod == "ornek":
                    b = min(b, t + maks_bosluk)
                kapali = False
            else:
                b, kapali = t, False  # ufuk yoksa son satır kapsam üretmez
                if ufuk is not None:
                    cap = t + maks_bosluk if mod == "ornek" else math.inf
                    b, kapali = min(ufuk, cap), ufuk < cap
            if b > t or kapali:
                parcalar.append((t, b, durum, kapali))
        sonuc[anahtar] = parcalar
    return sonuc


def alarmla(satirlar, esik, mod="ornek", maks_bosluk=None, ufuk=None):
    """Alarm listesi [(kayit, durak, t)] üretir. Etiket almaz.
    t = alarmın hesaplanan zamanı (t0+esik). ufuk=None: tüm kayıt bilinen geriye dönük hesap.
    ufuk=T: çevrimdışı kesit. Canlı üretimi kanıtlamaz."""
    if not (isinstance(esik, (int, float)) and math.isfinite(esik) and esik > 0):
        raise ValueError("esik pozitif ve sonlu olmalı")
    alarmlar = []
    for (kayit, durak), parcalar in sorted(parcala(satirlar, mod, maks_bosluk, ufuk).items()):
        t0 = None          # kesintisiz taşmanın başlangıcı
        verildi = False    # bu taşma için alarm verildi mi (ici ile silahlanır)
        onceki_son = None
        for a, b, durum, kapali in parcalar:
            if onceki_son is not None and a > onceki_son:
                t0 = None  # kapsamsız boşluk: süreklilik koptu
            onceki_son = b
            if durum == "ici":
                t0, verildi = None, False
            elif durum == "gozlenemiyor":
                t0 = None
            else:  # disi
                if t0 is None:
                    t0 = a
                if not verildi and (t0 + esik < b or (kapali and t0 + esik <= b)):
                    alarmlar.append((kayit, durak, t0 + esik))
                    verildi = True
    return sorted(alarmlar, key=lambda x: (x[2], x[0], x[1]))
