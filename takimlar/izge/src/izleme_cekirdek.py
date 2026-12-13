"""İnceleme aracının çekirdeği (arayüzden bağımsız, test edilebilir): işaret oturumu, geri alma, sonuç, video okuyucu.

MANUEL İŞARETLEME: görüntüdeki hayvan hareketini/taşmayı otomatik algılayan bir yöntem UYGULANMADI.
Durumları (içeride/dışarıda/gözlenemiyor), ilk görünür belirtiyi ve insanın ilk göründüğü anı kullanıcı işaretler;
araç yalnız bu işaretlerden mevcut deney hattını (tasma_dedektoru + olay_metrigi) çalıştırır.
Gizlilik: kare, ses, dosya yolu ve dosya adı hiçbir yerde saklanmaz; yalnız klip kodu (klipA/klipB) ve saniyeler.
"""
import copy
import json
import math
import shutil
import subprocess

import deney1
from tasma_dedektoru import alarmla

DURUMLAR = {"i": "ici", "d": "disi", "g": "gozlenemiyor"}
KLIPLER = {"A": ("klipA", "müdahale klibi"), "B": ("klipB", "kendiliğinden düzelen klip")}
ORNEK_ESIK = 30.0


class Klip:
    def __init__(self, harf):
        self.harf, (self.kod, self.rol) = harf, KLIPLER[harf]
        self.sure = None            # klip uzunluğu (sn)
        self.durak = "1"            # etkin durak
        self.gecisler = {}          # durak -> {t: durum}
        self.sinir = {}             # durak -> ("cizildi", (x0,y0,x1,y1) normalize) | ("gorunmuyor", None)
        self.belirti = None         # (t, durak)
        self.insan = None           # t
        self.geri = []              # geri alma yığını (anlık görüntüler)

    def _durum(self):
        return copy.deepcopy((self.gecisler, self.sinir, self.belirti, self.insan))

    def _yukle(self, d):
        self.gecisler, self.sinir, self.belirti, self.insan = d

    def _kaydet_geri(self):
        self.geri.append(self._durum())


def _t(t):
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
        raise ValueError(f"geçersiz zaman: {t!r}")
    return round(float(t), 3)


class Oturum:
    def __init__(self):
        self.klipler = {h: Klip(h) for h in KLIPLER}

    def klip_ac(self, harf, sure):
        k = self.klipler[harf]
        if not (isinstance(sure, (int, float)) and math.isfinite(sure) and sure > 0):
            raise ValueError("klip uzunluğu geçersiz")
        self.klipler[harf] = k = Klip(harf)  # yeni klip: önceki işaretler silinir
        k.sure = float(sure)
        return k

    def isaretle(self, harf, t, tus):
        """i/d/g: o saniyeden itibaren durum. b: ilk görünür belirti. h: insan ilk göründü."""
        k, t = self.klipler[harf], _t(t)
        if k.sure is None:
            raise ValueError("önce klip açın")
        if t >= k.sure:
            raise ValueError("işaret klip sonundan önce olmalı")
        k._kaydet_geri()
        if tus in DURUMLAR:
            k.gecisler.setdefault(k.durak, {})[t] = DURUMLAR[tus]
        elif tus == "b":
            k.belirti = (t, k.durak)
        elif tus == "h":
            k.insan = t
        else:
            k.geri.pop()
            raise ValueError(f"bilinmeyen tuş: {tus}")

    def durak_sec(self, harf, durak):
        self.klipler[harf].durak = str(durak)

    def sinir_isaretle(self, harf, bicim, dikdortgen=None):
        k = self.klipler[harf]
        k._kaydet_geri()
        if bicim == "gorunmuyor":
            k.sinir[k.durak] = ("gorunmuyor", None)
        else:
            x0, y0, x1, y1 = dikdortgen
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                k.geri.pop()
                raise ValueError("sınır dikdörtgeni geçersiz")
            k.sinir[k.durak] = ("cizildi", (x0, y0, x1, y1))

    def geri_al(self, harf):
        k = self.klipler[harf]
        if not k.geri:
            return False
        k._yukle(k.geri.pop())
        return True

    # --- mevcut deney hattının girdilerini üretir ---
    def hat_girdisi(self):
        gozlem, kayitlar, olaylar = [], [], []
        for h, k in self.klipler.items():
            if k.sure is None:
                continue
            kayitlar.append({"id": k.kod, "tur": "secilmis_pozitif", "bas": 0, "son": k.sure, "gozlenemeyen": []})
            for durak, g in sorted(k.gecisler.items()):
                if k.sinir.get(durak, (None,))[0] != "cizildi":
                    continue  # sınırı işaretlenmeyen/seçilemeyen durak değerlendirilemez
                for t in sorted(g):
                    gozlem.append((k.kod, durak, float(t), g[t]))
                son_t = max(g)
                if son_t < k.sure:
                    gozlem.append((k.kod, durak, k.sure, g[son_t]))  # kapanış satırı: son durum klip sonuna kadar
            if k.belirti and k.sinir.get(k.belirti[1], (None,))[0] == "cizildi" and k.belirti[0] < k.sure:
                o = {"id": "E1", "kayit": k.kod, "durak": k.belirti[1], "bas": k.belirti[0], "son": k.sure}
                if k.insan is not None and k.insan < k.sure:
                    o["insan"] = k.insan
                olaylar.append(o)
        return gozlem, {"kayitlar": kayitlar, "olaylar": olaylar}

    def sonuc(self, esik=ORNEK_ESIK):
        """Tek görünüm: müdahale klibi + karşılaştırma klibi. Eksik/seçilemeyen her şey 'değerlendirilemedi'."""
        gozlem, etiket = self.hat_girdisi()
        alarmlar, metrik, _ = deney1.calistir(gozlem, etiket, esik, None, "gecis")
        canli = metrik["canli"]
        r = {"esik": esik, "A": self._a(alarmlar, canli, esik), "B": self._b(alarmlar, esik)}
        return r

    def _ned(self, k, durak=None):
        if k.sure is None:
            return "klip açılmadı"
        d = durak or (k.belirti[1] if k.belirti else None)
        if d is not None:
            s = k.sinir.get(d)
            if s is None:
                return f"durak {d} sınırı işaretlenmedi"
            if s[0] == "gorunmuyor":
                return f"durak {d} sınırı seçilemiyor"
        return None

    def _a(self, alarmlar, canli, esik):
        k = self.klipler["A"]; r = {"kod": k.kod}
        nedenler = []
        if k.sure is None:
            return {**r, "degerlendirilemedi": ["klip açılmadı"]}
        if k.belirti is None:
            nedenler.append("ilk görünür belirti (b) işaretlenmedi")
        n = self._ned(k)
        if n:
            nedenler.append(n)
        ilk_belirti = k.belirti[0] if k.belirti else None
        r["ilk_belirti"], r["insan"] = ilk_belirti, k.insan
        d = k.belirti[1] if k.belirti else None
        mine = sorted(a[2] for a in alarmlar if a[0] == k.kod and (d is None or a[1] == d))
        r["alarmlar"] = mine
        r["canli_uyumlu"] = all(canli.get(a, False) for a in alarmlar if a[0] == k.kod)
        if nedenler:
            r["degerlendirilemedi"] = nedenler
            return r
        sonra = [t for t in mine if t >= ilk_belirti]
        r["belirtiden_once_alarm"] = [t for t in mine if t < ilk_belirti]
        r["ilk_alarm"] = sonra[0] if sonra else None
        if r["ilk_alarm"] is None:
            r["sonuc"] = "alarm çıkmadı (kaçırıldı)"
        else:
            r["belirtiden_alarma_sn"] = round(r["ilk_alarm"] - ilk_belirti, 3)
            if k.insan is None:
                r["insandan_once"] = None
                r["insan_notu"] = "insanın ilk göründüğü an (h) işaretlenmedi → değerlendirilemedi"
            else:
                r["insandan_once"] = r["ilk_alarm"] < k.insan
                r["alarm_insan_farki_sn"] = round(k.insan - r["ilk_alarm"], 3)  # + : alarm insandan önce
        r["zaman_notu"] = "alarm zamanı = alarm üretim anı (yalnız o ana kadarki işaretlerle doğrulanır)"
        return r

    def _b(self, alarmlar, esik):
        k = self.klipler["B"]; r = {"kod": k.kod}
        if k.sure is None:
            return {**r, "degerlendirilemedi": ["klip açılmadı"]}
        nedenler = []
        izlenen = [d for d in k.gecisler]
        if not izlenen:
            nedenler.append("hiç durum işaretlenmedi")
        for d in izlenen:
            n = self._ned(k, d)
            if n:
                nedenler.append(n)
        mine = sorted(a[2] for a in alarmlar if a[0] == k.kod)
        r["alarmlar"] = mine
        if nedenler and not mine:
            r["degerlendirilemedi"] = nedenler
        else:
            r["alarm_var"] = bool(mine)
            if nedenler:
                r["notlar"] = nedenler
        return r

    def canli_alarmlar(self, harf, simdi, esik=ORNEK_ESIK):
        """Klip 'simdi' anındayken, yalnız t<=simdi işaretleriyle üretilebilen alarmlar (gelecek işaret görülmez)."""
        k = self.klipler[harf]
        satirlar = [(k.kod, d, t, g[t]) for d, g in k.gecisler.items() if k.sinir.get(d, (None,))[0] == "cizildi" for t in g if t <= simdi]
        return alarmla(satirlar, esik, "gecis", ufuk=simdi)

    def disa_aktar(self, onek):
        """Yalnız saniyeler: deney1.py ile uyumlu CSV/JSON. Dosya yolu/adı/kare saklanmaz. Kullanıcı isteyince çağrılır."""
        gozlem, etiket = self.hat_girdisi()
        with open(onek + "_gozlem.csv", "w", encoding="utf-8", newline="") as f:
            f.write("kayit,durak,t,durum\n")
            for kayit, durak, t, durum in gozlem:
                f.write(f"{kayit},{durak},{t:g},{durum}\n")
        with open(onek + "_etiket.json", "w", encoding="utf-8") as f:
            json.dump(etiket, f, ensure_ascii=False, indent=1)
        return onek + "_gozlem.csv", onek + "_etiket.json"


# ---------------- video (ffmpeg/ffprobe; ek kurulum yok) ----------------
class VideoHatasi(Exception):
    pass


def ffmpeg_yolu():
    f, p = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not f or not p:
        raise VideoHatasi("ffmpeg/ffprobe bulunamadı (macOS: brew install ffmpeg)")
    return f, p


class VideoKaynak:
    """Yolu YALNIZ açmak için kullanır; yolu/adı özellik olarak tutmaz ve hiçbir yere yazmaz."""

    def __init__(self, yol, genislik=800):
        self._ff, ffprobe = ffmpeg_yolu()
        self._yol = yol
        self.genislik = genislik
        try:
            c = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
                                "-of", "json", yol], capture_output=True, text=True, timeout=30)
            d = json.loads(c.stdout)
            self.sure = float(d["format"]["duration"])
            w, h = d["streams"][0]["width"], d["streams"][0]["height"]
        except Exception as e:
            raise VideoHatasi("video açılamadı (bozuk dosya veya desteklenmeyen biçim)") from e
        self.kare_w = min(genislik, w) // 2 * 2
        self.kare_h = max(2, int(round(h * self.kare_w / w)) // 2 * 2)

    def _komut(self, t, fps=None, tek=False):
        vf = f"scale={self.kare_w}:{self.kare_h}" + (f",fps={fps}" if fps else "")
        k = [self._ff, "-v", "error", "-ss", f"{t:.3f}", "-i", self._yol, "-an", "-vf", vf]
        if tek:
            k += ["-frames:v", "1"]
        return k + ["-f", "image2pipe", "-vcodec", "ppm", "-"]

    def kare(self, t):
        """t anındaki kareyi PPM baytları olarak döndürür (yalnız bellekte)."""
        t = min(max(0.0, t), max(0.0, self.sure - 0.05))
        c = subprocess.run(self._komut(t, tek=True), capture_output=True, timeout=30)
        if not c.stdout.startswith(b"P6"):
            raise VideoHatasi("kare okunamadı")
        return c.stdout

    def akis(self, t0, fps=10):
        """Sürekli oynatma: (kare_zamani, ppm) üretir. Çağıran kapatmak için .close() çağırır."""
        p = subprocess.Popen(self._komut(max(0.0, t0), fps=fps), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        boyut = self.kare_w * self.kare_h * 3
        baslik = f"P6\n{self.kare_w} {self.kare_h}\n255\n".encode()
        n = 0
        try:
            while True:
                b = p.stdout.read(len(baslik) + boyut)
                if len(b) < len(baslik) + boyut:
                    return
                yield t0 + n / fps, b
                n += 1
        finally:
            p.kill()
            p.wait()
            p.stdout.close()


def _sn(x):
    return "—" if x is None else f"{x:g} sn"


def sonuc_metni(r):
    """Tek görünümde iki klibin sonucu (Türkçe). Eksik/seçilemeyen her şey 'değerlendirilemedi'."""
    a, b = r["A"], r["B"]
    s = [f"ÖRNEK EŞİK: {r['esik']:g} sn (saha önerisi değil; tek klip çifti model seçtirmez)", ""]
    s.append(f"[{a['kod']} — müdahale klibi]")
    if a.get("degerlendirilemedi"):
        s.append("  DEĞERLENDİRİLEMEDİ: " + "; ".join(a["degerlendirilemedi"]))
    if "ilk_belirti" in a:
        s.append(f"  İlk görünür belirti : {_sn(a['ilk_belirti'])}")
    if "ilk_alarm" in a:
        s.append(f"  İlk alarm           : {_sn(a['ilk_alarm'])}" + (f"  (belirtiden {a['belirtiden_alarma_sn']:g} sn sonra)" if a["ilk_alarm"] is not None else "  (alarm çıkmadı → kaçırıldı)"))
        if a.get("belirtiden_once_alarm"):
            s.append(f"  Belirtiden ÖNCE alarm: {', '.join(f'{t:g}' for t in a['belirtiden_once_alarm'])} sn (işaretli belirtiden önce)")
    s.append(f"  İnsan ilk göründü   : {_sn(a.get('insan'))}")
    if a.get("ilk_alarm") is not None:
        if a.get("insandan_once") is None:
            s.append("  İnsandan önce mi    : DEĞERLENDİRİLEMEDİ (h işaretlenmedi)")
        elif a["insandan_once"]:
            s.append(f"  İnsandan önce mi    : EVET, alarm insandan {a['alarm_insan_farki_sn']:g} sn önce")
        else:
            s.append(f"  İnsandan önce mi    : HAYIR, alarm insandan {-a['alarm_insan_farki_sn']:g} sn sonra/aynı an")
        s.append("  Karşılaştırmada kullanılan zaman: alarm ÜRETİM anı"
                 + (" (yalnız o ana kadarki işaretlerle üretilebildiği doğrulandı)" if a.get("canli_uyumlu") else " (UYARI: canlı üretilebilirlik doğrulanamadı)"))
    s += ["", f"[{b['kod']} — kendiliğinden düzelen klip]"]
    if b.get("degerlendirilemedi"):
        s.append("  DEĞERLENDİRİLEMEDİ: " + "; ".join(b["degerlendirilemedi"]))
    elif "alarm_var" in b:
        s.append("  Alarm: " + (f"ÇIKTI (t = {', '.join(f'{t:g}' for t in b['alarmlar'])} sn) → bu klipte gereksiz alarm" if b["alarm_var"] else "ÇIKMADI"))
        for n in b.get("notlar", []):
            s.append(f"  Not: {n}")
    s += ["", "Bu sonuç tek klip çiftinden gelir: bir sonraki deneyi aday gösterir, modeli seçtirmez ve saha başarımı değildir."]
    return "\n".join(s)
