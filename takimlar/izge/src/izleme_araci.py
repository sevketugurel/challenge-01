#!/usr/bin/env python3
"""Yerel video inceleme aracı (tkinter + ffmpeg; ek paket yok).

MANUEL İŞARETLEME: görüntüdeki hayvan hareketini otomatik algılayan bir yöntem UYGULANMADI. Durumları siz işaretlersiniz;
araç yalnız işaretlerinizden mevcut deney hattını çalıştırır. Video yerelde kalır; kare/ses/dosya yolu kaydedilmez.
"""
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

from izleme_cekirdek import ORNEK_ESIK, KLIPLER, Oturum, VideoHatasi, VideoKaynak, sonuc_metni

YARDIM = """TUŞLAR (klip açıkken)
 Boşluk   oynat / duraklat
 ← →      1 sn geri / ileri   (Shift: 5 sn)
 , .      0,2 sn geri / ileri (kare kare)
 i        hayvan durak İÇİNDE   (o andan itibaren)
 d        hayvan durak DIŞINDA  (o andan itibaren)
 g        GÖZLENEMİYOR          (o andan itibaren)
 b        İLK GÖRÜNÜR BELİRTİ   (yalnız müdahale klibi)
 h        İNSAN İLK GÖRÜNDÜ     (yalnız müdahale klibi)
 u / ⌫    SON işareti GERİ AL
 r        durak sınırını bir kez ÇİZ (fareyle sürükle)
 n        durak sınırı SEÇİLEMİYOR → bu durak değerlendirilemez
 1-9      etkin durak
 Tab      klip A ↔ B     s  işaretleri dışa aktar (yalnız saniyeler)
 q        çık
"""


class Uygulama:
    def __init__(self, kok, esik=ORNEK_ESIK):
        self.kok, self.oturum = kok, Oturum()
        self.video = {"A": None, "B": None}
        self.konum = {"A": 0.0, "B": 0.0}
        self.aktif, self.oynuyor, self.cizim, self._surukle = "A", False, False, None
        self._kuyruk, self._okuyucu, self._t0, self._w0 = queue.Queue(maxsize=6), None, 0.0, 0.0
        self.mesaj = tk.StringVar(value="Başlamak için bir klip açın.")
        self.esik_var = tk.StringVar(value=f"{esik:g}")
        self._foto, self.sessiz, self._bekleyen = None, False, None
        kok.title("Deney 1 — yerel klip inceleme (MANUEL işaretleme)")
        ust = tk.Frame(kok); ust.pack(fill="x")
        for h, (kod, rol) in KLIPLER.items():
            tk.Button(ust, text=f"Klip {h} aç ({rol})", command=lambda h=h: self.sec_ve_ac(h)).pack(side="left", padx=3, pady=3)
        tk.Label(ust, text="Örnek eşik (sn):").pack(side="left", padx=(12, 2))
        self.esik_kutu = tk.Entry(ust, textvariable=self.esik_var, width=5); self.esik_kutu.pack(side="left")
        self.esik_kutu.bind("<Return>", lambda e: (self.kok.focus_set(), self.guncelle()))
        self.etkin_etiket = tk.Label(ust, text="", font=("Helvetica", 12, "bold")); self.etkin_etiket.pack(side="right", padx=8)
        orta = tk.Frame(kok); orta.pack(fill="both", expand=True)
        sol = tk.Frame(orta); sol.pack(side="left")
        self.tuval = tk.Canvas(sol, width=800, height=450, bg="black", highlightthickness=0); self.tuval.pack()
        self.seri = tk.Canvas(sol, width=800, height=34, bg="#222", highlightthickness=0); self.seri.pack(fill="x")
        self.seri.bind("<Button-1>", self._seri_tikla)
        sag = tk.Frame(orta); sag.pack(side="left", fill="both", expand=True)
        self.metin = tk.Text(sag, width=62, height=36, font=("Menlo", 11), wrap="word"); self.metin.pack(fill="both", expand=True)
        tk.Label(kok, textvariable=self.mesaj, anchor="w", font=("Helvetica", 12)).pack(fill="x")
        self.tuval.bind("<ButtonPress-1>", self._fare_bas); self.tuval.bind("<B1-Motion>", self._fare_surukle)
        self.tuval.bind("<ButtonRelease-1>", self._fare_birak)
        kok.bind("<Key>", self._tus_olayi)
        kok.protocol("WM_DELETE_WINDOW", self.kapat)
        self.guncelle()
        self.kok.after(15, self._tik)

    # ---------- klip ----------
    def sec_ve_ac(self, h):
        yol = filedialog.askopenfilename(title=f"Klip {h} — kendi bilgisayarınızdan seçin", filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("Tümü", "*.*")])
        if yol:
            self.ac(h, yol)

    def ac(self, h, yol):
        self.duraklat()
        try:
            v = VideoKaynak(yol)
        except VideoHatasi as e:
            if not self.sessiz:
                messagebox.showerror("Video açılamadı", str(e))
            self.mesaj.set(f"HATA: {e}")
            return False
        self.video[h] = v
        self.oturum.klip_ac(h, v.sure)
        self.konum[h] = 0.0
        self.aktif = h
        self.ara(0.0)
        self.mesaj.set(f"Klip {h} açıldı. Önce durak sınırını çizin (r) veya seçilemiyorsa n; sonra i/d/g ile işaretleyin.")
        self.guncelle()
        return True

    @property
    def klip(self):
        return self.oturum.klipler[self.aktif]

    def degistir(self):
        self.duraklat(); self.aktif = "B" if self.aktif == "A" else "A"
        if self.video[self.aktif]:
            self.ara(self.konum[self.aktif])
        else:
            self.tuval.delete("all")
        self.guncelle()

    # ---------- zaman / oynatma ----------
    def ara(self, t):
        v = self.video[self.aktif]
        if not v:
            return
        was = self.oynuyor; self.duraklat()
        t = min(max(0.0, t), max(0.0, v.sure - 0.05))
        self.konum[self.aktif] = t
        try:
            self._goster(v.kare(t))
        except VideoHatasi as e:
            self.mesaj.set(f"HATA: {e}")
        self.guncelle()
        if was:
            self.oynat()

    def oynat(self):
        v = self.video[self.aktif]
        if not v or self.oynuyor:
            return
        self._bekleyen = None
        self.oynuyor = True; self._t0 = self.konum[self.aktif]; self._w0 = self.kok.tk.call("clock", "milliseconds") / 1000
        self._durdur_okuyucu = threading.Event()
        kuyruk, dur = queue.Queue(maxsize=6), self._durdur_okuyucu
        self._kuyruk = kuyruk

        def oku(g=v.akis(self._t0, 10)):
            try:
                for kare in g:
                    while not dur.is_set():
                        try:
                            kuyruk.put(kare, timeout=0.1); break
                        except queue.Full:
                            pass
                    if dur.is_set():
                        break
            finally:
                g.close(); kuyruk.put(None) if not dur.is_set() else None
        self._okuyucu = threading.Thread(target=oku, daemon=True); self._okuyucu.start()

    def duraklat(self):
        if self.oynuyor:
            self.oynuyor = False
            self._durdur_okuyucu.set()
            if self._okuyucu:
                self._okuyucu.join(timeout=2)

    def _tik(self):
        if self.oynuyor:
            simdi = self._t0 + (self.kok.tk.call("clock", "milliseconds") / 1000 - self._w0)
            son = None
            try:
                while True:
                    k = self._bekleyen or self._kuyruk.get_nowait()
                    self._bekleyen = None
                    if k is None:
                        self.duraklat(); break
                    if k[0] <= simdi:
                        son = k
                    else:
                        self._bekleyen = k; break
            except queue.Empty:
                pass
            if son:
                self.konum[self.aktif] = son[0]; self._goster(son[1]); self.guncelle(hafif=True)
        self.kok.after(15, self._tik)

    def _goster(self, ppm):
        self._foto = tk.PhotoImage(data=ppm)
        self.tuval.config(width=self._foto.width(), height=self._foto.height())
        self.tuval.delete("goruntu"); self.tuval.create_image(0, 0, image=self._foto, anchor="nw", tags="goruntu")
        self.tuval.tag_lower("goruntu"); self._ciz_bindirme()

    # ---------- işaretleme ----------
    def tus(self, ad, shift=False):
        """Test ve olay yönlendirme için tek giriş noktası."""
        h, k = self.aktif, self.klip
        try:
            if ad == "space":
                self.duraklat() if self.oynuyor else self.oynat()
            elif ad in ("Left", "Right"):
                self.ara(self.konum[h] + (5 if shift else 1) * (-1 if ad == "Left" else 1))
            elif ad in ("comma", "period"):
                self.ara(self.konum[h] + 0.2 * (-1 if ad == "comma" else 1))
            elif ad in ("i", "d", "g", "b", "h"):
                if not self.video[h]:
                    self.mesaj.set("Önce klip açın."); return
                if ad in ("b", "h") and h != "A":
                    self.mesaj.set("b ve h yalnız müdahale klibinde (A) kullanılır."); return
                if ad in ("i", "d", "g") and k.sinir.get(k.durak, (None,))[0] != "cizildi":
                    self.mesaj.set(f"Durak {k.durak}: önce sınırı çizin (r). Seçilemiyorsa n.")
                    return
                self.oturum.isaretle(h, self.konum[h], ad)
                self.mesaj.set(f"Klip {h} durak {k.durak}: t={self.konum[h]:.1f} sn → {ad}")
            elif ad in ("u", "BackSpace"):
                self.mesaj.set("Son işaret geri alındı." if self.oturum.geri_al(h) else "Geri alınacak işaret yok.")
            elif ad == "n":
                self.oturum.sinir_isaretle(h, "gorunmuyor"); self.mesaj.set(f"Durak {k.durak} sınırı SEÇİLEMİYOR → değerlendirilemez.")
            elif ad == "r":
                if not self.video[h]:
                    self.mesaj.set("Önce klip açın."); return
                self.cizim = True; self.mesaj.set(f"Durak {k.durak}: sınırı fareyle sürükleyerek çizin.")
            elif len(ad) == 1 and ad in "123456789":
                self.oturum.durak_sec(h, ad); self.mesaj.set(f"Etkin durak: {ad}")
            elif ad == "Tab":
                self.degistir(); return
            elif ad == "s":
                self.disa_aktar()
            elif ad == "q":
                self.kapat(); return
        except ValueError as e:
            self.mesaj.set(f"Geçersiz işaret: {e}")
        self.guncelle()

    def _tus_olayi(self, e):
        if isinstance(e.widget, tk.Entry):
            return
        self.tus(e.keysym, shift=bool(e.state & 1)); return "break"

    # ---------- sınır çizimi (fare) ----------
    def _fare_bas(self, e):
        if self.cizim:
            self._surukle = [e.x, e.y, e.x, e.y]

    def _fare_surukle(self, e):
        if self.cizim and self._surukle:
            self._surukle[2:] = [e.x, e.y]; self._ciz_bindirme()

    def _fare_birak(self, e):
        if self.cizim and self._surukle and self._foto:
            x0, y0, x1, y1 = self._surukle; w, h = self._foto.width(), self._foto.height()
            x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
            self.cizim, self._surukle = False, None
            try:
                self.oturum.sinir_isaretle(self.aktif, "cizildi", (max(0, x0) / w, max(0, y0) / h, min(w, x1) / w, min(h, y1) / h))
                self.mesaj.set(f"Durak {self.klip.durak} sınırı işaretlendi. Şimdi i/d/g ile durumu işaretleyin.")
            except ValueError as ex:
                self.mesaj.set(f"Sınır geçersiz: {ex}")
            self.guncelle()

    def _ciz_bindirme(self):
        self.tuval.delete("bindirme")
        if not self._foto:
            return
        w, h = self._foto.width(), self._foto.height(); k = self.klip
        for d, (tur, r) in k.sinir.items():
            if tur == "cizildi":
                x0, y0, x1, y1 = r
                self.tuval.create_rectangle(x0 * w, y0 * h, x1 * w, y1 * h, outline="#ffd400" if d == k.durak else "#888", width=2, tags="bindirme")
                self.tuval.create_text(x0 * w + 4, y0 * h + 4, text=f"durak {d}", anchor="nw", fill="#ffd400", tags="bindirme")
        if self._surukle:
            self.tuval.create_rectangle(*self._surukle, outline="cyan", dash=(4, 2), tags="bindirme")
        self.tuval.create_text(6, h - 6, anchor="sw", fill="white", font=("Menlo", 13, "bold"), tags="bindirme",
                               text=f"t = {self.konum[self.aktif]:.2f} sn   |   MANUEL işaretleme: otomatik algılama YOK")

    # ---------- şerit ----------
    def _seri_tikla(self, e):
        v = self.video[self.aktif]
        if v:
            self.ara(e.x / max(1, self.seri.winfo_width()) * v.sure)

    def _ciz_seri(self):
        self.seri.delete("all"); k = self.klip; v = self.video[self.aktif]
        if not v:
            return
        W = max(1, self.seri.winfo_width()); renk = {"ici": "#2e9e4f", "disi": "#d63b3b", "gozlenemiyor": "#777"}
        g = k.gecisler.get(k.durak, {}); ts = sorted(g)
        for i, t in enumerate(ts):
            son = ts[i + 1] if i + 1 < len(ts) else k.sure
            self.seri.create_rectangle(t / k.sure * W, 8, son / k.sure * W, 26, fill=renk[g[t]], width=0)
        if k.belirti:
            self.seri.create_text(k.belirti[0] / k.sure * W, 4, text="b", fill="yellow")
        if k.insan is not None:
            self.seri.create_text(k.insan / k.sure * W, 4, text="h", fill="cyan")
        x = self.konum[self.aktif] / k.sure * W
        self.seri.create_line(x, 0, x, 34, fill="white", width=2)

    # ---------- panel ----------
    def esik(self):
        try:
            e = float(self.esik_var.get().replace(",", "."))
            return e if e > 0 else ORNEK_ESIK
        except ValueError:
            return ORNEK_ESIK

    def guncelle(self, hafif=False):
        self._ciz_seri(); self._ciz_bindirme()
        k = self.klip
        self.etkin_etiket.config(text=f"Etkin: Klip {self.aktif} ({k.rol}) · durak {k.durak}")
        if hafif:
            return
        r = self.oturum.sonuc(self.esik())
        canli = self.oturum.canli_alarmlar(self.aktif, self.konum[self.aktif], self.esik()) if k.sure else []
        satir = [YARDIM, "—" * 40, sonuc_metni(r), "—" * 40,
                 f"CANLI GÖSTERGE (klip {self.aktif}, t={self.konum[self.aktif]:.1f} sn, yalnız bu ana kadarki işaretlerle): "
                 + ("ALARM var → " + ", ".join(f"d{a[1]}@{a[2]:g}" for a in canli) if canli else "alarm yok")]
        self.metin.config(state="normal"); self.metin.delete("1.0", "end"); self.metin.insert("1.0", "\n".join(satir)); self.metin.config(state="disabled")

    def disa_aktar(self):
        onek = filedialog.asksaveasfilename(title="İşaretleri kaydet (yalnız saniyeler; yol/kare/ses yok) — önek", defaultextension="")
        if onek:
            g, e = self.oturum.disa_aktar(onek)
            self.mesaj.set("Kaydedildi (yalnız saniyeler): " + g.rsplit('/', 1)[-1] + ", " + e.rsplit('/', 1)[-1])

    def kapat(self):
        self.duraklat(); self.kok.destroy()


def main():
    kok = tk.Tk()
    Uygulama(kok)
    kok.mainloop()


if __name__ == "__main__":
    sys.exit(main())
