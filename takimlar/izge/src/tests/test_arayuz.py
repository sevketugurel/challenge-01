"""Gerçek Tk penceresiyle arayüz denemesi (tkinter yoksa atlanır). Sentetik sahne; gerçek video yok."""
import os, sys, tempfile, time, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    import tkinter as tk
    KOK = tk.Tk(); KOK.withdraw(); KOK.destroy(); TK = True
except Exception:
    TK = False

@unittest.skipUnless(TK and os.system("command -v ffmpeg >/dev/null 2>&1") == 0, "tkinter/ffmpeg yok: arayüz testi atlandı")
class Arayuz(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import video_uret, izleme_araci
        cls.d = tempfile.TemporaryDirectory(); cls.yol = os.path.join(cls.d.name, "gizli_cifllik_adi.mp4"); video_uret.uret(cls.yol)
        cls.kok = tk.Tk(); cls.app = izleme_araci.Uygulama(cls.kok); cls.app.sessiz = True; cls.kok.update()
    @classmethod
    def tearDownClass(cls):
        cls.app.kapat(); cls.d.cleanup()
    def pompa(self, sn=0.0):
        son = time.time() + sn
        while True:
            self.kok.update()
            if time.time() >= son: break
            time.sleep(0.01)
    def cizim(self, x0, y0, x1, y1):
        c = self.app.tuval
        self.app.tus("r")
        c.event_generate("<ButtonPress-1>", x=x0, y=y0); c.event_generate("<B1-Motion>", x=x1, y=y1); c.event_generate("<ButtonRelease-1>", x=x1, y=y1); self.kok.update()
    def test_akis(self):
        a = self.app
        self.assertTrue(a.ac("A", self.yol)); self.assertTrue(a.ac("B", self.yol)); a.tus("Tab")
        self.assertEqual(a.aktif, "A")
        a.tus("i"); self.assertIn("önce sınırı çizin", a.mesaj.get())                      # sınır yokken işaret reddedilir
        self.cizim(40, 30, 120, 90); self.assertEqual(a.klip.sinir["1"][0], "cizildi")
        a.ara(0); a.tus("i"); a.ara(42); a.tus("d"); a.tus("b")
        a.ara(60); a.ara(10); a.ara(120); a.ara(42.0)                                       # ileri-geri sarma
        a.ara(97); a.tus("i"); a.ara(80); a.tus("h")
        self.assertEqual(sorted(a.klip.gecisler["1"].items()), [(0.0, "ici"), (42.0, "disi"), (97.0, "ici")])
        r = a.oturum.sonuc(30)["A"]; self.assertEqual((r["ilk_alarm"], r["insandan_once"], r["alarm_insan_farki_sn"]), (72, True, 8))
        metin = a.metin.get("1.0", "end")
        self.assertIn("EVET, alarm insandan 8 sn önce", metin); self.assertIn("MANUEL", self.kok.title() + a.tuval.itemcget(a.tuval.find_withtag("bindirme")[-1], "text"))
        a.tus("u")                                                                          # h geri alındı
        self.assertIn("DEĞERLENDİRİLEMEDİ (h işaretlenmedi)", a.metin.get("1.0", "end"))
        self.assertNotIn("EVET, alarm insandan 8 sn önce", a.metin.get("1.0", "end"))
        # klip B: kendiliğinden düzelen
        a.tus("Tab"); self.assertEqual(a.aktif, "B"); self.cizim(40, 30, 120, 90)
        a.ara(0); a.tus("i"); a.ara(20); a.tus("d"); a.ara(50); a.tus("i")
        self.assertIn("ÇIKMADI", a.metin.get("1.0", "end"))
        a.tus("n"); self.assertEqual(a.klip.sinir["1"][0], "gorunmuyor")
        self.assertIn("DEĞERLENDİRİLEMEDİ", a.metin.get("1.0", "end"))
    def test_oynatma_ve_isaret_zamani(self):
        a = self.app; a.ac("A", self.yol); a.aktif = "A"; self.cizim(40, 30, 120, 90)
        a.ara(40.0); a.tus("space"); self.assertTrue(a.oynuyor)
        self.pompa(2.0); t1 = a.konum["A"]
        self.assertTrue(40.8 < t1 < 42.8, t1)                                             # ~1x hızda ilerledi
        a.tus("d"); isaret = max(a.klip.gecisler["1"]); self.assertAlmostEqual(isaret, a.konum["A"], delta=0.3)
        a.tus("space"); self.assertFalse(a.oynuyor); t2 = a.konum["A"]; self.pompa(0.5); self.assertEqual(a.konum["A"], t2)  # duraklatınca durur
        a.ara(30.0); self.assertAlmostEqual(a.konum["A"], 30.0)                           # geri sarma
    def test_yol_ekranda_ve_bellekte_yok(self):
        a = self.app; a.ac("A", self.yol)
        goruntulenen = " ".join([self.kok.title(), a.mesaj.get(), a.metin.get("1.0", "end"), a.etkin_etiket.cget("text")])
        for yasak in ("gizli_cifllik_adi", self.d.name, ".mp4"): self.assertNotIn(yasak, goruntulenen)
        self.assertFalse(any(isinstance(v, str) and "gizli_cifllik_adi" in v for v in vars(a.oturum).values()))

if __name__ == "__main__":
    unittest.main(verbosity=2)
