import copy, os, sys, tempfile, unittest, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from izleme_cekirdek import Oturum, VideoKaynak, VideoHatasi, ffmpeg_yolu
import deney1

CIZ = (0.25, 0.25, 0.75, 0.75)
def hazir(sureA=130, sureB=130):
    o = Oturum(); o.klip_ac("A", sureA); o.klip_ac("B", sureB)
    for h in "AB":
        o.sinir_isaretle(h, "cizildi", CIZ)
    return o
def mudahale(o, insan=80):
    o.isaretle("A", 0, "i"); o.isaretle("A", 42, "d"); o.isaretle("A", 42, "b"); o.isaretle("A", 97, "i")
    if insan is not None:
        o.isaretle("A", insan, "h")

class Oturumu(unittest.TestCase):
    def test_regresyon_42_97_esik30_sonuc(self):
        o = hazir(); mudahale(o, 80)
        a = o.sonuc(30)["A"]
        self.assertEqual((a["ilk_belirti"], a["ilk_alarm"], a["insan"]), (42, 72, 80))
        self.assertEqual((a["belirtiden_alarma_sn"], a["alarm_insan_farki_sn"], a["insandan_once"]), (30, 8, True))
        self.assertTrue(a["canli_uyumlu"])
    def test_insan_alarmdan_once_ise_insandan_once_degil(self):
        o = hazir(); mudahale(o, 60)
        a = o.sonuc(30)["A"]
        self.assertFalse(a["insandan_once"]); self.assertEqual(a["alarm_insan_farki_sn"], -12)
    def test_geri_al_sonucu_gunceller(self):
        o = hazir(); mudahale(o, 80)
        self.assertEqual(o.sonuc(30)["A"]["ilk_alarm"], 72)
        self.assertTrue(o.geri_al("A"))      # h geri
        a = o.sonuc(30)["A"]; self.assertIsNone(a["insandan_once"]); self.assertIn("değerlendirilemedi", a["insan_notu"])
        self.assertTrue(o.geri_al("A"))      # i(97) geri: taşma klip sonuna kadar sürer → alarm hâlâ 72
        self.assertEqual(o.sonuc(30)["A"]["ilk_alarm"], 72)
        for _ in range(3):
            o.geri_al("A")                   # b, d(42), i(0)
        a = o.sonuc(30)["A"]
        self.assertIn("ilk görünür belirti (b) işaretlenmedi", a["degerlendirilemedi"])
        self.assertFalse(o.geri_al("A")) if not o.klipler["A"].geri else None
    def test_geri_al_alarmi_kaldirir(self):
        o = hazir()
        o.isaretle("B", 0, "i"); o.isaretle("B", 20, "d")
        self.assertTrue(o.sonuc(30)["B"]["alarm_var"])
        o.geri_al("B"); o.isaretle("B", 20, "d"); o.isaretle("B", 40, "i")   # 20 sn: eşik altı
        self.assertFalse(o.sonuc(30)["B"]["alarm_var"])
    def test_geri_al_sinir_ve_durak_durumunu_da_alir(self):
        o = hazir(); o.klipler["A"].sinir.clear()
        o.sinir_isaretle("A", "cizildi", CIZ); self.assertIn("1", o.klipler["A"].sinir)
        o.geri_al("A"); self.assertEqual(o.klipler["A"].sinir, {})
    def test_hata_durumunda_geri_yigini_bozulmaz(self):
        o = hazir(); n = len(o.klipler["A"].geri)
        for tus, t in (("x", 5), ("i", 130), ("i", -1), ("i", float("nan"))):
            with self.assertRaises(ValueError): o.isaretle("A", t, tus)
        with self.assertRaises(ValueError): o.sinir_isaretle("A", "cizildi", (0.5, 0.5, 0.2, 0.9))
        self.assertEqual(len(o.klipler["A"].geri), n)
    def test_sarma_isaret_zamanlarini_bozmaz(self):
        o = hazir(); a = o.klipler["A"]
        konum = 0.0
        def ara(t): nonlocal konum; konum = min(max(0.0, t), a.sure)
        ara(0); o.isaretle("A", konum, "i"); ara(42); o.isaretle("A", konum, "d"); o.isaretle("A", konum, "b")
        for t in (10, 120, 3, 129.9, 0, 97.0):         # ileri-geri sarma
            ara(t)
        self.assertEqual(sorted(a.gecisler["1"].items()), [(0.0, "ici"), (42.0, "disi")])
        o.isaretle("A", konum, "i")                    # 97'de
        self.assertEqual(sorted(a.gecisler["1"].items()), [(0.0, "ici"), (42.0, "disi"), (97.0, "ici")])
        self.assertEqual((a.belirti, o.sonuc(30)["A"]["ilk_alarm"]), ((42.0, "1"), 72))
    def test_ayni_ana_ikinci_isaret_oncekini_degistirir(self):
        o = hazir(); o.isaretle("A", 10, "d"); o.isaretle("A", 10, "i")
        self.assertEqual(o.klipler["A"].gecisler["1"], {10.0: "ici"})
    def test_degerlendirilemedi_durumlari(self):
        o = Oturum(); self.assertIn("klip açılmadı", o.sonuc()["A"]["degerlendirilemedi"])
        o = hazir(); mudahale(o); o.klipler["A"].sinir.clear()
        self.assertTrue(any("sınırı işaretlenmedi" in n for n in o.sonuc()["A"]["degerlendirilemedi"]))
        o = hazir(); o.durak_sec("A", "1"); mudahale(o); o.sinir_isaretle("A", "gorunmuyor")
        self.assertTrue(any("sınırı seçilemiyor" in n for n in o.sonuc()["A"]["degerlendirilemedi"]))
        o = hazir(); mudahale(o, insan=None)
        self.assertIsNone(o.sonuc()["A"]["insandan_once"]); self.assertEqual(o.sonuc()["A"]["ilk_alarm"], 72)
        o = hazir(); self.assertIn("hiç durum işaretlenmedi", o.sonuc()["B"]["degerlendirilemedi"])
    def test_B_kendiliginden_duzelen_alarm_yok(self):
        o = hazir(); o.isaretle("B", 0, "i"); o.isaretle("B", 20, "d"); o.isaretle("B", 50, "i")
        self.assertFalse(o.sonuc(30)["B"]["alarm_var"])     # 30 sn: eşik dolmadan düzeldi (esik tam ici anı → alarm yok)
    def test_gelecek_isaret_erken_alarma_sizmaz(self):
        o = hazir(); mudahale(o, 80)
        self.assertEqual(o.canli_alarmlar("A", 71.9, 30), [])
        self.assertEqual(o.canli_alarmlar("A", 72, 30), [("klipA", "1", 72)])
        self.assertEqual(o.canli_alarmlar("A", 41, 30), [])
        # gelecekteki işaret değişse de geçmiş canlı alarm değişmez
        o2 = copy.deepcopy(o); o2.isaretle("A", 100, "g"); o2.isaretle("A", 120, "d")
        self.assertEqual(o.canli_alarmlar("A", 90, 30), o2.canli_alarmlar("A", 90, 30))
    def test_iki_durak_bagimsiz(self):
        o = hazir(); a = o.klipler["A"]
        o.durak_sec("A", "1"); o.isaretle("A", 0, "i"); o.isaretle("A", 10, "d")
        o.durak_sec("A", "2"); o.sinir_isaretle("A", "cizildi", CIZ); o.isaretle("A", 0, "i"); o.isaretle("A", 5, "d"); o.isaretle("A", 20, "i")
        self.assertEqual(o.canli_alarmlar("A", 100, 30), [("klipA", "1", 40)])
    def test_disa_aktar_deney1_ile_ayni_sonuc_ve_yol_yok(self):
        o = hazir(); mudahale(o, 80)
        with tempfile.TemporaryDirectory() as d:
            g, e = o.disa_aktar(os.path.join(d, "x"))
            alarmlar, m, _ = deney1.calistir(deney1.gozlem_oku(g), deney1.etiket_oku(e), 30, None, "gecis")
            self.assertEqual(alarmlar, [("klipA", "1", 72)])
            with open(g, encoding='utf-8') as f1, open(e, encoding='utf-8') as f2:
                metin = f1.read() + f2.read()
            for yasak in (".mp4", "/Users", "/tmp", d):
                self.assertNotIn(yasak, metin)

@unittest.skipUnless(os.system("command -v ffmpeg >/dev/null 2>&1") == 0, "ffmpeg yok")
class Video(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import video_uret
        cls.vu = video_uret; cls.d = tempfile.TemporaryDirectory(); cls.yol = os.path.join(cls.d.name, "s.mp4"); video_uret.uret(cls.yol)
        cls.v = VideoKaynak(cls.yol, genislik=160)
    @classmethod
    def tearDownClass(cls): cls.d.cleanup()
    def piksel(self, ppm, x, y):
        i = ppm.index(b"255\n") + 4; k = i + (y * self.v.kare_w + x) * 3; return ppm[k]
    def test_sure_ve_boyut(self):
        self.assertAlmostEqual(self.v.sure, 130, delta=0.5); self.assertEqual((self.v.kare_w, self.v.kare_h), (160, 120))
    def test_kare_icerigi_zamana_uyar(self):
        for t, merkez in ((20, (80, 60)), (50, (140, 60)), (12, (140, 60)), (100, (80, 60))):
            self.assertGreater(self.piksel(self.v.kare(t), *merkez), 200, t)
        self.assertLess(self.piksel(self.v.kare(115), 80, 60), 60)     # görünürlük kaybı: hayvan yok
        self.assertLess(self.piksel(self.v.kare(115), 140, 60), 60)
    def test_ileri_geri_sarma_ayni_kareyi_verir(self):
        a = self.v.kare(42.6)
        for t in (100, 5, 125, 0, 60): self.v.kare(t)
        self.assertEqual(self.v.kare(42.6), a)
    def test_akis_zaman_ve_ara(self):
        g = self.v.akis(40.0, fps=5); kareler = [next(g) for _ in range(6)]; g.close()
        self.assertEqual([round(t, 1) for t, _ in kareler], [40.0, 40.2, 40.4, 40.6, 40.8, 41.0])
        self.assertGreater(self.piksel(kareler[-1][1], 80, 60), 200)  # t=41: içeride
        g = self.v.akis(43.0, fps=5); t, b = next(g); g.close(); self.assertGreater(self.piksel(b, 140, 60), 200)  # t=43: dışarıda
    def test_uctan_uca_sentetik_sahne_simule_kullanici(self):
        """Simüle kullanıcı: kareye bakıp (piksel) durum işaretler; kısa taşma, uzun taşma, görünürlük kaybı."""
        o = Oturum(); o.klip_ac("A", self.v.sure); o.klip_ac("B", self.v.sure)
        o.sinir_isaretle("A", "cizildi", CIZ); o.sinir_isaretle("B", "cizildi", CIZ)
        onceki = None
        for t in range(0, 130):
            ppm = self.v.kare(t + 0.1)
            durum = "d" if self.piksel(ppm, 140, 60) > 200 else ("i" if self.piksel(ppm, 80, 60) > 200 else "g")
            if durum != onceki:
                o.isaretle("A", t, durum); o.isaretle("B", t, durum); onceki = durum
        self.assertEqual(sorted(o.klipler["A"].gecisler["1"].items()),
                         [(0.0, "ici"), (10.0, "disi"), (15.0, "ici"), (42.0, "disi"), (97.0, "ici"), (110.0, "gozlenemiyor"), (120.0, "ici")])
        o.isaretle("A", 42, "b"); o.isaretle("A", 80, "h")
        a = o.sonuc(30)["A"]
        self.assertEqual((a["ilk_alarm"], a["belirtiden_alarma_sn"], a["insandan_once"], a["belirtiden_once_alarm"]), (72, 30, True, []))
        self.assertEqual(a["alarmlar"], [72])                       # 10–15 kısa taşma alarm üretmedi; 110–120 boşluk taşma sayılmadı
        self.assertEqual(o.sonuc(30)["B"]["alarm_var"], True)
        self.assertEqual(o.sonuc(60)["A"]["ilk_alarm"], None)       # eşik 60 sn: 55 sn'lik taşma alarm vermez

    def test_bozuk_dosya_acikca_reddedilir(self):
        bozuk = os.path.join(self.d.name, "b.mp4")
        with open(bozuk, "wb") as f: f.write(b"degil video")
        with self.assertRaises(VideoHatasi): VideoKaynak(bozuk)

if __name__ == "__main__":
    unittest.main(verbosity=2)
