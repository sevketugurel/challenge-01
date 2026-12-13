import json, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from olay_metrigi import hesapla

def K(id, tur, son, goz=(), bas=0): return {"id": id, "tur": tur, "kamera": "c", "bas": bas, "son": son, "gozlenemeyen": [list(g) for g in goz]}
def O(id, kayit, bas, son, durak="a"): return {"id": id, "kayit": kayit, "durak": durak, "bas": bas, "son": son}
def A(id, kayit, t, durak="a"): return {"id": id, "kayit": kayit, "durak": durak, "t": t}
def V(k, o, a): return {"kayitlar": k, "olaylar": o, "alarmlar": a}
KES = lambda id="k", son=1000, goz=(): K(id, "kesintisiz", son, goz)

class T(unittest.TestCase):
    @unittest.skipUnless(os.path.isfile(os.path.join(os.path.dirname(__file__), "fixtures", "karma.json")), "Yerel örnek veri kaynak yedeğinde yok")
    def test_karma_elle_hesap(self):  # BEKLENEN_TUR3.md
        with open(os.path.join(os.path.dirname(__file__), "fixtures", "karma.json"), encoding="utf-8") as f:
            r = hesapla(json.load(f))
        self.assertEqual((r["etiketli_olay"], r["yakalanan"], r["kacirilan"]), (3, 2, 1))
        self.assertAlmostEqual(r["olay_yakalama"], 2 / 3)
        self.assertEqual((r["tekrar_bildirim"], r["degerlendirme_disi_alarm"], r["yanlis_alarm"]), (1, 1, 3))
        self.assertEqual(r["gozlenebilir_kesintisiz_sure_sn"], 10500)
        self.assertAlmostEqual(r["yanlis_alarm_kamera_saat"], 3 * 3600 / 10500)
        self.assertEqual(r["medyan_gecikme_sn"], 75)
    # korunan davranışlar
    def test_eslesen(self):
        r = hesapla(V([KES()], [O("e", "k", 100, 200)], [A("x", "k", 150)]))
        self.assertEqual((r["yakalanan"], r["yanlis_alarm"], r["medyan_gecikme_sn"]), (1, 0, 50))
    def test_kacirilan(self):
        r = hesapla(V([KES()], [O("e", "k", 100, 200)], []))
        self.assertEqual((r["yakalanan"], r["kacirilan"], r["medyan_gecikme_sn"]), (0, 1, None))
    def test_tekrar_yanlis_sayilmaz(self):
        r = hesapla(V([KES()], [O("e", "k", 100, 200)], [A("x", "k", 110), A("y", "k", 120)]))
        self.assertEqual((r["yakalanan"], r["tekrar_bildirim"], r["yanlis_alarm"]), (1, 1, 0))
    def test_eslesmeyen_alarm(self):
        self.assertEqual(hesapla(V([KES()], [], [A("x", "k", 500)]))["yanlis_alarm"], 1)
    def test_onset_oncesi(self):
        r = hesapla(V([KES()], [O("e", "k", 100, 200)], [A("x", "k", 99)]))
        self.assertEqual((r["yakalanan"], r["yanlis_alarm"]), (0, 1))
    def test_baska_kamera(self):
        r = hesapla(V([KES("k1"), KES("k2")], [O("e", "k1", 100, 200)], [A("x", "k2", 150)]))
        self.assertEqual((r["yakalanan"], r["yanlis_alarm"]), (0, 1))
    def test_sifir_pozitif(self):
        r = hesapla(V([KES(son=3600)], [], [A("x", "k", 5)]))
        self.assertIsNone(r["olay_yakalama"]); self.assertEqual(r["yanlis_alarm_kamera_saat"], 1.0)
    def test_sifir_sure_pozitif_klip(self):
        r = hesapla(V([K("p", "secilmis_pozitif", 600)], [O("e", "p", 100, 200)], [A("x", "p", 150)]))
        self.assertIsNone(r["yanlis_alarm_kamera_saat"]); self.assertEqual(r["olay_yakalama"], 1.0)
    def test_tamamen_gozlenemeyen_olay_dislanir(self):
        r = hesapla(V([KES(goz=[(50, 300)])], [O("e", "k", 100, 200)], []))
        self.assertIsNone(r["olay_yakalama"]); self.assertEqual(r["degerlendirme_disi_olay"], 1)
    def test_farkli_durakta_cakisma_serbest(self):
        r = hesapla(V([KES()], [O("e", "k", 100, 200), O("f", "k", 150, 250, "b")], []))
        self.assertEqual(r["etiketli_olay"], 2)
    def test_cakisan_olay_hata(self):
        with self.assertRaises(ValueError):
            hesapla(V([KES()], [O("e", "k", 100, 200), O("f", "k", 150, 250)], []))
    # Tur 3 regresyonları
    def test_R1_ortak_sinir_yalniz_sonraki_olay_her_sirada(self):
        for sira in (False, True):
            ev = [O("e1", "k", 100, 200), O("e2", "k", 200, 300)]
            r = hesapla(V([KES()], ev[::-1] if sira else ev, [A("x", "k", 200)]))
            self.assertEqual((r["yakalanan"], r["etiketli_olay"], r["medyan_gecikme_sn"]), (1, 2, 0))
            self.assertEqual(r["olay_yakalama"], 0.5)
    def test_R2_ayni_kayitta_yinelenen_olay_id_reddedilir(self):
        with self.assertRaises(ValueError):
            hesapla(V([KES()], [O("e", "k", 100, 200), O("e", "k", 300, 400)], [A("x", "k", 150)]))
    def test_R3_kayitlar_arasi_ayni_olay_id_tek_alarm_tek_tespit(self):
        r = hesapla(V([KES("k1"), KES("k2")], [O("e", "k1", 100, 200), O("e", "k2", 100, 200)], [A("x", "k1", 150)]))
        self.assertEqual((r["yakalanan"], r["etiketli_olay"], r["kacirilan"]), (1, 2, 1))
    def test_R4_gecersiz_girdiler(self):
        gecersiz = [
            V([K("k", "kesintisiz", 60)], [], [A("x", "k", 90)]),
            V([KES(), KES()], [], []),
            V([KES()], [], [A("x", "k", float("nan"))]),
            V([KES()], [O("e", "k", 100, 100)], []),
            V([K("k", "bilinmeyen", 100)], [], []),
            V([KES()], [O("e", "yok", 1, 2)], []),
            V([KES(son=100)], [O("e", "k", 50, 150)], []),
            V([KES()], [], [A("x", "k", 1), A("x", "k", 2)]),
            V([KES(son=1000, goz=[(0, 2000)])], [], []),
            V([K("k", "kesintisiz", float("inf"))], [], []),
        ]
        for v in gecersiz:
            with self.subTest(v=v), self.assertRaises(ValueError):
                hesapla(v)
    def test_R4b_alarm_kayit_sonunda_dislanir(self):
        with self.assertRaises(ValueError):
            hesapla(V([K("k", "kesintisiz", 60)], [], [A("x", "k", 60)]))  # yarı açık: son dahil değil
    def test_R5_gozlenemeyen_aralik_sonu(self):
        r = hesapla(V([KES(goz=[(50, 100)])], [], [A("a", "k", 99), A("b", "k", 100)]))
        self.assertEqual((r["degerlendirme_disi_alarm"], r["yanlis_alarm"]), (1, 1))
    def test_R6_sifir_gozlenebilir_sure(self):
        r = hesapla(V([KES(goz=[(0, 1000)])], [], [A("x", "k", 10)]))
        self.assertIsNone(r["yanlis_alarm_kamera_saat"]); self.assertEqual(r["degerlendirme_disi_alarm"], 1)
    def test_R7_gercek_olay_sirasinda_yanlis_durak(self):
        r = hesapla(V([KES()], [O("e", "k", 100, 200, "a")], [A("x", "k", 150, "b")]))
        self.assertEqual((r["yakalanan"], r["yanlis_alarm"]), (0, 1))
    def test_R8_payda_olay_suresini_dusmez(self):
        r = hesapla(V([KES(son=3600)], [O("e", "k", 0, 1800, "a")], [A("x", "k", 3000, "b")]))
        self.assertEqual(r["gozlenebilir_kesintisiz_sure_sn"], 3600); self.assertAlmostEqual(r["yanlis_alarm_kamera_saat"], 1.0)
    def test_R9_pozitif_klip_orani_degistirmez(self):
        a = hesapla(V([KES(son=3600)], [], [A("x", "k", 5)]))
        b = hesapla(V([KES(son=3600), K("p", "secilmis_pozitif", 600)], [O("e", "p", 100, 200)], [A("x", "k", 5), A("y", "p", 500, "b")]))
        self.assertEqual(a["yanlis_alarm_kamera_saat"], b["yanlis_alarm_kamera_saat"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
