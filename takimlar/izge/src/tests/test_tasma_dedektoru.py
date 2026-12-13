import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tasma_dedektoru import alarmla

def S(kayit, durak, *olcumler):  # (t, durum) -> satırlar
    return [(kayit, durak, t, d) for t, d in olcumler]
ORN = dict(mod="ornek", maks_bosluk=15)

class T(unittest.TestCase):
    def test_kisa_tasma_sifirlanir_alarm_yok(self):
        g = S("k", "A", (0, "ici"), (10, "disi"), (20, "disi"), (30, "ici"), (40, "disi"), (50, "disi"), (60, "ici"))
        self.assertEqual(alarmla(g, 30, **ORN), [])  # 10–30 = 20 sn, 40–60 = 20 sn
    def test_uzun_tasma_tek_alarm_esik_aninda(self):
        g = S("k", "A", *[(t, "disi") for t in range(0, 100, 10)], (100, "ici"))
        self.assertEqual(alarmla(g, 30, **ORN), [("k", "A", 30)])  # sürerken tekrar alarm yok
    def test_esik_tam_parca_sonunda_dolarsa_sayilmaz(self):
        g = S("k", "A", (0, "disi"), (10, "disi"), (20, "disi"), (30, "ici"))  # kapsam [0,30): 30 sn dolmadı
        self.assertEqual(alarmla(g, 30, **ORN), [])
    def test_eksik_gozlem_bosluk_kopruleme(self):
        g = S("k", "A", (0, "disi"), (10, "disi"), (60, "disi"), (70, "disi"), (80, "ici"))  # 10→60 boşluk 50 > 15
        self.assertEqual(alarmla(g, 30, **ORN), [])  # köprülenseydi 0→70 alarm olurdu
    def test_gozlenemiyor_sayaci_sifirlar(self):
        g = S("k", "A", (0, "disi"), (10, "disi"), (20, "gozlenemiyor"), (30, "disi"), (40, "disi"), (50, "ici"))
        self.assertEqual(alarmla(g, 30, **ORN), [])
    def test_gozlenemiyor_sonrasi_ayni_tasma_tekrar_bildirilmez(self):
        g = S("k", "A", *[(t, "disi") for t in range(0, 50, 10)], (50, "gozlenemiyor"), *[(t, "disi") for t in range(60, 120, 10)], (120, "ici"))
        self.assertEqual(alarmla(g, 30, **ORN), [("k", "A", 30)])
    def test_ici_sonrasi_yeniden_alarm(self):
        g = S("k", "A", *[(t, "disi") for t in range(0, 50, 10)], (50, "ici"), (60, "ici"), *[(t, "disi") for t in range(70, 120, 10)], (120, "ici"))
        self.assertEqual(alarmla(g, 30, **ORN), [("k", "A", 30), ("k", "A", 100)])
    def test_iki_durak_bagimsiz_iç_ice_satirlar(self):
        a = S("k", "A", *[(t, "disi") for t in range(0, 60, 10)], (60, "ici"))
        b = S("k", "B", (0, "ici"), (10, "disi"), (20, "disi"), (30, "ici"), (40, "ici"))
        satirlar = [x for pr in zip(a, b + [None] * 10) for x in pr if x]
        self.assertEqual(alarmla(satirlar, 30, **ORN), [("k", "A", 30)])
        self.assertEqual(alarmla(a + b, 30, **ORN), alarmla(satirlar[::-1], 30, **ORN))  # sıra bağımsız
    def test_iki_kayit_bagimsiz(self):
        a = S("k1", "A", *[(t, "disi") for t in range(0, 50, 10)], (50, "ici"))
        b = S("k2", "A", (0, "ici"), (10, "disi"), (20, "disi"), (30, "ici"))
        self.assertEqual(alarmla(a + b, 30, **ORN), [("k1", "A", 30)])
    def test_zaman_damgasindan_sure_kare_sayisindan_degil(self):
        sik = S("k", "A", *[(t * 0.5, "disi") for t in range(0, 80)], (40, "ici"))   # 0,5 sn aralık, 80 kare
        seyrek = S("k", "A", (0, "disi"), (10, "disi"), (20, "disi"), (40, "ici"))    # 3 kare
        self.assertEqual(alarmla(sik, 30, **ORN), alarmla(seyrek, 30, mod="ornek", maks_bosluk=20))
    def test_gecis_modu(self):
        g = S("k", "A", (0, "ici"), (100, "disi"), (160, "ici"), (200, "ici"))
        self.assertEqual(alarmla(g, 30, mod="gecis"), [("k", "A", 130)])
        self.assertEqual(alarmla(S("k", "A", (0, "disi"), (20, "ici")), 30, mod="gecis"), [])
    def test_gecis_son_satir_kapsam_uretmez(self):
        self.assertEqual(alarmla(S("k", "A", (0, "ici"), (10, "disi")), 5, mod="gecis"), [])  # kapanış satırı yok
    def test_gecersiz_girdiler(self):
        for g, kw in [(S("k", "A", (0, "belki")), ORN), (S("k", "A", (0, "ici"), (0, "disi")), ORN),
                      (S("k", "A", (float("nan"), "ici")), ORN), (S("k", "A", (-1, "ici")), ORN),
                      (S("k", "A", (0, "ici")), dict(mod="ornek")), (S("k", "A", (0, "ici")), dict(mod="x"))]:
            with self.subTest(g=g, kw=kw), self.assertRaises(ValueError):
                alarmla(g, 30, **kw)
        for e in (0, -5, float("inf"), None):
            with self.assertRaises(ValueError):
                alarmla(S("k", "A", (0, "ici")), e, **ORN)

if __name__ == "__main__":
    unittest.main(verbosity=2)
