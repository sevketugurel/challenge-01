"""Zaman denetimi: alarmın HESAPLANAN zamanı ile gerçekten ÜRETİLEBİLDİĞİ an; gelecek satır sızıntısı yok."""
import os, random, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tasma_dedektoru import alarmla
import deney1

def S(*o): return [("k", "A", t, d) for t, d in o]
DURUMLAR = ("ici", "disi", "gozlenemiyor")

class T(unittest.TestCase):
    def test_regresyon_42_97_esik30(self):
        g = S((0, "ici"), (42, "disi"), (97, "ici"), (120, "ici"))
        self.assertEqual(alarmla(g, 30, "gecis"), [("k", "A", 72)])                         # geriye dönük hesap
        self.assertEqual(alarmla(g[:2], 30, "gecis", ufuk=72), [("k", "A", 72)])           # t=72'de, 97 ve 120 satırı OKUNMADAN
        self.assertEqual(alarmla(g, 30, "gecis", ufuk=71.9), [])                           # 72'den önce üretilemez
        self.assertEqual(alarmla(g, 30, "gecis", ufuk=96.9), [("k", "A", 72)])
    def test_ufuk_gelecek_satiri_okumaz(self):
        a = S((0, "ici"), (42, "disi"), (97, "ici"))
        b = S((0, "ici"), (42, "disi"), (97, "disi"), (500, "gozlenemiyor"))
        self.assertEqual(alarmla(a, 30, "gecis", ufuk=80), alarmla(b, 30, "gecis", ufuk=80))
    def test_ornek_modu_canli(self):
        g = S(*[(t, "disi") for t in range(0, 100, 10)])
        self.assertEqual(alarmla(g, 30, "ornek", 15), [("k", "A", 30)])
        self.assertEqual(alarmla([x for x in g if x[2] <= 30], 30, "ornek", 15, ufuk=30), [("k", "A", 30)])
        self.assertEqual(alarmla([x for x in g if x[2] <= 20], 30, "ornek", 15, ufuk=29.9), [])
    def test_ornek_modu_tutma_siniri(self):  # son satır en çok maks_bosluk tutulur: canlıda boşlukta alarm üretilmez
        g = S((0, "disi"))
        self.assertEqual(alarmla(g, 30, "ornek", 15, ufuk=40), [])
        self.assertEqual(alarmla(g, 10, "ornek", 15, ufuk=10), [("k", "A", 10)])
        self.assertEqual(alarmla(g, 10, "ornek", 15, ufuk=16), [("k", "A", 10)])
    def test_esik_tam_ici_ile_ayni_anda_alarm_yok(self):
        g = S((0, "disi"), (30, "ici"))
        self.assertEqual(alarmla(g, 30, "gecis", ufuk=30), [])      # t=30'daki ici satırı ufuktan önce işlenir
        self.assertEqual(alarmla(g, 30, "gecis"), [])
        self.assertEqual(alarmla(g[:1], 30, "gecis", ufuk=30), [("k", "A", 30)])  # satır henüz yok: süre doldu
    def test_mulkiyet_onek_degismezligi_rastgele(self):
        rnd = random.Random(7)
        for mod, mb in (("gecis", None), ("ornek", 12)):
            for _ in range(300):
                ts = sorted(rnd.sample(range(0, 120), rnd.randint(2, 14)))
                g = [("k", rnd.choice("AB"), t, rnd.choice(DURUMLAR)) for t in ts]
                esik = rnd.choice((5, 15, 30))
                ref = alarmla(g, esik, mod, mb, ufuk=1e9)
                for x in sorted({t for _, _, t, _ in g} | {t + 0.5 for _, _, t, _ in g} | {a[2] for a in ref}):
                    canli = alarmla([r for r in g if r[2] <= x], esik, mod, mb, ufuk=x)
                    self.assertEqual(canli, [a for a in ref if a[2] <= x], (mod, g, esik, x))
    def test_mulkiyet_gelecek_degisince_gecmis_alarm_degismez(self):
        rnd = random.Random(11)
        for _ in range(300):
            ts = sorted(rnd.sample(range(0, 100), 8)); x = ts[4]
            a = [("k", "A", t, rnd.choice(DURUMLAR)) for t in ts]
            b = a[:5] + [("k", "A", t, rnd.choice(DURUMLAR)) for t in ts[5:]]
            for mod, mb in (("gecis", None), ("ornek", 12)):
                self.assertEqual([r for r in alarmla(a, 10, mod, mb, ufuk=1e9) if r[2] <= x],
                                 [r for r in alarmla(b, 10, mod, mb, ufuk=1e9) if r[2] <= x])
    def test_zincir_canli_uyumlu_ve_insan_zamani(self):
        g = S((0, "ici"), (42, "disi"), (97, "ici"), (120, "ici"))
        e = {"kayitlar": [{"id": "k", "tur": "secilmis_pozitif", "bas": 0, "son": 120, "gozlenemeyen": []}],
             "olaylar": [{"id": "E", "kayit": "k", "durak": "A", "bas": 42, "son": 97, "insan": 80}]}
        al, m, _ = deney1.calistir(g, e, 30, None, "gecis")
        self.assertEqual(al, [("k", "A", 72)]); self.assertTrue(m["canli"][al[0]])
        metin = deney1.ozet(al, m, [], 30, None, "gecis")
        self.assertIn("canlı üretilebilir", metin); self.assertIn("alarm üretim anı t=72", metin); self.assertIn("8 sn ÖNCE", metin)

if __name__ == "__main__":
    unittest.main(verbosity=2)
