"""Yeni akış sözleşmesi için küçük regresyon testleri. Gerçek saha metriği üretmez."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akis import Akis, Ayar, TasmaAkisi
from dogrulanmis import degerlendir


class TestAkis(unittest.TestCase):
    def test_yalniz_siradaki_olcum(self):
        stream = TasmaAkisi(3, 2)

        def observations():
            yield 42
            yield 44
            yield 46
            self.fail("Gelecek satır tüketildi")

        for t in observations():
            ev = stream.guncelle("K", "R", "D", t, "disi")
            if ev:
                self.assertEqual((ev["onset"], ev["threshold_at"], ev["emitted"]), (42, 45, 46))
                break
        self.assertIsNotNone(ev)
        self.assertIsNone(stream.guncelle("K", "R", "D", 47, "disi"))

    def test_kamera_kesinti_bosluk_ve_yeniden_kurma(self):
        a = TasmaAkisi(2, 1.5)

        def f(t, d="disi", c="X", z="B"):
            return a.guncelle(c, "R", z, t, d)

        f(0)
        f(1)
        f(0, c="Y")
        f(1, c="Y")
        a.kesinti("X", "R", 1.5)
        self.assertIsNotNone(f(2, c="Y"))
        self.assertIsNone(f(2))
        self.assertIsNone(f(5))
        self.assertIsNone(f(6))
        self.assertIsNotNone(f(7))
        f(8, "gozlenemiyor")
        for n in (9, 10, 11):
            self.assertIsNone(f(n))
        f(12, "ici")
        f(13)
        f(14)
        self.assertIsNotNone(f(15))
        self.assertIsNone(f(15, z="C"))

    def test_sirali_damga(self):
        a = TasmaAkisi(3, 1)
        a.guncelle("C", "R", "D", 4, "disi")
        for t in (3, 4, -1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                a.guncelle("C", "R", "D", t, "ici")

    def test_kayip_ve_sakinlik(self):
        stream = Akis(Ayar(warmup=7, still=3))
        f = lambda t: stream.update("K", "R", "B", t, (0.001, 0.001, 0.9, 0.001))[0]
        self.assertEqual(sum(len(f(t)) for t in range(10)), 0)
        self.assertEqual(f(10)[0]["signal"], "quiet")
        stream.interrupt("K", "R", 11)
        self.assertEqual(f(13), [])
        with self.assertRaises(ValueError):
            f(12)
        stream.close("K", "R")
        self.assertFalse(stream.tracks)

    def test_sadece_dogrulanmis_metrik(self):
        with self.assertRaises(ValueError):
            degerlendir({"origin": "human_review_unverified"}, [])
        a = {
            "id": "E",
            "record": "R",
            "zone": "B",
            "origin": "auto_unverified",
            "onset": 2,
            "emitted": 7,
        }
        r = {
            "id": "R",
            "bas": 0,
            "son": 10,
            "tur": "kesintisiz",
            "gozlenemeyen": [],
            "zaman_dogrulandi": True,
        }
        labels = {
            "origin": "human_verified",
            "kayitlar": [r],
            "bolgeler": {"R": {"B": "S"}},
            "olaylar": [{"id": "o", "kayit": "R", "durak": "S", "bas": 1, "son": 8}],
        }
        with self.assertRaises(ValueError):
            degerlendir(labels, [a])
        r["eksiksiz_tarandi"] = True
        self.assertEqual(degerlendir(labels, [a])["medyan_gecikme_sn"], 6)
