import io, json, os, subprocess, sys, tempfile, unittest
AD = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(AD, ".."); sys.path.insert(0, SRC)
import deney1, tasma_dedektoru
KOK = os.path.join(SRC, "..")
G = os.path.join(KOK, "docs", "deney1", "ornek", "gozlem.csv"); E = os.path.join(KOK, "docs", "deney1", "ornek", "etiket.json")

class T(unittest.TestCase):
    @unittest.skipUnless(os.path.isfile(G) and os.path.isfile(E), "Yerel örnek veri kaynak yedeğinde yok")
    def test_beklenen_ornek_BEKLENEN_md(self):  # BEKLENEN.md ile aynı sayılar
        al, m, at = deney1.calistir(deney1.gozlem_oku(G), deney1.etiket_oku(E), 30, 15, "ornek")
        self.assertEqual(al, [("K1", "A", 110)]); self.assertEqual(at, [])
        self.assertEqual((m["etiketli_olay"], m["yakalanan"], m["yanlis_alarm"]), (1, 1, 0))
        self.assertEqual((m["gozlenebilir_kesintisiz_sure_sn"], m["medyan_gecikme_sn"], m["yanlis_alarm_kamera_saat"]), (200, 30, 0))
        self.assertEqual(m["ayrinti"]["olaylar"][0]["alarm_t"], 110)
    @unittest.skipUnless(os.path.isfile(G) and os.path.isfile(E), "Yerel örnek veri kaynak yedeğinde yok")
    def test_dedektor_etiket_degisince_degismez(self):
        satirlar = deney1.gozlem_oku(G)
        self.assertEqual(tasma_dedektoru.alarmla(satirlar, 30, "ornek", 15), [("K1", "A", 110)])  # etiketsiz çağrı
        import inspect; self.assertEqual(list(inspect.signature(tasma_dedektoru.alarmla).parameters), ["satirlar", "esik", "mod", "maks_bosluk", "ufuk"])
    @unittest.skipUnless(os.path.isfile(G) and os.path.isfile(E), "Yerel örnek veri kaynak yedeğinde yok")
    def test_tek_olayda_tek_alarm(self):
        al, m, _ = deney1.calistir(deney1.gozlem_oku(G), deney1.etiket_oku(E), 30, 15, "ornek")
        self.assertEqual(len(al), 1); self.assertEqual(m["tekrar_bildirim"], 0)
    @unittest.skipUnless(os.path.isfile(G) and os.path.isfile(E), "Yerel örnek veri kaynak yedeğinde yok")
    def test_durak_siniri_gorunmuyor_degerlendirilemez(self):
        e = deney1.etiket_oku(E); e["kayitlar"][0]["durak_siniri"] = "gorunmuyor"
        al, m, at = deney1.calistir(deney1.gozlem_oku(G), e, 30, 15, "ornek")
        self.assertEqual((al, at, m["etiketli_olay"]), ([], ["K1"], 0))
        self.assertIn("DEĞERLENDİRİLEMEDİ", deney1.ozet(al, m, at, 30, 15, "ornek"))
    @unittest.skipUnless(os.path.isfile(G) and os.path.isfile(E), "Yerel örnek veri kaynak yedeğinde yok")
    def test_insandan_once_olcumu(self):
        e = deney1.etiket_oku(E)
        for insan, beklenen in ((125, "ÖNCE"), (110, "ÖNCE DEĞİL"), (100, "ÖNCE DEĞİL"), (None, "ölçülemedi")):
            e["olaylar"][0]["insan"] = insan
            metin = deney1.ozet(*deney1.calistir(deney1.gozlem_oku(G), e, 30, 15, "ornek"), 30, 15, "ornek")
            self.assertIn(beklenen, metin, insan)
    def test_bos_sablon_net_hata(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"kayitlar": [{"id": "k", "tur": "secilmis_pozitif", "bas": 0, "son": None, "gozlenemeyen": []}], "olaylar": []}, f)
        try:
            with self.assertRaisesRegex(ValueError, "doldurulmamış"):
                deney1.etiket_oku(f.name)
        finally:
            os.unlink(f.name)
    @unittest.skipUnless(os.path.isfile(G) and os.path.isfile(E), "Yerel örnek veri kaynak yedeğinde yok")
    def test_komut_satiri_cikis_kodlari(self):
        ok = subprocess.run([sys.executable, "-W", "error", os.path.join(SRC, "deney1.py"), "--gozlem", G, "--etiket", E, "--esik", "30", "--maks-bosluk", "15"], capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr); self.assertIn("t=110", ok.stdout)
        kotu = subprocess.run([sys.executable, os.path.join(SRC, "deney1.py"), "--gozlem", G, "--etiket", E, "--esik", "30"], capture_output=True, text=True)
        self.assertEqual(kotu.returncode, 2); self.assertIn("HATA", kotu.stderr)

if __name__ == "__main__":
    unittest.main(verbosity=2)
