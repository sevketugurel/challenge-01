"""Bildirimin kanıt süresi ve olay kimliğinden ayrı tutulması."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from akis import Akis
from komsuluk import Komsuluk


class Bekleyen(unittest.TestCase):
    def run_stream(self, changes=None, skip=()):
        flow = Akis()
        out = []
        for t in range(251):
            if t in skip:
                continue
            m = (changes or {}).get(t, 0.04 if t in (76, 77) else 0.001)
            data = None if m is None else (m, 0.0, 0.9, 0.001)
            events = flow.update("K", "R", "B", t, data)[0]
            out.extend(e for e in events if e["signal"] == "quiet")
        return out, flow.tracks[("K", "R", "B")]

    def test_yeniden_bildirim_ve_gercek_cikis(self):
        events, state = self.run_stream()
        self.assertEqual(
            [(e["onset"], e["threshold_at"], e["emitted"]) for e in events],
            [(45, 75, 75), (78, 108, 195)],
        )
        self.assertEqual(state.suppressed, 1)
        self.assertEqual(state.pending, {})

    def test_cozulme_iptal_ve_yeni_esik(self):
        for t in (194, 195):
            events, _ = self.run_stream({t: 0.04})
            self.assertEqual([e["emitted"] for e in events], [75, t + 31])

    def test_kesinti_iptal(self):
        for args in [dict(changes={190: None}), dict(skip=(190, 191))]:
            events, state = self.run_stream(**args)
            self.assertEqual([e["emitted"] for e in events], [75])
            self.assertFalse(state.pending)

    def test_kesintiden_sonra_taze_kanit(self):
        events, _ = self.run_stream({115: None})
        self.assertEqual([(e["onset"], e["emitted"]) for e in events], [(45, 75), (161, 195)])


class KomsulukKimligi(unittest.TestCase):
    def setUp(self):
        self.flow = Komsuluk()

    def feed(self, t, state=True, cam="A", zone="Z"):
        return self.flow.update(cam, "R", zone, t, state)

    def test_kisa_ortulmede_tek_bildirim(self):
        self.assertEqual([t for t in range(23) if self.feed(t, None if t == 11 else True)], [10])
        self.assertEqual(self.flow.repeats, 1)

    def test_ortulme_kanit_suresini_keser(self):
        self.assertEqual([t for t in range(17) if self.feed(t, None if t == 5 else True)], [16])

    def test_uzun_kesinti_yeni_kanit_gerektirir(self):
        for t in range(8):
            self.feed(t)
        self.flow.interrupt("A", "R", 8)
        self.assertEqual([t for t in range(80, 91) if self.feed(t)], [90])
        self.flow.interrupt("A", "R", 91)
        self.assertEqual([t for t in range(180, 195) if self.feed(t)], [190])
        self.flow.close("A", "R")
        self.assertFalse(self.flow.timers or self.flow.notified)
        self.assertEqual([t for t in range(11) if self.feed(t)], [10])

    def test_belirsizlik_suresi_siniri(self):
        for resume in [20, 21]:
            self.setUp()
            for t in range(11):
                self.feed(t)
            for t in range(11, resume):
                self.feed(t, None)
            events = [t for t in range(resume, resume + 11) if self.feed(t)]
            self.assertEqual(events, [] if resume == 20 else [31])

    def test_duzelme_ve_gercek_yeni_olay(self):
        self.assertEqual([t for t in range(26) if self.feed(t, t != 12)], [10, 23])

    def test_sira_hatasi_kimligi_degistirmez(self):
        for t in range(11):
            self.feed(t)
        for invalid in (10, 9, -1, float("nan"), True):
            with self.assertRaises(ValueError):
                self.feed(invalid, False)
        self.assertFalse(any(self.feed(t) for t in range(11, 23)))

    def test_kamera_bolge_ve_atomik_kesinti(self):
        for t in range(11):
            self.feed(t)
            if t < 10:
                self.feed(t, zone="Y")
                self.feed(t, cam="B")
        with self.assertRaises(ValueError):
            self.flow.interrupt("A", "R", 10)
        self.assertIsNotNone(self.feed(10, zone="Y"))
        self.assertIsNotNone(self.feed(10, cam="B"))
        self.assertIsNone(self.feed(11))
