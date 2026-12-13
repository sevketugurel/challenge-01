"""Duruş verisi olmadan iz eşleştirme ve bildirim ömrü."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/o1"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from iliskiler import Iliski

PAIR = ((0.1, 0.1, 0.5, 0.5), (0.1, 0.35, 0.5, 0.75))
CLEAR = (PAIR[0], (0.1, 0.48, 0.5, 0.88))


class Izler(unittest.TestCase):
    def setUp(self):
        self.flow = Iliski("K", "R")

    def test_bir_karelik_ortulme(self):
        for rate in (1, 2, 5, 10):
            flow = Iliski("K", "R")
            notices = []
            for frame in range(25 * rate):
                boxes = PAIR[:1] if frame == 11 * rate else PAIR
                notices.extend(flow.update(frame / rate, boxes)[0])
            self.assertEqual([e["emitted"] for e in notices], [10])
            self.assertEqual(flow.index, 2)
            self.assertFalse(notices[0]["verified"])

    def test_eksik_kanit_sureyi_bastan_baslatir(self):
        events = [
            e for t in range(21) for e in self.flow.update(t, PAIR[:1] if t == 8 else PAIR)[0]
        ]
        self.assertEqual([(e["onset"], e["emitted"]) for e in events], [(9, 19)])

    def test_bagimsiz_fotograflar_birlesmez(self):
        for t in range(23):
            events, _ = self.flow.update(t, PAIR, cut=t > 0)
            self.assertFalse(events)
            self.assertEqual(len(self.flow.stream.timers), 1)

    def test_kesinti_ve_yeni_kayit(self):
        stamps = list(range(11)) + list(range(400, 411))
        self.assertEqual([t for t in stamps if self.flow.update(t, PAIR)[0]], [10, 410])
        self.flow.update(422, ())
        self.assertFalse(self.flow.active or self.flow.tracks or self.flow.stream.timers)
        self.assertFalse(self.flow.stream.last_seen or self.flow.stream.notified)

    def test_gozlenen_duzelme(self):
        events = [t for t in range(25) if self.flow.update(t, CLEAR if t == 11 else PAIR)[0]]
        self.assertEqual(events, [10, 22])
        self.assertEqual(self.flow.index, 2)

    def test_hata_kimlik_silmez(self):
        self.flow.update(1, PAIR)
        for t, boxes in [(0, PAIR), (1, PAIR), (2, ((0, 0, 2, 1),))]:
            with self.assertRaises(ValueError):
                self.flow.update(t, boxes, cut=True)
        self.assertEqual(self.flow.last, 1)
        self.assertEqual(len(self.flow.active), 1)
        self.assertEqual([t for t in range(2, 15) if self.flow.update(t, PAIR[::-1])[0]], [11])
