"""Sanal hedefler üzerindeki hesap yükü ve eşleme kuralları."""

import unittest
from pathlib import Path
import json
import hashlib
import inspect
import numpy as np
import kart_kural
from kart_bolge import TARGETS
from kart_bolge_test import Mock
from kart_bir import shared


class A6(unittest.TestCase):
    def test_same_rule(self):
        meta = json.loads(Path(__file__).with_name("kart02.json").read_text())
        for name in ("single", "dims", "geo", "crop_geom"):
            src = inspect.getsource(getattr(kart_kural, name)).rstrip("\n")
            self.assertEqual(
                hashlib.sha256(src.encode()).hexdigest(), meta["rules_sha"][name]
            )

    def test_one(self):
        img = np.zeros((360, 640, 3), np.uint8)
        raw = [[0.2, 0.36, 0.3, 0.44, 0.95]]
        out, labels, metrics = shared(Mock([[], raw]), img, 3)
        self.assertEqual(metrics["before_missing"], [True] * 3)
        self.assertEqual(metrics["regional_calls"], 1)
        self.assertEqual(metrics["wall_ms"], 2)
        self.assertEqual(len(out), 1)
        self.assertEqual(labels, [1])

    def test_zero(self):
        img = np.zeros((360, 640, 3), np.uint8)
        all_boxes = [
            [x - 0.03, y - 0.03, x + 0.03, y + 0.03, 0.98]
            for group in TARGETS
            for x, y, *_ in group
        ]
        out, labels, metrics = shared(Mock([all_boxes]), img, 3)
        self.assertEqual(metrics["before_missing"], [False] * 3)
        self.assertEqual(metrics["regional_calls"], 0)
        self.assertEqual(len(out), len(labels))


if __name__ == "__main__":
    unittest.main()
