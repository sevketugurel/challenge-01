"""Yalnız kural ve maliyet sayacı sınamaları. Bu kurmaca kutular ölçüm değildir."""

import inspect
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import kart_kural
from kart_bolge import TARGETS, regional
from kart_olc import geometry


class Mock:
    def __init__(self, rows):
        self.rows = iter(rows)

    def run(self, img, policy):
        if policy != "base":
            raise ValueError("Kural")
        self.geometry = geometry(img.shape[1], img.shape[0])
        boxes = next(self.rows)
        return (
            boxes,
            [1] * len(boxes),
            dict(yolox_ms=1, wall_ms=1, center_ms=0, merge_ms=0, posture_crops_ms=0),
        )


class A5(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((360, 640, 3), np.uint8)
        self.left = [[0.20, 0.40, 0.30, 0.48, 0.94], [0.20, 0.52, 0.30, 0.60, 0.90]]

    def test_signed_functions(self):
        data = json.loads(Path(__file__).with_name("kart02.json").read_text())
        for name in ("signal", "merge", "roi", "standalone"):
            src = inspect.getsource(getattr(kart_kural, name)).rstrip("\n")
            self.assertEqual(
                hashlib.sha256(src.encode()).hexdigest(), data["rules_sha"][name]
            )

    def test_skip_complete_false(self):
        self.assertIs(kart_kural.signal(self.left, TARGETS[0])["flag"], False)
        out, labels, steps = regional(Mock([self.left]), self.im, 1)
        self.assertEqual(out, self.left)
        self.assertEqual(steps["regional_calls"], 0)
        self.assertEqual(len(labels), 2)

    def test_recovery(self):
        a, b, c, d = kart_kural.roi(640, 360, TARGETS[0])
        local = [
            [
                (640 * x - a) / (c - a),
                (360 * y - b) / (d - b),
                (640 * u - a) / (c - a),
                (360 * v - b) / (d - b),
                score,
            ]
            for x, y, u, v, score in self.left
        ]
        out, labels, steps = regional(Mock([self.left[:1], local]), self.im, 1)
        self.assertEqual(steps["regional_added"], 1)
        self.assertEqual(steps["regional_calls"], 1)
        self.assertEqual([len(out), len(labels)], [2, 2])
        self.assertEqual(steps["regional_details"][0]["final"], "pair")

    def test_budget(self):
        out, labels, steps = regional(Mock([[], [], [], []]), self.im, 3)
        self.assertEqual(steps["regional_calls"], 3)
        self.assertEqual(steps["wall_ms"], 4)
        self.assertEqual((out, labels), ([], []))
        with self.assertRaises(ValueError):
            regional(Mock([]), self.im, 4)


if __name__ == "__main__":
    unittest.main()
