"""Zaman akışı regresyonları. Gerçek ölçümler varsa özgün sıra da yeniden sınanır."""

import json
import os
from pathlib import Path
import unittest

from komsuluk import projection
from zaman import Akis, angle, follow, prefix, same

TARGETS = [(0.4, 0.3, 0.2, 0.2), (0.4, 0.58, 0.2, 0.2)]
PAIR = [[0.28, 0.10, 0.52, 0.50], [0.28, 0.38, 0.52, 0.78]]
OTHER = [[0.45, 0.10, 0.69, 0.50], [0.45, 0.38, 0.69, 0.78]]
OUT = [[0.28, 0.10, 0.52, 0.50], [0.28, 0.59, 0.52, 0.99]]
LAST = [[0.28, 0.10, 0.52, 0.50], [0.28, 0.58, 0.52, 0.98]]


def observation(t, pair=PAIR, light=True):
    flag = projection(pair, TARGETS)["flag"]
    return dict(
        t=t,
        quality=light,
        pair=pair,
        det=pair,
        after=flag,
        before=flag,
        flow=[None, None],
        features=[dict(axis=None, p=None, space=0.9) for _ in pair],
    )


class ZamanTest(unittest.TestCase):
    def test_order(self):
        s = Akis(TARGETS)
        s.update(observation(2))
        for t in [1, 2, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                s.update(observation(t))
        self.assertEqual(s.update(observation(4))["epoch"], 1)

    def test_horizon(self):
        def stream():
            yield observation(0)
            yield observation(2)
            raise AssertionError("Ufuk ötesi okuma")

        self.assertEqual(len(list(prefix(stream(), TARGETS, 2))), 2)
        self.assertEqual(list(prefix([], TARGETS)), [])
        self.assertEqual(list(prefix([observation(5)], TARGETS, 4)), [])

    def test_causal_and_timestamp(self):
        data = [observation(i) for i in range(0, 20, 2)]
        full = list(prefix(data, TARGETS))
        self.assertEqual(full[:6], list(prefix(data[:6], TARGETS)))
        self.assertFalse(any(v["notices"]["guarded"] for v in full[:5]))
        ev = full[5]["notices"]["guarded"]
        self.assertEqual((ev["onset"], ev["emitted"]), (0, 10))
        self.assertEqual(
            full[:4], list(prefix(data[:4] + [observation(8, OTHER)], TARGETS))[:4]
        )

    def test_one_missing_no_duplicate(self):
        data = [observation(i, [] if i == 12 else PAIR) for i in range(0, 30, 2)]
        full = list(prefix(data, TARGETS))
        self.assertTrue(full[6]["loss"])
        self.assertTrue(full[7]["recovery"])
        self.assertEqual(sum(bool(v["notices"]["guarded"]) for v in full), 1)
        self.assertIsNone(full[6]["observed"]["one"])
        self.assertIsNone(full[7]["compression"])

    def test_switch_and_missing_posture(self):
        data = [observation(i, OTHER if i >= 8 else PAIR) for i in range(0, 22, 2)]
        full = list(prefix(data, TARGETS))
        self.assertFalse(same(PAIR, OTHER, 0.45))
        self.assertTrue(full[4]["identity_change"])
        self.assertIsNone(full[4]["observed"]["guarded"])
        self.assertIsNone(full[5]["compression"])
        # Test kutularının göreli örtüşmesi 0,30. Yeterli süreden sonra sonuç olumsuz.
        self.assertIs(full[9]["compression"], False)
        self.assertIsNone(full[9]["orientation"])

    def test_interruption(self):
        data = [observation(i) for i in (0, 2, 4, 6, 8, 16, 18, 20, 22, 24, 26)]
        out = list(prefix(data, TARGETS))
        self.assertTrue(out[5]["gap"])
        self.assertIsNone(out[5]["compression"])
        self.assertEqual(out[-1]["notices"]["guarded"]["onset"], 16)

    def test_track_requires_new_unambiguous_pair(self):
        self.assertEqual(follow(LAST, OUT, TARGETS, 0.10), OUT)
        self.assertEqual(follow(LAST, OUT, TARGETS, 0), [])
        self.assertEqual(follow(LAST, OUT[:1], TARGETS, 0.1), [])
        self.assertEqual(follow(LAST, OUT + OUT[:1], TARGETS, 0.1), [])
        self.assertEqual(follow(LAST, OUT[::-1], TARGETS, 0.1), OUT)

    def test_coverage_uncertainty(self):
        x = [observation(i) for i in range(0, 24, 2)]
        x[5]["quality"] = False
        out = list(prefix(x, TARGETS))
        self.assertIsNone(out[5]["observed"]["guarded"])
        self.assertIsNone(out[-1]["roles"][0]["high_low_net"])
        self.assertEqual(angle(179, 1), 2)
        self.assertIsNone(angle(None, 1))




if __name__ == "__main__":
    unittest.main()
