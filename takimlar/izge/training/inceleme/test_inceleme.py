"""Kritik ayrım, karar yokluğu, tekil eşleme ve gerçek kayıt regresyonu."""

import json
import os
import unittest
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from dondur import read, verify_labels, strict
BATCH = "ornek"
from insan import evaluate, contrast, ratio, TASKS, compare, run
from olcum01 import score
from tamamla import fill
from kutu_al import validate
from merkez import decode
from agirlik import candidates


class Insan(unittest.TestCase):
    def test_duplicate_key(self):
        with self.assertRaises(ValueError):
            json.loads('{"ornek_a":0,"ornek_a":1}', object_pairs_hook=strict)

    def test_batch_and_ids(self):
        for a in (
            {"batch": "other", "labels": {"ornek_a": "normal"}},
            {"batch": BATCH, "labels": {"ornek_b": "normal"}},
            {"batch": BATCH, "labels": {"ornek_a": "incident"}},
            {"batch": BATCH, "labels": {"ornek_a": "normal"}, "extra": True},
        ):
            with self.assertRaises(ValueError):
                verify_labels(a, BATCH, ["ornek_a"])

    def test_abstention_is_not_recovery(self):
        y = dict(a="intervention", b="risk", c="normal", d="insufficient")
        v = evaluate(y, dict(a=None, b=True, c=False, d=True), TASKS["A"])
        self.assertEqual(v["recall_decided"]["rate"], 1.0)
        self.assertEqual(v["candidate_among_positive"]["rate"], 0.5)
        self.assertEqual(v["decision_coverage"]["n"], 3)
        self.assertEqual(v["abstain_positive"], 1)
        self.assertEqual(v["fp"], 0)
        self.assertEqual(v["excluded_insufficient"], 1)

    def test_intervention_specific_target(self):
        r = evaluate(dict(a="risk", b="intervention"), dict(a=True, b=None), TASKS["B"])
        self.assertEqual(r["fp"], 1)
        self.assertIsNone(r["balanced_accuracy_decided"])
        self.assertIsNone(r["recall_decided"]["rate"])

    def test_missing(self):
        with self.assertRaises(ValueError):
            evaluate(dict(a="normal"), {}, TASKS["A"])
        self.assertIsNone(ratio(0, 0)["wilson95"])

    def test_agreement(self):
        a = compare(dict(a="risk", b="normal"), dict(a="risk", b="insufficient"))
        self.assertEqual(a["agreement"]["k"], 1)
        self.assertEqual(set(a["differences"]), {"b"})
        self.assertAlmostEqual(a["kappa"], 1 / 3)
        self.assertIsNone(compare(dict(a="normal"), dict(a="normal"))["kappa"])

    def test_fisher(self):
        self.assertAlmostEqual(
            contrast(ratio(6, 12), ratio(3, 11))["fisher_two_sided"], 0.400323
        )


class Tespit(unittest.TestCase):
    def test_one_to_one_partial(self):
        frame = dict(
            id="k",
            width=500,
            height=300,
            boxes=[[1, 0.0, 0.0, 0.5, 0.5], [0, 0.3, 0.3, 0.9, 0.9]],
        )
        r = score(
            [frame],
            {"k": [[0.0, 0.0, 0.5, 0.5, 0.8], [0.0, 0.0, 0.5, 0.5, 0.9]]},
            {"k": [0, 1]},
        )
        self.assertEqual([r[k] for k in ("tp", "fp", "miss", "correct")], [1, 1, 1, 1])
        self.assertEqual(r["matrix"], [[0, 0, 1], [0, 1, 0]])
        self.assertEqual(r["ap50_truncated"], 0.5)
        with self.assertRaises(ValueError):
            score([frame], {})

    def test_boxes_not_automatically_human(self):
        obj = {
            "box": [0.0, 0.0, 0.7, 0.8],
            "origin": "machine_unverified",
            "posture": "unknown",
            "visibility": "partial",
        }
        validate(dict(status="pending", boxes=[obj]))
        for b in [
            [obj, obj],
            [dict(obj, box=[0, 0, 0, 1])],
            [dict(obj, box=[0, 0, math.nan, 1])],
            [dict(obj, box=[0, 0, 2, 2])],
        ]:
            with self.assertRaises(ValueError):
                validate(dict(status="checked", boxes=b))

    def test_roi_only_when_incomplete(self):
        t = [[0.25, 0.25, 0.18, 0.18], [0.25, 0.65, 0.18, 0.18]]
        boxes = [[0.1, 0.1, 0.4, 0.4, 0.9], [0.1, 0.5, 0.4, 0.8, 0.9]]
        self.assertFalse(fill(boxes, t, lambda: 1 / 0)["extra"])
        r = fill(boxes[:1], t, lambda: boxes)
        self.assertTrue(r["extra"])
        self.assertEqual(len(r["boxes"]), 2)
        self.assertIsNone(r["before"]["flag"])
        self.assertIs(r["after"]["flag"], False)

    def test_decoder_compatibility(self):
        x = np.full((5, 24, 48), -20, dtype=np.float32)
        x[:, 1, 0] = [1.5, 0.1, 0.2, 0.2, 0.1]
        self.assertEqual(candidates(x), [[*b, s] for s, *b in decode(x, 0.35)])


if __name__ == "__main__":
    unittest.main()
