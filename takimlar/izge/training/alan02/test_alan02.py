"""Gerçek kayıt denetimi ve karar sınırı testleri. Hiçbir etiket değiştirilmez."""

import os
import unittest
import json
import tempfile
import torch
import cv2
from pathlib import Path
from dondur import strict, verify_labels, read, sha
from sabitle02 import H, M, separation, RULES
from alan_motor import plan, roi, dims, crop_geom, signal, views, merge
from alan_olc import match, why, veto, frame, posture
from yanit02 import preflight
from kutu_al import validate
from insan import evaluate, TASKS
from merkez_olc import Merkez
from donusum import export
from bolge02 import stable, rect, select
from politika import apply_nms

TOP = [0.2, 0.10, 0.5, 0.40, 0.90]
BOT = [0.2, 0.32, 0.5, 0.65, 0.85]
TARGETS = [[0.35, 0.25, 0.12, 0.09], [0.35, 0.485, 0.12, 0.10]]


class Kurallar(unittest.TestCase):
    def test_boundary(self):
        for w in [2499, 2500, 2501]:
            self.assertEqual(
                plan("wide_recall", w / 1000)[1],
                ["full"] if w <= 2500 else ["full", "flip"],
            )
        self.assertEqual(plan("recall", 16 / 9)[1], ["full", "flip"])

    def test_original(self):
        g = dims(2560, 1440)
        self.assertFalse(g["wide"])
        self.assertEqual(g["yolo_content"][:2], [640, 360])
        self.assertEqual(g["yolo_input"][-1], 1)
        self.assertEqual(g["center"][-1], 2)
        self.assertEqual(crop_geom(2560, 1440, TOP)[-1], [80, 80, 1.0])

    def test_region(self):
        a, b, c, d = roi(2560, 1440, TARGETS)
        self.assertEqual(dims(c - a, d - b)["wide"], (c - a) > 2.5 * (d - b))
        self.assertEqual(len(plan("wide_recall", dims(1001, 400)["original"][2])[1]), 2)
        self.assertFalse(
            stable([0, 0, 0.4, 0.4, 0.9], rect("ikili", (2560, 1440))[1], 2560, 1440)
        )

    def test_single_and_flip(self):
        net = Merkez(M / "merkez.onnx")
        im = cv2.imread(str(sorted((M / "val").glob("*.jpg"))[0]))
        camera = cv2.resize(im, (640, 360))
        for key, n in (("base", 1), ("wide_recall", 1), ("strict", 2), ("recall", 2)):
            _, passes = views(camera, net, [], key)
            self.assertEqual(len(passes), n)

    def test_missing_recovery(self):
        self.assertIsNone(signal([TOP], TARGETS)["flag"])
        self.assertTrue(signal(merge([TOP], [BOT], TARGETS), TARGETS)["flag"])
        self.assertEqual(why([TOP], TARGETS), "partial")

    def test_false_match_and_empty(self):
        self.assertIsNone(signal([], TARGETS)["flag"])
        self.assertEqual(signal([], [])["state"], "uncalibrated")
        unrelated = [0.69, 0.32, 0.98, 0.65, 0.91]
        self.assertEqual(merge([TOP], [unrelated], TARGETS), [TOP])
        self.assertEqual(len(match([TOP], [TOP[:4], TOP[:4]])), 1)
        self.assertIsNone(signal([TOP, TOP], TARGETS)["flag"])

    def test_nms(self):
        self.assertEqual(apply_nms([TOP, TOP, BOT], 0.5), [TOP, BOT])
        self.assertEqual(merge([TOP], [TOP, BOT, BOT], TARGETS), [TOP, BOT])

    def test_missing_pose(self):
        self.assertIsNone(posture(None))
        self.assertIsNone(veto(True, None))
        self.assertFalse(veto(True, 0.11))
        self.assertTrue(signal([TOP, BOT], TARGETS)["flag"])

    def test_occlusion(self):
        row = dict(
            targets=[TARGETS],
            methods={
                "a": dict(
                    boxes=[TOP],
                    lying=[None],
                    signals=[signal([TOP], TARGETS)],
                    regions=[],
                    center_passes=1,
                )
            },
        )
        counts, _ = frame(
            row,
            "a",
            [
                dict(box=TOP[:4], visibility="partial", posture="lying"),
                dict(box=BOT[:4], visibility="severe"),
            ],
        )
        self.assertEqual(
            (
                counts["occluded"],
                counts["occluded_hit"],
                counts["abstained"],
                counts["correct_posture"],
            ),
            (2, 1, 1, 0),
        )

    def test_human_contract(self):
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=strict)
        for r in (
            dict(batch="a", labels={"x": "risk"}),
            dict(batch="b", labels={"y": "risk"}),
            dict(batch="b", labels={"x": "invalid"}),
        ):
            with self.assertRaises(ValueError):
                verify_labels(r, "b", ["x"])
        with self.assertRaises(ValueError):
            validate(
                dict(
                    status="checked",
                    boxes=[
                        dict(
                            box=[0.0, 0.0, 0.9, 1.3],
                            posture="unknown",
                            visibility="partial",
                            origin="manual_edit",
                        )
                    ],
                )
            )
        y = evaluate({"x": "insufficient"}, {"x": False}, TASKS["A"])
        self.assertIsNone(y["decision_coverage"]["rate"])

    def test_camera_split(self):
        with self.assertRaises(ValueError):
            separation([{"a", "b"}, {"b"}])
        with self.assertRaises(ValueError):
            separation([set(), {"b"}])
        separation([{"a"}, {"b"}])




if __name__ == "__main__":
    unittest.main()
