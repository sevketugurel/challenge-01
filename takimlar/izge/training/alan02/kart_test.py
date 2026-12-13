"""Açık arşivden çalışan izole çevrimdışı sınamalar."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kart_olc import dimensions, geometry, eligible, patch_size
from algila import digest
from oturum import authorized, integrity
from uzlasma import configs


class Denetim(unittest.TestCase):
    def test_geometri(self):
        self.assertFalse(geometry(2560, 1440)["wide"])
        self.assertFalse(geometry(640, 360)["wide"])
        self.assertFalse(geometry(640, 256)["wide"])
        self.assertTrue(geometry(641, 256)["wide"])
        self.assertTrue(geometry(640, 204)["wide"])
        self.assertEqual(geometry(2560, 1440)["resize"], dimensions(640, 360))
        self.assertEqual(patch_size(640, 360, [0, 0, 0.5, 0.5])[1], dimensions(80, 45))

    def test_tek_fark(self):
        a, b = configs()["wide_recall"], configs()["recall"]
        self.assertTrue(a.pop("wide_only"))
        self.assertEqual(a, b)
        self.assertEqual(b["views"], ["full", "flip"])

    def test_sure(self):
        for day in ("2000-01-01T00:00:00+03:00", "2099-01-01T04:00:00"):
            with self.assertRaises(ValueError):
                authorized(day)

    def test_5_hz_kilidi(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertFalse(eligible(p, {}))
            d = p / "once"
            d.mkdir()
            (d / "frames.jsonl").write_text(
                "".join(
                    json.dumps(dict(index=i, dropped=False, e2e_ms=400, pts=i / 2))
                    + "\n"
                    for i in range(1800)
                )
            )
            summary = dict(
                frames_sha=digest(d / "frames.jsonl"),
                first_pts=0,
                policy="base",
                seconds=900,
                complete=True,
                hz=2,
                counts=dict(processed=1800),
                stages=dict(e2e_ms=dict(p99=400), age_ms=dict(n=1800)),
                age_drift_ms=20,
            )
            (d / "summary.json").write_text(json.dumps(summary))
            entry = dict(folder="once", sha256={q.name: digest(q) for q in d.iterdir()})
            state = dict(finished={"base-stable": entry})
            self.assertTrue(eligible(p, state))
            summary["counts"]["late_after"] = 1
            (d / "summary.json").write_text(json.dumps(summary))
            entry["sha256"]["summary.json"] = digest(d / "summary.json")
            self.assertFalse(eligible(p, state))
            summary["counts"]["late_after"] = 0
            (d / "summary.json").write_text(json.dumps(summary))
            self.assertFalse(eligible(p, state))
            (d / "frames.jsonl").write_text("")
            summary["frames_sha"] = digest(d / "frames.jsonl")
            (d / "summary.json").write_text(json.dumps(summary))
            entry["sha256"] = {q.name: digest(q) for q in d.iterdir()}
            self.assertFalse(eligible(p, state))

    def test_ozetler(self):
        self.assertEqual(len(integrity()), 64)

    @unittest.skipUnless(
        os.environ.get("IZGE_KART_CPU"), "Açık YOLOX-S modeli yerel ana makineye özgü"
    )
    def test_sayaclar(self):
        import cv2
        from motor01 import Pipeline

        root = Path(__file__).parent
        k = Pipeline(
            root / "merkez.onnx", root / "durus.onnx", Path(os.environ["IZGE_KART_CPU"])
        )
        im = cv2.imread(str(sorted((root / "val").glob("*.jpg"))[0]))
        for w, h, policy, calls in [
            (640, 360, "wide_recall", 1),
            (640, 256, "wide_recall", 1),
            (640, 255, "wide_recall", 2),
            (640, 360, "recall", 2),
            (640, 360, "strict", 2),
            (640, 360, "base", 1),
        ]:
            frame = cv2.resize(im, (w, h))
            before = k.c_calls
            boxes, poses, stage = k.run(frame, policy)
            self.assertEqual(len(boxes), len(poses))
            self.assertEqual(k.c_calls - before, calls)
            self.assertEqual("center_flip_infer_ms" in stage, calls == 2)
            self.assertGreater(stage["detector_infer_ms"], 0)
            self.assertEqual(k.geometry["input"], dimensions(w, h))


if __name__ == "__main__":
    unittest.main()
