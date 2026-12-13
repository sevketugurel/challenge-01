"""Çalışma kanıtı, model kimliği ve bölge bildirimlerinde sınır koşulları."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/o1"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cikti import parse
from iliskiler import Iliski
from ti_uyum import Profil, verify, fingerprint


class Kalibre(unittest.TestCase):
    boxes = ((0.1, 0.05, 0.5, 0.45), (0.1, 0.3, 0.5, 0.7), (0.1, 0.55, 0.5, 0.95))
    targets = ((0.3, 0.25, 0.1, 0.1), (0.3, 0.50, 0.1, 0.1), (0.3, 0.75, 0.1, 0.1))

    def test_ayri_bolgeler(self):
        flow = Iliski("K", "R", regions={"L": self.targets[:2], "R": self.targets})
        for t in range(10):
            self.assertFalse(flow.update(t, self.boxes)[0])
        events, n = flow.update(10, self.boxes[::-1])
        self.assertEqual(n, 2)
        self.assertEqual({e["signal"] for e in events}, {"projected_pair", "projected_triple"})
        self.assertTrue(all(not e["verified"] for e in events))
        self.assertEqual(flow.update(11, self.boxes[::2]), ([], 0))
        self.assertEqual(flow.latest["R"]["state"], "middle_unresolved")
        self.assertIsNone(flow.latest["R"]["flag"])
        for t in range(12, 24):
            self.assertFalse(flow.update(t, self.boxes)[0])
        self.assertEqual(flow.stream.repeats, 2)

    def test_yeni_kesit_zaman_sifirlar(self):
        flow = Iliski("K", "R", regions={"R": self.targets})
        self.assertEqual([t for t in range(22) if flow.update(t, self.boxes, cut=t == 5)[0]], [15])

    def test_bozuk_bolge(self):
        for bad in ({}, {"R": []}, {"R": self.targets[:1]}, {"A": [(0.1, 0.1, 0, 0.3)] * 2}):
            with self.assertRaises(ValueError):
                Iliski("K", "R", regions=bad)


class CalismaKaniti(unittest.TestCase):
    def test_derleme_baska_aga_tasinmaz(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "durus.onnx"
            model.write_bytes(b"model")
            graph = root / "subgraph_0.bin"
            graph.write_bytes(b"graph")
            meta = dict(
                onnx_sha256=fingerprint(model),
                compiled=True,
                soc="am67a",
                tensor_bits=8,
                binaries={graph.name: fingerprint(graph)},
            )
            (root / "izge.json").write_text(json.dumps(meta))
            self.assertEqual(verify(model, root), meta)
            graph.write_bytes(b"other")
            with self.assertRaises(ValueError):
                verify(model, root)
            graph.write_bytes(b"graph")
            model.write_bytes(b"other")
            with self.assertRaises(ValueError):
                verify(model, root)

    def test_sabit_veya_eksik_profil_red(self):
        session = Mock()
        profile = Profil()
        for line in [{}, {"ts:subgraph_0_proc_start": 1, "ts:subgraph_0_proc_end": 1}]:
            session.get_TI_benchmark_data.return_value = line
            with self.assertRaises(RuntimeError):
                profile.read(session)
        session.get_TI_benchmark_data.return_value = {
            "ts:subgraph_0_proc_start": 1,
            "ts:subgraph_0_proc_end": 1000001,
        }
        self.assertEqual(profile.read(session), 1)
        with self.assertRaises(RuntimeError):
            profile.read(session)
        self.assertEqual(profile.calls, 1)

    def test_yalniz_saglayici_veya_yerlesim_yetmez(self):
        meta = dict(providers=["TIDLExecutionProvider", "CPUExecutionProvider"], subgraphs=1)
        placement = "Offloaded Nodes - 2, Total Nodes - 3\n"

        def build():
            return "IZGE_RESULT " + json.dumps(dict(meta=meta))

        with self.assertRaises(ValueError):
            parse(placement + build())
        meta.update(verified_calls=5)
        with self.assertRaises(ValueError):
            parse(build())
        self.assertEqual(parse(placement + build())[1], ("2", "3"))
