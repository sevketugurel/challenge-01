"""İzge T3 Gemstone O1 yerel birim testleri.

Doğrulanan davranışlar:
  1. Sıfır tespit (zero-detection) ve ekransız işaretli görsel üretimi
  2. Sabit RF-DETR export (dets=normalized cxcywh, labels=logits) -> kaynak xyxy koordinat dönüşümü
  3. Tek sınıflı RF-DETR etiket indeksi (kanal 0 vs kanal 1, C=1/C=2) doğrulaması
  4. Eksik ağırlık (exit 2) ve SHA256 uyuşmazlığı hatası
  5. Yan metadata (.meta.json) ile SHA256 + verified_class_index yükleme
  6. Test verisi/etiket eksikliğinde metrik uydurmama ve sonuc.json şema uyumu
  7. Depodaki lisanslı test setinin ve yerel boş duman örneğinin (tests/fixtures/blank.ppm) okunabilirliği
  8. TIDL yazılım desteği ile fiili derlenmiş alt graf kanıtı ayrımı
  9. ilk-demo.sh ve degerlendir.sh betiklerinin göreceli yol ve eksik ağırlık davranışı
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

TEAM_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = TEAM_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from izge_o1 import cli  # noqa: E402
from izge_o1.dataset import DatasetError, compute_counting_metrics, load_labeled_test_set  # noqa: E402
from izge_o1.image_io import load_image_rgb, render_annotated_image  # noqa: E402
from izge_o1.postprocess import (  # noqa: E402
    decode_rfdetr_outputs,
    extract_dets_and_labels,
    normalized_cxcywh_to_source_xyxy,
)
from izge_o1.runtime import (  # noqa: E402
    ModelChecksumError,
    ModelNotFoundError,
    ProviderUnavailableError,
    RFDETRDetector,
    compute_sha256,
    inspect_tidl_artifacts,
)


@dataclass
class _DummyTensorMeta:
    name: str
    shape: list[int]


class _FakeOnnxSession:
    """Harici model ağırlığı gerektirmeden sabit RF-DETR (dets, labels) döndüren sahte oturum."""

    def __init__(self, dets: np.ndarray, labels: np.ndarray, input_hw: tuple[int, int] = (704, 704)) -> None:
        self._dets = np.asarray(dets, dtype=np.float32)
        self._labels = np.asarray(labels, dtype=np.float32)
        self._input_hw = input_hw

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def get_inputs(self) -> list[_DummyTensorMeta]:
        h, w = self._input_hw
        return [_DummyTensorMeta(name="input", shape=[1, 3, h, w])]

    def get_outputs(self) -> list[_DummyTensorMeta]:
        return [
            _DummyTensorMeta(name="dets", shape=list(self._dets.shape)),
            _DummyTensorMeta(name="labels", shape=list(self._labels.shape)),
        ]

    def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        _ = (output_names, feed)
        return [self._dets.copy(), self._labels.copy()]


class TestIzgeO1(unittest.TestCase):
    def test_committed_smoke_test_set_loads(self) -> None:
        test_set_dir = TEAM_DIR / "test-seti"
        samples = load_labeled_test_set(test_set_dir)
        self.assertEqual(sorted(sample.gt_count for sample in samples), [5, 14])
        rgb = load_image_rgb(samples[0].image_path)
        self.assertEqual(rgb.shape[2], 3)
        self.assertEqual(rgb.dtype, np.uint8)

    def test_non_square_source_xyxy_coordinates(self) -> None:
        # 1920x1080 kaynak karede cx=0.5, cy=0.25, w=0.2, h=0.4 -> [768, 54, 1152, 486]
        dets = np.array(
            [
                [0.5, 0.25, 0.2, 0.4],
                [0.05, 0.95, 0.2, 0.2],  # kenar kırpma testi
                [0.5, 0.5, 0.0, 0.2],    # geçersiz (sıfır genişlik) kutu elenmeli
            ],
            dtype=np.float32,
        )
        xyxy = normalized_cxcywh_to_source_xyxy(dets, source_width=1920, source_height=1080)
        np.testing.assert_allclose(xyxy[0], [768.0, 54.0, 1152.0, 486.0], atol=1e-3)
        np.testing.assert_allclose(xyxy[1], [0.0, 918.0, 288.0, 1080.0], atol=1e-3)

        logits = np.array([[3.0], [2.0], [4.0]], dtype=np.float32)
        decoded = decode_rfdetr_outputs(
            dets_cxcywh=dets,
            labels_logits=logits,
            source_width=1920,
            source_height=1080,
            score_threshold=0.5,
            class_index=0,
        )
        # 3. kutu sıfır genişlikli olduğu için elenmeli, 2 kutu kalmalı
        self.assertEqual(len(decoded.detections), 2)
        self.assertEqual(decoded.detections[0]["bbox_xyxy"], [768.0, 54.0, 1152.0, 486.0])
        self.assertEqual(decoded.detections[1]["bbox_xyxy"], [0.0, 918.0, 288.0, 1080.0])

    def test_single_class_label_index_channel_0_and_1(self) -> None:
        # 2 kanallı RF-DETR: kanal 0 arka plan (-4.5), kanal 1 cow (+2.2 -> ~0.90025)
        dets = np.array([[0.5, 0.5, 0.3, 0.3], [0.2, 0.2, 0.1, 0.1]], dtype=np.float32)
        logits = np.array([[-4.5, 2.2], [-4.8, -3.5]], dtype=np.float32)

        # Doğru kanal (class_index=1)
        dec_ch1 = decode_rfdetr_outputs(dets, logits, 1000, 500, score_threshold=0.5, class_index=1)
        self.assertEqual(len(dec_ch1.detections), 1)
        self.assertEqual(dec_ch1.detections[0]["class_id"], 1)
        self.assertAlmostEqual(dec_ch1.detections[0]["score"], 1.0 / (1.0 + math.exp(-2.2)), places=5)
        self.assertLess(dec_ch1.per_class_max_score["0"], 0.02)
        self.assertGreater(dec_ch1.per_class_max_score["1"], 0.89)

        # Yanlış kanal (class_index=0) -> 0 tespit
        dec_ch0 = decode_rfdetr_outputs(dets, logits, 1000, 500, score_threshold=0.5, class_index=0)
        self.assertEqual(len(dec_ch0.detections), 0)

        # Otomatik RF-DETR top-k (class_index=None) -> kanal 1'i yakalar ve kanal 1 kimliğini korur
        dec_auto = decode_rfdetr_outputs(dets, logits, 1000, 500, score_threshold=0.5, class_index=None)
        self.assertEqual(len(dec_auto.detections), 1)
        self.assertEqual(dec_auto.detections[0]["class_id"], 1)

        # Geçersiz kanal indeksi hata verir
        with self.assertRaises(ValueError):
            decode_rfdetr_outputs(dets, logits, 1000, 500, class_index=3)

    def test_zero_detections_and_annotated_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dummy_model = tmp_dir / "mock_rfdetr.onnx"
            dummy_model.write_bytes(b"mock-onnx-bytes")

            dets = np.zeros((1, 5, 4), dtype=np.float32)
            logits = np.full((1, 5, 2), -6.0, dtype=np.float32)  # sigmoid(-6) ~= 0.0025

            detector = RFDETRDetector(
                model_path=dummy_model,
                provider="cpu",
                class_index=1,
                session_factory=lambda _p: _FakeOnnxSession(dets, logits),
            )
            smoke_img = TEAM_DIR / "tests/fixtures/blank.ppm"
            rgb, res = detector.predict_file(smoke_img, score_threshold=0.5, bench_runs=2)

            self.assertEqual(res["count"], 0)
            self.assertEqual(res["detections"], [])
            self.assertEqual(res["source_image_size"], {"width": 16, "height": 12})
            self.assertGreaterEqual(detector.info.load_ms, 0.0)
            self.assertEqual(detector.info.providers_active, ["CPUExecutionProvider"])
            self.assertFalse(detector.info.tidl_active)

            out_img = tmp_dir / "zero_det_out.ppm"
            saved = render_annotated_image(rgb, res["detections"], out_img, banner_text="cow=0")
            self.assertTrue(saved.is_file())
            self.assertGreater(saved.stat().st_size, 0)

    def test_missing_model_and_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing = tmp_dir / "yok.onnx"
            smoke_img = TEAM_DIR / "tests/fixtures/blank.ppm"

            # CLI eksik ağırlıkta çıkış kodu 2 döndürmeli
            code = cli.main(["predict", "--model", str(missing), "--image", str(smoke_img)])
            self.assertEqual(code, 2)

            with self.assertRaises(ModelNotFoundError):
                RFDETRDetector(model_path=missing)

            # SHA256 uyuşmazlığı hatası
            real_file = tmp_dir / "dummy.onnx"
            real_file.write_bytes(b"abc123")
            with self.assertRaises(ModelChecksumError):
                RFDETRDetector(
                    model_path=real_file,
                    expected_sha256="0" * 64,
                    session_factory=lambda _p: _FakeOnnxSession(
                        np.zeros((1, 2, 4), dtype=np.float32),
                        np.zeros((1, 2, 1), dtype=np.float32),
                    ),
                )

    def test_sidecar_meta_and_sha_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "rfdetr_large_cow.onnx"
            model_file.write_bytes(b"verified-onnx-payload")
            sha = compute_sha256(model_file)

            meta_file = model_file.with_suffix(".meta.json")
            meta_file.write_text(
                json.dumps(
                    {
                        "model_sha256": sha,
                        "verified_class_index": 1,
                        "class_names": {"1": "cow"},
                    }
                ),
                encoding="utf-8",
            )

            dets = np.array([[[0.5, 0.5, 0.4, 0.5]]], dtype=np.float32)
            logits = np.array([[[-4.0, 2.5]]], dtype=np.float32)
            detector = RFDETRDetector(
                model_path=model_file,
                provider="auto",
                session_factory=lambda _p: _FakeOnnxSession(dets, logits),
            )
            self.assertTrue(detector.info.sha256_verified)
            self.assertEqual(detector.info.model_sha256, sha)
            self.assertEqual(detector.info.class_index_resolved, 1)

            rgb = np.zeros((100, 200, 3), dtype=np.uint8)
            out = detector.predict_rgb(rgb, score_threshold=0.5)
            self.assertEqual(out["count"], 1)
            self.assertEqual(out["detections"][0]["class_id"], 1)
            self.assertEqual(out["detections"][0]["class_name"], "cow")
            self.assertEqual(out["detections"][0]["bbox_xyxy"], [60.0, 25.0, 140.0, 75.0])

    def test_dataset_loader_no_fabrication_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Boş klasörde hata (asla uydurma metrik yok)
            with self.assertRaises(DatasetError):
                load_labeled_test_set(tmp_dir)

            # Eksik etiket eşleşmesinde hata
            (tmp_dir / "goruntuler").mkdir()
            (tmp_dir / "etiketler").mkdir()
            smoke_bytes = (TEAM_DIR / "tests/fixtures/blank.ppm").read_bytes()
            (tmp_dir / "goruntuler" / "kare_01.ppm").write_bytes(smoke_bytes)
            with self.assertRaises(DatasetError):
                load_labeled_test_set(tmp_dir)

            # Geçerli etiket eklenince yüklenir
            (tmp_dir / "etiketler" / "kare_01.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.2 0.3 0.1 0.1\n", encoding="utf-8")
            samples = load_labeled_test_set(tmp_dir)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].gt_count, 2)

        metrics = compute_counting_metrics([0, 2, 5], [0, 3, 4])
        self.assertAlmostEqual(metrics["count_mae"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(metrics["exact_match_rate"], 1.0 / 3.0, places=5)
        self.assertEqual(metrics["total_gt_count"], 7)
        self.assertEqual(metrics["total_pred_count"], 7)

    def test_extract_dets_and_labels_by_name_or_shape(self) -> None:
        dets_raw = np.zeros((1, 10, 4), dtype=np.float32)
        labels_raw = np.zeros((1, 10, 2), dtype=np.float32)
        d, l = extract_dets_and_labels([labels_raw, dets_raw], ["out_cls", "out_box"])
        self.assertEqual(d.shape, (10, 4))
        self.assertEqual(l.shape, (10, 2))

    def test_tidl_support_vs_empirical_artifacts_distinction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dummy_model = tmp_dir / "mock_rfdetr.onnx"
            dummy_model.write_bytes(b"mock-onnx-bytes")
            tidl_dir = tmp_dir / "tidl_artifacts"
            tidl_dir.mkdir()
            # Yalnızca README/metin dosyası derlenmiş TIDL kanıtı değildir
            (tidl_dir / "README.md").write_text("placeholder", encoding="utf-8")

            ready, count = inspect_tidl_artifacts(tidl_dir)
            self.assertFalse(ready)
            self.assertEqual(count, 0)

            dets = np.zeros((1, 2, 4), dtype=np.float32)
            logits = np.full((1, 2, 2), -5.0, dtype=np.float32)
            detector = RFDETRDetector(
                model_path=dummy_model,
                provider="auto",
                tidl_artifacts_dir=tidl_dir,
                session_factory=lambda _p: _FakeOnnxSession(dets, logits),
            )
            self.assertFalse(detector.info.tidl_artifacts_ready)
            self.assertEqual(detector.info.tidl_subgraph_count, 0)
            self.assertFalse(detector.info.tidl_active)
            self.assertEqual(detector.info.input_resolution, [704, 704])

            # Gerçek derlenmiş alt graf ikilisi (*_net.bin) eklendiğinde hazır olarak algılanır
            (tidl_dir / "subgraph_0_tidl_net.bin").write_bytes(b"\x00\x01")
            ready2, count2 = inspect_tidl_artifacts(tidl_dir)
            self.assertTrue(ready2)
            self.assertEqual(count2, 1)

            # TIDLExecutionProvider mevcut değilken --provider tidl hata vermeli (ProviderUnavailableError)
            with self.assertRaises(ProviderUnavailableError):
                RFDETRDetector(
                    model_path=dummy_model,
                    provider="tidl",
                    tidl_artifacts_dir=tidl_dir,
                    session_factory=lambda _p: _FakeOnnxSession(dets, logits),
                )

    def test_cli_evaluate_produces_valid_sonuc_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "mock_eval.onnx"
            model_file.write_bytes(b"mock-eval-onnx")
            sha = compute_sha256(model_file)

            test_set = tmp_dir / "test-seti"
            (test_set / "goruntuler").mkdir(parents=True)
            (test_set / "etiketler").mkdir(parents=True)
            blank = (TEAM_DIR / "tests/fixtures/blank.ppm").read_bytes()
            (test_set / "goruntuler" / "ornek_01.ppm").write_bytes(blank)
            (test_set / "etiketler" / "ornek_01.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
            (test_set / "goruntuler" / "ornek_02.ppm").write_bytes(blank)
            (test_set / "etiketler" / "ornek_02.txt").write_text("", encoding="utf-8")

            dets = np.array([[[0.5, 0.5, 0.3, 0.3], [0.2, 0.2, 0.1, 0.1]]], dtype=np.float32)
            logits = np.array([[[2.0, -4.0], [-4.0, -4.0]]], dtype=np.float32)

            real_ctor = RFDETRDetector

            def _fake_ctor(*args: Any, **kwargs: Any) -> RFDETRDetector:
                kwargs["session_factory"] = lambda _p: _FakeOnnxSession(dets, logits)
                return real_ctor(*args, **kwargs)

            out_dir = tmp_dir / "cikti"
            with mock.patch.object(cli, "RFDETRDetector", side_effect=_fake_ctor):
                code = cli.main(
                    [
                        "evaluate",
                        "--model",
                        str(model_file),
                        "--expected-sha256",
                        sha,
                        "--test-set",
                        str(test_set),
                        "--output-dir",
                        str(out_dir),
                        "--provider",
                        "cpu",
                        "--class-index",
                        "0",
                        "--threshold",
                        "0.3",
                        "--warmup",
                        "1",
                    ]
                )
            self.assertEqual(code, 0)
            sonuc_path = out_dir / "sonuc.json"
            rapor_path = out_dir / "rapor.json"
            self.assertTrue(sonuc_path.is_file())
            self.assertTrue(rapor_path.is_file())

            # Resmi olcum/calistir.py sonucu_dogrula() ile dogrula
            olcum_dir = TEAM_DIR.parent.parent / "olcum"
            if str(olcum_dir) not in sys.path:
                sys.path.insert(0, str(olcum_dir))
            from calistir import sonucu_dogrula  # type: ignore

            validated = sonucu_dogrula(sonuc_path)
            self.assertEqual(validated["metrik_adi"], "count_mae")
            # gt=[1, 0], pred=[1, 1] -> MAE = 0.5
            self.assertAlmostEqual(validated["metrik_degeri"], 0.5, places=5)
            self.assertEqual(validated["ornek_sayisi"], 2)
            self.assertEqual(validated["ek_metrikler"]["tidl_active"], 0)

    def test_shell_scripts_syntax_and_missing_weight_from_other_cwd(self) -> None:
        for script_name in ("ilk-demo.sh", "degerlendir.sh", "kurulum.sh"):
            syntax = subprocess.run(
                ["bash", "-n", str(TEAM_DIR / script_name)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env = os.environ.copy()
            env["PYTHON_BIN"] = sys.executable
            env["IZGE_MODEL_PATH"] = "eksik_goreceli_model.onnx"
            env["IZGE_DEMO_OUT"] = str(tmp_dir / "demo_out")

            # Farklı çalışma dizininden göreceli yollarla eksik ağırlık -> çıkış kodu 2
            res_demo = subprocess.run(
                ["bash", str(TEAM_DIR / "ilk-demo.sh"), "goreceli_kare.ppm"],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_demo.returncode, 2, msg=res_demo.stderr)
            self.assertIn("EKSIK_AGIRLIK", res_demo.stderr)

            # degerlendir.sh eksik ağırlıkta sonuc.json uydurmadan çıkış kodu 2 ile durmalı
            eval_out = tmp_dir / "eval_out"
            env["CIKTI_DIZINI"] = str(eval_out)
            res_eval = subprocess.run(
                ["bash", str(TEAM_DIR / "degerlendir.sh")],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_eval.returncode, 2, msg=res_eval.stderr)
            self.assertFalse((eval_out / "sonuc.json").exists())

    def test_segmentation_detector_all_three_architectures_and_mask_overlay(self) -> None:
        from izge_o1.seg_runtime import SegmentationDetector

        class _FakeSegSession:
            def __init__(self, outputs: list[tuple[str, np.ndarray]], hw: tuple[int, int] = (64, 64)) -> None:
                self._outputs = outputs
                self._hw = hw

            def get_providers(self) -> list[str]:
                return ["CPUExecutionProvider"]

            def get_inputs(self) -> list[_DummyTensorMeta]:
                return [_DummyTensorMeta(name="images", shape=[1, 3, self._hw[0], self._hw[1]])]

            def get_outputs(self) -> list[_DummyTensorMeta]:
                return [_DummyTensorMeta(name=n, shape=list(a.shape)) for n, a in self._outputs]

            def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
                _ = (output_names, feed)
                return [a.copy() for _, a in self._outputs]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dummy_model = tmp_dir / "seg.onnx"
            dummy_model.write_bytes(b"mock-seg-onnx")
            rgb = np.full((48, 80, 3), 80, dtype=np.uint8)

            # 1) YOLO26x-seg ([1, 300, 38] + [1, 32, 16, 16])
            det26 = np.zeros((1, 300, 38), dtype=np.float32)
            det26[0, 0, :6] = [16.0, 20.0, 48.0, 44.0, 0.88, 19.0]
            det26[0, 0, 6] = 2.5
            proto = np.full((1, 32, 16, 16), -1.0, dtype=np.float32)
            proto[0, 0, 5:12, 4:12] = 3.0
            s26 = SegmentationDetector(dummy_model, provider="cpu", class_index=19, session_factory=lambda _p: _FakeSegSession([("output0", det26), ("output1", proto)]))
            self.assertEqual(s26.arch, "yolo26_seg")
            out26 = s26.predict_rgb(rgb, score_threshold=0.3, include_masks=True)
            self.assertEqual(out26["count"], 1)
            self.assertGreater(out26["detections"][0]["mask_area_px"], 0)
            saved_vis = render_annotated_image(rgb, out26["detections"], tmp_dir / "vis26.ppm", banner_text="yolo26")
            self.assertTrue(saved_vis.is_file())

            # 2) YOLO11x-seg ([1, 116, 20] + [1, 32, 16, 16])
            det11 = np.zeros((1, 116, 20), dtype=np.float32)
            det11[0, :4, 0] = [32.0, 32.0, 28.0, 20.0]  # cx, cy, w, h
            det11[0, 4 + 19, 0] = 0.91
            det11[0, 84, 0] = 2.5
            s11 = SegmentationDetector(dummy_model, provider="cpu", class_index=19, session_factory=lambda _p: _FakeSegSession([("output0", det11), ("output1", proto)]))
            self.assertEqual(s11.arch, "yolo11_seg")
            out11 = s11.predict_rgb(rgb, score_threshold=0.3, include_masks=False)
            self.assertEqual(out11["count"], 1)

            # 3) RF-DETR-Seg-Large ([1, 10, 4] + [1, 10, 91] + [1, 10, 16, 16])
            r_dets = np.zeros((1, 10, 4), dtype=np.float32)
            r_dets[0, 0] = [0.5, 0.5, 0.4, 0.5]
            r_lbl = np.full((1, 10, 91), -6.0, dtype=np.float32)
            r_lbl[0, 0, 21] = 2.5
            r_msk = np.full((1, 10, 16, 16), -2.0, dtype=np.float32)
            r_msk[0, 0, 4:12, 4:12] = 2.0
            srf = SegmentationDetector(dummy_model, provider="cpu", class_index=21, session_factory=lambda _p: _FakeSegSession([("dets", r_dets), ("labels", r_lbl), ("masks", r_msk)]))
            self.assertEqual(srf.arch, "rfdetr_seg")
            outrf = srf.predict_rgb(rgb, score_threshold=0.3, include_masks=False)
            self.assertEqual(outrf["count"], 1)
            self.assertGreater(outrf["detections"][0]["mask_area_px"], 0)


if __name__ == "__main__":
    unittest.main()
