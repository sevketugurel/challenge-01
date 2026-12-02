#!/usr/bin/env python3
"""Kilitli RF-DETR Large (1.11.2) checkpoint'ini ONNX'e aktarır ve sabit gerçek karede parite doğrular.

Doğrulananlar:
  - Kaynak checkpoint SHA256 (experiments/rfdetr_det/cow.model.lock.json ile birebir)
  - Tek sınıflı RF-DETR etiket kanal indeksi (labels [1, Q, C] içinde cow kanalı)
  - PyTorch RFDETRLarge referans çıktısı ile ONNX Runtime CPU çıktısı arasında sayım,
    kaynak piksel xyxy kutu ve gerçek sınıf skoru paritesi
  - Model yükleme (load_ms) ve sıcak çıkarım (warm inference_mean_ms / p95_ms) gecikmeleri
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image
from rfdetr import RFDETRLarge

_TEAM_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _TEAM_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from izge_o1.runtime import RFDETRDetector, compute_sha256  # noqa: E402

LOCKED_CHECKPOINT_SHA256 = "7a4cc3e72b48407e522add9576dc3b1fc1cb7669f013805d5e607dd8ed91465f"


def _resolve_exported_onnx(export_result: Any, output_dir: Path) -> Path:
    if export_result is not None:
        candidate = Path(export_result)
        if candidate.is_file():
            return candidate
    for name in ("inference_model.onnx", "rfdetr-large.onnx", "model.onnx"):
        candidate = output_dir / name
        if candidate.is_file():
            return candidate
    onnx_files = sorted(output_dir.glob("*.onnx"))
    if onnx_files:
        return onnx_files[0]
    raise SystemExit(f"Dışa aktarılan ONNX dosyası bulunamadı: {output_dir}")


def _sort_reference(xyxy: np.ndarray, scores: np.ndarray, class_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = sorted(
        range(len(scores)),
        key=lambda i: (
            -round(float(scores[i]), 6),
            round(float(xyxy[i][0]), 2),
            round(float(xyxy[i][1]), 2),
            round(float(xyxy[i][2]), 2),
            round(float(xyxy[i][3]), 2),
        ),
    )
    idx = np.asarray(order, dtype=np.int64)
    return xyxy[idx], scores[idx], class_ids[idx]


def _run_pytorch_reference(
    model: RFDETRLarge,
    image: Image.Image,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """RF-DETR PyTorch referans çıkarımını çalıştırır.

    `supervision` kuruluysa doğrudan `model.predict()` çağrılır; kurulu olmayan ortamlarda
    `RFDETRLarge.predict()` ile birebir aynı ön işleme (`F.resize(..., antialias=False)`,
    `F.normalize`) ve `model.model.postprocess()` akışı kullanılır.
    """
    if importlib.util.find_spec("supervision") is not None:
        ref = model.predict(image, threshold=threshold)
        return (
            np.asarray(ref.xyxy, dtype=np.float32),
            np.asarray(ref.confidence, dtype=np.float32),
            np.asarray(ref.class_id, dtype=np.int64),
            "RFDETRLarge.predict",
        )

    model.model.model.eval()
    w, h = image.size
    tensor = F.to_tensor(image)
    res = int(model.model.resolution)
    batch = F.resize(tensor, [res, res], antialias=False).unsqueeze(0)
    batch = F.normalize(batch, model.means, model.stds)
    with torch.inference_mode():
        predictions = model.model.model(batch)
        if isinstance(predictions, tuple):
            predictions = {"pred_boxes": predictions[0], "pred_logits": predictions[1]}
        target_sizes = torch.tensor([(h, w)], device=batch.device)
        results = model.model.postprocess(predictions, target_sizes=target_sizes, score_threshold=threshold)
    res0 = results[0]
    scores = res0["scores"]
    keep = scores > threshold
    return (
        res0["boxes"][keep].detach().cpu().numpy().astype(np.float32),
        scores[keep].detach().cpu().numpy().astype(np.float32),
        res0["labels"][keep].detach().cpu().numpy().astype(np.int64),
        "RFDETRLarge.model+postprocess",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RF-DETR Large PyTorch referans <-> ONNX CPU parite doğrulayıcı.")
    ap.add_argument("--checkpoint", required=True, type=Path, help="Kilitli RF-DETR Large .pth yolu")
    ap.add_argument("--image", required=True, type=Path, help="Sabit gerçek doğrulama karesi")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Yeni ONNX aktarımı için yerel çıktı klasörü")
    mode.add_argument("--onnx", type=Path, help="Önceden dışa aktarılmış yerel ONNX dosya yolu")
    ap.add_argument("--threshold", type=float, default=0.3, help="Skor eşiği (varsayılan: 0.3)")
    ap.add_argument("--threads", type=int, default=3, help="CPU iş parçacığı sayısı (varsayılan: 3)")
    ap.add_argument("--warmup", type=int, default=1, help="ONNX ısınma sayısı (varsayılan: 1)")
    ap.add_argument("--runs", type=int, default=3, help="ONNX sıcak gecikme tekrar sayısı (varsayılan: 3)")
    ap.add_argument("--expected-checkpoint-sha256", type=str, default=LOCKED_CHECKPOINT_SHA256)
    ap.add_argument("--report-json", type=Path, default=None, help="Parite raporunu JSON olarak kaydet")
    args = ap.parse_args(argv)

    ckpt_sha = compute_sha256(args.checkpoint)
    if args.expected_checkpoint_sha256 and ckpt_sha != args.expected_checkpoint_sha256.lower():
        raise SystemExit(
            f"Checkpoint SHA256 eşleşmiyor: beklenen={args.expected_checkpoint_sha256}, hesaplanan={ckpt_sha}"
        )

    torch.set_num_threads(args.threads)
    model = RFDETRLarge(pretrain_weights=str(args.checkpoint), device="cpu")
    image = Image.open(args.image).convert("RGB")
    raw_ref_xyxy, raw_ref_scores, raw_ref_classes, ref_backend = _run_pytorch_reference(
        model, image, threshold=args.threshold
    )

    if args.onnx is not None:
        exported = args.onnx
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        exported = _resolve_exported_onnx(
            model.export(output_dir=str(args.output), verbose=False),
            args.output,
        )

    ref_classes = sorted({int(c) for c in raw_ref_classes}) if len(raw_ref_classes) else []
    verified_class_index = ref_classes[0] if len(ref_classes) == 1 else 0

    detector = RFDETRDetector(
        exported,
        provider="cpu",
        class_index=verified_class_index,
        intra_op_threads=args.threads,
    )
    warmup_ms = detector.warmup(runs=args.warmup)
    pred = detector.predict_rgb(
        np.asarray(image, dtype=np.uint8),
        score_threshold=args.threshold,
        bench_runs=args.runs,
    )
    actual = pred["detections"]

    if not actual or len(raw_ref_scores) != len(actual) or ref_classes != [verified_class_index]:
        raise SystemExit(
            f"Referans sayımı veya sınıf kanalı uyuşmuyor: "
            f"ref_count={len(raw_ref_scores)}, onnx_count={len(actual)}, ref_classes={ref_classes}"
        )

    ref_xyxy, ref_scores, _ = _sort_reference(raw_ref_xyxy, raw_ref_scores, raw_ref_classes)
    onnx_xyxy = np.asarray([d["bbox_xyxy"] for d in actual], dtype=np.float32)
    onnx_scores = np.asarray([d["score"] for d in actual], dtype=np.float32)

    max_box_delta = float(np.max(np.abs(onnx_xyxy - ref_xyxy)))
    max_score_delta = float(np.max(np.abs(onnx_scores - ref_scores)))

    np.testing.assert_allclose(onnx_xyxy, ref_xyxy, atol=0.05, rtol=0.0)
    np.testing.assert_allclose(onnx_scores, ref_scores, atol=1e-4, rtol=0.0)

    report = {
        "checkpoint_sha256": ckpt_sha,
        "reference_backend": ref_backend,
        "onnx_file": exported.name,
        "onnx_sha256": detector.info.model_sha256,
        "image_file": args.image.name,
        "image_sha256": compute_sha256(args.image),
        "source_image_size": pred["source_image_size"],
        "input_shape": detector.info.input_shape,
        "score_threshold": args.threshold,
        "providers_active": detector.info.providers_active,
        "verified_class_index": verified_class_index,
        "reference_classes": ref_classes,
        "label_diagnostics": pred["label_diagnostics"],
        "reference_count": int(len(raw_ref_scores)),
        "onnx_count": int(len(actual)),
        "max_box_delta_px": round(max_box_delta, 6),
        "max_score_delta": round(max_score_delta, 8),
        "warmup_ms": warmup_ms,
        "timing_ms": pred["timing_ms"],
    }

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
