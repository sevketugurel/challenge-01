"""İzge O1 tek girişli (unified) çevrimdışı ve ekransız komut satırı arayüzü.

Alt komutlar:
  - predict       : Yerel model + tek gerçek kare -> gerçek sınıf skorları, kaynak xyxy,
                    sayım JSON ve işaretli görsel.
  - evaluate      : Jüri değerlendirmesi (`degerlendir.sh` tarafından çağrılır); aynı çıkarım
                    motoruyla gerçek etiketli test-seti üzerinde sayım MAE ve `sonuc.json` üretir.
  - inspect-model : ONNX modelinin SHA256, giriş/çıkış tensörleri ve mevcut sağlayıcılarını denetler.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import DatasetError, compute_counting_metrics, load_labeled_test_set
from .image_io import render_annotated_image
from .runtime import (
    ModelChecksumError,
    ModelNotFoundError,
    ProviderUnavailableError,
    compute_sha256,
)
from .seg_runtime import SegmentationDetector as RFDETRDetector


def _model_summary_dict(detector: RFDETRDetector, score_threshold: float, max_detections: int) -> dict[str, Any]:
    info = detector.info
    return {
        "model_file": Path(info.model_path).name,
        "model_sha256": info.model_sha256,
        "expected_sha256": info.expected_sha256,
        "sha256_verified": info.sha256_verified,
        "provider_requested": info.provider_requested,
        "providers_available": info.providers_available,
        "providers_active": info.providers_active,
        "tidl_provider_available": info.tidl_provider_available,
        "tidl_artifacts_ready": info.tidl_artifacts_ready,
        "tidl_subgraph_count": info.tidl_subgraph_count,
        "tidl_active": info.tidl_active,
        "tidl_artifacts_dir": info.tidl_artifacts_dir,
        "input_name": info.input_name,
        "input_shape": info.input_shape,
        "input_resolution": info.input_resolution,
        "output_names": info.output_names,
        "score_threshold": float(score_threshold),
        "max_detections": int(max_detections),
        "class_index_resolved": info.class_index_resolved,
        "class_name": info.class_name,
        "load_ms": info.load_ms,
    }


def _cmd_predict(args: argparse.Namespace) -> int:
    detector = RFDETRDetector(
        model_path=args.model,
        provider=args.provider,
        tidl_artifacts_dir=args.tidl_artifacts,
        expected_sha256=args.expected_sha256,
        input_size=args.input_size,
        class_index=args.class_index,
        class_name=args.class_name,
        intra_op_threads=args.threads,
        tidl_debug_level=args.tidl_debug_level,
    )
    warmup_timings = detector.warmup(runs=args.warmup)
    rgb, pred = detector.predict_file(
        image_path=args.image,
        score_threshold=args.threshold,
        max_detections=args.max_detections,
        bench_runs=args.runs,
        include_masks=args.output_image is not None,
    )

    saved_img_str: str | None = None
    if args.output_image is not None:
        active_prov = detector.info.providers_active[0] if detector.info.providers_active else "unknown"
        banner = (
            f"cow={pred['count']} | {getattr(detector, 'arch', 'onnx')} | {active_prov} | "
            f"warm={pred['timing_ms']['inference_mean_ms']:.1f}ms | thr={args.threshold:.2f}"
        )
        saved_img = render_annotated_image(
            rgb=rgb,
            detections=pred["detections"],
            output_path=args.output_image,
            banner_text=banner,
        )
        saved_img_str = str(saved_img)
        for d in pred["detections"]:
            d.pop("mask", None)

    payload: dict[str, Any] = {
        "mode": "predict",
        "image_file": Path(args.image).name,
        "model": _model_summary_dict(detector, args.threshold, args.max_detections),
        "warmup_ms": warmup_timings,
        "count": pred["count"],
        "detections": pred["detections"],
        "segmentation_summary": pred.get("segmentation_summary"),
        "source_image_size": pred["source_image_size"],
        "label_diagnostics": pred["label_diagnostics"],
        "timing_ms": pred["timing_ms"],
        "annotated_image": saved_img_str,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    samples = load_labeled_test_set(args.test_set, gt_class_id=args.gt_class_id)

    detector = RFDETRDetector(
        model_path=args.model,
        provider=args.provider,
        tidl_artifacts_dir=args.tidl_artifacts,
        expected_sha256=args.expected_sha256,
        input_size=args.input_size,
        class_index=args.class_index,
        class_name=args.class_name,
        intra_op_threads=args.threads,
        tidl_debug_level=args.tidl_debug_level,
    )
    warmup_timings = detector.warmup(runs=args.warmup)

    gt_counts: list[int] = []
    pred_counts: list[int] = []
    latencies_ms: list[float] = []
    per_sample_records: list[dict[str, Any]] = []

    annotated_dir = args.output_dir / "isaretli" if args.save_annotated else None
    t_eval_start = time.perf_counter()

    for sample in samples:
        rgb, pred = detector.predict_file(
            image_path=sample.image_path,
            score_threshold=args.threshold,
            max_detections=args.max_detections,
            bench_runs=1,
            include_masks=annotated_dir is not None,
        )
        pred_count = int(pred["count"])
        gt_counts.append(sample.gt_count)
        pred_counts.append(pred_count)
        latencies_ms.append(float(pred["timing_ms"]["total_ms"]))

        saved_ann: str | None = None
        if annotated_dir is not None:
            active_prov = detector.info.providers_active[0] if detector.info.providers_active else "unknown"
            banner = (
                f"pred={pred_count} gt={sample.gt_count} | {getattr(detector, 'arch', 'onnx')} | {active_prov} | "
                f"{pred['timing_ms']['inference_mean_ms']:.1f}ms"
            )
            out_img = annotated_dir / f"{sample.sample_id}.jpg"
            saved_ann = str(render_annotated_image(rgb, pred["detections"], out_img, banner_text=banner))
            for d in pred["detections"]:
                d.pop("mask", None)

        per_sample_records.append(
            {
                "sample_id": sample.sample_id,
                "image_file": sample.image_path.name,
                "label_source": sample.label_source,
                "gt_count": sample.gt_count,
                "pred_count": pred_count,
                "abs_error": abs(pred_count - sample.gt_count),
                "source_image_size": pred["source_image_size"],
                "segmentation_summary": pred.get("segmentation_summary"),
                "detections": pred["detections"],
                "label_diagnostics": pred["label_diagnostics"],
                "timing_ms": pred["timing_ms"],
                "annotated_image": saved_ann,
            }
        )

    total_eval_s = max(time.perf_counter() - t_eval_start, 1e-9)
    metrics = compute_counting_metrics(gt_counts=gt_counts, pred_counts=pred_counts)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    p95_ms = float(np.percentile(lat_arr, 95))
    fps = float(len(samples) / total_eval_s)

    # olcum/calistir.py sonucu_dogrula() sözleşmesine birebir uygun sonuc.json
    sonuc_json = {
        "metrik_adi": "count_mae",
        "metrik_degeri": float(metrics["count_mae"]),
        "fps": round(fps, 3),
        "gecikme_ort_ms": round(mean_ms, 3),
        "gecikme_p95_ms": round(p95_ms, 3),
        "ornek_sayisi": len(samples),
        "ek_metrikler": {
            "count_rmse": float(metrics["count_rmse"]),
            "count_bias": float(metrics["count_bias"]),
            "exact_match_rate": float(metrics["exact_match_rate"]),
            "total_gt_count": int(metrics["total_gt_count"]),
            "total_pred_count": int(metrics["total_pred_count"]),
            "load_ms": float(detector.info.load_ms),
            "tidl_active": 1 if detector.info.tidl_active else 0,
        },
    }

    rapor_json = {
        "mode": "evaluate",
        "model": _model_summary_dict(detector, args.threshold, args.max_detections),
        "warmup_ms": warmup_timings,
        "sonuc": sonuc_json,
        "ornekler": per_sample_records,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sonuc_path = args.output_dir / "sonuc.json"
    rapor_path = args.output_dir / "rapor.json"
    sonuc_path.write_text(json.dumps(sonuc_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rapor_path.write_text(json.dumps(rapor_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(sonuc_json, ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect_model(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    if not model_path.is_file():
        raise ModelNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    detector = RFDETRDetector(
        model_path=model_path,
        provider=args.provider,
        tidl_artifacts_dir=args.tidl_artifacts,
        expected_sha256=args.expected_sha256,
        input_size=args.input_size,
        class_index=args.class_index,
        class_name=args.class_name,
        intra_op_threads=args.threads,
        tidl_debug_level=args.tidl_debug_level,
    )
    info = _model_summary_dict(detector, args.threshold, args.max_detections)
    info["sha256_recheck"] = compute_sha256(model_path)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=Path, required=True, help="Yerel ONNX model dosya yolu")
    parser.add_argument(
        "--provider",
        choices=("auto", "cpu", "tidl"),
        default="auto",
        help="ONNX Runtime sağlayıcı seçimi (auto: hazır TIDL varsa TIDL, yoksa CPU)",
    )
    parser.add_argument(
        "--tidl-artifacts",
        type=Path,
        default=None,
        help="TI Edge AI 11.0 TIDL derleme çıktı klasörü (yalnızca TIDL kullanımı için)",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Opsiyonel model SHA256 doğrulama özeti",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=704,
        help="Dinamik girişli modellerde yedek kare çözünürlük (varsayılan: 704)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Gerçek sınıf olasılık eşiği (varsayılan: 0.3)",
    )
    parser.add_argument(
        "--max-detections",
        type=int,
        default=300,
        help="Kare başına üst tespit sınırı (varsayılan: 300)",
    )
    parser.add_argument(
        "--class-index",
        type=int,
        default=0,
        help="Tek sınıflı RF-DETR modelinde doğrulanmış etiket kanal indeksi (ör. 0 veya 1)",
    )
    parser.add_argument(
        "--class-name",
        type=str,
        default="cow",
        help="Çıktı ve görselleştirmede kullanılacak sınıf adı (varsayılan: cow)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU intra-op iş parçacığı sayısı (0: ONNX Runtime varsayılanı)",
    )
    parser.add_argument(
        "--tidl-debug-level",
        type=int,
        default=0,
        help="TIDL günlük ayrıntı düzeyi (0-3)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="izge_demo.py",
        description="İzge T3 Gemstone O1 çevrimdışı, ekransız RF-DETR tek girişli çıkarım ve değerlendirme aracı.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Tek gerçek kare üzerinde çıkarım, JSON ve işaretli görsel üretir.")
    _add_common_model_args(p_pred)
    p_pred.add_argument("--image", type=Path, required=True, help="Giriş görüntü dosyası")
    p_pred.add_argument("--output-json", type=Path, default=None, help="Çıktı sayım/tespit JSON dosyası")
    p_pred.add_argument("--output-image", type=Path, default=None, help="İşaretli görsel çıktı yolu")
    p_pred.add_argument("--warmup", type=int, default=1, help="Isınma çalıştırma sayısı (varsayılan: 1)")
    p_pred.add_argument("--runs", type=int, default=5, help="Sıcak gecikme ölçüm tekrar sayısı (varsayılan: 5)")
    p_pred.set_defaults(func=_cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Etiketli test-seti üzerinde sayım MAE ve sonuc.json üretir.")
    _add_common_model_args(p_eval)
    p_eval.add_argument("--test-set", type=Path, required=True, help="Etiketli test-seti/ klasörü")
    p_eval.add_argument("--output-dir", type=Path, required=True, help="sonuc.json ve rapor.json çıktı klasörü")
    p_eval.add_argument("--warmup", type=int, default=1, help="Isınma çalıştırma sayısı (varsayılan: 1)")
    p_eval.add_argument(
        "--gt-class-id",
        type=int,
        default=None,
        help="YOLO etiket dosyalarında yalnızca belirli sınıf kimliğini say (varsayılan: tüm satırlar)",
    )
    p_eval.add_argument(
        "--save-annotated",
        action="store_true",
        help="Değerlendirilen karelerin işaretli görsellerini output-dir/isaretli/ altına kaydet",
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    p_insp = sub.add_parser("inspect-model", help="ONNX model SHA256, tensör şekli ve sağlayıcılarını gösterir.")
    _add_common_model_args(p_insp)
    p_insp.set_defaults(func=_cmd_inspect_model)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ModelNotFoundError as exc:
        print(f"HATA [EKSIK_AGIRLIK]: {exc}", file=sys.stderr)
        return 2
    except ModelChecksumError as exc:
        print(f"HATA [SHA256_UYUSMAZLIGI]: {exc}", file=sys.stderr)
        return 3
    except DatasetError as exc:
        print(f"HATA [TEST_SETI]: {exc}", file=sys.stderr)
        return 4
    except ProviderUnavailableError as exc:
        print(f"HATA [SAGLAYICI]: {exc}", file=sys.stderr)
        return 5
    except FileNotFoundError as exc:
        print(f"HATA [DOSYA_YOK]: {exc}", file=sys.stderr)
        return 6
    except ValueError as exc:
        print(f"HATA [GECERSIZ_PARAMETRE]: {exc}", file=sys.stderr)
        return 7


if __name__ == "__main__":
    raise SystemExit(main())
