#!/usr/bin/env python3
"""TI Edge AI 11.0 (AM67A / J722S) TIDL derleme denemesi ve kanıt raporlayıcısı.

Bu betik TIDL yazılım desteği ile fiili derleme kanıtını kesin biçimde ayırır:
  - Ortamda `TIDLCompilationProvider` yoksa veya derleme bir operatörde tıkanırsa
    somut hata ve izleme çıktısını `tidl_compile_report.json` içine yazar ve sıfır dışı çıkar.
  - Derleme tamamlanırsa üretilen alt graf (subgraph) dosyalarını sayıp fiili kanıt olarak kaydeder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

_TEAM_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = _TEAM_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from izge_o1.image_io import SUPPORTED_IMAGE_EXTENSIONS, load_image_rgb, preprocess_rfdetr  # noqa: E402
from izge_o1.runtime import compute_sha256  # noqa: E402


def _collect_calibration_images(calib_dir: Path, limit: int) -> list[Path]:
    if not calib_dir.is_dir():
        return []
    files = sorted(
        p for p in calib_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    return files[:limit]


def _inspect_tidl_artifacts(artifacts_dir: Path) -> dict[str, Any]:
    if not artifacts_dir.is_dir():
        return {"exists": False, "file_count": 0, "subgraph_bins": [], "allowed_nodes_file": None}
    all_files = sorted(p.name for p in artifacts_dir.rglob("*") if p.is_file())
    subgraphs = [name for name in all_files if name.endswith("_net.bin") or "tidl_net" in name]
    allowed = next((name for name in all_files if "allowedNode" in name), None)
    return {
        "exists": True,
        "file_count": len(all_files),
        "subgraph_bins": subgraphs,
        "subgraph_count": len(subgraphs),
        "allowed_nodes_file": allowed,
        "sample_files": all_files[:30],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ONNX modelini TI Edge AI 11.0 TIDLCompilationProvider ile derler ve somut kanıt raporu yazar."
    )
    parser.add_argument("--model", type=Path, required=True, help="Giriş ONNX dosya yolu")
    parser.add_argument("--artifacts-dir", type=Path, required=True, help="TIDL derleme çıktı klasörü")
    parser.add_argument("--report-json", type=Path, required=True, help="Derleme kanıt raporu JSON yolu")
    parser.add_argument("--calibration-dir", type=Path, default=None, help="Kalibrasyon görüntü klasörü")
    parser.add_argument("--calibration-frames", type=int, default=5, help="Kalibrasyon kare sayısı (varsayılan: 5)")
    parser.add_argument("--calibration-iterations", type=int, default=5, help="TIDL kalibrasyon yineleme sayısı")
    parser.add_argument("--tensor-bits", type=int, choices=(8, 16), default=8, help="Kuantizasyon bit genişliği")
    parser.add_argument("--accuracy-level", type=int, choices=(0, 1), default=1, help="TIDL doğruluk düzeyi")
    parser.add_argument("--input-size", type=int, default=704, help="Dinamik modelde yedek kare boyut")
    parser.add_argument(
        "--deny-list",
        type=str,
        default="",
        help="Virgülle ayrılmış CPU'da bırakılacak ONNX operatör listesi (ör. GridSample,LayerNormalization)",
    )
    parser.add_argument("--debug-level", type=int, default=1, help="TIDL derleme günlük düzeyi (0-3)")
    parser.add_argument("--preprocess", choices=("rfdetr", "yolo"), default="rfdetr")
    args = parser.parse_args(argv)

    if not args.model.is_file():
        print(f"HATA: Model bulunamadı: {args.model}", file=sys.stderr)
        return 2

    model_sha = compute_sha256(args.model)
    report: dict[str, Any] = {
        "model_file": args.model.name,
        "model_sha256": model_sha,
        "artifacts_dir": str(args.artifacts_dir),
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH"),
        "tensor_bits": args.tensor_bits,
        "accuracy_level": args.accuracy_level,
        "deny_list": args.deny_list,
        "status": "unknown",
        "error": None,
        "traceback": None,
        "compile_ms": None,
        "artifacts_summary": None,
    }

    try:
        import onnxruntime as ort  # type: ignore
    except ImportError as exc:
        report["status"] = "env_unavailable"
        report["error"] = f"onnxruntime içe aktarılamadı: {exc}"
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 5

    available = list(ort.get_available_providers())
    report["providers_available"] = available

    if "TIDLCompilationProvider" not in available:
        report["status"] = "env_unavailable"
        report["error"] = (
            "TIDLCompilationProvider bu ortamda mevcut değil. "
            "TIDL derlemesi için TI Edge AI 11.0 x86 tidl-tools veya O1 derleme ortamı gerekir."
        )
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 5

    if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
        parser.error("Derleme çıktısı için yeni veya boş bir klasör seçin")
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    calib_files = _collect_calibration_images(args.calibration_dir, args.calibration_frames) if args.calibration_dir else []
    calib_count = max(1, len(calib_files) if calib_files else args.calibration_frames)

    compile_options: dict[str, Any] = {
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
        "artifacts_folder": str(args.artifacts_dir.resolve()),
        "tensor_bits": int(args.tensor_bits),
        "accuracy_level": int(args.accuracy_level),
        "advanced_options:calibration_frames": int(calib_count),
        "advanced_options:calibration_iterations": int(args.calibration_iterations),
        "debug_level": int(args.debug_level),
    }
    if args.deny_list.strip():
        compile_options["deny_list"] = args.deny_list.strip()

    t0 = time.perf_counter()
    try:
        sess_opts = ort.SessionOptions()
        session = ort.InferenceSession(
            str(args.model),
            sess_options=sess_opts,
            providers=[("TIDLCompilationProvider", compile_options), "CPUExecutionProvider"],
        )
        inp = session.get_inputs()[0]
        shape = list(inp.shape)
        in_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else args.input_size
        in_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else args.input_size
        out_names = [o.name for o in session.get_outputs()]

        if calib_files:
            for img_path in calib_files:
                rgb = load_image_rgb(img_path)
                if args.preprocess == "yolo":
                    from izge_o1.seg_runtime import _letterbox_rgb
                    tensor, *_ = _letterbox_rgb(rgb, in_w, in_h)
                else:
                    tensor = preprocess_rfdetr(rgb, input_width=in_w, input_height=in_h)
                session.run(out_names, {inp.name: tensor})
        else:
            dummy = np.zeros((1, 3, in_h, in_w), dtype=np.float32)
            for _ in range(calib_count):
                session.run(out_names, {inp.name: dummy})

        compile_ms = (time.perf_counter() - t0) * 1000.0
        summary = _inspect_tidl_artifacts(args.artifacts_dir)
        report["compile_ms"] = round(compile_ms, 3)
        report["artifacts_summary"] = summary
        report["calibration_images_used"] = len(calib_files)
        report["status"] = "compiled_with_subgraphs" if summary["subgraph_count"] > 0 else "compiled_zero_subgraphs"
        exit_code = 0 if summary["subgraph_count"] > 0 else 1
    except Exception as exc:  # noqa: BLE001
        compile_ms = (time.perf_counter() - t0) * 1000.0
        report["compile_ms"] = round(compile_ms, 3)
        report["status"] = "blocked"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        report["artifacts_summary"] = _inspect_tidl_artifacts(args.artifacts_dir)
        exit_code = 1

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
