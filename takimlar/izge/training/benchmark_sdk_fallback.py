#!/usr/bin/env python3
"""TI Edge AI 11.0 SDK uyumlu yedek ONNX modeli (ör. YOLOX-nano/s) için ayrı hız/sağlayıcı ölçümü.

RF-DETR Large TIDL derlemesi operatör engeline takılırsa, bu betik ana RF-DETR
metrikleriyle KARIŞTIRILMADAN SDK uyumlu alternatifin CPU ve TIDLExecutionProvider
yükleme/sıcak gecikmesini ayrı bir JSON dosyasına kaydeder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_TEAM_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = _TEAM_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from izge_o1.image_io import load_image_rgb, resize_rgb_bilinear  # noqa: E402
from izge_o1.runtime import compute_sha256  # noqa: E402


def _make_input_tensor(image_path: Path | None, shape: list[Any], dtype_str: str) -> np.ndarray:
    n = shape[0] if len(shape) >= 1 and isinstance(shape[0], int) and shape[0] > 0 else 1
    c = shape[1] if len(shape) >= 2 and isinstance(shape[1], int) and shape[1] > 0 else 3
    h = shape[2] if len(shape) >= 3 and isinstance(shape[2], int) and shape[2] > 0 else 416
    w = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 416

    np_dtype = np.uint8 if "uint8" in dtype_str else np.float32
    if image_path is not None and image_path.is_file() and c == 3:
        rgb = load_image_rgb(image_path)
        resized = resize_rgb_bilinear(rgb, width=w, height=h)
        chw = np.transpose(resized, (2, 0, 1))[None, ...]
        if np_dtype == np.uint8:
            return np.ascontiguousarray(chw, dtype=np.uint8)
        return np.ascontiguousarray(chw.astype(np.float32), dtype=np.float32)

    return np.zeros((n, c, h, w), dtype=np_dtype)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SDK uyumlu alternatif ONNX modeli (ör. YOLOX) için ayrı CPU/TIDL gecikme ölçümü."
    )
    parser.add_argument("--model", type=Path, required=True, help="SDK uyumlu alternatif ONNX yolu")
    parser.add_argument("--label", type=str, default="sdk_fallback_cnn", help="Alternatif model etiketi")
    parser.add_argument("--provider", choices=("cpu", "tidl"), default="cpu", help="Ölçülecek sağlayıcı")
    parser.add_argument("--tidl-artifacts", type=Path, default=None, help="TIDL derleme klasörü")
    parser.add_argument("--image", type=Path, default=None, help="Opsiyonel gerçek örnek görüntü")
    parser.add_argument("--warmup", type=int, default=3, help="Isınma sayısı (varsayılan: 3)")
    parser.add_argument("--runs", type=int, default=20, help="Sıcak gecikme tekrar sayısı (varsayılan: 20)")
    parser.add_argument("--output-json", type=Path, required=True, help="Ayrı ölçüm çıktı JSON yolu")
    args = parser.parse_args(argv)

    if not args.model.is_file():
        print(f"HATA: Alternatif ONNX bulunamadı: {args.model}", file=sys.stderr)
        return 2

    import onnxruntime as ort  # type: ignore

    available = list(ort.get_available_providers())
    if args.provider == "tidl":
        if "TIDLExecutionProvider" not in available:
            print(f"HATA: TIDLExecutionProvider yok. Mevcutlar: {available}", file=sys.stderr)
            return 5
        if args.tidl_artifacts is None or not args.tidl_artifacts.is_dir():
            print(f"HATA: TIDL derleme klasörü eksik: {args.tidl_artifacts}", file=sys.stderr)
            return 5
        tidl_opts: dict[str, Any] = {
            "artifacts_folder": str(args.tidl_artifacts.resolve()),
            "debug_level": 0,
        }
        if os.environ.get("TIDL_TOOLS_PATH"):
            tidl_opts["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
        providers: list[Any] = [("TIDLExecutionProvider", tidl_opts), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    model_sha = compute_sha256(args.model)
    t0 = time.perf_counter()
    session = ort.InferenceSession(str(args.model), providers=providers)
    load_ms = (time.perf_counter() - t0) * 1000.0

    inp = session.get_inputs()[0]
    out_names = [o.name for o in session.get_outputs()]
    tensor = _make_input_tensor(args.image, list(inp.shape), str(inp.type))

    for _ in range(max(0, args.warmup)):
        session.run(out_names, {inp.name: tensor})

    timings: list[float] = []
    for _ in range(max(1, args.runs)):
        t1 = time.perf_counter()
        session.run(out_names, {inp.name: tensor})
        timings.append((time.perf_counter() - t1) * 1000.0)

    arr = np.asarray(timings, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))

    result = {
        "measurement_scope": "sdk_compatible_fallback_separate",
        "model_label": args.label,
        "model_file": args.model.name,
        "model_sha256": model_sha,
        "provider_requested": args.provider,
        "providers_available": available,
        "providers_active": list(session.get_providers()),
        "tidl_active": bool(args.provider == "tidl" and "TIDLExecutionProvider" in session.get_providers()),
        "input_name": inp.name,
        "input_shape": list(tensor.shape),
        "output_names": out_names,
        "load_ms": round(load_ms, 3),
        "warm_latency_mean_ms": round(mean_ms, 3),
        "warm_latency_p95_ms": round(p95_ms, 3),
        "fps_warm": round(1000.0 / mean_ms, 3) if mean_ms > 0 else 0.0,
        "warmup_runs": args.warmup,
        "bench_runs": args.runs,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
