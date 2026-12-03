"""ONNX Runtime çıkarım motoru: SHA256 doğrulama, CPU/TIDL sağlayıcı seçimi ve gecikme ölçümü."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .image_io import load_image_rgb, preprocess_rfdetr
from .postprocess import decode_rfdetr_outputs, extract_dets_and_labels

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover
    ort = None


class ModelNotFoundError(FileNotFoundError):
    """Yerel model ağırlık dosyası bulunamadığında fırlatılır."""


class ModelChecksumError(ValueError):
    """Model SHA256 özeti beklenen değerle eşleşmediğinde fırlatılır."""


class ProviderUnavailableError(RuntimeError):
    """İstenen hızlandırıcı sağlayıcısı (ör. TIDL) etkinleştirilemediğinde fırlatılır."""


def compute_sha256(path: Path) -> str:
    """Dosyanın SHA256 özetini bellek dostu parçalı okuma ile hesaplar."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_sidecar_metadata(model_path: Path) -> dict[str, Any]:
    """Model yanında `<model>.meta.json` varsa okur; yoksa boş sözlük döndürür."""
    candidates = [
        model_path.with_suffix(".meta.json"),
        model_path.parent / f"{model_path.name}.meta.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                return {}
    return {}


def _resolve_static_hw(input_shape: list[Any], fallback_size: int) -> tuple[int, int]:
    """ONNX giriş şekli `[N, C, H, W]` içinden H ve W değerlerini çıkarır."""
    if len(input_shape) == 4:
        h, w = input_shape[2], input_shape[3]
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            return h, w
    if fallback_size <= 0:
        raise ValueError(f"Geçersiz giriş çözünürlüğü: {fallback_size}")
    return fallback_size, fallback_size


@dataclass(frozen=True)
class ModelInfo:
    model_path: str
    model_sha256: str
    expected_sha256: str | None
    sha256_verified: bool | None
    provider_requested: str
    providers_available: list[str]
    providers_active: list[str]
    tidl_provider_available: bool
    tidl_artifacts_ready: bool
    tidl_subgraph_count: int
    tidl_active: bool
    tidl_artifacts_dir: str | None
    input_name: str
    input_shape: list[int]
    input_resolution: list[int]
    output_names: list[str]
    load_ms: float
    class_index_resolved: int | None
    class_name: str
    sidecar_meta: dict[str, Any]


def inspect_tidl_artifacts(artifacts_dir: Path | None) -> tuple[bool, int]:
    """TIDL klasöründe gerçek derlenmiş alt graf (.bin) dosyalarının varlığını denetler.

    Yalnızca boş olmayan klasör veya README/.gitkeep varlığı fiili TIDL derleme kanıtı
    sayılmaz; en az bir derlenmiş alt graf ikilisi (*_net.bin / *tidl_net*.bin) aranır.
    """
    if artifacts_dir is None or not artifacts_dir.is_dir():
        return False, 0
    subgraph_bins = [
        p
        for p in artifacts_dir.rglob("*")
        if p.is_file() and (p.name.endswith("_net.bin") or ("tidl_net" in p.name and p.suffix == ".bin"))
    ]
    return len(subgraph_bins) > 0, len(subgraph_bins)


def _has_tidl_artifacts(artifacts_dir: Path | None) -> bool:
    ready, _ = inspect_tidl_artifacts(artifacts_dir)
    return ready


def _build_providers(
    provider_mode: str,
    available_providers: list[str],
    tidl_artifacts_dir: Path | None,
    tidl_debug_level: int = 0,
) -> tuple[list[Any], bool]:
    mode = provider_mode.lower().strip()
    if mode not in ("auto", "cpu", "tidl"):
        raise ValueError(f"Desteklenmeyen sağlayıcı modu: {provider_mode} (auto | cpu | tidl)")

    tidl_available = "TIDLExecutionProvider" in available_providers
    artifacts_ready = _has_tidl_artifacts(tidl_artifacts_dir)

    if mode == "cpu":
        return ["CPUExecutionProvider"], False

    if mode == "tidl":
        if not tidl_available:
            raise ProviderUnavailableError(
                f"TIDLExecutionProvider mevcut değil. Kullanılabilir sağlayıcılar: {available_providers}. "
                "TIDL yalnızca T3 Gemstone O1 Edge AI 11.0 (root + /opt/t3-edgeai-env) ortamında çalışır."
            )
        if not artifacts_ready or tidl_artifacts_dir is None:
            raise ProviderUnavailableError(
                f"TIDL derleme çıktıları bulunamadı veya boş: {tidl_artifacts_dir}. "
                "Önce training/compile_tidl.py ile derleme yapın veya --provider cpu kullanın."
            )
        tidl_options: dict[str, Any] = {
            "artifacts_folder": str(tidl_artifacts_dir.resolve()),
            "debug_level": int(tidl_debug_level),
        }
        tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
        if tidl_tools:
            tidl_options["tidl_tools_path"] = tidl_tools
        return [("TIDLExecutionProvider", tidl_options), "CPUExecutionProvider"], True

    # mode == "auto": TIDL yalnızca hem sağlayıcı hem derlenmiş çıktı hazırsa etkinleşir
    if tidl_available and artifacts_ready and tidl_artifacts_dir is not None:
        tidl_options = {
            "artifacts_folder": str(tidl_artifacts_dir.resolve()),
            "debug_level": int(tidl_debug_level),
        }
        tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
        if tidl_tools:
            tidl_options["tidl_tools_path"] = tidl_tools
        return [("TIDLExecutionProvider", tidl_options), "CPUExecutionProvider"], True

    return ["CPUExecutionProvider"], False


class RFDETRDetector:
    """RF-DETR ONNX (dets=normalized cxcywh, labels=logits) çıkarım sınıfı."""

    def __init__(
        self,
        model_path: Path,
        provider: str = "auto",
        tidl_artifacts_dir: Path | None = None,
        expected_sha256: str | None = None,
        input_size: int = 704,
        class_index: int | None = None,
        class_name: str = "cow",
        intra_op_threads: int = 0,
        tidl_debug_level: int = 0,
        session_factory: Any | None = None,
    ) -> None:
        resolved_model = Path(model_path)
        if not resolved_model.is_file():
            raise ModelNotFoundError(
                f"Model dosyası bulunamadı: {resolved_model}. "
                "Yerel ONNX model yolunu --model veya IZGE_MODEL_PATH ile belirtin."
            )

        actual_sha256 = compute_sha256(resolved_model)
        sidecar = load_sidecar_metadata(resolved_model)

        effective_expected_sha = expected_sha256 or sidecar.get("model_sha256")
        sha_verified: bool | None = None
        if effective_expected_sha:
            if actual_sha256.lower() != str(effective_expected_sha).strip().lower():
                raise ModelChecksumError(
                    f"Model SHA256 uyuşmuyor ({resolved_model.name}): "
                    f"beklenen={effective_expected_sha}, hesaplanan={actual_sha256}"
                )
            sha_verified = True

        resolved_class_index = class_index
        if resolved_class_index is None and sidecar.get("verified_class_index") is not None:
            resolved_class_index = int(sidecar["verified_class_index"])

        t0 = time.perf_counter()
        if session_factory is not None:
            self.session = session_factory(resolved_model)
            available = list(self.session.get_providers())
            tidl_requested = provider.lower() == "tidl"
        else:
            if ort is None:
                raise RuntimeError(
                    "onnxruntime kurulu değil. T3 Gemstone O1 ortamında t3-onnxruntime veya "
                    "yerel geliştirme ortamında onnxruntime paketi gereklidir."
                )
            available = list(ort.get_available_providers())
            providers_arg, tidl_requested = _build_providers(
                provider_mode=provider,
                available_providers=available,
                tidl_artifacts_dir=tidl_artifacts_dir,
                tidl_debug_level=tidl_debug_level,
            )
            sess_opts = ort.SessionOptions()
            if intra_op_threads > 0:
                sess_opts.intra_op_num_threads = int(intra_op_threads)
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(resolved_model),
                sess_options=sess_opts,
                providers=providers_arg,
            )
        load_ms = (time.perf_counter() - t0) * 1000.0

        active_providers = list(self.session.get_providers())
        tidl_provider_available = "TIDLExecutionProvider" in available
        tidl_artifacts_ready, tidl_subgraph_count = inspect_tidl_artifacts(tidl_artifacts_dir)
        tidl_active = bool(
            tidl_requested
            and "TIDLExecutionProvider" in active_providers
            and tidl_artifacts_ready
            and tidl_subgraph_count > 0
        )

        if provider.lower().strip() == "tidl" and not tidl_active:
            raise ProviderUnavailableError(
                f"TIDL istendi ancak fiili alt graf yürütmesi doğrulanamadı "
                f"(oturum sağlayıcıları: {active_providers}, alt graf sayısı: {tidl_subgraph_count})."
            )

        inputs = self.session.get_inputs()
        if not inputs:
            raise ValueError(f"ONNX modelinde giriş tensörü yok: {resolved_model}")
        input_meta = inputs[0]
        in_h, in_w = _resolve_static_hw(list(input_meta.shape), fallback_size=input_size)
        output_names = [out.name for out in self.session.get_outputs()]

        self.input_height = in_h
        self.input_width = in_w
        self.class_names_map: dict[int, str] | None = None
        if isinstance(sidecar.get("class_names"), dict):
            self.class_names_map = {int(k): str(v) for k, v in sidecar["class_names"].items()}

        self.info = ModelInfo(
            model_path=str(resolved_model),
            model_sha256=actual_sha256,
            expected_sha256=str(effective_expected_sha) if effective_expected_sha else None,
            sha256_verified=sha_verified,
            provider_requested=provider,
            providers_available=available,
            providers_active=active_providers,
            tidl_provider_available=tidl_provider_available,
            tidl_artifacts_ready=tidl_artifacts_ready,
            tidl_subgraph_count=tidl_subgraph_count,
            tidl_active=tidl_active,
            tidl_artifacts_dir=str(tidl_artifacts_dir) if tidl_artifacts_dir else None,
            input_name=input_meta.name,
            input_shape=[1, 3, in_h, in_w],
            input_resolution=[in_h, in_w],
            output_names=output_names,
            load_ms=round(load_ms, 3),
            class_index_resolved=resolved_class_index,
            class_name=class_name,
            sidecar_meta=sidecar,
        )

    def warmup(self, runs: int = 1) -> list[float]:
        """Sabit sıfır tensörüyle ısınma çalıştırmaları yapar ve sürelerini ms döndürür."""
        timings: list[float] = []
        if runs <= 0:
            return timings
        dummy = np.zeros((1, 3, self.input_height, self.input_width), dtype=np.float32)
        for _ in range(runs):
            t0 = time.perf_counter()
            self.session.run(self.info.output_names, {self.info.input_name: dummy})
            timings.append(round((time.perf_counter() - t0) * 1000.0, 3))
        return timings

    def predict_rgb(
        self,
        rgb: np.ndarray,
        score_threshold: float = 0.3,
        max_detections: int = 300,
        bench_runs: int = 1,
    ) -> dict[str, Any]:
        """RGB görüntü üzerinde çıkarım yapar; gerçek skorlar, kaynak xyxy ve zamanlamayı döndürür."""
        src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])
        t_pre0 = time.perf_counter()
        inp = preprocess_rfdetr(rgb, input_width=self.input_width, input_height=self.input_height)
        preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

        runs = max(1, int(bench_runs))
        infer_timings: list[float] = []
        raw_outputs: list[np.ndarray] = []
        for _ in range(runs):
            t_inf0 = time.perf_counter()
            raw_outputs = self.session.run(self.info.output_names, {self.info.input_name: inp})
            infer_timings.append((time.perf_counter() - t_inf0) * 1000.0)

        t_post0 = time.perf_counter()
        dets, labels = extract_dets_and_labels(raw_outputs, self.info.output_names)
        decoded = decode_rfdetr_outputs(
            dets_cxcywh=dets,
            labels_logits=labels,
            source_width=src_w,
            source_height=src_h,
            score_threshold=score_threshold,
            max_detections=max_detections,
            class_index=self.info.class_index_resolved,
            class_name=self.info.class_name,
            class_names_map=self.class_names_map,
        )
        postprocess_ms = (time.perf_counter() - t_post0) * 1000.0

        infer_arr = np.asarray(infer_timings, dtype=np.float64)
        mean_infer_ms = float(np.mean(infer_arr))
        p95_infer_ms = float(np.percentile(infer_arr, 95))
        total_ms = preprocess_ms + mean_infer_ms + postprocess_ms

        return {
            "count": len(decoded.detections),
            "detections": decoded.detections,
            "source_image_size": {"width": src_w, "height": src_h},
            "label_diagnostics": {
                "num_queries": decoded.num_queries,
                "num_label_channels": decoded.num_label_channels,
                "class_index_filter": decoded.class_index_filter,
                "per_class_max_score": decoded.per_class_max_score,
                "per_class_count_above_threshold": decoded.per_class_count_above_threshold,
            },
            "timing_ms": {
                "load_ms": self.info.load_ms,
                "preprocess_ms": round(preprocess_ms, 3),
                "inference_mean_ms": round(mean_infer_ms, 3),
                "inference_p95_ms": round(p95_infer_ms, 3),
                "postprocess_ms": round(postprocess_ms, 3),
                "total_ms": round(total_ms, 3),
                "bench_runs": runs,
            },
        }

    def predict_file(
        self,
        image_path: Path,
        score_threshold: float = 0.3,
        max_detections: int = 300,
        bench_runs: int = 1,
        include_masks: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Diskteki bir görüntü dosyası üzerinde çıkarım yapar ve (rgb, sonuç) döndürür."""
        _ = include_masks
        rgb = load_image_rgb(image_path)
        result = self.predict_rgb(
            rgb=rgb,
            score_threshold=score_threshold,
            max_detections=max_detections,
            bench_runs=bench_runs,
        )
        return rgb, result
