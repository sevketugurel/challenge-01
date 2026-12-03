"""Offline, sequential O1 instance-segmentation comparison (CPU & TIDL).

Compares the three segmentation models head-to-head on identical real frames:
  - YOLO26x-seg      (704x704, class_index=19, preprocess=yolo)
  - YOLO11x-seg      (704x704, class_index=19, preprocess=yolo)
  - RF-DETR-Seg-Large (504x504, class_index=21, preprocess=rfdetr)

Each (model, backend) lane runs in an isolated subprocess, saves mask-annotated
real images, verifies actual TIDL kernel execution via ONNX Runtime profiling,
and optionally syncs Runs, Registered Models, and Traces to MLflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path

MODELS: dict[str, tuple[str, int, int, str]] = {
    "YOLO26x-seg": ("yolo26x-seg.onnx", 19, 704, "yolo"),
    "YOLO11x-seg": ("yolo11x-seg.onnx", 19, 704, "yolo"),
    "RF-DETR-Seg-Large": ("rfdetr-seg-large.onnx", 21, 504, "rfdetr"),
}
HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def worker(a: argparse.Namespace) -> None:
    import numpy as np
    import onnxruntime as ort

    name, backend = a.worker
    where = a.out / f"{name}-{backend}"
    team = a.kit / name / "izge-o1/takimlar/izge"
    sys.path.insert(0, str(team / "src"))
    from izge_o1.dataset import load_labeled_test_set
    from izge_o1.image_io import load_image_rgb, render_annotated_image
    from izge_o1.runtime import _build_providers
    from izge_o1.seg_runtime import SegmentationDetector

    file_name, cls_idx, input_sz, prep_kind = MODELS[name]
    model = team / "model" / file_name
    model_hash = sha(model)
    samples = load_labeled_test_set(team / "test-seti")
    sample_meta = [[s.image_path.name, sha(s.image_path), s.gt_count] for s in samples]
    record: dict = {
        "model": name,
        "task": "instance_segmentation",
        "sha256": model_hash,
        "backend": backend,
        "input_size": input_sz,
        "class_index": cls_idx,
        "start_ns": time.time_ns(),
        "frames": [],
        "annotated_images": [],
        "test_set": sample_meta,
        "ort": ort.__version__,
        "providers": ort.get_available_providers(),
    }
    result_path = where / "result.json"
    save(result_path, record)

    try:
        tidl_dir = a.kit / "tidl" / name / model_hash
        if backend == "tidl":
            if "TIDLExecutionProvider" not in record["providers"]:
                raise LookupError("TIDLExecutionProvider bulunamadı")
            if not list(tidl_dir.rglob("*_net.bin")):
                calib = a.kit / "calibration"
                if (
                    "TIDLCompilationProvider" not in record["providers"]
                    or not calib.is_dir()
                    or not any(calib.glob("*.jpg"))
                ):
                    raise LookupError(
                        "Model SHA256 ile eşleşen derlenmiş TIDL alt grafları veya desteklenen derleme ortamı + kalibrasyon kareleri gerekiyor"
                    )
                compiled = where / "compiled"
                subprocess.run(
                    [
                        sys.executable,
                        str(team / "training/compile_tidl.py"),
                        "--model",
                        str(model),
                        "--artifacts-dir",
                        str(compiled),
                        "--report-json",
                        str(where / "compile.json"),
                        "--calibration-dir",
                        str(calib),
                        "--input-size",
                        str(input_sz),
                        "--preprocess",
                        prep_kind,
                    ],
                    check=True,
                    timeout=1800,
                )
                tidl_dir = compiled

        det = SegmentationDetector(
            model,
            provider=backend,
            tidl_artifacts_dir=tidl_dir if backend == "tidl" else None,
            input_size=input_sz,
            class_index=cls_idx,
            intra_op_threads=a.threads,
        )
        record["architecture"] = det.arch
        images = [load_image_rgb(s.image_path) for s in samples]
        # Warmup pass (excluded from measurement)
        det.predict_rgb(images[0], score_threshold=0.30, include_masks=False)

        for rep in range(a.repeat):
            for s, img in zip(samples, images):
                t0 = time.time_ns()
                output = det.predict_rgb(img, score_threshold=0.30, include_masks=False)
                t1 = time.time_ns()
                seg_sum = output.get("segmentation_summary") or {}
                record["frames"].append(
                    {
                        "image": s.image_path.name,
                        "repeat": rep,
                        "truth": s.gt_count,
                        "count": output["count"],
                        "start_ns": t0,
                        "end_ns": t1,
                        "latency_ms": output["timing_ms"]["total_ms"],
                        "inference_ms": output["timing_ms"]["inference_mean_ms"],
                        "mask_coverage_pct": seg_sum.get("mask_coverage_pct", 0.0),
                        "standing_proxy_count": seg_sum.get("standing_proxy_count", 0),
                        "lying_proxy_count": seg_sum.get("lying_proxy_count", 0),
                        "detections": output["detections"],
                    }
                )

        # Render segmentation mask overlays outside timed benchmark loop
        ann_dir = where / "annotated"
        ann_dir.mkdir(parents=True, exist_ok=True)
        for s, img in zip(samples, images):
            vis_out = det.predict_rgb(img, score_threshold=0.30, include_masks=True)
            banner = (
                f"{name} ({backend}) | pred={vis_out['count']} gt={s.gt_count} | "
                f"mask={vis_out['segmentation_summary']['mask_coverage_pct']:.1f}% | "
                f"{vis_out['timing_ms']['total_ms']:.1f}ms"
            )
            out_file = ann_dir / s.image_path.name
            render_annotated_image(img, vis_out["detections"], out_file, banner_text=banner)
            record["annotated_images"].append(out_file.name)

        if backend == "tidl":
            # Independent ORT profiling pass to prove hardware TIDL kernel execution
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = str(where / "ort")
            providers, _ = _build_providers("tidl", record["providers"], tidl_dir)
            det.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
            det.predict_rgb(images[0], score_threshold=0.30, include_masks=False)
            profile = Path(det.session.end_profiling())
            nodes = [
                e
                for e in json.loads(profile.read_text(encoding="utf-8"))
                if e.get("args", {}).get("provider") == "TIDLExecutionProvider" and e.get("dur", 0) > 0
            ]
            if not nodes:
                raise LookupError("ORT profilinde fiili TIDLExecutionProvider çekirdek yürütme kanıtı bulunamadı")
            record["tidl_kernel_events"] = len(nodes)

        rows = record["frames"]
        delay = [r["latency_ms"] for r in rows]
        errors = [abs(r["count"] - r["truth"]) for r in rows]
        coverages = [r["mask_coverage_pct"] for r in rows]
        record.update(
            status="measured",
            metrics={
                "count_mae": float(np.mean(errors)),
                "exact_rate": errors.count(0) / len(rows),
                "median_ms": float(np.median(delay)),
                "p95_ms": float(np.percentile(delay, 95)),
                "fps": 1000.0 / float(np.mean(delay)),
                "mean_mask_coverage_pct": float(np.mean(coverages)),
            },
        )
    except LookupError as exc:
        record.update(status="unavailable", reason=str(exc))
    except Exception as exc:  # noqa: BLE001
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    finally:
        record["end_ns"] = time.time_ns()
        save(result_path, record)


def main(a: argparse.Namespace) -> None:
    batch = str(uuid.uuid4())
    a.out = (a.out / batch).resolve()
    a.out.mkdir(parents=True)
    selected = [m for m in a.models if m in MODELS]
    manifest = {
        "batch": batch,
        "task": "instance_segmentation",
        "environment": a.environment,
        "machine": platform.machine(),
        "repeat": a.repeat,
        "threads": a.threads,
        "models": selected,
        "lanes": [],
    }

    for name in selected:
        for backend in ("cpu", "tidl"):
            lane = f"{name}-{backend}"
            folder = a.out / lane
            folder.mkdir()
            start = time.time_ns()
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                name,
                backend,
                "--kit",
                str(a.kit),
                "--out",
                str(a.out),
                "--repeat",
                str(a.repeat),
                "--threads",
                str(a.threads),
            ]
            with (folder / "worker.log").open("w", encoding="utf-8") as log:
                try:
                    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=2400)
                    reason = f"worker exit {proc.returncode}"
                except subprocess.TimeoutExpired:
                    reason = "worker timeout"
            file = folder / "result.json"
            data = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
            if "status" not in data:
                data.update(
                    model=name,
                    backend=backend,
                    status="failed",
                    reason=reason,
                    start_ns=start,
                    end_ns=time.time_ns(),
                    frames=[],
                )
                save(file, data)
            manifest["lanes"].append(lane)
            save(a.out / "benchmark.json", manifest)
            print(lane, data["status"], data.get("metrics", data.get("reason")), flush=True)

    print("Sonuç:", a.out, flush=True)
    if os.environ.get("MLFLOW_TRACKING_URI"):
        subprocess.run(
            [os.environ.get("MLFLOW_PYTHON", sys.executable), str(HERE / "sync_mlflow.py"), str(a.out), "--kit", str(a.kit)],
            check=True,
        )

    records = [json.loads((a.out / lane / "result.json").read_text(encoding="utf-8")) for lane in manifest["lanes"]]
    valid = [r["test_set"] for r in records if r.get("test_set")]
    if (
        not valid
        or any(s != valid[0] for s in valid)
        or any(r["status"] == "failed" or (r["backend"] == "cpu" and r["status"] != "measured") for r in records)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", type=Path, default=HERE.parent)
    p.add_argument("--out", type=Path, default=Path.cwd() / "sonuclar")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--environment", default="O1")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.repeat < 1:
        p.error("--repeat must be positive")
    args.kit = args.kit.resolve()
    if args.worker:
        worker(args)
    else:
        main(args)
