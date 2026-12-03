"""Synchronize recorded O1 segmentation measurements to MLflow (Runs, Registered Models, Traces & Overlays)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import onnx
from mlflow import MlflowClient
from mlflow.entities import SpanType

from compare import MODELS, sha


def model_version(client: MlflowClient, name: str, digest: str, kit: Path):
    registered = f"Izge-O1-{name}"
    file_name, cls_idx, input_sz, prep_kind = MODELS[name]
    path = kit / name / "izge-o1/takimlar/izge/model" / file_name
    if sha(path) != digest:
        raise ValueError(f"{name}: model SHA256 mismatch")
    for version in client.search_model_versions(f"name = '{registered}'"):
        if version.tags.get("weights_sha256") == digest:
            return version
    info = mlflow.onnx.log_model(
        onnx.load(str(path)),
        name=name.replace("-", "_"),
        model_type="instance_segmenter",
        onnx_execution_providers=["CPUExecutionProvider"],
        save_as_external_data=False,
        pip_requirements=["onnxruntime>=1.20.1", "onnx>=1.16", "numpy>=1.24"],
        tags={"weights_sha256": digest, "task": "instance_segmentation"},
        metadata={
            "format": "ONNX",
            "task": "instance_segmentation",
            "input_size": input_sz,
            "class": "cow",
            "class_index": cls_idx,
            "preprocess": prep_kind,
        },
    )
    return mlflow.register_model(info.model_uri, registered, tags={"weights_sha256": digest, "task": "instance_segmentation"})


def sync(folder: Path, kit: Path) -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("http://127.0.0.1:5001")
    exp = mlflow.set_experiment("Izge-Gemstone-O1-Benchmark")
    client = MlflowClient()
    batch = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    verified_traces: list[tuple[str, str, int]] = []

    for lane in batch["lanes"]:
        file = folder / lane / "result.json"
        d = json.loads(file.read_text(encoding="utf-8"))
        key = f"{batch['batch']}-{lane}"
        matches = client.search_runs([exp.experiment_id], f"tags.benchmark_key = '{key}'")
        if matches and matches[0].data.tags.get("synced") == "yes":
            continue

        with mlflow.start_run(
            run_id=matches[0].info.run_id if matches else None,
            run_name=f"{lane} · {batch['environment']}",
            tags={
                "benchmark_key": key,
                "batch": batch["batch"],
                "environment": batch["environment"],
                "task": "instance_segmentation",
                "model": d["model"],
                "backend": d["backend"],
            },
        ) as run:
            params = {
                "model": d["model"],
                "task": "instance_segmentation",
                "architecture": d.get("architecture", "onnx_seg"),
                "backend": d["backend"],
                "input_size": d.get("input_size", 704),
                "class_index": d.get("class_index", 19),
                "repeat": batch["repeat"],
                "host_arch": batch["machine"],
                "threads": batch.get("threads", 3),
                "threshold": 0.30,
            }
            mlflow.log_params(params)
            status = d["status"]
            mlflow.set_tag("measurement_status", status)

            model_id = None
            if d.get("sha256"):
                version = model_version(client, d["model"], d["sha256"], kit)
                model_id = version.model_id or version.source.removeprefix("models:/")
                mlflow.set_active_model(model_id=model_id)
                mlflow.set_tags(
                    {
                        "model_id": model_id,
                        "registered_model": version.name,
                        "model_version": str(version.version),
                    }
                )

            try:
                for k, v in d.get("metrics", {}).items():
                    client.log_metric(run.info.run_id, k, v, model_id=model_id)
                mlflow.log_artifact(str(file))
                ann_dir = folder / lane / "annotated"
                if ann_dir.is_dir() and any(ann_dir.iterdir()):
                    mlflow.log_artifacts(str(ann_dir), artifact_path="annotated_frames")

                existing = client.search_traces(
                    locations=[exp.experiment_id],
                    filter_string=f"tags.benchmark_key = '{key}'",
                    max_results=1,
                )
                if not existing:
                    root = mlflow.start_span_no_context(
                        lane,
                        span_type=SpanType.CHAIN,
                        tags={
                            "benchmark_key": key,
                            "environment": batch["environment"],
                            "measurement_status": status,
                            "model": d["model"],
                            "backend": d["backend"],
                        },
                        inputs={"params": params, "test_set": d.get("test_set", [])},
                        start_time_ns=d["start_ns"],
                    )
                    for r in d["frames"]:
                        span = mlflow.start_span_no_context(
                            "segment_frame",
                            span_type=SpanType.TOOL,
                            parent_span=root,
                            inputs={
                                "image": r["image"],
                                "ground_truth_count": r["truth"],
                                "repeat": r["repeat"],
                            },
                            start_time_ns=r["start_ns"],
                        )
                        span.end(
                            outputs={
                                "predicted_count": r["count"],
                                "absolute_error": abs(r["truth"] - r["count"]),
                                "latency_ms": r["latency_ms"],
                                "inference_ms": r.get("inference_ms"),
                                "mask_coverage_pct": r.get("mask_coverage_pct"),
                                "standing_proxy_count": r.get("standing_proxy_count"),
                                "lying_proxy_count": r.get("lying_proxy_count"),
                                "detections": r.get("detections", []),
                            },
                            end_time_ns=r["end_ns"],
                        )
                    root.end(
                        outputs={
                            "status": status,
                            "reason": d.get("reason"),
                            "metrics": d.get("metrics", {}),
                            "providers": d.get("providers", []),
                            "tidl_kernel_events": d.get("tidl_kernel_events", 0),
                            "annotated_images": d.get("annotated_images", []),
                        },
                        status="OK" if status == "measured" else "ERROR",
                        end_time_ns=d["end_ns"],
                    )
                    trace_id = root.request_id
                    mlflow.flush_trace_async_logging()
                    tr = mlflow.get_trace(trace_id)
                    assert tr is not None and len(tr.data.spans) >= 1, f"Trace verification failed for {lane}"
                    verified_traces.append((lane, trace_id, len(tr.data.spans)))

                mlflow.set_tag("synced", "yes")
            finally:
                mlflow.clear_active_model()

    print("MLflow sync verified traces:", verified_traces, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--kit", type=Path, default=Path(__file__).resolve().parent.parent)
    args = p.parse_args()
    sync(args.results, args.kit)
