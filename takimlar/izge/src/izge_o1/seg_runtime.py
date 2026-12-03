"""Unified ONNX Runtime instance-segmentation engine for T3 Gemstone O1.

Supports static FP32/TIDL ONNX graphs for:
  1. YOLO26x-seg (end-to-end NMS-free: `[1, 300, 38]` + proto `[1, 32, Hp, Wp]`)
  2. YOLO11x-seg (anchor-grid + NMS: `[1, 116, A]` + proto `[1, 32, Hp, Wp]`)
  3. RF-DETR-Seg-Large (query-based: `dets [1, Q, 4]`, `labels [1, Q, C]`, `masks [1, Q, Hm, Wm]`)

Depends only on `numpy`, `onnxruntime`, and optional `cv2`/`PIL`.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

from .image_io import load_image_rgb, preprocess_rfdetr, resize_rgb_bilinear
from .postprocess import normalized_cxcywh_to_source_xyxy, stable_sigmoid
from .runtime import RFDETRDetector


def _resize_2d_bilinear(plane: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize of 2D float32 mask logits `(Hm, Wm) -> (height, width)` (`align_corners=False`)."""
    if plane.shape[0] == height and plane.shape[1] == width:
        return plane
    if cv2 is not None:
        return cv2.resize(plane.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)

    src_h, src_w = plane.shape
    yc = np.clip((np.arange(height, dtype=np.float32) + 0.5) * np.float32(src_h / height) - 0.5, 0.0, src_h - 1.0)
    xc = np.clip((np.arange(width, dtype=np.float32) + 0.5) * np.float32(src_w / width) - 0.5, 0.0, src_w - 1.0)
    y0 = np.floor(yc).astype(np.int32)
    x0 = np.floor(xc).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (yc - y0)[:, None]
    wx = (xc - x0)[None, :]
    top = plane[y0][:, x0] * (1.0 - wx) + plane[y0][:, x1] * wx
    bot = plane[y1][:, x0] * (1.0 - wx) + plane[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _letterbox_rgb(rgb: np.ndarray, dst_w: int, dst_h: int) -> tuple[np.ndarray, float, int, int, int, int]:
    """Ultralytics-compatible letterbox resize with pad value 114."""
    src_h, src_w = rgb.shape[:2]
    gain = min(dst_h / float(src_h), dst_w / float(src_w))
    nw = int(round(src_w * gain))
    nh = int(round(src_h * gain))
    pad_x = int(round((dst_w - nw) / 2.0 - 0.1))
    pad_y = int(round((dst_h - nh) / 2.0 - 0.1))
    canvas = np.full((dst_h, dst_w, 3), 114, dtype=np.uint8)
    if cv2 is not None:
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = np.rint(resize_rgb_bilinear(rgb, width=nw, height=nh)).astype(np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return tensor, gain, pad_x, pad_y, nw, nh


def _box_nms(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float, max_det: int) -> np.ndarray:
    """Deterministic greedy IoU NMS in pixel coordinates."""
    if boxes_xyxy.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores, kind="mergesort")
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def _mask_geometry(mask: np.ndarray, bbox_xyxy: list[float]) -> dict[str, Any]:
    """Compute compact behavior-ready mask descriptors (area, centroid, PCA elongation, solidity, posture proxy)."""
    h, w = mask.shape[:2]
    area = int(mask.sum())
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    clipped = bool(x1 <= 2.0 or y1 <= 2.0 or x2 >= (w - 2.0) or y2 >= (h - 2.0))
    if area <= 0:
        return {
            "mask_area_px": 0,
            "centroid_xy": [round(0.5 * (x1 + x2), 2), round(0.5 * (y1 + y2), 2)],
            "elongation": 1.0,
            "solidity": 0.0,
            "posture_proxy": "unknown",
            "boundary_clipped": clipped,
        }
    ys, xs = np.nonzero(mask)
    cx = float(xs.mean())
    cy = float(ys.mean())
    dx = xs.astype(np.float64) - cx
    dy = ys.astype(np.float64) - cy
    cxx = float(np.mean(dx * dx)) + 1e-6
    cyy = float(np.mean(dy * dy)) + 1e-6
    cxy = float(np.mean(dx * dy))
    tr = cxx + cyy
    det_t = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
    lam1 = max(1e-6, 0.5 * (tr + det_t))
    lam2 = max(1e-6, 0.5 * (tr - det_t))
    elong = math.sqrt(lam1 / lam2)
    solidity = min(1.0, area / max(1.0, bw * bh))
    posture = "unknown"
    if not clipped:
        if (bw / bh) >= 1.35 and solidity < 0.78:
            posture = "lying"
        elif (bh / bw) >= 1.05:
            posture = "standing"
    return {
        "mask_area_px": area,
        "centroid_xy": [round(cx, 2), round(cy, 2)],
        "elongation": round(elong, 4),
        "solidity": round(solidity, 4),
        "posture_proxy": posture,
        "boundary_clipped": clipped,
    }


def _decode_yolo_proto_masks(
    coeffs: np.ndarray,
    proto: np.ndarray,
    boxes_source_xyxy: np.ndarray,
    *,
    input_w: int,
    input_h: int,
    pad_x: int,
    pad_y: int,
    nw: int,
    nh: int,
    src_w: int,
    src_h: int,
) -> list[np.ndarray]:
    """Decode Ultralytics prototype masks (`retina_masks=True` source-pixel parity)."""
    if coeffs.shape[0] == 0:
        return []
    nm, hp, wp = proto.shape
    raw_logits = (coeffs @ proto.reshape(nm, -1)).reshape(-1, hp, wp)
    sx = wp / float(input_w)
    sy = hp / float(input_h)
    px0 = max(0, int(round(pad_x * sx)))
    py0 = max(0, int(round(pad_y * sy)))
    px1 = min(wp, int(round((pad_x + nw) * sx)))
    py1 = min(hp, int(round((pad_y + nh) * sy)))
    cropped = raw_logits[:, py0:py1, px0:px1]

    masks: list[np.ndarray] = []
    for idx in range(cropped.shape[0]):
        up = _resize_2d_bilinear(cropped[idx], width=src_w, height=src_h)
        bx1, by1, bx2, by2 = boxes_source_xyxy[idx]
        ix1 = max(0, min(src_w, int(math.floor(float(bx1)))))
        iy1 = max(0, min(src_h, int(math.floor(float(by1)))))
        ix2 = max(0, min(src_w, int(math.ceil(float(bx2)))))
        iy2 = max(0, min(src_h, int(math.ceil(float(by2)))))
        m = np.zeros((src_h, src_w), dtype=bool)
        if ix2 > ix1 and iy2 > iy1:
            m[iy1:iy2, ix1:ix2] = up[iy1:iy2, ix1:ix2] > 0.0
        masks.append(m)
    return masks


class SegmentationDetector(RFDETRDetector):
    """Auto-detecting ONNX segmentation runtime for YOLO26x-seg, YOLO11x-seg, and RF-DETR-Seg-Large."""

    def __init__(self, *args: Any, nms_iou: float = 0.50, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.nms_iou = float(nms_iou)
        out_shapes = [tuple(o.shape) for o in self.session.get_outputs()]
        self.arch = self._detect_arch(out_shapes)

    @staticmethod
    def _detect_arch(out_shapes: list[tuple[Any, ...]]) -> str:
        if len(out_shapes) == 3 and any(len(s) == 4 for s in out_shapes):
            return "rfdetr_seg"
        if len(out_shapes) == 2:
            det_s = next((s for s in out_shapes if len(s) == 3), None)
            proto_s = next((s for s in out_shapes if len(s) == 4 and s[1] == 32), None)
            if det_s is not None and proto_s is not None:
                if det_s[2] == 38:
                    return "yolo26_seg"
                if det_s[1] >= 37:
                    return "yolo11_seg"
        return "rfdetr_box"

    def predict_rgb(
        self,
        rgb: np.ndarray,
        score_threshold: float = 0.3,
        max_detections: int = 300,
        bench_runs: int = 1,
        include_masks: bool = False,
    ) -> dict[str, Any]:
        if self.arch == "rfdetr_box":
            return super().predict_rgb(
                rgb=rgb,
                score_threshold=score_threshold,
                max_detections=max_detections,
                bench_runs=bench_runs,
            )

        src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])
        t_pre0 = time.perf_counter()
        if self.arch in ("yolo26_seg", "yolo11_seg"):
            inp, gain, pad_x, pad_y, nw, nh = _letterbox_rgb(rgb, self.input_width, self.input_height)
        else:
            inp = preprocess_rfdetr(rgb, input_width=self.input_width, input_height=self.input_height)
            gain, pad_x, pad_y, nw, nh = 1.0, 0, 0, self.input_width, self.input_height
        preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

        runs = max(1, int(bench_runs))
        infer_timings: list[float] = []
        raw_outputs: list[np.ndarray] = []
        for _ in range(runs):
            t_inf0 = time.perf_counter()
            raw_outputs = self.session.run(self.info.output_names, {self.info.input_name: inp})
            infer_timings.append((time.perf_counter() - t_inf0) * 1000.0)

        t_post0 = time.perf_counter()
        target_cls = 19 if self.arch in ("yolo26_seg", "yolo11_seg") else 21
        if self.info.class_index_resolved is not None:
            target_cls = int(self.info.class_index_resolved)

        detections: list[dict[str, Any]] = []
        total_mask_union = np.zeros((src_h, src_w), dtype=bool)

        if self.arch == "yolo26_seg":
            det_arr = next(np.asarray(o, dtype=np.float32)[0] for o in raw_outputs if np.ndim(o) == 3)
            proto_arr = next(np.asarray(o, dtype=np.float32)[0] for o in raw_outputs if np.ndim(o) == 4)
            keep = (det_arr[:, 4] > score_threshold) & (np.rint(det_arr[:, 5]).astype(np.int64) == target_cls)
            sel = det_arr[keep][:max_detections]
            if sel.shape[0] > 0:
                order = np.argsort(-sel[:, 4], kind="mergesort")
                sel = sel[order]
                boxes_in = sel[:, :4]
                boxes_src = np.clip(
                    (boxes_in - np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32)) / float(gain),
                    0.0,
                    np.array([src_w, src_h, src_w, src_h], dtype=np.float32),
                )
                masks = _decode_yolo_proto_masks(
                    sel[:, 6:38],
                    proto_arr,
                    boxes_src,
                    input_w=self.input_width,
                    input_h=self.input_height,
                    pad_x=pad_x,
                    pad_y=pad_y,
                    nw=nw,
                    nh=nh,
                    src_w=src_w,
                    src_h=src_h,
                )
                for idx in range(sel.shape[0]):
                    x1, y1, x2, y2 = [float(v) for v in boxes_src[idx]]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    m = masks[idx]
                    total_mask_union |= m
                    geom = _mask_geometry(m, [x1, y1, x2, y2])
                    item: dict[str, Any] = {
                        "class_id": target_cls,
                        "class_name": self.info.class_name,
                        "score": round(float(sel[idx, 4]), 6),
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        **geom,
                    }
                    if include_masks:
                        item["mask"] = m
                    detections.append(item)

        elif self.arch == "yolo11_seg":
            pred_raw = next(np.asarray(o, dtype=np.float32)[0] for o in raw_outputs if np.ndim(o) == 3)
            proto_arr = next(np.asarray(o, dtype=np.float32)[0] for o in raw_outputs if np.ndim(o) == 4)
            # pred_raw: [4 + C + 32, A] -> transpose to [A, 4 + C + 32]
            rows = pred_raw.T
            num_classes = rows.shape[1] - 36
            cls_scores = rows[:, 4 + target_cls]
            keep = cls_scores > score_threshold
            cand = rows[keep]
            cand_scores = cls_scores[keep]
            if cand.shape[0] > 0:
                cx, cy, bw, bh = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]
                boxes_in = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1)
                nms_idx = _box_nms(boxes_in, cand_scores, iou_threshold=self.nms_iou, max_det=max_detections)
                boxes_in = boxes_in[nms_idx]
                cand_scores = cand_scores[nms_idx]
                coeffs = cand[nms_idx, 4 + num_classes : 4 + num_classes + 32]
                boxes_src = np.clip(
                    (boxes_in - np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32)) / float(gain),
                    0.0,
                    np.array([src_w, src_h, src_w, src_h], dtype=np.float32),
                )
                masks = _decode_yolo_proto_masks(
                    coeffs,
                    proto_arr,
                    boxes_src,
                    input_w=self.input_width,
                    input_h=self.input_height,
                    pad_x=pad_x,
                    pad_y=pad_y,
                    nw=nw,
                    nh=nh,
                    src_w=src_w,
                    src_h=src_h,
                )
                for idx in range(boxes_src.shape[0]):
                    x1, y1, x2, y2 = [float(v) for v in boxes_src[idx]]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    m = masks[idx]
                    total_mask_union |= m
                    geom = _mask_geometry(m, [x1, y1, x2, y2])
                    item = {
                        "class_id": target_cls,
                        "class_name": self.info.class_name,
                        "score": round(float(cand_scores[idx]), 6),
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        **geom,
                    }
                    if include_masks:
                        item["mask"] = m
                    detections.append(item)

        else:  # rfdetr_seg
            dets_cxcywh = next(np.asarray(o, dtype=np.float32)[0] for o in raw_outputs if np.ndim(o) == 3 and o.shape[-1] == 4)
            labels_logits = next(np.asarray(o, dtype=np.float32)[0] for o in raw_outputs if np.ndim(o) == 3 and o.shape[-1] != 4)
            masks_logits = next(np.asarray(o, dtype=np.float32)[0] for o in raw_outputs if np.ndim(o) == 4)
            probs = stable_sigmoid(labels_logits)
            num_q, num_c = probs.shape
            flat = probs.reshape(-1)
            k = min(max_detections, flat.size)
            top_flat = np.argpartition(flat, -k)[-k:] if k < flat.size else np.arange(flat.size, dtype=np.int64)
            top_scores = flat[top_flat]
            top_q = top_flat // num_c
            top_cls = top_flat % num_c
            keep = (top_scores > score_threshold) & (top_cls == target_cls)
            sel_scores = top_scores[keep]
            sel_q = top_q[keep]
            if sel_scores.size > 0:
                order = np.argsort(-sel_scores, kind="mergesort")
                sel_scores = sel_scores[order]
                sel_q = sel_q[order]
                boxes_src = normalized_cxcywh_to_source_xyxy(dets_cxcywh[sel_q], source_width=src_w, source_height=src_h)
                for idx in range(sel_scores.size):
                    x1, y1, x2, y2 = [float(v) for v in boxes_src[idx]]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    up = _resize_2d_bilinear(masks_logits[int(sel_q[idx])], width=src_w, height=src_h)
                    m = up > 0.0
                    total_mask_union |= m
                    geom = _mask_geometry(m, [x1, y1, x2, y2])
                    item = {
                        "class_id": target_cls,
                        "class_name": self.info.class_name,
                        "score": round(float(sel_scores[idx]), 6),
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        **geom,
                    }
                    if include_masks:
                        item["mask"] = m
                    detections.append(item)

        postprocess_ms = (time.perf_counter() - t_post0) * 1000.0
        infer_arr = np.asarray(infer_timings, dtype=np.float64)
        mean_infer_ms = float(np.mean(infer_arr))
        p95_infer_ms = float(np.percentile(infer_arr, 95))
        total_ms = preprocess_ms + mean_infer_ms + postprocess_ms

        standing_cnt = sum(1 for d in detections if d.get("posture_proxy") == "standing")
        lying_cnt = sum(1 for d in detections if d.get("posture_proxy") == "lying")
        coverage_pct = 100.0 * float(total_mask_union.sum()) / max(1, src_h * src_w)

        return {
            "count": len(detections),
            "detections": detections,
            "source_image_size": {"width": src_w, "height": src_h},
            "segmentation_summary": {
                "architecture": self.arch,
                "mask_coverage_pct": round(coverage_pct, 3),
                "standing_proxy_count": standing_cnt,
                "lying_proxy_count": lying_cnt,
                "unknown_posture_count": len(detections) - standing_cnt - lying_cnt,
            },
            "label_diagnostics": {
                "architecture": self.arch,
                "class_index_filter": target_cls,
                "output_shapes": [list(np.shape(o)) for o in raw_outputs],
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
        rgb = load_image_rgb(image_path)
        result = self.predict_rgb(
            rgb=rgb,
            score_threshold=score_threshold,
            max_detections=max_detections,
            bench_runs=bench_runs,
            include_masks=include_masks,
        )
        return rgb, result
