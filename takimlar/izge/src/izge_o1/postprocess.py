"""RF-DETR sabit ONNX export varyantı için son işleme (dets=normalized cxcywh, labels=logits).

Desteklenen çıkış sözleşmesi:
  - dets:   [1, Q, 4] veya [Q, 4], normalize edilmiş [cx, cy, w, h] ([0, 1] aralığında)
  - labels: [1, Q, C] veya [Q, C], ham sınıf logitleri (sigmoid öncesi)

Tek sınıflı RF-DETR modellerinde etiket indeksi uyarısı:
  RF-DETR eğitiminde COCO kategori kimliği 1 tabanlı ise (ör. category_id=1 -> cow)
  modelin `labels` tensörü C=2 kanallı olabilir (kanal 0 arka plan/kullanılmayan, kanal 1 cow).
  Kategori kimliği 0 tabanlı ise kanal 0 cow olabilir. Bu modül hem açık `class_index`
  sabitlemesini hem de her kanalın en yüksek sigmoid skorunu raporlayarak etiket indeksinin
  doğrulanabilir olmasını sağlar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DecodedOutputs:
    detections: list[dict[str, Any]]
    num_queries: int
    num_label_channels: int
    per_class_max_score: dict[str, float]
    per_class_count_above_threshold: dict[str, int]
    class_index_filter: int | None


def stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    """Taşma güvenli (numerically stable) eleman bazlı sigmoid."""
    x = np.asarray(logits, dtype=np.float32)
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def extract_dets_and_labels(
    raw_outputs: list[np.ndarray],
    output_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """ONNX çıktılarından (dets [Q, 4], labels [Q, C]) tensörlerini ayırır."""
    if len(raw_outputs) < 2:
        raise ValueError(
            f"RF-DETR sabit export en az 2 çıkış (dets, labels) gerektirir; alınan: {len(raw_outputs)}"
        )

    dets_arr: np.ndarray | None = None
    labels_arr: np.ndarray | None = None

    # Önce ad eşleştirmesi (dets/boxes/pred_boxes ve labels/logits/pred_logits)
    for name, arr in zip(output_names, raw_outputs):
        lower = name.lower()
        if dets_arr is None and any(tok in lower for tok in ("det", "box", "bbox")):
            dets_arr = np.asarray(arr, dtype=np.float32)
        elif labels_arr is None and any(tok in lower for tok in ("label", "logit", "class", "score")):
            labels_arr = np.asarray(arr, dtype=np.float32)

    # Ad eşleşmezse şekil tabanlı ayrım ([..., 4] -> dets, diğer 2D/3D -> labels)
    if dets_arr is None or labels_arr is None:
        candidates = [np.asarray(arr, dtype=np.float32) for arr in raw_outputs]
        for cand in candidates:
            squeezed = cand[0] if cand.ndim == 3 and cand.shape[0] == 1 else cand
            if dets_arr is None and squeezed.ndim == 2 and squeezed.shape[-1] == 4:
                dets_arr = cand
            elif labels_arr is None and squeezed.ndim == 2:
                labels_arr = cand

    if dets_arr is None or labels_arr is None:
        shapes = [(name, tuple(np.asarray(arr).shape)) for name, arr in zip(output_names, raw_outputs)]
        raise ValueError(f"RF-DETR dets/labels çıkışları çözümlenemedi: {shapes}")

    if dets_arr.ndim == 3:
        if dets_arr.shape[0] != 1:
            raise ValueError(f"Yalnızca batch=1 desteklenir, alınan dets şekli: {dets_arr.shape}")
        dets_arr = dets_arr[0]
    if labels_arr.ndim == 3:
        if labels_arr.shape[0] != 1:
            raise ValueError(f"Yalnızca batch=1 desteklenir, alınan labels şekli: {labels_arr.shape}")
        labels_arr = labels_arr[0]

    if dets_arr.ndim != 2 or dets_arr.shape[1] != 4:
        raise ValueError(f"dets [Q, 4] şeklini sağlamalıdır; alınan: {dets_arr.shape}")
    if labels_arr.ndim != 2 or labels_arr.shape[0] != dets_arr.shape[0]:
        raise ValueError(
            f"labels [Q, C] şeklini ve dets ile aynı sorgu sayısını sağlamalıdır; "
            f"dets={dets_arr.shape}, labels={labels_arr.shape}"
        )

    return dets_arr, labels_arr


def normalized_cxcywh_to_source_xyxy(
    cxcywh: np.ndarray,
    source_width: int,
    source_height: int,
) -> np.ndarray:
    """Normalize [cx, cy, w, h] kutularını kaynak görüntü piksel [x1, y1, x2, y2] koordinatlarına çevirir."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError(f"Geçersiz kaynak görüntü boyutu: {source_width}x{source_height}")

    boxes = np.asarray(cxcywh, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    cx = boxes[:, 0]
    cy = boxes[:, 1]
    bw = boxes[:, 2]
    bh = boxes[:, 3]

    x1 = np.clip((cx - 0.5 * bw) * float(source_width), 0.0, float(source_width))
    y1 = np.clip((cy - 0.5 * bh) * float(source_height), 0.0, float(source_height))
    x2 = np.clip((cx + 0.5 * bw) * float(source_width), 0.0, float(source_width))
    y2 = np.clip((cy + 0.5 * bh) * float(source_height), 0.0, float(source_height))
    return np.stack([x1, y1, x2, y2], axis=-1)


def decode_rfdetr_outputs(
    dets_cxcywh: np.ndarray,
    labels_logits: np.ndarray,
    source_width: int,
    source_height: int,
    score_threshold: float = 0.5,
    max_detections: int = 300,
    class_index: int | None = None,
    class_name: str = "cow",
    class_names_map: dict[int, str] | None = None,
) -> DecodedOutputs:
    """RF-DETR (dets=normalized cxcywh, labels=logits) çıktılarını gerçek skor ve kaynak xyxy'ye dönüştürür.

    RF-DETR PostProcess ile birebir uyumlu olarak:
      1. `probs = sigmoid(labels_logits)` hesaplanır.
      2. `class_index` belirtilmişse yalnızca ilgili kanal; belirtilmemişse (veya C==1 ise)
         tüm `(sorgu, sınıf)` çiftleri arasından `top-k` (max_detections) seçilir.
      3. `score >= score_threshold` ve geçerli alan (`x2 > x1` ve `y2 > y1`) süzülür.
      4. Kaynak görüntü piksel koordinatlarına (`xyxy`) dönüştürülüp skora göre sıralanır.
    """
    if not (0.0 <= score_threshold <= 1.0):
        raise ValueError(f"score_threshold [0, 1] aralığında olmalıdır: {score_threshold}")
    if max_detections <= 0:
        raise ValueError(f"max_detections pozitif olmalıdır: {max_detections}")

    num_queries, num_channels = labels_logits.shape
    if num_channels <= 0:
        raise ValueError(f"labels kanal sayısı pozitif olmalıdır: {labels_logits.shape}")

    if class_index is not None and not (0 <= class_index < num_channels):
        raise ValueError(
            f"class_index={class_index} geçersiz; modelin etiket kanal sayısı C={num_channels} "
            f"(geçerli aralık: 0..{num_channels - 1})."
        )

    probs = stable_sigmoid(labels_logits)  # [Q, C]

    per_class_max: dict[str, float] = {}
    per_class_above: dict[str, int] = {}
    for ch in range(num_channels):
        col = probs[:, ch]
        per_class_max[str(ch)] = round(float(np.max(col)) if col.size else 0.0, 6)
        per_class_above[str(ch)] = int(np.sum(col >= score_threshold))

    effective_class_index = 0 if (class_index is None and num_channels == 1) else class_index

    if effective_class_index is not None:
        scores_all = probs[:, effective_class_index]
        k = min(max_detections, num_queries)
        if k < num_queries:
            top_q = np.argpartition(scores_all, -k)[-k:]
        else:
            top_q = np.arange(num_queries, dtype=np.int64)
        cand_scores = scores_all[top_q]
        cand_boxes_idx = top_q
        cand_class_ids = np.full(top_q.shape, effective_class_index, dtype=np.int64)
    else:
        flat_probs = probs.reshape(-1)
        total = flat_probs.size
        k = min(max_detections, total)
        if k < total:
            top_flat = np.argpartition(flat_probs, -k)[-k:]
        else:
            top_flat = np.arange(total, dtype=np.int64)
        cand_scores = flat_probs[top_flat]
        cand_boxes_idx = top_flat // num_channels
        cand_class_ids = top_flat % num_channels

    keep = cand_scores >= score_threshold
    cand_scores = cand_scores[keep]
    cand_boxes_idx = cand_boxes_idx[keep]
    cand_class_ids = cand_class_ids[keep]

    detections: list[dict[str, Any]] = []
    if cand_scores.size > 0:
        selected_cxcywh = dets_cxcywh[cand_boxes_idx]
        selected_xyxy = normalized_cxcywh_to_source_xyxy(
            selected_cxcywh,
            source_width=source_width,
            source_height=source_height,
        )
        for idx in range(cand_scores.size):
            x1, y1, x2, y2 = [float(v) for v in selected_xyxy[idx]]
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(cand_class_ids[idx])
            cname = (
                class_names_map.get(cid, class_name)
                if class_names_map is not None
                else class_name
            )
            detections.append(
                {
                    "class_id": cid,
                    "class_name": cname,
                    "score": round(float(cand_scores[idx]), 6),
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "bbox_cxcywh_norm": [round(float(v), 6) for v in selected_cxcywh[idx]],
                }
            )

    detections.sort(
        key=lambda d: (-d["score"], d["bbox_xyxy"][0], d["bbox_xyxy"][1], d["bbox_xyxy"][2], d["bbox_xyxy"][3])
    )

    return DecodedOutputs(
        detections=detections,
        num_queries=int(num_queries),
        num_label_channels=int(num_channels),
        per_class_max_score=per_class_max,
        per_class_count_above_threshold=per_class_above,
        class_index_filter=effective_class_index,
    )
