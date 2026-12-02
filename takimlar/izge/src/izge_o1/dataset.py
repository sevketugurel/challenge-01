"""Etiketli test seti yükleyici ve sayım MAE/RMSE metrik hesaplayıcı.

Desteklenen test-seti/ biçimleri:
1. Nesne tespiti (YOLO biçimi — olcum/kontrol.py ile tam uyumlu):
   test-seti/
   ├── goruntuler/<ad>.<uzanti>
   └── etiketler/<ad>.txt         (her geçerli satır 1 hedef nesne; boş dosya = 0)
2. Sayım CSV biçimi:
   test-seti/
   ├── etiketler.csv              (sütunlar: dosya,sayim veya filename,count veya image,count)
   └── goruntuler/<ad>.<uzanti>   (veya doğrudan test-seti/<ad>.<uzanti>)

Test verisi yoksa veya etiket eşleşmesi eksikse metrik uydurmaz; hata yükseltir.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .image_io import SUPPORTED_IMAGE_EXTENSIONS


class DatasetError(ValueError):
    """Test seti eksik, boş veya etiketleri uyumsuz olduğunda fırlatılır."""


@dataclass(frozen=True)
class LabeledSample:
    sample_id: str
    image_path: Path
    gt_count: int
    label_source: str


def _count_yolo_boxes(label_path: Path, gt_class_id: int | None = None) -> int:
    count = 0
    for line_no, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            raise DatasetError(
                f"Geçersiz YOLO etiket satırı ({label_path}:{line_no}): en az 5 alan beklenir."
            )
        try:
            cls_id = int(float(parts[0]))
            _ = [float(v) for v in parts[1:5]]
        except ValueError as exc:
            raise DatasetError(
                f"Sayısal olmayan YOLO etiketi ({label_path}:{line_no}): {line}"
            ) from exc
        if gt_class_id is None or cls_id == gt_class_id:
            count += 1
    return count


def _load_from_csv(test_set_dir: Path, csv_path: Path) -> list[LabeledSample]:
    samples: list[LabeledSample] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise DatasetError(f"Boş etiket CSV dosyası: {csv_path}")

        lower_map = {name.strip().lower(): name for name in reader.fieldnames if name}
        img_col = next(
            (lower_map[k] for k in ("dosya", "goruntu", "image", "filename", "file", "path") if k in lower_map),
            None,
        )
        cnt_col = next(
            (lower_map[k] for k in ("sayim", "count", "gt_count", "hedef", "adet") if k in lower_map),
            None,
        )
        if img_col is None or cnt_col is None:
            raise DatasetError(
                f"etiketler.csv sütunları tanınamadı ({csv_path}): {reader.fieldnames}. "
                "Beklenen: dosya,sayim (veya filename,count)."
            )

        for row_idx, row in enumerate(reader, 2):
            rel_name = (row.get(img_col) or "").strip()
            raw_cnt = (row.get(cnt_col) or "").strip()
            if not rel_name:
                continue
            try:
                gt_count = int(raw_cnt)
            except ValueError as exc:
                raise DatasetError(
                    f"Geçersiz sayım değeri ({csv_path}:{row_idx}): {raw_cnt!r}"
                ) from exc
            if gt_count < 0:
                raise DatasetError(f"Negatif sayım değeri ({csv_path}:{row_idx}): {gt_count}")

            candidates = [test_set_dir / rel_name, test_set_dir / "goruntuler" / rel_name]
            resolved = next((p for p in candidates if p.is_file()), None)
            if resolved is None:
                raise DatasetError(
                    f"CSV'de listelenen görüntü bulunamadı ({csv_path}:{row_idx}): {rel_name}"
                )
            samples.append(
                LabeledSample(
                    sample_id=resolved.stem,
                    image_path=resolved,
                    gt_count=gt_count,
                    label_source=str(csv_path.relative_to(test_set_dir)),
                )
            )

    if not samples:
        raise DatasetError(f"etiketler.csv içinde değerlendirilecek satır yok: {csv_path}")
    return samples


def load_labeled_test_set(
    test_set_dir: Path,
    gt_class_id: int | None = None,
) -> list[LabeledSample]:
    """Etiketli test setini yükler; eksik veya tutarsızsa hata fırlatır."""
    root = Path(test_set_dir)
    if not root.is_dir():
        raise DatasetError(f"Test seti klasörü bulunamadı: {root}")

    csv_path = root / "etiketler.csv"
    if csv_path.is_file():
        return _load_from_csv(root, csv_path)

    images_dir = root / "goruntuler"
    labels_dir = root / "etiketler"
    if not images_dir.is_dir():
        raise DatasetError(
            f"Test seti içinde goruntuler/ klasörü veya etiketler.csv bulunamadı: {root}"
        )
    if not labels_dir.is_dir():
        raise DatasetError(
            f"Gerçek sayım MAE hesabı için etiketler/ klasörü zorunludur: {labels_dir}"
        )

    image_files = sorted(
        p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not image_files:
        raise DatasetError(f"goruntuler/ altında desteklenen görüntü bulunamadı: {images_dir}")

    samples: list[LabeledSample] = []
    missing_labels: list[str] = []
    for img_path in image_files:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            missing_labels.append(img_path.name)
            continue
        gt_count = _count_yolo_boxes(lbl_path, gt_class_id=gt_class_id)
        samples.append(
            LabeledSample(
                sample_id=img_path.stem,
                image_path=img_path,
                gt_count=gt_count,
                label_source=str(lbl_path.relative_to(root)),
            )
        )

    if missing_labels:
        preview = ", ".join(missing_labels[:5])
        raise DatasetError(
            f"{len(missing_labels)} görüntünün etiketler/ karşılığı eksik (ör. {preview}). "
            "Eksik etiketle metrik üretilmez."
        )

    return samples


def compute_counting_metrics(
    gt_counts: list[int],
    pred_counts: list[int],
) -> dict[str, float | int]:
    """Gerçek ve tahmin edilen sayımlar üzerinden MAE, RMSE, sapma ve tam eşleşme oranını hesaplar."""
    if not gt_counts or len(gt_counts) != len(pred_counts):
        raise ValueError("Sayım metrikleri için boş olmayan ve eşit uzunlukta diziler gerekir.")

    n = len(gt_counts)
    abs_errors = [abs(p - g) for g, p in zip(gt_counts, pred_counts)]
    sq_errors = [(p - g) ** 2 for g, p in zip(gt_counts, pred_counts)]
    signed_errors = [p - g for g, p in zip(gt_counts, pred_counts)]
    exact = sum(1 for g, p in zip(gt_counts, pred_counts) if g == p)

    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(sq_errors) / n)
    bias = sum(signed_errors) / n
    exact_rate = exact / n

    return {
        "count_mae": round(float(mae), 6),
        "count_rmse": round(float(rmse), 6),
        "count_bias": round(float(bias), 6),
        "exact_match_rate": round(float(exact_rate), 6),
        "total_gt_count": int(sum(gt_counts)),
        "total_pred_count": int(sum(pred_counts)),
    }
