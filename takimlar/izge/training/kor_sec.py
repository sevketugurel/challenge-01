"""Yedek yalnız bağımsız yardımcıları içerir. Özel örnek listeleri dışarıda bırakıldı."""

import json
import cv2
from envanter import read


LABELS = ("normal", "risk", "intervention", "insufficient")


GROUPS = {"pair": 8, "triple": 4, "comparison": 8, "perspective": 4}


def fingerprint(image):
    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Görüntü okunamadı")
    thumb = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    return int("".join("1" if v else "0" for v in (thumb[:, 1:] > thumb[:, :-1]).flat), 2)


def ingest(root, path):
    source = read(path)
    target = read(root / "ozel/esleme.json")
    labels = source.get("labels", {})
    if (
        set(source) != {"batch", "labels"}
        or source["batch"] != target["batch"]
        or not isinstance(labels, dict)
        or set(labels) != set(target["entries"])
        or any(v not in LABELS for v in labels.values())
    ):
        raise ValueError("Eksik yanıt veya farklı kart grubu")
    data = dict(
        batch=target["batch"],
        labels=labels,
        origin="human_blind_review_unverified",
        use_for_training=False,
        independent_ground_truth=False,
    )
    with (root / "insan.json").open("x") as f:
        json.dump(data, f, indent=2)
    print("Bağımsız insan değerlendirmesi", len(labels))
