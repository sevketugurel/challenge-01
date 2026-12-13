"""Yedek yalnız bağımsız yardımcıları içerir. Özel örnek listeleri dışarıda bırakıldı."""

import hashlib
import json
from pathlib import Path


LABELS = ("normal", "risk", "intervention", "insufficient")


TEAM = Path("takimlar/izge")


BASE = Path(".yerel")


R = BASE / "o1-1212"


A = BASE / "ornek01/ozel"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def strict(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Yinelenen JSON anahtarı")
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=strict)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_labels(submission, batch, ids):
    check(set(submission) == {"batch", "labels"} and submission["batch"] == batch, "Paket kimliği")
    y = submission["labels"]
    check(
        set(y) == set(ids) and all(isinstance(v, str) and v in LABELS for v in y.values()),
        "Etiketler",
    )
    return y


def verify(root):
    meta = read(root / "kayit.json")
    for name, digest in meta["files"].items():
        check(sha(root / name) == digest, "Kopya değişti")
    return meta
