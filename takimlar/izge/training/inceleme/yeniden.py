"""Director paketinde çevrimdışı ham sonuçlardan 24 yanıtı ve tam kareleri yeniden puanla."""

from pathlib import Path
import argparse
import json
import tempfile
import hashlib
from insan import run
from olcum01 import score, compare


def verify_director(root):
    seen = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sig, name = line.split("  ", 1)
        p = root / name
        if (
            name in seen
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or p.is_symlink()
            or root.resolve() not in p.resolve().parents
            or not p.is_file()
            or hashlib.sha256(p.read_bytes()).hexdigest() != sig
        ):
            raise ValueError("İnceleme özeti bozuk")
        seen.add(name)
    if not {
        "DIREKTOR.md",
        "kanit/insan/yanit.json",
        "takimlar/izge/model/durus.onnx",
    }.issubset(seen):
        raise ValueError("Temel kanıt listesi eksik")
    print("SHA-256", len(seen))


def evaluate(folder):
    def read(p):
        return json.loads((folder / p).read_text())

    with tempfile.TemporaryDirectory() as dst:
        run(folder / "insan", Path(dst))
        for p in Path(dst).iterdir():
            ref = folder / "sonuc" / p.name
            if p.read_bytes() != ref.read_bytes():
                raise RuntimeError(p.name)
    records = read("tam/open.json")
    for split in ("val", "test"):
        ground = records[split]
        for tag in ("base", "candidate", "strict", "kart"):
            name = (
                "tam/mac-" + split + "-" + tag if tag != "kart" else "tam/kart-" + split
            )
            summary = read(name + ".json")
            data = read(name + "-kutular.json")
            result = score(ground, data["pred"], data.get("classes"))
            if result != summary["total"]:
                raise ValueError(name)
            groups = compare(ground, data["pred"], data.get("classes"))
            if groups != summary.get("by_group", summary.get("group")):
                raise ValueError("Grup")
            print(
                split,
                tag,
                result["tp"],
                result["fp"],
                result["miss"],
                result.get("correct"),
            )
    ground = records["val"]
    for tag in ("control", "ema"):
        data = read("egitim/erken/" + tag + "-val.json")
        summary = read("egitim/erken/" + tag + "-kiyas.json")
        result = score(ground, **data)
        if result != summary["overall"] or compare(ground, **data) != summary["groups"]:
            raise ValueError("Dönem 5 karşılaştırma")
        print(
            "val",
            tag + "-5",
            result["tp"],
            result["fp"],
            result["miss"],
            result["correct"],
        )
    print(
        "24 eşleme, 8 ilk ve 2 ek tam kare değerlendirmesi ve tüm alt gruplar doğrulandı."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        verify_director(a.root)
    evaluate(a.root / "kanit")
