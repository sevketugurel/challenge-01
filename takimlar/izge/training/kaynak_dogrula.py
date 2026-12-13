"""Yayıncının ZIP merkez dizinini al. Yalnız sabit URL, en çok 1 MiB, özel veri gönderilmez."""

import argparse
import io
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path

from envanter import read, save

URL = "https://zenodo.org/records/20426189/files/CowAnalysis_Dataset.zip?download=1"


def compare(folder, out):
    query = urllib.request.Request(
        URL, headers={"Range": "bytes=-1048576", "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(query, timeout=20) as r:
        if r.status != 206:
            raise RuntimeError("Sunucu kısmi indirmeyi kabul etmedi")
        payload = r.read(1048576)
    with zipfile.ZipFile(io.BytesIO(payload)) as directory:
        files = {
            Path(i.filename).name: (i.file_size, i.CRC)
            for i in directory.infolist()
            if i.filename.lower().endswith((".jpg", ".jpeg", ".txt", ".png"))
            and "__MACOSX" not in i.filename
        }
    info = read(folder / "files.json")
    paths = read(folder / "paths.json")
    counts = Counter()
    for k, m in info.items():
        if m["src"] != "Z1":
            continue
        p = Path(paths[k]["path"])
        if p.name not in files:
            counts[m["kind"] + "_no_name"] += 1
        else:
            match = (m["size"], zlib.crc32(p.read_bytes())) == files[p.name]
            counts[m["kind"] + ("_match" if match else "_differ")] += 1
    summary = dict(
        doi="10.5281/zenodo.20426189",
        zip_entries=len(files),
        counts=dict(counts),
        downloaded_bytes=len(payload),
    )
    save(out, summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inventory", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    compare(a.inventory, a.out)
