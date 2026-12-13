"""Beş kanalda özgün 50 görüntüyle ayrık 10 önerisiz kontrol karesi."""

from pathlib import Path
import argparse
import os
import json
import shutil
from collections import Counter
from dondur import read, sha, check
from sabitle02 import D, N, P, BASE
from ikinci import canonical
from ortak01 import write
from kutu_al import ingest
from alan_motor import one
from motor01 import Pipeline
from merkez_olc import Merkez
from sabitle02 import M, R
import av
from yanit02 import preflight


def prepare(d, dest):
    preflight(d)
    q = read(d / "plan.json")
    pool = read(P / "havuz.json")
    mapping = read(BASE / "envanter/paths.json")
    img = read(P / "imza.json")
    files = read(BASE / "envanter/files.json")
    split = read(BASE / "envanter/ayrim_v1.json")
    eligible = q["audit"]
    main = {r["key"] for r in q["rows"].values()}
    other = {u for v in q["cal"].values() for u in v["keys"]}
    check(len(set(eligible)) == 10 and not set(eligible) & (main | other), "Çakışma")
    check(
        set(Counter(pool[k]["channel"] for k in eligible).values()) == {2},
        "Kanal dengesi",
    )
    check(not dest.exists(), "Var olan tur korunuyor")
    ui = dest / "kutu"
    ui.mkdir(parents=True)
    data = {}
    entries = {}
    pipe = Pipeline(M / "merkez.onnx", M / "durus.onnx", R / "zoo/8220-embedded.onnx")
    ema = Merkez(M / "ema5.onnx")
    frozen = {}
    for i, k in enumerate(eligible, 1):
        uid = f"J{i:02}"
        check(split[k] == "tarama" and pool[k]["arm"] == "boxes", "Ayrım")
        photo = P / "girdi" / (k + ".jpg")
        check(sha(photo) == img[k]["sha256"], "Görsel özeti")
        shutil.copyfile(photo, ui / (uid + ".jpg"))
        data[uid] = dict(initial=[], extra=[])
        entries[uid] = dict(source=k, sha256=sha(photo), proposals=data[uid])
        source = Path(mapping[k]["path"])
        check(sha(source) == files[k]["sha256"], "Özgün görüntü")
        with av.open(str(source)) as f:
            f.streams.video[0].thread_count = 1
            im = next(f.decode(video=0)).to_ndarray(format="bgr24")
        channel = pool[k]["channel"]
        record = one(
            im,
            uid,
            dict(
                channel=channel,
                targets=q["cal"][channel]["slots"],
                proxy=[],
                arm="audit",
            ),
            pipe,
            ema,
            None,
        )
        p = dest / "anahtar" / (uid + ".json")
        write(p, record)
        p.chmod(0o400)
        frozen[uid] = sha(p)
    batch = canonical(entries)[:16]
    write(dest / "anahtar/kutu.json", dict(batch=batch, entries=entries))
    write(dest / "anahtar/kilit.json", dict(batch=batch, sha=frozen))
    text = (
        (N / "kutu.html")
        .read_text()
        .replace("__DATA__", json.dumps(data))
        .replace("__ID__", batch)
    )
    text = (
        text.replace('max="50"', 'max="10"')
        .replace("Sığır kutularını düzelt", "Bağımsız kutu incelemesi")
        .replace('id="more"', 'id="more" hidden')
        .replace(
            "Mavi kutular makine önerisidir. Kırık çizgili ek öneriye tıklarsanız kutuya dönüşür. Eksik hayvanı çizmek",
            "Önceden çizilmiş kutu yok. Duruşu ve örtülmeyi seçebiliyorsanız işaretleyin. Yeni kutu çizmek",
        )
    )
    text = text.replace("izge-kutu-", "izge-denetim-")
    (ui / "index.html").write_text(text)
    print(len(entries), "görüntü, 0 öneri", sha(dest / "anahtar/kilit.json"))


def assess(dest, reply, out):
    from alan_olc import detect

    lock = read(dest / "anahtar/kilit.json")
    check(
        all(sha(dest / "anahtar" / (i + ".json")) == v for i, v in lock["sha"].items()),
        "Mühür",
    )
    records = read(reply)["records"]
    check(
        all(b["origin"] == "manual_edit" for r in records.values() for b in r["boxes"]),
        "Öneri tespit edildi",
    )
    out.mkdir(parents=True, exist_ok=False)
    ingest(dest, reply, out / "dogrulama.json")
    checked = {i: v["boxes"] for i, v in records.items() if v["status"] == "checked"}
    check(bool(checked), "Onaylı kare yok")
    detect(
        {i: read(dest / "anahtar" / (i + ".json")) for i in checked},
        checked,
        "unassisted_human",
        out,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=D)
    p.add_argument("--response", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.response:
        if not a.out:
            p.error("Sonuç klasörü gerekli")
        assess(a.dest, a.response, a.out)
    else:
        prepare(a.root, a.dest)
