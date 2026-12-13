"""Yalnız girdi kayıtları ve kararlar. İkinci yanıt dosyası burada okunmaz."""

import os, shutil, sys
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from ikinci import canonical, positions
from dondur import BASE, R, A, read, sha, check, TEAM
from ortak01 import write
from politika import policy
from uzlasma import configs
from motor01 import CHECKS, RESEARCH
from yerel_ti import EMBEDDED

H = BASE / "insan-01"
P = H / "ikinci"
F = H / "sabit"
U = H / "tur02"
M = H / "prova-genis"
D = BASE / "alan02"
X = TEAM / "training/alan02"
N = TEAM / "training/inceleme"
OLD = ()  # Önceki insan kararlarıyla bağlantılı örnekler yedekte bulunmaz.
MODELS = {M / n: s for n, s in {**CHECKS, **RESEARCH}.items()} | {
    R / "zoo/8220-embedded.onnx": EMBEDDED
}
RULES = {
    "A0": "base",
    "A1": "wide_recall",
    "A2": "strict",
    "A3": "recall",
    "A4-0": "base",
    "A4-1": "wide_recall",
    "A4-2": "strict",
    "A4-3": "recall",
    "A5": "regional",
    "N": "nms",
    "W": "weighted",
    "NW": "single",
    "F": "flip_union",
}


def separation(groups):
    check(
        all(
            x and all(not (x & y) for y in groups[i + 1 :])
            for i, x in enumerate(groups)
        ),
        "Kanal sızıntısı",
    )


def verify(d):
    obj = read(d / "ilk.json")
    for k, v in obj["proof"].items():
        check(sha(d / "an" / k) == v, "Kopya tutarsız")
    for p, s in MODELS.items():
        check(sha(p) == s, "Ağırlık değişti")
    return obj


def seal(d):
    if (d / "ilk.json").exists():
        return verify(d)
    base = d / "an"
    base.mkdir(parents=True, exist_ok=False)
    proof = {}

    def keep(path):
        q = base / path
        q.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, q)
        q.chmod(0o400)
        proof[str(path)] = sha(q)
        check(sha(path) == sha(q), "Anlık kopya uyuşmuyor")

    for f in [
        U / "anahtar/kor.json",
        U / "anahtar/kutu.json",
        H / "hareket/gizli.json",
        H / "rapor/ikinci-tur.json",
        H / "rapor/insan/yanit.json",
        H / "rapor/insan/sabit.json",
        H / "rapor/insan/yontem.json",
        H / "rapor/tam/karar.json",
        H / "rapor/egitim/erken/paket-karar.json",
        F / R / "kor/ozel/esleme.json",
        F / A / "anchor.json",
        F / A / "kirpim.json",
        F / R / "ti-saha-arsiv/ozel/gozlem.jsonl",
        P / "havuz.json",
        P / "imza.json",
        P / "df.json",
        P / "rt.json",
        BASE / "envanter/ayrim_v1.json",
        *P.glob("motor/*.json"),
        *M.glob("*.py"),
        *N.glob("*.py"),
        *X.glob("sabitle02.py"),
        TEAM / "src/komsuluk.py",
        TEAM / "src/yama.py",
        TEAM / "src/merkez.py",
        TEAM / "training/tespit.py",
        H / "karar/ikinci.py",
        H / "sabit/kayit.json",
    ]:
        keep(f)
    for p, s in MODELS.items():
        check(sha(p) == s, "Model özeti")
        keep(p)
    pool = read(P / "havuz.json")
    meta = read(P / "imza.json")
    split = read(BASE / "envanter/ayrim_v1.json")
    ref = read(H / "rapor/ikinci-tur.json")
    kor = read(U / "anahtar/kor.json")
    kutu = read(U / "anahtar/kutu.json")
    klip = read(H / "hareket/gizli.json")
    first = read(F / R / "kor/ozel/esleme.json")
    channels = read(BASE / "envanter/channels.json")
    check(
        sha(U / "anahtar/kor.json") == ref["snapshot_sha256"]
        and sha(U / "anahtar/kutu.json") == ref["box_manifest_sha256"],
        "Önceki özet uyuşmadı",
    )
    check(sha(H / "karar/ikinci.py") == kor["source_code"], "İlk politika")
    for data, prefix, n in [
        (kor, "G", 48),
        (kutu, "K", 50),
        (klip, "T", 12),
        (first, "G", 24),
    ]:
        check(
            canonical(data["entries"])[:16] == data["batch"]
            and set(data["entries"]) == {prefix + f"{i:02}" for i in range(1, n + 1)},
            "Parti, atlama veya tekrar",
        )
    for uid, v in klip["entries"].items():
        check(sha(U / "hareket" / (uid + ".mp4")) == v["sha256"], "Klip özeti")
    seen = set()
    channels0 = {channels[v["key"]]["channel"] for v in first["entries"].values()}
    rows = {}

    def get(k):
        check(
            split[k] == "tarama"
            and sha(P / "girdi" / (k + ".jpg")) == meta[k]["sha256"],
            "Girdi ve ayrım",
        )
        rec = read(P / "motor" / (k + ".json"))
        check(rec["sha256"] == meta[k]["sha256"], "Kayıt eşleşmesi")
        return rec

    for sets in (kor, kutu):
        for uid, v in sets["entries"].items():
            k = v["source"]
            check(k not in seen, "Çift girdi")
            seen.add(k)
            rec = get(k)
            b = uid.startswith("G")
            if b:
                check(
                    rec == v["frozen"]
                    and v["channel"] == pool[k]["channel"]
                    and pool[k]["arm"] == v["arm"],
                    "Eski tahmin",
                )
                check(
                    [sha(U / "kor" / (uid + u + ".jpg")) for u in ("", "b")]
                    == v["sha256"],
                    "Kırpım",
                )
            else:
                check(
                    sha(U / "kutu" / (uid + ".jpg"))
                    == v["sha256"]
                    == meta[k]["sha256"],
                    "Kutu",
                )
            rows[uid] = dict(
                key=k,
                channel=pool[k]["channel"],
                arm=pool[k]["arm"],
                targets=[v["positions"]] if b else [],
                proxy=[p[1:] for p in rec["proxy"]],
            )
    check(
        Counter(v["arm"] for v in rows.values())
        == {"boxes": 50, "natural": 24, "diagnostic": 24},
        "Grup",
    )
    cc = {v["channel"] for v in rows.values() if v["arm"] == "boxes"}
    separation([channels0, set(kor["calibration"]), cc])
    audit = []
    cal = {}
    for c in sorted(cc):
        free = sorted(k for k, v in pool.items() if v["channel"] == c and k not in seen)
        check(len(free) >= 10, "Kalibrasyon alanı")
        seeds = free[:8]
        cal[c] = dict(keys=seeds, slots=positions([get(k) for k in seeds]))
        for v in rows.values():
            if v["channel"] == c:
                v["targets"] = cal[c]["slots"]
        for k in free[8:10]:
            check(split[k] == "tarama", "Ayrım")
            audit.append(k)
    check(
        not seen.intersection(audit)
        and not seen.intersection(
            k for x in kor["calibration"].values() for k in x["source"]
        ),
        "Bağımsız kalibrasyon",
    )
    anchors = read(F / A / "anchor.json")
    truth = read(H / "rapor/insan/sabit.json")["predictions"]
    for uid in OLD:
        e = first["entries"][uid]
        v = truth[uid]
        check(split[e["key"]] == "tarama", "Tanı")
        rows["B" + uid[1:]] = dict(
            key=e["key"],
            channel="ilk",
            arm="prior",
            targets=[anchors[e["side"]]],
            proxy=v["wide"]["boxes"],
        )
    write(d / "plan.json", dict(rows=rows, cal=cal, audit=audit))
    cfg = dict(
        arms=RULES,
        thresholds=configs()
        | {
            "base": policy(),
            "nms": policy(nms=0.50),
            "weighted": policy(weighted=True),
        },
        camera_split=dict(
            future_development=sorted(cc)[:3], future_protected=sorted(cc)[3:]
        ),
        protocol=dict(
            iou=0.5,
            small_px=32,
            near_edge=0.02,
            pair=[0.15, 0.50],
            triple=[0.08, 0.50],
            wide_gt=2.5,
            roi_margin=[2.1, 1.9],
            roi_trigger="A0 missing",
            roi_detector="A0",
            roi_merge="keep originals, reject IoU >= 0.5, center in fixed slot",
            labels="A risk+intervention, B intervention, insufficient excluded",
            abstain="explicit unknown, separate decided and all evaluable",
            unit="frame",
            strata=["natural", "diagnostic"],
            orientation_veto=False,
        ),
        sha={p.name: s for p, s in MODELS.items()},
        batches=[kor["batch"], kutu["batch"], klip["batch"], first["batch"]],
        plan=sha(d / "plan.json"),
        batch_before_export=ref["snapshot_sha256"],
        frozen=datetime.now(timezone.utc).isoformat(),
        proof=proof,
    )
    write(d / "ilk.json", cfg)
    for f in ["plan.json", "ilk.json"]:
        (d / f).chmod(0o400)
    return cfg


if __name__ == "__main__":
    os.umask(0o077)
    loc = Path(sys.argv[1]) if len(sys.argv) > 1 else D
    snap = seal(loc)
    print(
        len(snap["proof"]),
        "dosya",
        len(read(loc / "plan.json")["rows"]),
        "sahne",
        sha(loc / "ilk.json"),
    )
