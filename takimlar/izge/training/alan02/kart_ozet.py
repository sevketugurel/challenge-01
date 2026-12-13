"""Açık paket için yalnız sayısal ve anonim denetim dosyaları üret."""

import argparse
from pathlib import Path
import os
import json
import hashlib
import sys
import csv


def read(p):
    return json.loads(p.read_text())


def dump(p, d):
    with p.open("x") as output:
        json.dump(d, output, indent=2, ensure_ascii=False, allow_nan=False)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(p, rows):
    with p.open("x", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(ok):
    if not ok:
        raise ValueError("Açık prova özeti doğrulanamadı")


def report(h, previous):
    folder = h / "final/IZGE-ACIK-PROVA-02"
    dest = h / "rapor"
    dest.mkdir(parents=True, exist_ok=True)
    run = h / "son"
    sys.path.insert(0, str(folder.resolve()))
    from olcum01 import score, compare, paired

    sig = sha(folder / "SHA256SUMS")
    status = read(run / "durum.json")
    check(
        sig == status["bundle"] and status["backend"] == "host" and not status["failed"]
    )
    for entry in status["finished"].values():
        for fn, digest in entry["sha256"].items():
            check(sha(run / entry["folder"] / fn) == digest)
    compact = []
    timings = []
    extra = {}
    labels = {"A0": "base", "A1": "wide", "A2": "strict", "A3": "recall"}
    for key, phase in labels.items():
        d = run / (phase + "-flow-000")
        info = read(d / "summary.json")
        rows = [json.loads(x) for x in (d / "frames.jsonl").read_text().splitlines()]
        counts = info["counts"]
        check(
            info["hz"] == 2
            and info["complete"]
            and info["policy"] == ("wide_recall" if key == "A1" else phase)
        )
        check(info["model"]["ti_dsp_calls"] == 0)
        check(
            info["model"]["center_calls"]
            == counts["processed"] * (2 if key in ("A2", "A3") else 1)
        )
        check(sha(d / "frames.jsonl") == info["frames_sha"])
        for r in rows:
            if r["dropped"]:
                continue
            check(
                r["geometry"]["input"][:2] == [640, 360] and not r["geometry"]["wide"]
            )
            check(len(r["geometry"]["pose_patches"]) == r["boxes"])
        compact.append(
            dict(
                arm=key,
                planned=info["planned"],
                processed=counts["processed"],
                late=counts["late_after"],
                age_drift=info["age_drift_ms"],
                throughput=round(info["effective_fps"], 5),
                missed_slots=info["missed_slots"],
                dropped=sum(r["dropped"] for r in rows),
                decoded=counts["decoded"],
                peak_rss=info["peak_mib"],
                cpu_single_core=info["cpu_one_core_pct"],
                center_calls=info["model"]["center_calls"],
                boxes=counts["boxes"],
                **info["stages"]["e2e_ms"],
            )
        )
        for stage, metrics in {**info["stages"], **info["decoder_timing"]}.items():
            timings.append(dict(arm=key, stage=stage, **metrics))
        extra[key] = dict(summary=info, samples=rows)
    table(dest / "kart_akis.csv", compact)
    table(dest / "kart_sureler.csv", timings)
    dump(dest / "kart_ayrinti.json", extra)
    prev = previous / "kanit/tam"
    check(sha(prev / "open.json") == sha(folder / "open.json"))
    records = read(folder / "open.json")["val"]
    still = run / "recall-val-000"
    p = read(still / "pred.json")
    r = read(still / "report.json")
    check(score(records, **p) == r["total"] and compare(records, **p) == r["by_group"])
    check(r["engine"]["center_calls"] == 2 * len(records))
    check(all(s["views"] == ["full", "flip"] for s in r["geometry"].values()))
    check(sha(still / "pred.json") == sha(h / "kosu2/recall-val-000/pred.json"))
    pairs = {}
    old = {"A0": "base", "A1": "candidate", "A2": "strict"}
    for k, tag in old.items():
        ref = read(prev / ("mac-val-" + tag + "-kutular.json"))
        pairs[k] = dict(
            total=score(records, **ref),
            groups=compare(records, **ref),
            delta=paired(records, ref["pred"], p["pred"]),
        )
    dump(
        dest / "kart_A3.json",
        dict(
            total=r["total"],
            groups=r["by_group"],
            timing=r["timing"],
            engine=r["engine"],
            reference=pairs,
        ),
    )
    dump(
        dest / "kart_A3_tahmin.json",
        {
            f"V{i + 1:02d}": dict(
                geometry=r["geometry"][item["id"]],
                boxes=p["pred"][item["id"]],
                classes=p["classes"][item["id"]],
            )
            for i, item in enumerate(records)
        },
    )
    nodes = read(h / "yerlesim.json")
    check(
        nodes["backend"] == "host"
        and nodes["bundle"] == sig
        and nodes["model"]["ti_dsp_calls"] == 0
    )
    dump(dest / "kart_profil.json", nodes)
    dump(
        dest / "kart_ozetler.json",
        dict(
            archive=sha(folder.with_suffix(".zip")),
            manifest=sig,
            config=read(folder / "kart02.json"),
            results=status,
        ),
    )
    log = (h / "dogrulama.txt").read_text()
    for f in ("test", "kosu", "tekrar", "bes", "profil"):
        log += f + "\n" + (h / (f + ".log")).read_text()
    check(
        "Ran 6 tests" in log
        and "skipped" not in log
        and "OK" in log
        and log.count("Doğrulandı") == 5
        and "zaman exit=1 expected=1" in log
    )
    check("zaman dilimli oturum" in (h / "zaman.log").read_text())
    check(not (h / "yasak").exists())
    log += "Süresi geçmiş oturum çıkış 1 ile çalıştırma öncesi engellendi.\n"
    with (dest / "kart_test.txt").open("x") as out:
        out.write(log)
    print("Açık veri üç ağ, beş aşama, dört akış, tüm sayısal kontroller geçti.")


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("previous", type=Path)
    args = ap.parse_args()
    report(args.root, args.previous)
