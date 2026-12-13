"""Kişisel ortam yolları ve kutu kayıtları olmadan kart ölçümlerini özetle."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
import os
import re
from cikti import parse


def save(p, d):
    with p.open("x") as f:
        json.dump(d, f, indent=2, ensure_ascii=False, allow_nan=False)


def load(p):
    return json.loads(p.read_text())


def table(name, item):
    for idx, s in enumerate(item["streams"]):
        timings = s["timing_ms"]
        st = s["stats"]
        src = s["source"]

        def measure(stage, field="median"):
            return timings.get(stage, {}).get(field)

        yield dict(
            deney=name,
            akim=idx + 1,
            kopya_akim=int(item["duplicate_streams"]),
            hedef_hz=item["rate"],
            ortam_sn=s["media_s"],
            duvar_sn=s["wall_s"],
            duvar_fps=s["stream_fps"],
            medya_fps=s["media_fps"],
            cozulen=st["decoded"],
            islenen=st["selected"],
            gec=st.get("late_results", 0),
            atlanan=s["missing_samples"],
            kayip_kare=s["missing_source_frames"],
            ilk_kare_ms=st["first_wait_ms"],
            pts_medyan_ms=measure("pts_to_result"),
            pts_p95_ms=measure("pts_to_result", "p95"),
            pts_p99_ms=measure("pts_to_result", "p99"),
            kuyruk_son_ms=s["backlog_end_ms"],
            renk_ms=measure("to_bgr"),
            algilama_ms=measure("detector"),
            dsp_ms=measure("dsp"),
            merkez_ms=measure("cpu_detector"),
            kirpim_ms=measure("crop_pre"),
            durus_ms=measure("posture"),
            tum_hayvanlar_ms=measure("all_animals"),
            komsuluk_ms=measure("relations"),
            olay=len(s["events"]),
            cpu_yuzde_toplam=item["cpu_percent"],
            rss_mib_toplam=item["peak_mib"],
            dma=int(bool(src.get("dmabuf_import"))),
            yontem=item["variant"],
        )


def summarize(kart, dest):
    dest.mkdir(parents=True)
    summary = {}
    streams = []
    placements = []
    for filename in ("yerlesim-v2.log", "yerlesim-ek.log"):
        for line in (kart / filename).read_text().splitlines():
            name = line.split()[0].removesuffix(".log")
            if not re.fullmatch(r"[a-z][a-z0-9-]+", name) or name in summary:
                raise ValueError("Deney adı geçersiz")
            obj = (kart / (name + ".json")).read_text()
            d, pair = parse(line + "\nIZGE_RESULT " + obj)
            d.pop("pred", None)
            if "streams" in d:
                if d["origin"] != "public_images_hevc_replay":
                    raise ValueError("Yalnız açık oynatma")
                for stream in d["streams"]:
                    stream.pop("audit", None)
                    if any(e.get("verified") is not False for e in stream["events"]):
                        raise ValueError("Oynatmaya olay etiketi eklenemez")
                streams.extend(table(name, d))
            meta = d.get("detector", d.get("meta"))
            model = meta.get("first", meta)
            placements.append(
                dict(
                    experiment=name,
                    model=model["name"],
                    offloaded=int(pair[0]),
                    total=int(pair[1]),
                    cpu_nodes=int(pair[1]) - int(pair[0]),
                    subgraphs=model["subgraphs"],
                    profiled_calls=model["verified_calls"],
                )
            )
            summary[name] = d
    for key in (
        "merkez-test",
        "merkez-val",
        "merkez-test-durus",
        "det-test-durus",
        "s-test-durus",
        "h-test-durus",
    ):
        data = load(kart / (key + ".json"))
        data.pop("classes", None)
        data.pop("pred", None)
        summary[key] = data
    for name, rows in (("akim", streams), ("yerlesim", placements)):
        with (dest / (name + ".csv")).open("x", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    save(dest / "sureler.json", summary)
    decodes = [
        json.loads(line)
        for f in ("hw", "sw")
        for line in (kart / (f + ".jsonl")).read_text().splitlines()
    ]
    if any(d["frames"] != 540 or d["missing"] for d in decodes):
        raise ValueError("Çözme eksik")
    save(dest / "cozme.json", decodes)
    for k in ("cpu-olc", "ti-cpu-olc", "qdq-olc", "ti-qdq-olc"):
        report = load(kart / k / "olcum.json")
        if (
            report["providers"] != ["CPUExecutionProvider"]
            or report["metrics"]["n"] != 500
            or report["machine"] != "aarch64"
        ):
            raise ValueError("CPU ölçümü uyuşmuyor")
        save(dest / (k + ".json"), report)
    save(dest / "ortam.json", load(kart / "ortam.json"))
    print(
        "Model yerleşimi",
        dict(Counter(p["model"] for p in placements)),
        "Akış satırları",
        len(streams),
    )


if __name__ == "__main__":
    os.umask(0o077)
    ap = ArgumentParser()
    ap.add_argument("kart", type=Path)
    ap.add_argument("dest", type=Path)
    summarize(**vars(ap.parse_args()))
