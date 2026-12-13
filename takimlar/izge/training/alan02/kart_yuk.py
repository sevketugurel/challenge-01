"""Açık tuvalde bölgesel yük ölçümlerini sayısal olarak denetle ve özetle."""

from pathlib import Path
import csv
import json
import hashlib
import argparse
import os
import numpy as np


def verify(ok):
    if not ok:
        raise ValueError("A5 yük dosyasının tutarlılığı doğrulanamadı")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sample(a):
    return (
        [round(float(v), 4) for v in np.percentile(a, [50, 95, 99])]
        if a
        else [None] * 3
    )


def run(h):
    q = h / "final2/IZGE-ACIK-PROVA-02-A5"
    outputs = h / "bolge"
    dest = h / "rapor"
    dest.mkdir(exist_ok=True)
    status = json.loads((outputs / "durum.json").read_text())
    verify(
        status["bundle"] == sha(q / "SHA256SUMS")
        and status["backend"] == "host"
        and not status["failed"]
    )
    compact = []
    record = dict(
        archive=sha(q.with_suffix(".zip")),
        manifest=status["bundle"],
        setup=json.loads((q / "kart02.json").read_text()),
        streams=[],
    )
    for i in range(4):
        name = f"regional{i}-flow" if i else "density-base"
        entry = status["finished"][name]
        d = outputs / entry["folder"]
        verify(all(sha(d / p) == s for p, s in entry["sha256"].items()))
        result = json.loads((d / "summary.json").read_text())
        c = result["counts"]
        verify(result["hz"] == 2 and result["planned"] == 40 and result["complete"])
        verify(len(result["synthetic_regions"]) == i)
        lines = [json.loads(s) for s in (d / "frames.jsonl").read_text().splitlines()]
        verify(len(lines) == result["planned"] - result["missed_slots"])
        valid = [e for e in lines if not e["dropped"]]
        total = len(valid)
        verify(
            total == c["processed"]
            and all(v["geometry"]["input"][:2] == [640, 360] for v in valid)
        )
        extra = sum(v.get("regional_calls", 0) for v in valid)
        verify(extra == c.get("regional_calls", 0))
        verify(
            total + extra
            == result["model"]["detections"]
            == result["model"]["center_calls"]
        )
        verify(not result["model"]["ti_dsp_calls"])
        verify(c["late_after"] == sum(r["e2e_ms"] > 500 for r in valid))
        details = [item for e in valid for item in e.get("regional_details", [])]
        triggered = [t for t in details if t["triggered"]]
        verify(len(details) == i * total and len(triggered) == extra)
        verify(
            all(
                (t["state"] in ("missing", "middle_unresolved")) == t["triggered"]
                for t in details
            )
        )
        extra_times = [e["ms"] for e in triggered]
        wall = [e["e2e_ms"] for e in valid]
        compact.append(
            dict(
                regions=i,
                planned=result["planned"],
                processed=total,
                stale=c.get("stale_dropped", 0),
                missed_slots=result["missed_slots"],
                late=c["late_after"],
                on_time=total - c["late_after"],
                checks=len(details),
                extra=extra,
                skipped=len(details) - extra,
                extra_boxes=c.get("regional_added", 0),
                detector_calls=total + extra,
                wall_p50=sample(wall)[0],
                wall_p95=sample(wall)[1],
                wall_p99=sample(wall)[2],
                extra_p50=sample(extra_times)[0],
                extra_p95=sample(extra_times)[1],
                hz=round(result["effective_fps"], 4),
                rss=result["peak_mib"],
                age_drift=result["age_drift_ms"],
            )
        )
        # Ölçülen gerçek girdi ve sanal kırpım boyutları, anonim sayaçlar.
        record["streams"].append(
            dict(
                summary=result,
                samples=[
                    dict(
                        index=e["index"],
                        pts=e["pts"],
                        dropped=e["dropped"],
                        e2e_ms=e.get("e2e_ms"),
                        age_ms=e["age_ms"],
                        added=e.get("regional_added"),
                        regions=e.get("regional_details", []),
                    )
                    for e in lines
                ],
            )
        )
    with (dest / "kart_bolge.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(compact[0]))
        writer.writeheader()
        writer.writerows(compact)
    with (dest / "kart_bolge.json").open("x") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
    log = (h / "a5-kod.txt").read_text()
    for name in ("kart_test", "kart_bolge_test", "deneme", "devam"):
        log += (h / ("a5-" + name + ".log")).read_text()
    verify(
        log.count("OK") == 2
        and log.count("Doğrulandı") == 4
        and "süre exit=1 expected=1" in log
    )
    verify(
        "zaman dilimli oturum" in (h / "a5-sure.log").read_text()
        and not (h / "engelli").exists()
    )
    with (dest / "kart_bolge_test.txt").open("x") as f:
        f.write(log)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    run(ap.parse_args().root)
