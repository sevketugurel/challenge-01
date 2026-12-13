"""Gözlem akışını zaman sırasıyla tekrar et. Öğretmen kutularını yalnız ölçümde kullan."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
import os

from dondur import read, sha, check
from komsuluk import distance, center
from merkez import iou
from ortak01 import write, table
from zaman import prefix, Esikler, size
from zaman_olc import signature


SIGNALS = ["repeated_up", "repeated_left", "high_low_net", "abrupt_quiet", "less_space"]
METHODS = ["before", "after", "tracked", "one", "chain", "flexible", "guarded"]
CONFOUNDERS = [
    "feeding",
    "grooming",
    "ordinary_lying_down",
    "ordinary_rising",
    "neighbor",
    "human",
    "vibration",
    "illumination_ir_transition",
    "occlusion",
]


def series(items, outputs):
    valid = [j for j, x in enumerate(items) if x is not None]
    positive = [j for j, x in enumerate(items) if x]
    runs = [
        j
        for j in positive
        if not j or not items[j - 1] or outputs[j]["epoch"] != outputs[j - 1]["epoch"]
    ]
    return dict(
        evaluable=len(valid),
        unknown=len(items) - len(valid),
        positive=len(positive),
        runs=len(runs),
    )


def teacher_ok(pair, ref):
    return len(pair) == len(ref) == 2 and all(
        iou(a, b) >= 0.5 for a, b in zip(pair, ref)
    )


def comparison(src, outputs, tag):
    signals = [o["observed"][tag] for o in outputs]
    added = []
    concordance = 0
    checked = 0
    for r, o, v in zip(src, outputs, signals):
        current = o["additions"].get(tag, o["track"]) if v is not None else []
        proxy = r["teacher"]
        if current:
            checked += int(bool(proxy))
            concordance += int(teacher_ok(current, proxy))
        if current and not r["pair"]:
            added.append(dict(has_ref=bool(proxy), matches=teacher_ok(current, proxy)))
    return dict(
        variant=tag,
        observed=sum(k is not None for k in signals),
        unknown=signals.count(None),
        positive=signals.count(True),
        notices=sum(bool(z["notices"][tag]) for z in outputs),
        checked_with_teacher=checked,
        matches_teacher=concordance,
        added=len(added),
        added_agree=sum(i["matches"] for i in added),
        added_disagree=sum(i["has_ref"] and not i["matches"] for i in added),
        added_no_ref=sum(not i["has_ref"] for i in added),
    )


def inspect_failures(rows, targets):
    failures = Counter()
    for a, b in zip(rows, rows[1:]):
        if b["pair"]:
            continue
        available = [any(distance(d, t) <= 1 for d in b["det"]) for t in targets]
        failures["presence_" + "".join(str(int(i)) for i in available)] += 1
        prev = a["pair"]
        if not prev:
            continue
        failures["observed_to_missing"] += 1
        choices = [
            [
                d
                for d in b["det"]
                if iou(d, v) >= 0.5 and iou(d, v) > iou(d, prev[1 - i])
            ]
            for i, v in enumerate(prev)
        ]
        if all(len(s) == 1 for s in choices):
            failures["two_current_proposals"] += 1
            out = [distance(s[0], t) > 1 for s, t in zip(choices, targets)]
            failures["outside_" + "".join(str(int(i)) for i in out)] += 1
        elif sorted(map(len, choices)) == [0, 1]:
            ix = 0 if not choices[0] else 1
            failures[
                "no_motion" if b["flow"][ix] is None else "motion_no_recovery"
            ] += 1
        else:
            failures["ambiguous"] += 1
    return failures


def directions(rows, out, cfg):
    """Kutu merkezinin tek adım kaymasını aynı aralıkta medyan akışla karşılaştır."""
    result = []
    for role in (0, 1):
        totals = {
            name: dict(samples=0, observed=0, sign=0, aligned_01=0)
            for name in ("left", "up")
        }
        both = 0
        for k, (a, b) in enumerate(zip(rows, rows[1:]), 1):
            if out[k]["epoch"] is None or out[k]["epoch"] != out[k - 1]["epoch"]:
                continue
            u, v = a["pair"][role], b["pair"][role]
            scale = size(u)
            dx = (center(v)[0] - center(u)[0]) * 640 / scale
            dy = (center(v)[1] - center(u)[1]) * 360 / scale
            dh = (v[3] - v[1] - u[3] + u[1]) * 360 / scale
            f = b["flow"][role]
            flags = {
                "left": dx < -cfg.directional,
                "up": dy < -cfg.directional and dh >= cfg.directional,
            }
            for name, value in flags.items():
                if not value:
                    continue
                c = totals[name]
                c["samples"] += 1
                if f:
                    d = (f["dx"] * 640 if name == "left" else f["dy"] * 360) / scale
                    c["observed"] += 1
                    c["sign"] += int(d < 0)
                    c["aligned_01"] += int(d < -0.01)
            r = out[k]["roles"][role]
            both += int(bool(r["repeated_up"] and r["repeated_left"]))
        result.append(dict(role=role, cooccurring_windows=both, **totals))
    return result


def counts(rows, out):
    signals = {
        key: series([o[key] for o in out], out)
        for key in ("compression", "orientation")
    }
    for j in (0, 1):
        for key in SIGNALS:
            sig = [o["roles"][j][key] for o in out]
            report = series(sig, out)
            report["positive_with_lying_estimate"] = sum(
                r["features"][j]["p"] >= 0.5 for r, v in zip(rows, sig) if v
            )
            report["positive_with_high_motion"] = sum(
                bool(v) and bool(g["roles"][j]["high_low_net"])
                for v, g in zip(sig, out)
            )
            signals[key + "_" + str(j)] = report
    return signals


def freeze_clips(base, dest, rows, out, cfg):
    clips = read(base / "hareket/gizli.json")
    results = {}
    for ident, q in clips["entries"].items():
        indices = [i for i, r in enumerate(rows) if q["t"] <= r["t"] <= q["end"]]
        check(
            indices
            and rows[indices[0]]["index"] == q["first"]
            and rows[indices[-1]]["index"] == q["last"],
            "Kesit aralığı",
        )
        roles = [out[i]["roles"][q["role"]] for i in indices]
        results[ident] = dict(
            observations=len(indices),
            visible=sum(bool(rows[i]["pair"]) for i in indices),
            samples={
                key: series([r[key] for r in roles], [out[i] for i in indices])
                for key in SIGNALS
            },
            end={k: v for k, v in roles[-1].items()},
            orientation=out[indices[-1]]["orientation"],
            compression=out[indices[-1]]["compression"],
            role=q["role"],
        )
    frozen = dict(
        batch=clips["batch"],
        config=asdict(cfg),
        predictions=results,
        labels_available=False,
        retrospective_sample=True,
    )
    out_path = dest / "klip_sabit.json"
    if out_path.exists():
        check(read(out_path) == frozen, "Farklı deney, özgün klip kaydını koruyun")
    else:
        write(out_path, frozen)
        out_path.chmod(0o400)
    return dict(
        total=len(results),
        sha=sha(out_path),
        complete_pair_last=sum(i["end"]["net"] is not None for i in results.values()),
        observed_motion_last=sum(
            i["end"]["high_low_net"] is not None for i in results.values()
        ),
        observed_motion_any=sum(
            bool(i["samples"]["high_low_net"]["evaluable"]) for i in results.values()
        ),
        positive_motion_last=sum(
            i["end"]["high_low_net"] is True for i in results.values()
        ),
        human_labels=0,
        frames=sum(r["frames"] for r in clips["entries"].values()),
    )


def run(base, dest, report):
    src = read(dest / "akis.json")
    rows = src["rows"]
    targets = src["targets"]
    check(len(rows) == 813, "Kayıt uzunluğu")
    original = read(base / "bolge/sinyal.json")
    for r, v in zip(rows, original.values()):
        r["pair_before"] = [v["boxes"][j][:4] for j in v["before"]["ids"]]
    # Öğretmen ve ölçüm alanları akış nesnesine aktarılmaz.
    data = [
        {k: v for k, v in r.items() if k not in ("teacher", "pair_before")}
        for r in rows
    ]
    cfg = Esikler()
    out = list(prefix(data, targets, cfg=cfg))
    clips = freeze_clips(base, dest, rows, out, cfg)
    sweep = []
    for m in (0, 0.05, 0.1, 0.2):
        a = (
            out
            if m == cfg.margin
            else list(prefix(data, targets, cfg=replace(cfg, margin=m)))
        )
        for tag in METHODS if m == cfg.margin else ("one", "chain", "flexible"):
            record = comparison(rows, a, tag)
            sweep.append(dict(margin=m, **record))
    table(report / "zaman_esleme.csv", sweep)
    raw = []

    def code(v):
        return "?" if v is None else str(int(v))

    for k, (row, o) in enumerate(zip(rows, out), 1):
        line = dict(
            id=k,
            **{n: code(o["observed"][n]) for n in METHODS},
            notifications="".join(str(int(bool(o["notices"][n]))) for n in METHODS),
            teacher=int(bool(row["teacher"])),
            after_match=int(teacher_ok(row["pair"], row["teacher"])),
            one_match=int(teacher_ok(o["additions"]["one"], row["teacher"])),
            chain_match=int(teacher_ok(o["additions"]["chain"], row["teacher"])),
            switch=int(o["identity_change"]),
            lost=int(o["loss"]),
            recovered=int(o["recovery"]),
            compression=code(o["compression"]),
            orientation=code(o["orientation"]),
        )
        for j in (0, 1):
            line["signals_" + str(j)] = "".join(code(o["roles"][j][n]) for n in SIGNALS)
        raw.append(line)
    table(report / "zaman_seri.csv", raw)
    durations = [s["missing_seconds"] for s in out if s["recovery"]]
    sens = {}
    for net in (0.05, 0.1, 0.15):
        z = list(prefix(data, targets, cfg=replace(cfg, net=net)))
        sens[str(net)] = [
            series([o["roles"][j]["high_low_net"] for o in z], z) for j in (0, 1)
        ]
    # Önceki bir örneğin sonuçları akışın erken kesilmesiyle değişmemeli.
    horizons = [0, 1, 20, 111, 250, 405, 721, 811, 812]
    for idx in horizons:
        check(
            list(prefix(data, targets, horizon=data[idx]["t"])) == out[: idx + 1],
            "Ufuk ihlali",
        )
    summary = dict(
        scope="private_local_development",
        labels=None,
        confirmed_events=None,
        source=src["meta"],
        input_sha=sha(dest / "akis.json"),
        config=asdict(cfg),
        analysis_sha=sha(Path(__file__)),
        engine_sha=sha(Path(__file__).with_name("zaman.py")),
        observations=len(rows),
        seconds=rows[-1]["t"] - rows[0]["t"],
        slots_with_teacher=sum(bool(r["teacher"]) for r in rows),
        diagnostic=inspect_failures(rows, targets),
        features=counts(rows, out),
        directional_control=directions(rows, out, cfg),
        missing=dict(
            gaps=sum(o["gap"] for o in out),
            loss=sum(o["loss"] for o in out),
            recovered=len(durations),
            median=median(durations),
            identity_resets=sum(o["identity_change"] for o in out),
            unusable_background=sum(not r["quality"] for r in rows),
        ),
        net_sensitivity=sens,
        clip=clips,
        prefix_checks=len(horizons),
        methods=METHODS,
        signals=SIGNALS,
        confounder_truth={k: None for k in CONFOUNDERS},
        timestamps="relative_pts",
        series_sha=signature(raw),
    )
    write(report / "zaman_sayilar.json", summary)
    print(
        "Ufuk",
        len(horizons),
        "örnek",
        len(rows),
        "kesit",
        clips["total"],
        "gözlem eksildi",
        summary["missing"]["loss"],
    )
    for z in sweep:
        if z["margin"] == cfg.margin:
            print(z["variant"], z["observed"], z["notices"], z["matches_teacher"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    run(args.base, args.dest, args.report)
