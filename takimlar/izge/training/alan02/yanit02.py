"""Yalnız mühürlenmiş tahminleri kullanarak tur 2 yanıtı için koşullu ve tüm paydalı karşılaştırma."""

from pathlib import Path
import argparse
from datetime import datetime, timezone
from collections import Counter
import os
from dondur import verify_labels, read, check, sha, LABELS
from ikinci import canonical, ingest
from sabitle02 import U, D, X, verify, RULES
from insan import TASKS, evaluate, ratio, compare
from ortak01 import table, write
from komsuluk import projection


def preflight(d):
    cfg = verify(d)
    locked = read(d / "kilit.json")
    check(
        locked["inputs"] == sha(d / "ilk.json") and cfg["plan"] == sha(d / "plan.json"),
        "Plan mührü",
    )
    check(
        locked["code"]
        == canonical(
            {p.name: sha(p) for p in [X / "alan_motor.py", X / "sabitle02.py"]}
        ),
        "Kaynak mührü",
    )
    ids = read(d / "plan.json")["rows"]
    check(set(ids) == set(locked["predictions"]), "Tahmin kapsamı")
    for k, v in locked["predictions"].items():
        check(sha(d / "pred" / (k + ".json")) == v, "Tahmin değişmiş")
    return locked


def get_labels(d, path):
    reg = read(d / "an" / U / "anahtar/kor.json")
    check(
        canonical(reg["entries"])[:16] == reg["batch"]
        and sha(U / "anahtar/kor.json") == sha(d / "an" / U / "anahtar/kor.json"),
        "İlk eşleme",
    )
    return verify_labels(read(path), reg["batch"], reg["entries"])


def signals(v, group):
    prior = group[v["uid"]]
    check(v["targets"] == [prior["positions"]], "Komşuluk bağlantısı")
    result = {}
    for meth, source in (("ogretmen", "teacher"), ("kayit", "edge")):
        boxes = prior["frozen"]["proxy" if source == "teacher" else "hybrid"]
        pred = projection(
            [b[1:] if source == "teacher" else b[:4] for b in boxes], v["targets"][0]
        )
        check(pred == prior[source], "İlk kural değişti")
        result[meth] = pred["flag"]
    for k, m in v["methods"].items():
        pred = projection([b[:4] for b in m["boxes"]], v["targets"][0])
        check(pred == m["signals"][0], "Projeksiyon değişti")
        result[k] = pred["flag"]
    return result


def calculate(rows, output):
    tab = []
    details = {}
    for arm in ("natural", "diagnostic"):
        sample = [v for v in rows if v["arm"] == arm]
        check(len(sample) == len(set(v["uid"] for v in sample)) == 24, "Alt grup")
        for c in ["all"] + sorted(set(v["channel"] for v in sample)):
            group = [v for v in sample if c == "all" or v["channel"] == c]
            y = {v["uid"]: v["human"] for v in group}
            for key in ("ogretmen", "kayit", *RULES):
                p = {v["uid"]: v[key] for v in group}
                for t, pos in TASKS.items():
                    ans = evaluate(y, p, pos)
                    n = sum(l != "insufficient" for l in y.values())
                    freq = Counter(y.values())
                    tp, fp, tn, fn, up, un = (
                        ans[k]
                        for k in (
                            "tp",
                            "fp",
                            "tn",
                            "fn",
                            "abstain_positive",
                            "abstain_negative",
                        )
                    )
                    details["/".join([arm, c, key, t])] = ans
                    tab.append(
                        dict(
                            arm=arm,
                            channel=c,
                            method=key,
                            target=t,
                            **{l: freq[l] for l in LABELS},
                            assessed=n,
                            decided=n - up - un,
                            positive=tp + fn + up,
                            negative=tn + fp + un,
                            candidate=tp + fp,
                            tp=tp,
                            fp=fp,
                            tn=tn,
                            fn=fn,
                            unknown_pos=up,
                            unknown_neg=un,
                            missed_including_unknown=fn + up,
                            coverage=ans["decision_coverage"]["rate"],
                            coverage95=ans["decision_coverage"]["wilson95"],
                            observed_positive_yield=ans["candidate_among_positive"][
                                "rate"
                            ],
                            yield95=ans["candidate_among_positive"]["wilson95"],
                            negative_mark_rate=ans["candidate_among_negative"]["rate"],
                            negative95=ans["candidate_among_negative"]["wilson95"],
                            matrix_with_unknown=[[tn, fp, un], [fn, tp, up]],
                            decided_matrix=[[tn, fp], [fn, tp]],
                        )
                    )
    table(output / "gruplar.csv", tab)
    table(output / "kararlar.csv", rows)
    write(output / "araliklar.json", details)
    for a in ("natural", "diagnostic"):
        for t in ("A", "B"):
            print(
                a,
                t,
                [
                    (
                        r["method"],
                        r["tp"],
                        r["fn"],
                        r["unknown_pos"],
                        r["fp"],
                        r["unknown_neg"],
                    )
                    for r in tab
                    if r["channel"] == "all"
                    and r["target"] == t
                    and r["arm"] == a
                    and r["method"]
                    in ["ogretmen", "kayit", "A0", "A1", "A2", "A3", "A4-1", "A5"]
                ],
            )


def run(d, path, out, second=None):
    locked = preflight(d)
    group = read(d / "an" / U / "anahtar/kor.json")["entries"]
    init = []
    for uid, v in sorted(group.items()):
        x = read(d / "pred" / (uid + ".json"))
        preds = signals(dict(x, uid=uid), group)
        init.append(
            dict(
                uid=uid,
                arm=v["arm"],
                channel=v["channel"],
                size=len(v["positions"]),
                **preds,
            )
        )
    out.mkdir(parents=True, exist_ok=False)
    note = dict(
        batch=read(U / "anahtar/kor.json")["batch"],
        prediction_seal=sha(d / "kilit.json"),
        predictions_utc=locked["utc"],
        evaluation_code=sha(Path(__file__)),
        prejoin=canonical(init),
        checked=datetime.now(timezone.utc).isoformat(),
        reviewers=1 if second is None else 2,
    )
    write(out / "oncesi.json", note)
    labels = get_labels(d, path)
    ingest(U, path, out / "ilk-yontem.json", second)
    note.update(
        export_sha=sha(path),
        unique=len(labels),
        results="pre-existing response; new methods frozen before opening",
    )
    if second:
        check(sha(path) != sha(second), "Aynı yanıtı iki kez kullanmayın")
        y2 = get_labels(d, second)
        for arm in ["natural", "diagnostic"]:
            keys = [k for k, v in group.items() if v["arm"] == arm]
            note[arm] = compare({k: labels[k] for k in keys}, {k: y2[k] for k in keys})
    write(out / "sonrasi.json", note)
    for row in init:
        row["human"] = labels[row["uid"]]
    for arm in ("natural", "diagnostic"):
        print(arm, dict(Counter(v["human"] for v in init if v["arm"] == arm)))
    calculate(init, out)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("response", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=D)
    p.add_argument("--second", type=Path)
    a = p.parse_args()
    run(a.root, a.response, a.dest, a.second)
