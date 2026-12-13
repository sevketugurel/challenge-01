"""Kör yanıtı sabit anonim kayıtla birleştirir. Test ve ikinci değerlendirici desteği."""

import argparse
import math
from collections import Counter
from pathlib import Path
import numpy as np
from dondur import read, verify_labels, LABELS, check, sha
from ortak01 import write, table, stats

TASKS = {"A": ("risk", "intervention"), "B": ("intervention",)}
NAMES = {
    "pair": "İkili",
    "triple": "Üçlü",
    "comparison": "Karşılaştırma",
    "perspective": "Perspektif",
}
CUES = {
    "static": lambda r: r["static"]["flag"],
    "full": lambda r: r["full"]["flag"],
    "yolo": lambda r: r["yolo"]["flag"],
    "zoom": lambda r: r["zoom"],
}
REASON = {
    "review": "İki kadrajda eşik ve poz kanıtı",
    "unstable_overlap": "Kadrajlar arası eşik uyuşmazlığı",
    "no_overlap": "İki kadrajda da geometrik koşul sağlanmadı",
}
TEXT = {True: "aday", False: "eşik altı", None: "belirsiz"}


def ratio(a, n):
    if not n:
        return dict(k=a, n=n, rate=None, wilson95=None)
    z = 1.95996398454
    r = a / n
    c = (r + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(r * (1 - r) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(
        k=a, n=n, rate=round(r, 6), wilson95=[round(max(0, c - d), 6), round(min(1, c + d), 6)]
    )


def contrast(a, b):
    from math import comb

    i, m = a["k"], a["n"]
    j, n = b["k"], b["n"]
    if not (m and n):
        return None

    def ways(q):
        return comb(m, q) * comb(n, i + j - q)

    p = sum(
        ways(q) for q in range(max(0, i + j - n), min(m, i + j) + 1) if ways(q) <= ways(i)
    ) / comb(m + n, i + j)
    return dict(delta=round(i / m - j / n, 6), fisher_two_sided=round(p, 6), a=a, b=b)


def evaluate(y, p, positive):
    check(
        set(y) == set(p) and all(v is None or type(v) is bool for v in p.values()), "Bozuk tahmin"
    )
    valid = [k for k, v in y.items() if v != "insufficient"]
    c = Counter((y[k] in positive, p[k]) for k in valid)
    tp, fp, tn, fn = c[True, True], c[False, True], c[False, False], c[True, False]
    ap, an = c[True, None], c[False, None]
    n = tp + fp + tn + fn
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    ba = (tp / (tp + fn) + tn / (tn + fp)) / 2 if tp + fn and tn + fp else None
    # Koşullu açıklayıcı yeniden örnekleme. Sıfır hücreli sınırlarda yapay dar aralık verme.
    bounds = None
    if min(tp, fn, tn, fp) > 0:
        gen = np.random.default_rng(123)
        a, b, d, e = gen.multinomial(n, np.array([tp, fp, tn, fn]) / n, 20000).T
        ok = (a + e > 0) & (d + b > 0)
        a, b, d, e = (x[ok] for x in (a, b, d, e))

        def q(u):
            return np.percentile(u, [2.5, 97.5]).round(5).tolist()

        bounds = dict(
            draws=int(ok.sum()),
            f1=q(2 * a / (2 * a + b + e)),
            balanced=q((a / (a + e) + d / (d + b)) / 2),
        )
    return dict(
        human_coverage=ratio(len(valid), len(y)),
        decision_coverage=ratio(n, len(valid)),
        excluded_insufficient=len(y) - len(valid),
        abstain_positive=ap,
        abstain_negative=an,
        candidate_among_positive=ratio(tp, tp + fn + ap),
        candidate_among_negative=ratio(fp, fp + tn + an),
        confusion_TN_FP_FN_TP=[[tn, fp], [fn, tp]],
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall_decided=ratio(tp, tp + fn),
        specificity_decided=ratio(tn, tn + fp),
        f1_decided=round(f1, 6) if f1 is not None else None,
        balanced_accuracy_decided=round(ba, 6) if ba is not None else None,
        bootstrap_descriptive=bounds,
    )


def compare(y, z):
    check(set(y) == set(z), "İkinci değerlendirici kimlikleri")
    tally = Counter((v, z[k]) for k, v in y.items())
    n = len(y)
    agree = sum(tally[v, v] for v in LABELS)
    expected = sum(Counter(y.values())[v] * Counter(z.values())[v] for v in LABELS)
    return dict(
        agreement=ratio(agree, n),
        kappa=(n * agree - expected) / (n * n - expected) if n * n > expected else None,
        labels=LABELS,
        table=[[tally[v, w] for w in LABELS] for v in LABELS],
        differences={k: [v, z[k]] for k, v in y.items() if v != z[k]},
    )


def distribution(ys, features, records):
    summary = []
    for scope in ("all", "L", "R"):
        ids = [k for k in ys if scope == "all" or records[k]["side"] == scope]
        for name in sorted(set().union(*(set(x) for x in features.values()))):
            a = {k: features[k].get(name) for k in ids}
            pos = [v for k, v in a.items() if ys[k] in TASKS["A"] and v is not None]
            neg = [v for k, v in a.items() if ys[k] == "normal" and v is not None]
            delta = None
            if pos and neg:
                delta = round(float(np.median(pos) - np.median(neg)), 5)
            for category in [*LABELS, "A+"]:
                values = [
                    v
                    for k, v in a.items()
                    if (ys[k] in TASKS["A"] if category == "A+" else ys[k] == category)
                ]
                summary.append(
                    dict(
                        scope=scope,
                        feature=name,
                        label=category,
                        **stats(values),
                        delta_A_normal=delta,
                    )
                )
    return summary


def agree_text(v, y):
    if y == "insufficient":
        return "değerlendirme dışı"
    if v is None:
        return "çekimser"
    return "uyumlu" if v == (y in TASKS["A"]) else "uyuşmuyor"


def explanation(rec, y):
    f = rec["static"]["flag"]
    if y == "insufficient":
        return "Kişi de karar veremedi. Başarım paydasının dışında."
    if f is None:
        return "Geniş ve dar kırpım eşik kararını değiştirdi."
    if f and y == "normal":
        return "İzdüşüm ve eklem desteği normal örnekte de var."
    if not f and y in TASKS["A"]:
        return "İnsan kaygısı iki kadrajda da geometrik eşik altında."
    return "İnsanla aday düzeyinde uyum. Fiziksel sonuç bilinmiyor."


def cases(rec, ys, feat, ctx):
    texts = [
        "# Ayrıntılı örnekler",
        "",
        "Aşağıdaki karşılaştırma aynı bölgenin geniş ve dar görünümünü kullanır. Kutular D-FINE ve RT-DETR uzlaşı önerileridir. Eşleşme, tam kare hibrit çıktısıyla 0,50 IoU sınırında bire bir hesaplandı. Sıra yukarıdan aşağıdır. Hedef vekili ikinci kutudur. İnsan yalnız bölgeyi etiketledi. Kutunun ilgili hayvanı temsil edip etmediği, tüm hayvanların bulunması, duruş doğruluğu, fiziksel ayrılma ve örtülme derecesi her örnekte bilinmiyor.",
        "",
        f"Her kaynak tek kare. Üç geliştirme videosunun {ctx['sampled_video_frames']} küçük örneği içinde birebir eşleşme sayısı {ctx['identical_thumbnails']}. Arşivde güvenilir saat yok. Her vaka için önceki ve sonraki durum, süre ve zaman kuralının etkisi bilinmiyor. Tek kare işlenirken zaman kuralı çalıştırılmadı. Sonradan hesaplanan duruş çıktısı ilk kararı etkilemedi.",
        "",
    ]
    for label in ["intervention", "risk", "insufficient"]:
        for uid, r in rec.items():
            if ys[uid] != label:
                continue
            s = r["static"]
            triple = r["side"] == "R"
            f = r["full"]
            hits = [i + 1 for i in r["full_aligned_with_wide"]]
            n = len(r["wide"]["boxes"])
            cause = REASON[s["state"]]
            if s["flag"]:
                cause += ". " + (
                    "Orta baş iki kadrajda desteklendi"
                    if triple
                    else f"Alt baş ve {len(s['foot_index'])} ortak üst ayak noktası desteklendi"
                )
            detail = (
                f"Komşu payları {r['wide']['shares']} ve {r['tight']['shares']}, iki payın her biri ≥0,08 ve birleşim ≥0,50 olmalı."
                if triple
                else f"Yatay paylar {r['wide']['horizontal']} ve {r['tight']['horizontal']}. Yatay sınır 0,50, ortak alan sınırı 0,15."
            )
            full = "Konum dizisi tamamlanamadı. Ölçüm eksik."
            if f["flag"] is not None:
                full = (
                    f"Konum dizisi oluştu. İzdüşüm {f['score']}. "
                    + (f"Paylar {f['shares']}. " if triple else "")
                    + ("İnceleme işareti üretildi." if f["flag"] else "Geometri koşulu sağlanmadı.")
                )
            if label == "insufficient":
                full += " Belirsizlik insan yanıtıyla uyumlu olsa da doğruluk hesabına katılmaz."
            t = feat[uid]
            texts.extend(
                [
                    f"## {uid} · {label} · {NAMES[r['group']]}",
                    "",
                    f"- İki kadrajda {n} kutuluk dizinin en düşük tekrarlanma IoU değeri {t['min_box_repeat_iou']:.3f}. Hedef için hibrit eşleşme {'var' if 2 in hits else 'yok'}. Eşleşen konumlar {hits} ({len(hits)}/{n}). Her kutunun en yakın hibrit IoU değeri {r['full_max_iou_to_wide']}.",
                    f"- Tarama {TEXT[s['flag']]}. {cause}. Geniş ve dar izdüşüm {s['coverage']}. {detail}",
                    f"- Tam kare hibrit {TEXT[f['flag']]}. {full}",
                    f"- Sonraki analizde hedefin yatıyor çıktısı {t['posthoc_lying']:.3f} ve {t['posthoc_tight_lying']:.3f}. Maskelerin en büyük kesişim IoU değeri {t['mask_max_iou']:.3f}. En düşük maske tekrarı {t['mask_min_repeat_iou']:.3f}.",
                    f"- {explanation(r, label)}",
                    "",
                ]
            )
    return "\n".join(texts)


def run(root, dest, second=None):
    fixed = read(root / "sabit.json")
    r = fixed["predictions"]
    check(
        sha(root / "yanit.json")
        == read(root / "yontem.json")["original_inputs_sha256"]["yanit.json"],
        "Yanıt kopyası",
    )
    y = verify_labels(read(root / "yanit.json"), fixed["batch"], r)
    feats = read(root / "olcum.json")
    ctx = read(root / "baglam.json")
    check(set(feats) == set(r) == set(ctx["cases"]), "Eksik örnek")
    measures = {
        k: {
            task: evaluate(y, {i: fn(x) for i, x in r.items()}, labels)
            for task, labels in TASKS.items()
        }
        for k, fn in CUES.items()
    }
    if second:
        z = verify_labels(read(second), fixed["batch"], r)
        measures["agreement"] = compare(y, z)
    groups = []
    for g in NAMES:
        sub = [y[k] for k, x in r.items() if x["group"] == g]
        groups.append(dict(group=g, **{k: sub.count(k) for k in LABELS}, n=len(sub)))
    results = {}
    for filt in ("all", "without_prior", "systematic_source"):
        group = {}
        for tag, types in {
            "candidates": ["pair", "triple"],
            "controls": ["comparison", "perspective"],
            **{k: [k] for k in NAMES},
        }.items():
            k = [
                i
                for i, x in r.items()
                if x["group"] in types
                and y[i] != "insufficient"
                and (filt != "without_prior" or not x["priority"])
                and (filt != "systematic_source" or x["pool"] == "arsiv")
            ]
            group[tag] = ratio(sum(y[j] in TASKS["A"] for j in k), len(k))
        results[filt] = dict(
            groups=group,
            all_controls=contrast(group["candidates"], group["controls"]),
            clear_controls=contrast(group["candidates"], group["comparison"]),
            triple_pair=contrast(group["triple"], group["pair"]),
        )
    output = []
    mapping = []
    for uid, v in r.items():
        s = v["static"]
        z = v["full"]
        human = y[uid]
        annot = feats[uid]
        item = dict(
            blind_id=uid,
            selection=v["group"],
            source=v["pool"],
            original_category=v["original_category"],
            side=v["side"],
            prior_example=v["priority"],
        )
        mapping.append(item)
        output.append(
            dict(
                **item,
                human=human,
                teacher_static=TEXT[s["flag"]],
                teacher_A=agree_text(s["flag"], human),
                reason=REASON[s["state"]],
                trigger=s["state"],
                risk_score=None,
                animals_confirmed=None,
                chosen_boxes=len(v["wide"]["boxes"]),
                box_confidence_min=annot["min_teacher_confidence"],
                visibility_gt=None,
                visibility_proxy_mask_iou=annot["mask_min_repeat_iou"],
                geometry_wide=s["coverage"][0],
                geometry_tight=s["coverage"][1],
                mask_max_iou=annot["mask_max_iou"],
                head_support=s["head"] if s["projected"] else None,
                foot_support=s["foot"],
                original_posture=None,
                posthoc_target_p_lying=annot["posthoc_lying"],
                posthoc_lying_all=ctx["cases"][uid]["posthoc_p_lying"]["wide"],
                full_frame_count=v["full_cows"],
                full_proxy_matches=len(v["full_aligned_with_wide"]),
                target_proxy_present=1 in v["full_aligned_with_wide"],
                full_signal=TEXT[z["flag"]],
                full_state=z["state"],
                full_projection=z["score"],
                full_A=agree_text(z["flag"], human),
                zoom=TEXT[v["zoom"]],
                temporal_alarm=None,
                explanation=explanation(v, human),
                source_frames=1,
            )
        )
    write(dest / "metrik.json", measures)
    table(dest / "grup.csv", groups)
    table(dest / "esleme.csv", mapping)
    table(dest / "inceleme24.csv", output)
    table(dest / "ozellikler.csv", distribution(y, feats, r))
    write(dest / "zenginlesme.json", results)
    (dest / "vakalar.md").write_text(cases(r, y, feats, ctx))
    for k in CUES:
        print(
            k,
            [
                (t, v["confusion_TN_FP_FN_TP"], v["abstain_positive"], v["abstain_negative"])
                for t, v in measures[k].items()
            ],
        )
    for filt, d in results.items():
        print(
            filt,
            [
                (a, v["k"], v["n"])
                for a, v in d["groups"].items()
                if a in ["candidates", "controls", "triple", "pair"]
            ],
            d["all_controls"]["fisher_two_sided"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--second", type=Path)
    a = p.parse_args()
    run(a.root, a.dest, a.second)
