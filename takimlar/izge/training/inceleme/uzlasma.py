"""İki yönlü merkez ağı, farklı güvenilirlikte tek ve çift öneriler."""

from merkez import decode
from politika import apply_nms, fuse, project, policy
from tespit import pairs


def centers(v, threshold):
    return project([[*b, s] for s, *b in decode(v["grid"], threshold)], v["tr"])


def vote(views, config, wide):
    y = apply_nms([b for b in views["full"]["y"] if b[4] >= config["ys"]], config["nms"])
    if config.get("wide_only") and not wide:
        return fuse(y, centers(views["full"], 0.35), config)
    a, b = [centers(views[k], config["cs"]) for k in ("full", "flip")]
    found = pairs([[s, *v] for *v, s in a], [[s, *v] for *v, s in b], 0.45)
    keep = []
    for i, j, _ in found:
        p, q = a[i], b[j]
        keep.append([0.5 * (x + z) for x, z in zip(p[:4], q[:4])] + [max(p[4], q[4])])
    for src, used in [(a, {i for i, _, _ in found}), (b, {j for _, j, _ in found})]:
        keep.extend(v for i, v in enumerate(src) if i not in used and v[4] >= config["single"])
    return fuse(y, apply_nms(keep, 0.50), config)


def configs():
    opts = dict(nms=0.5, weighted=True, views=["full", "flip"], center_only=True)
    return {
        "flip_union": policy(cs=0.35, single=0.35, **opts),
        "support": policy(cs=0.25, single=0.40, **opts),
        "strict": policy(cs=0.30, single=0.40, **opts),
        "recall": policy(cs=0.25, single=0.35, **opts),
        "wide_support": policy(cs=0.25, single=0.40, wide_only=True, **opts),
        "wide_recall": policy(cs=0.25, single=0.35, wide_only=True, **opts),
        "single": policy(weighted=True, nms=0.5),
    }
