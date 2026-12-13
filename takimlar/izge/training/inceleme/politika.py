"""Deney ayarları ve gömülü yeniden oynatma için bağımsız son işleme."""

from merkez import decode, iou


def apply_nms(boxes, limit):
    out = []
    for b in sorted(boxes, key=lambda q: -q[-1]):
        if all(iou(b[:4], x[:4]) <= limit for x in out):
            out.append(b)
    return out


def project(boxes, tr):
    x, y, w, h = tr
    out = []
    for x1, y1, x2, y2, p in boxes:
        a, b = sorted((x + w * x1, x + w * x2))
        out.append([max(0.0, a), max(0.0, y + h * y1), min(1.0, b), min(1.0, y + h * y2), p])
    return out


def fuse(y, c, config):
    out = []
    for b in y:
        u = b
        if config.get("weighted"):
            reference = max(c, key=lambda v: iou(b[:4], v[:4]), default=None)
            if reference and iou(b[:4], reference[:4]) >= 0.5:
                u = [0.65 * a + 0.35 * z for a, z in zip(b[:4], reference[:4])] + [b[4]]
        out.append(u)
    out.extend(v for v in c if all(iou(v[:4], z[:4]) < config["join"] for z in y))
    return out


def predict(views, config, wide):
    ys, cs = [], []
    use = config["views"] if wide or not config.get("wide_only") else ["full"]
    for name in use:
        v = views[name]
        tr = v["tr"]
        if name == "full" or not config.get("center_only"):
            ys += project([b for b in v["y"] if b[-1] >= config["ys"]], tr)
        if name == "full" or not config.get("ti_only"):
            cs += project([[*b, s] for s, *b in decode(v["grid"], config["cs"])], tr)
    y = apply_nms(ys, config["nms"])
    c = apply_nms(cs, 0.5) if len(use) > 1 else cs
    return fuse(y, c, config)


def policy(**options):
    return dict(dict(ys=0.4, cs=0.35, nms=0.65, join=0.5, views=["full"]), **options)


def trials():
    return {
        "baseline": policy(),
        "s_30": policy(ys=0.30),
        "s_35": policy(ys=0.35),
        "m_25": policy(cs=0.25),
        "m_20": policy(cs=0.20),
        "m_45": policy(cs=0.45),
        "both_30_25": policy(ys=0.30, cs=0.25),
        "join_40": policy(join=0.40),
        "join_60": policy(join=0.60),
        "nms_45": policy(nms=0.45),
        "nms_55": policy(nms=0.55),
        "nms_75": policy(nms=0.75),
        "weighted": policy(weighted=True),
        "m_flip": policy(views=["full", "flip"], center_only=True),
        "m_scale": policy(views=["full", "roi"], center_only=True),
        "tile": policy(views=["tile0", "tile1"]),
        "wide_tile": policy(views=["full", "tile0", "tile1"], wide_only=True, ti_only=True),
        "scale": policy(views=["full", "roi"]),
        "roi": policy(views=["roi"]),
        "clahe": policy(views=["clahe"]),
        "flip": policy(views=["full", "flip"]),
        "s_20_host": policy(ys=0.20),
        "s_10_host": policy(ys=0.10),
    }
