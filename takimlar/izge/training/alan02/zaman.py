"""İki konum için nedensel süreklilik deneyi. Gözlenen izdüşüm fiziksel temas anlamına gelmez."""

from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite
from statistics import median

from akis import ilerle
from komsuluk import Komsuluk, center, projection
from merkez import iou


@dataclass(frozen=True)
class Esikler:
    gap: float = 2.6
    iou: float = 0.45
    high: float = 0.020
    low: float = 0.003
    abrupt: float = 0.04
    net: float = 0.10
    directional: float = 0.05
    compression: float = 0.50
    orientation: float = 35
    exposure_drop: float = 0.20
    margin: float = 0.10


def size(box):
    return hypot((box[2] - box[0]) * 640, (box[3] - box[1]) * 360)


def norm(x, y, scale):
    return hypot(x * 640, y * 360) / scale


def same(a, b, threshold):
    return len(a) == len(b) == 2 and all(
        iou(a[i], b[i]) >= threshold
        and iou(a[i], b[i]) > iou(a[i], b[1 - i])
        and iou(a[i], b[i]) > iou(a[1 - i], b[i])
        for i in (0, 1)
    )


def targets_with_margin(targets, margin):
    if not 0 <= margin <= 0.5:
        raise ValueError("Konum toleransı")
    return [(a, b, c * (1 + margin), d * (1 + margin)) for a, b, c, d in targets]


def follow(prev, detections, targets, margin):
    """İki güncel, benzersiz ve sıralı eşleşme gerekiyor. İzden hayali kutu üretmez."""
    if not prev:
        return []
    choices = [
        [b for b in detections if iou(b, v) >= 0.50 and iou(b, v) > iou(b, prev[1 - i])]
        for i, v in enumerate(prev)
    ]
    if any(len(c) != 1 for c in choices):
        return []
    pair = [c[0] for c in choices]
    if not same(prev, pair, 0.5):
        return []
    if projection(pair, targets_with_margin(targets, margin))["ids"] != [0, 1]:
        return []
    return pair


def recovery(last, row, targets, cfg):
    """En çok bir aralık. En az bir güncel kutu ve diğerinde yeterli akış zorunlu."""
    if row["pair"] or not last or not last["pair"] or not row["quality"]:
        return []
    if not 0 < row["t"] - last["t"] <= cfg.gap:
        return []
    prev = last["pair"]
    direct = row["det"]
    matched = [
        [b for b in direct if iou(b, v) >= 0.50 and iou(b, v) > iou(b, prev[1 - i])]
        for i, v in enumerate(prev)
    ]
    if sorted(map(len, matched)) != [0, 1]:
        return []
    j = 0 if not matched[0] else 1
    f = row["flow"][j]
    if not f or f["n"] < 6 or not f["complete"] or f["coherence"] < 0.60:
        return []
    if norm(f["dx"], f["dy"], size(prev[j])) > cfg.net:
        return []
    new = [v + s for v, s in zip(prev[j], [f["dx"], f["dy"]] * 2)]
    if min(new) < 0 or max(new) > 1 or any(iou(new, v) >= 0.45 for v in direct):
        return []
    boxes = [matched[1 - j][0]]
    boxes.insert(j, new)
    valid = projection(boxes, targets)
    return boxes if valid["ids"] == [0, 1] and same(prev, boxes, cfg.iou) else []


def bursts(bits):
    return sum(f and not a for a, f in zip([False] + bits, bits))


def angle(a, b):
    if a is None or b is None:
        return None
    return abs((a - b + 90) % 180 - 90)


def sustained(rows, key, threshold, duration):
    # Yalnız kesintisiz, kullanılabilir ve yeterli uzunlukta son pencere.
    for i in range(len(rows) - 1, -1, -1):
        if rows[-1]["t"] - rows[i]["t"] >= duration:
            x = [r[key] for r in rows[i:]]
            return None if None in x else all(t >= threshold for t in x)
    return None


def role_features(rows, j, cfg):
    out = dict(
        repeated_up=None,
        repeated_left=None,
        high_low_net=None,
        abrupt_quiet=None,
        less_space=None,
        net=None,
        bursts=None,
    )
    if len(rows) < 2:
        return out
    if rows[-1]["t"] - rows[0]["t"] >= 4:
        i = max(i for i, r in enumerate(rows) if rows[-1]["t"] - r["t"] >= 4)
        out["less_space"] = (
            rows[i]["features"][j]["space"] - rows[-1]["features"][j]["space"]
            >= cfg.exposure_drop
        )
    if rows[-1]["t"] - rows[1]["t"] >= 10:
        i = max(i for i, r in enumerate(rows) if rows[-1]["t"] - r["t"] >= 10)
        flow = [r["flow"][j] for r in rows[i:]]
        if i > 0 and all(flow):
            out["abrupt_quiet"] = flow[0]["rate"] >= cfg.abrupt and all(
                k["rate"] <= cfg.low for k in flow[1:]
            )
    if len(rows) < 11 or rows[-1]["t"] - rows[0]["t"] < 18:
        return out
    b = [r["pair"][j] for r in rows]
    centers = [center(x) for x in b]
    scale = median(size(x) for x in b)
    net = norm(centers[-1][0] - centers[0][0], centers[-1][1] - centers[0][1], scale)
    dx = [(v[0] - u[0]) * 640 / scale for u, v in zip(centers, centers[1:])]
    dy = [(v[1] - u[1]) * 360 / scale for u, v in zip(centers, centers[1:])]
    dh = [(v[3] - v[1] - (u[3] - u[1])) * 360 / scale for u, v in zip(b, b[1:])]
    # Tek yönlü kademeli kaymayı birden çok hareket kabul etme. Arada geri dönüş gerekir.
    previous_up = previous_left = False
    n_up = n_left = 0
    for x, y, h in zip(dx, dy, dh):
        if y < -cfg.directional and h >= cfg.directional and not previous_up:
            n_up += 1
            previous_up = True
        if y > cfg.directional * 0.5:
            previous_up = False
        if x < -cfg.directional and not previous_left:
            n_left += 1
            previous_left = True
        if x > cfg.directional * 0.5:
            previous_left = False
    out.update(net=round(net, 6), repeated_up=n_up >= 2, repeated_left=n_left >= 2)
    steps = [r["flow"][j] for r in rows[1:]]
    if all(steps):
        n = bursts([f["rate"] >= cfg.high for f in steps])
        out.update(bursts=n, high_low_net=n >= 2 and net < cfg.net)
    return out


class Akis:
    """Her kamera/kayıt/ikili için ayrı örnek. Eksik ölçüm, etkinliği doğrulamaz."""

    def __init__(self, targets, cfg=Esikler()):
        self.targets = targets
        self.cfg = cfg
        self.prev = None
        self.last_valid = False
        self.epoch = 0
        self.history = deque(maxlen=11)
        self.timers = Komsuluk(delay=10, max_gap=cfg.gap)
        self.prior = None
        self.prior_seen = None
        self.last_direct = None
        self.chain = []
        self.lost = None

    def update(self, row):
        t = row["t"]
        prev = self.prev
        cfg = self.cfg
        ilerle(prev["t"] if prev else None, t)
        gap = prev and t - prev["t"] > cfg.gap
        now = row["pair"]
        usable = bool(now) and row["quality"]
        valid_previous = bool(prev and prev["pair"] and prev["quality"] and not gap)
        identity_change = bool(
            valid_previous and usable and not same(prev["pair"], now, cfg.iou)
        )
        if not usable or not valid_previous or identity_change:
            self.history.clear()
            if usable:
                self.epoch += 1
        if usable:
            theta = angle(*(r["axis"] for r in row["features"]))
            self.history.append(
                {**row, "theta": theta, "over": projection(now, self.targets)["score"]}
            )
        history = list(self.history)
        strong = sustained(history, "over", cfg.compression, 10) if history else None
        orient = sustained(history, "theta", cfg.orientation, 6) if history else None
        roles = [role_features(history, j, cfg) for j in range(2)]
        loss = bool(self.last_valid and not usable and not gap)
        if gap:
            self.lost = None
        if loss:
            self.lost = t
        regained = bool(usable and self.lost is not None)
        duration = t - self.lost if regained else None
        if regained:
            self.lost = None

        bridge = recovery(prev, row, self.targets, cfg) if valid_previous else []
        tracked = now or bridge
        projected = projection(tracked, self.targets)["flag"]
        observed = dict(before=row["before"], after=row["after"], tracked=projected)
        targets = targets_with_margin(self.targets, cfg.margin)
        small = (
            follow(prev["pair"], row["det"], self.targets, cfg.margin)
            if not now and valid_previous and row["quality"]
            else []
        )
        if now:
            self.last_direct = t
        carry = (
            not now
            and not gap
            and row["quality"]
            and self.last_direct is not None
            and t - self.last_direct <= 10
        )
        more = follow(self.chain, row["det"], self.targets, cfg.margin) if carry else []
        self.chain = (now or more) if row["quality"] else []
        loose = projection(row["det"], targets)
        direct = row["after"]
        one = direct if now else projection(small, targets)["flag"]
        ten = direct if now else projection(more, targets)["flag"]
        observed.update(flexible=direct if now else loose["flag"], one=one, chain=ten)
        additions = dict(
            flexible=now or [row["det"][j] for j in loose["ids"]],
            one=now or small,
            chain=now or more,
        )
        notices = {}
        for variant, signal in observed.items():
            notices[variant] = self.timers.update("C", "S", variant, t, signal)
        # İz kopması veya eksik kanıt sürenin ilerlemesini keser.
        # Belirsizliği alarmların yeniden kurulması için kullanma.
        reliable = projected if tracked and row["quality"] else None
        if (
            reliable is not None
            and self.prior
            and t - self.prior_seen <= cfg.gap
            and not same(self.prior, tracked, cfg.iou)
        ):
            reliable = None
        if tracked:
            self.prior = tracked
            self.prior_seen = t
        observed["guarded"] = reliable
        notices["guarded"] = self.timers.update("C", "S", "guarded", t, reliable)
        self.prev = row
        self.last_valid = usable
        return dict(
            t=t,
            observed=observed,
            notices=notices,
            track=tracked,
            additions=additions,
            bridge=bool(bridge),
            gap=bool(gap),
            loss=loss,
            recovery=regained,
            missing_seconds=duration,
            epoch=self.epoch if usable else None,
            identity_change=identity_change,
            roles=roles,
            compression=strong,
            orientation=orient,
        )


def prefix(rows, targets, horizon=None, cfg=Esikler()):
    if horizon is not None and (not isfinite(horizon) or horizon < 0):
        raise ValueError("Geçersiz ufuk")
    engine = Akis(targets, cfg)
    for row in rows:
        if horizon is not None and row["t"] > horizon:
            return
        yield engine.update(row)
        if row["t"] == horizon:
            return
