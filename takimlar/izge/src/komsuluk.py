"""Aynı sıra içindeki görünür kutuların ikili ve üçlü izdüşümü. Temas ölçmez."""

import itertools
import math

from akis import Sure, ilerle, zaman


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def common(*boxes):
    w = min(b[2] for b in boxes) - max(b[0] for b in boxes)
    h = min(b[3] for b in boxes) - max(b[1] for b in boxes)
    return max(0.0, w) * max(0.0, h)


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def distance(b, target):
    x, y = center(b)
    tx, ty, rx, ry = target
    return math.hypot((x - tx) / rx, (y - ty) / ry)


def matched(boxes, targets):
    """En yakın farklı kutuları seç. Sıra ve konum seçimi, örtüşme puanından bağımsızdır."""
    choices = []
    for target in targets:
        choices.append(
            [(j, distance(b, target)) for j, b in enumerate(boxes) if distance(b, target) <= 1.0]
        )
    best = None
    for combo in itertools.product(*choices):
        ids = [j for j, _ in combo]
        if len(set(ids)) != len(ids):
            continue
        picked = [boxes[j] for j in ids]
        ys = [center(b)[1] for b in picked]
        if any(f - n < 0.026 for n, f in zip(ys, ys[1:])):
            continue
        if any(
            common(a, b) / (area(a) + area(b) - common(a, b)) >= 0.50
            for a, b in itertools.combinations(picked, 2)
        ):
            continue
        merit = (sum(d for _, d in combo), ids)
        if best is None or merit < best:
            best = merit
    return best[1] if best else []


def projection(boxes, targets):
    """Normalize birim karede aynı kameraya özgü hedefler. Sonuç bir görsel inceleme önerisidir."""
    if len(targets) not in (2, 3):
        raise ValueError("İki veya üç ayrı konum gerekiyor")
    if any(
        len(t) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in t) or min(t[2:]) <= 0
        for t in targets
    ):
        raise ValueError("Konum merkezi ve arama yarıçapı geçersiz")
    if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1) for b in boxes):
        raise ValueError("Geçersiz kutu")
    ids = matched(boxes, targets)
    if not ids:
        state = "missing"
        if len(targets) == 3:
            ids = matched(boxes, [targets[0], targets[2]])
            if ids:
                state = "middle_unresolved"
        return dict(ids=ids, flag=None, state=state, score=None)
    upper, lower = boxes[ids[0]], boxes[ids[-1]]
    if len(ids) == 2:
        # Aynı sıradaki iki kutu birbirinin üzerinde görünebilir. Derinlik bilinmiyor.
        fraction = common(upper, lower) / min(area(upper), area(lower))
        w = min(upper[2], lower[2]) - max(upper[0], lower[0])
        xcover = max(0.0, w) / min(upper[2] - upper[0], lower[2] - lower[0])
        return dict(
            ids=ids,
            state="pair",
            flag=fraction >= 0.15 and xcover >= 0.50,
            score=round(fraction, 4),
            horizontal=round(xcover, 4),
        )
    mid = boxes[ids[1]]
    near = common(mid, lower) / area(mid)
    far = common(mid, upper) / area(mid)
    covered = near + far - common(upper, mid, lower) / area(mid)
    gap = (lower[1] - upper[3]) / (mid[3] - mid[1])
    return dict(
        ids=ids,
        state="triple",
        flag=min(near, far) >= 0.08 and covered >= 0.5,
        score=round(covered, 4),
        shares=[round(far, 4), round(near, 4)],
        projected_gap=round(gap, 4),
    )


class Komsuluk:
    """Her kamera/kayıt/bölge için süre ve ardışık kanıt. Bilinmeyen kareler köprülenmez."""

    def __init__(self, delay=10.0, max_gap=2.6, minimum=4, identity_gap=10.0):
        if not zaman(delay) or not zaman(max_gap) or type(minimum) is not int or minimum < 2:
            raise ValueError("Süre ve örnek sayısı geçersiz")
        self.delay, self.gap, self.minimum = delay, max_gap, minimum
        if not zaman(identity_gap) or identity_gap < max_gap:
            raise ValueError("Kimlik boşluğu örnek aralığından kısa olamaz")
        self.identity_gap = identity_gap
        self.timers = {}
        # Kimlik yalnız kesintisiz veya kısa süre örtülü bir öneriye aittir.
        # Uzun belirsizlikten sonra yeni öneri için süre koşulu baştan sağlanır.
        # Bu boşluk, fiziksel iyileşme ya da farklı bir hayvan anlamına gelmez.
        self.last_seen = {}
        self.notified = {}
        self.repeats = 0

    def update(self, camera, record, zone, t, flag):
        key = (camera, record, zone)
        if flag is not None and type(flag) is not bool:
            raise ValueError("Ölçüm True, False veya None olmalı")
        timer, count = self.timers.get(key, (Sure(), 0))
        ilerle(timer.son, t)
        if key in self.last_seen and t - self.last_seen[key] > self.identity_gap:
            self.notified.pop(key, None)
            self.last_seen.pop(key)
        if flag is not None:
            self.last_seen[key] = t
        if flag is None or (timer.son is not None and t - timer.son > self.gap):
            # Belirsizlik süreyi keser. Görünür bir düzelme kanıtı oluşturmaz.
            timer, count = Sure(), 0
        if flag is False:
            self.notified.pop(key, None)
            count = 0
        count += int(bool(flag))
        # Asgari sayıya ulaşana dek erken tetiklemeyi kapat.
        ev = timer.guncelle(t, flag, self.delay if count >= self.minimum else math.inf, self.gap)
        self.timers[key] = timer, count
        if ev and key in self.notified:
            self.repeats += 1
            return None
        if ev:
            self.notified[key] = ev["onset"]
            return dict(
                camera=camera, record=record, zone=zone, **ev, n=count, origin="auto_unverified"
            )
        return None

    def interrupt(self, camera, record, t):
        keys = [k for k in self.timers if k[:2] == (camera, record)]
        for key in keys:
            ilerle(self.timers[key][0].son, t)
        for key in keys:
            self.update(*key, t, None)

    def forget(self, camera, record, zone):
        """Süresi dolmuş geçici bir iz çiftine ayrılan belleği bırak."""
        key = camera, record, zone
        self.timers.pop(key, None)
        self.notified.pop(key, None)
        self.last_seen.pop(key, None)

    def close(self, camera, record):
        for k in [k for k in self.timers if k[:2] == (camera, record)]:
            self.forget(*k)
