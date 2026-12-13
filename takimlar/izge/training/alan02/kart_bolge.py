"""A5 işlem maliyeti. Sanal merkez ve yarıçaplar yalnız yük sağlamak için tasarlandı."""

from collections import Counter
from kart_kural import merge, roi, signal, standalone
from politika import project

# Normalize 16:9 tuvalde eşit aralıklı sanal bölgeler. Kaynağı geometrik tasarımdır.
TARGETS = (
    ((0.25, 0.44, 0.19, 0.095), (0.25, 0.56, 0.19, 0.095)),
    ((0.75, 0.44, 0.19, 0.095), (0.75, 0.56, 0.19, 0.095)),
    ((0.50, 0.40, 0.16, 0.085), (0.50, 0.50, 0.16, 0.085), (0.50, 0.60, 0.16, 0.085)),
)


class Recorder:
    """Aynı gerçek motoru çağır. Özgün kutuları ve bölge boyutlarını kaybetme."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.calls = []
        self.timings = Counter()

    def run(self, im, policy):
        if policy != "base":
            raise ValueError("Bölgesel maliyet yalnız temel motorla ölçülür")
        boxes, labels, stats = self.pipe.run(im, policy)
        self.calls.append((boxes, labels, stats, self.pipe.geometry))
        self.timings.update(stats)
        return boxes, labels, stats


def regional(pipe, im, count):
    if count not in (1, 2, 3) or im.shape[:2] != (360, 640):
        raise ValueError("1–3 sanal bölge ve 640 × 360 görüntü gerekir")
    windows = TARGETS[:count]
    log = Recorder(pipe)
    final, signs, timing = standalone(log, im, windows, "regional")
    primary, classes, base, geometry = log.calls[0]
    # standalone ilk etiket listesini kurtarılan kutularla yerinde genişletir.
    if len(classes) != len(final) or len(log.calls) != timing["extra"] + 1:
        raise RuntimeError("A5 kutu veya çağrı uyuşmazlığı")
    h, w = im.shape[:2]
    states = []
    calls = iter(log.calls[1:])
    extra = sum(r[2]["wall_ms"] for r in log.calls[1:])
    replay = primary
    # Süre ölçümünden sonra aynı hesaptan tetiklenen geçişleri doğrula.
    for i, t in enumerate(windows):
        v = signal(replay, t)
        item = dict(
            index=i,
            state=v["state"],
            triggered=v["flag"] is None,
            final=signs[i]["state"],
        )
        if item["triggered"]:
            b, _, stage, detail = next(calls)
            a, y, c, z = roi(w, h, t)
            if [c - a, z - y] != detail["input"][:2]:
                raise RuntimeError("Bölgesel kırpım uyuşmuyor")
            mapped = project(b, (a / w, y / h, (c - a) / w, (z - y) / h))
            current = merge(replay, mapped, t)
            item.update(
                rect=[a, y, c, z],
                added=len(current) - len(replay),
                geometry=detail,
                ms=stage["wall_ms"],
            )
            replay = current
        states.append(item)
    if final != replay or next(calls, None) is not None:
        raise RuntimeError("Bölgesel yeniden hesaplama uyuşmadı")
    pipe.geometry = geometry
    parts = dict(log.timings)
    parts.update(
        regional_calls=timing["extra"],
        regional_details=states,
        regional_added=len(final) - len(primary),
        regional_wall_ms=timing["ms"],
        regional_base_ms=base["wall_ms"],
        regional_extra_ms=extra,
    )
    return final, classes, parts
