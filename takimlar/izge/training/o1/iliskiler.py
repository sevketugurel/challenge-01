"""Kısa ömürlü izler ve komşuluk izdüşümü. Kimlik veya fiziksel temas iddiası yok."""

from itertools import combinations
from komsuluk import Komsuluk, common, area, center, projection
from akis import ilerle


class Iliski:
    def __init__(self, camera, recording, delay=10.0, max_gap=1.25, regions=None):
        self.camera, self.recording = camera, recording
        self.stream = Komsuluk(delay=delay, max_gap=max_gap)
        self.last = None
        self.index = 0
        self.tracks = {}
        self.active = set()
        self.reused = 0
        self.regions = {}
        self.latest = {}
        if regions is not None:
            if not isinstance(regions, dict) or not regions:
                raise ValueError("Bölge kalibrasyonu boş")
            for key, points in regions.items():
                if not isinstance(key, str) or not key or not key.isascii() or not key.isalnum():
                    raise ValueError("Anonim bölge kodu gerekli")
                projection([], points)
                self.regions[key] = tuple(tuple(p) for p in points)

    def update(self, t, boxes, *, cut=False):
        ilerle(self.last, t)
        if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1) for b in boxes):
            raise ValueError("Görünür kutu geçersiz")
        if cut:
            # Kaynak görüntü değiştiğinde önceki hayvan izleri geçerli değildir.
            self.stream.close(self.camera, self.recording)
            self.active.clear()
            self.tracks.clear()
        self.last = t
        candidates = []
        retained = {uid for pair in self.active for uid in pair}
        for uid, (old, when) in self.tracks.items():
            lost = t - when > self.stream.gap
            if lost and (uid not in retained or t - when > self.stream.identity_gap):
                continue
            for ix, b in enumerate(boxes):
                intersection = common(old, b)
                iou = intersection / (area(old) + area(b) - intersection)
                # Kısa süreli kayıpta bildirim kimliğini koru. Süre kanıtı yeniden başlar.
                if iou >= (0.70 if lost else 0.35):
                    candidates.append((lost, -iou, uid, ix))
        current = {}
        used = set()
        for _, _, uid, ix in sorted(candidates):
            if uid not in current and ix not in used:
                current[uid] = boxes[ix]
                used.add(ix)
                self.reused += 1
        for ix, b in enumerate(boxes):
            if ix not in used:
                self.index += 1
                current[self.index] = b
        self.tracks = {
            k: v
            for k, v in self.tracks.items()
            if t - v[1] <= (self.stream.identity_gap if k in retained else self.stream.gap)
        }
        self.tracks.update({k: (b, t) for k, b in current.items()})
        if self.regions:
            # Bölge kimliği, geçici kutu kimliğinden bağımsız kalır.
            self.latest = {k: projection(boxes, targets) for k, targets in self.regions.items()}
            events = []
            for zone, view in self.latest.items():
                event = self.stream.update(self.camera, self.recording, zone, t, view["flag"])
                if event:
                    events.append(
                        dict(
                            **event,
                            signal="projected_" + view["state"],
                            fraction=view["score"],
                            verified=False,
                        )
                    )
            return events, sum(v["flag"] is True for v in self.latest.values())
        signals = {}
        for (a, x), (b, y) in combinations(sorted(current.items()), 2):
            z = (a, b)
            fraction = common(x, y) / min(area(x), area(y))
            width = max(0, min(x[2], y[2]) - max(x[0], y[0])) / min(x[2] - x[0], y[2] - y[0])
            dy = abs(center(x)[1] - center(y)[1])
            flag = fraction >= 0.15 and width >= 0.50 and dy >= 0.026
            if flag or z in self.active:
                signals[z] = (flag, fraction)
        events = []
        for pair in sorted(self.active | set(signals)):
            zone = "-".join(map(str, pair))
            value, fraction = signals.get(pair, (None, None))
            event = self.stream.update(self.camera, self.recording, zone, t, value)
            if event:
                events.append(
                    dict(
                        **event,
                        signal="projected_pair",
                        fraction=round(fraction, 4),
                        verified=False,
                    )
                )
            if value is False or not all(k in self.tracks for k in pair):
                self.active.discard(pair)
                self.stream.forget(self.camera, self.recording, zone)
            elif value:
                self.active.add(pair)
        return events, sum(int(v[0]) for v in signals.values())
