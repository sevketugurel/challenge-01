"""Artımlı olay mantığı. Her çağrı yalnız o ana kadar gelen ölçümleri kullanır."""

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median


def zaman(t):
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
        raise ValueError("Geçersiz zaman damgası")
    return float(t)


def ilerle(son, t):
    zaman(t)
    if son is not None and t <= son:
        raise ValueError("Sıra dışı veya yinelenen zaman damgası")


@dataclass
class Sure:
    bas: float = None
    son: float = None
    verildi: bool = False

    def guncelle(self, t, durum, esik, bosluk):
        """True başlatır, False yeniden kurar, None belirsizdir. Eşikte yeni kanıt gerekir."""
        ilerle(self.son, t)
        if self.son is not None and t - self.son > bosluk:
            self.bas = None
        self.son = t
        if durum is None:
            self.bas = None
        elif not durum:
            self.bas, self.verildi = None, False
        else:
            if self.bas is None:
                self.bas = t
            if not self.verildi and t >= self.bas + esik:
                self.verildi = True
                return {"onset": self.bas, "threshold_at": self.bas + esik, "emitted": t}
        return None


class TasmaAkisi:
    """Elle veya sensörle sağlanan örnekler. Gelecek satırları ve bitiş zamanını almaz."""

    def __init__(self, esik, maks_bosluk):
        if not zaman(esik) or not zaman(maks_bosluk):
            raise ValueError("Süreler pozitif olmalı")
        self.esik, self.bosluk = esik, maks_bosluk
        self.durum = {}

    def guncelle(self, kamera, kayit, durak, t, durum):
        if durum not in ("ici", "disi", "gozlenemiyor"):
            raise ValueError("Geçersiz durak durumu")
        s = self.durum.setdefault((kamera, kayit, durak), Sure())
        state = None if durum == "gozlenemiyor" else durum == "disi"
        event = s.guncelle(t, state, self.esik, self.bosluk)
        if event:
            return dict(camera=kamera, record=kayit, zone=durak, signal="disi", **event)
        return None

    def kesinti(self, kamera, kayit, t):
        hedef = [v for (c, r, _), v in self.durum.items() if (c, r) == (kamera, kayit)]
        for v in hedef:
            ilerle(v.son, t)
        for v in hedef:
            v.guncelle(t, None, self.esik, self.bosluk)


@dataclass(frozen=True)
class Ayar:
    gap: float = 1.25
    warmup: float = 45.0
    still: float = 30.0
    shift: float = 25.0
    active: float = 12.0
    cooldown: float = 120.0
    paired: float = 8.0
    burst_shift: float = 0.35
    burst_time: float = 8.0
    shift_mad: float = 5.0

    def __post_init__(self):
        if (
            any(
                zaman(v) == 0
                for k, v in vars(self).items()
                if k not in ("burst_shift", "shift_mad")
            )
            or zaman(self.burst_shift) > 1
            or zaman(self.shift_mad) > 20
        ):
            raise ValueError("Süreler pozitif olmalı")


@dataclass
class Iz:
    last: float = None
    timers: dict = field(default_factory=dict)
    history: deque = field(default_factory=lambda: deque(maxlen=400))
    thresholds: tuple = None
    last_burst: float = None
    bursts: deque = field(default_factory=lambda: deque(maxlen=20))
    high: bool = False
    sent: dict = field(default_factory=dict)
    peaks: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    suppressed: int = 0
    warm: float = None

    def reset(self, t, cfg):
        for timer in self.timers.values():
            timer.guncelle(t, None, 1, cfg.gap)
        # Bekleyip hiç iletilmeyen işaret, kesintiden sonraki olayı engelleyemez.
        for signal in self.pending:
            self.timers[signal].verildi = False
        self.pending.clear()
        self.history.clear()
        self.peaks.clear()
        self.bursts.clear()
        self.thresholds = self.last_burst = self.warm = None
        self.high = False

    def observe(self, t, obs, cfg):
        ilerle(self.last, t)
        if obs is not None and (
            len(obs) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in obs)
        ):
            raise ValueError("Dört ölçüm [0,1] aralığında olmalı")
        broken = self.last is not None and t - self.last > cfg.gap
        self.last = t
        if broken or obs is None:
            self.reset(t, cfg)
            return [], "gap" if broken else "unknown"
        motion, displacement, quality, neighbor = obs
        if self.warm is None:
            self.warm = t
        # İlk dönem istatistiği öğrenilir. Sonraki sapmalar eşiklere geri beslenmez.
        if self.thresholds is None:
            self.history.append((motion, displacement))
            if t - self.warm < cfg.warmup or len(self.history) < 8:
                return [], "warmup"
            m, d = zip(*self.history)
            center = median(m)
            spread = median(abs(v - center) for v in m)
            mid = median(d)
            mad = median(abs(v - mid) for v in d)
            change = min(0.60, max(0.26, mid + cfg.shift_mad * mad)) if cfg.shift_mad else 0.26
            quiet = min(0.028, max(0.006, center * 0.50))
            high = min(0.35, max(0.08, center + 4 * max(0.012, spread)))
            self.thresholds = quiet, high, change
        quiet, high, change = self.thresholds
        if motion >= high:
            if not self.high and (self.last_burst is None or t - self.last_burst >= 3):
                self.bursts.append(t)
            self.high = True
            self.last_burst = t
        elif motion < high * 0.5:
            self.high = False
        while self.bursts and t - self.bursts[0] > 45:
            self.bursts.popleft()
        # Konumsal sinyaller. Bir kutu hayvan kimliği, durak ya da klinik tanı değildir.
        flags = {
            "quiet": (motion <= quiet, cfg.still, max(0.0, 1 - motion / quiet)),
            "shift": (displacement >= change, cfg.shift, displacement),
            "active": (motion >= high, cfg.active, min(1.0, motion / (2 * high))),
            "adjacent": (
                motion >= high and neighbor >= 0.10,
                cfg.paired,
                min(1.0, motion + neighbor),
            ),
            "cycles": (
                len(self.bursts) >= 3 and displacement >= cfg.burst_shift,
                cfg.burst_time,
                min(1.0, len(self.bursts) / 5),
            ),
        }
        events = []
        for signal, (flag, delay, score) in flags.items():
            timer = self.timers.setdefault(signal, Sure())
            self.peaks[signal] = max(self.peaks.get(signal, 0.0), score) if flag else 0.0
            ev = timer.guncelle(t, flag, delay, cfg.gap)
            if not flag:
                self.pending.pop(signal, None)
                continue
            if ev is not None:
                self.pending[signal] = ev
                if t - self.sent.get(signal, -math.inf) < cfg.cooldown:
                    self.suppressed += 1
            if signal not in self.pending or t - self.sent.get(signal, -math.inf) < cfg.cooldown:
                continue
            # Eşik daha önce aşılmış olabilir. Sadece aktif ve geçerli ilk örnekte ilet.
            ev = self.pending.pop(signal)
            ev["emitted"] = t
            label = signal
            if (
                signal == "quiet"
                and self.last_burst is not None
                and 0 <= ev["onset"] - self.last_burst <= 8
            ):
                label = "peak_quiet"
            self.sent[signal] = t
            events.append(
                dict(
                    **ev,
                    signal=label,
                    score=round(self.peaks[signal], 4),
                    quality=round(quality, 3),
                    origin="auto_unverified",
                )
            )
        return events, "valid"


class Akis:
    """Sınırlı bellekli kamera/kayıt/bölge durumu. Kesinti bir sonraki ölçüme taşınmaz."""

    def __init__(self, cfg=None):
        self.cfg = cfg or Ayar()
        self.tracks = {}

    def update(self, camera, record, zone, t, observation):
        track = self.tracks.setdefault((camera, record, zone), Iz())
        events, state = track.observe(t, observation, self.cfg)
        return [dict(camera=camera, record=record, zone=zone, **e) for e in events], state

    def interrupt(self, camera, record, t):
        tracks = [v for (c, r, _), v in self.tracks.items() if (c, r) == (camera, record)]
        for v in tracks:
            ilerle(v.last, t)
        for v in tracks:
            v.observe(t, None, self.cfg)

    def close(self, camera, record):
        for k in [k for k in self.tracks if k[:2] == (camera, record)]:
            del self.tracks[k]
