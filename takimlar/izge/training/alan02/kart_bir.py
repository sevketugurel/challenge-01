"""A6 ek geçiş tavanı. Kural tek ortak kırpımla sanal üç diziyi değerlendirir."""

from kart_kural import signal, single
from kart_bolge import Recorder, TARGETS


def shared(pipe, im, count):
    if count != len(TARGETS) or im.shape[:2] != (360, 640):
        raise ValueError("A6 için üç sanal dizi ve tam 640 × 360 gerekir")
    log = Recorder(pipe)
    primary, res = single(log, im, TARGETS)
    extras = len(log.calls) - 1
    flags = [signal(primary, t)["flag"] is None for t in TARGETS]
    if extras != int(any(flags)) or extras != len(res["regions"]):
        raise ValueError("Ortak kırpım sayısı")
    if len(res["boxes"]) != len(res["lying"]):
        raise ValueError("Duruş eşlenmedi")
    base = log.calls[0]
    pipe.geometry = base[3]
    parts = dict(log.timings)
    parts.update(
        regional_calls=extras,
        regional_added=len(res["boxes"]) - len(primary),
        regional_details=res["regions"],
        before_missing=flags,
        after_states=[x["state"] for x in res["signals"]],
        regional_base_ms=base[2]["wall_ms"],
        regional_wall_ms=res["cost"]["total"],
        regional_extra_ms=log.calls[1][2]["wall_ms"] if extras else 0.0,
    )
    return res["boxes"], res["lying"], parts
