"""Tek akış ve açık kareler için aşama sayaçları. İZGE çalışma kurallarını değiştirmez."""

from collections import Counter, OrderedDict
import json
from pathlib import Path
from threading import Lock
from time import perf_counter_ns

from algila import desc, digest


def ms():
    return perf_counter_ns() / 1e6


def dimensions(width, height):
    if width <= 0 or height <= 0:
        raise ValueError("Boş boyut")
    return [width, height, round(width / height, 7)]


def geometry(w, h):
    ratio = min(640 / w, 640 / h)
    return dict(
        input=dimensions(w, h),
        resize=dimensions(round(w * ratio), round(h * ratio)),
        padded=dimensions(640, 640),
        center=dimensions(384, 192),
        posture=dimensions(80, 80),
        wide=w / h > 2.5,
    )


def patch_size(w, h, b):
    x, y, r, s = b[:4]
    w, h = round(w * r) - round(w * x), round(h * s) - round(h * y)
    scale = 80 / max(w, h)
    return [
        dimensions(w, h),
        dimensions(max(1, round(w * scale)), max(1, round(h * scale))),
    ]


class Session:
    """Mevcut ONNX oturumuna dokunmadan her run çağrısının duvar süresini say."""

    def __init__(self, base):
        self.base = base
        self.total = 0.0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def run(self, *args, **kwargs):
        start = ms()
        result = self.base.run(*args, **kwargs)
        self.total += ms() - start
        return result


def measured_av(path, info, delays):
    """PyAV paket çözümü. G/Ç ve seçilen örneğin renk dönüşümü ayrı."""
    import av

    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        ctx = stream.codec_context
        ctx.thread_count = 2
        if ctx.name != "hevc":
            raise ValueError("Yazılım HEVC çözücüsü bekleniyor")
        info.update(
            backend="pyav/hevc",
            width=ctx.width,
            height=ctx.height,
            threads=2,
            av=av.__version__,
            decoding="PyAV packet.decode",
            source_geometry=dimensions(ctx.width, ctx.height),
        )
        hist = Counter()
        for packet in source.demux(stream):
            start = ms()
            frames = packet.decode()
            delays.append(ms() - start)
            hist[len(frames)] += 1
            for frame in frames:
                yield float(frame.pts * frame.time_base), frame
        info["frame_count_per_packet"] = dict(hist)


class DecoderClock:
    """V4L2 duvar süresi. PTS başına sink girişinden src çıkışına, kuyruk dahil."""

    def __init__(self, stream):
        self.pending = OrderedDict()
        self.stats = Counter()
        self.decoding = []
        self.lock = Lock()
        Gst = stream.Gst

        def probe(pad, info, entry):
            now = ms()
            buf = info.get_buffer()
            with self.lock:
                self.stats["sink" if entry else "src"] += 1
                if buf is None or buf.pts == Gst.CLOCK_TIME_NONE:
                    self.stats["missing_pts"] += 1
                elif entry:
                    if buf.pts in self.pending:
                        self.stats["duplicate_pts"] += 1
                        self.pending[buf.pts] = None
                    else:
                        self.pending[buf.pts] = now
                    if len(self.pending) > 256:
                        self.pending.popitem(last=False)
                        self.stats["expired"] += 1
                else:
                    start = self.pending.pop(buf.pts, None)
                    if start is None or now < start:
                        self.stats["unmatched"] += 1
                    else:
                        self.decoding.append(now - start)
                if entry:
                    caps = (
                        pad.get_current_caps()
                        if "source_geometry" not in stream.detail
                        else None
                    )
                    if caps:
                        shape = caps.get_structure(0)
                        w, h = shape.get_value("width"), shape.get_value("height")
                        if w and h:
                            stream.detail["source_geometry"] = dimensions(w, h)
            return Gst.PadProbeReturn.OK

        decoder = stream.graph.get_by_name("decoder")
        for key in ("sink", "src"):
            decoder.get_static_pad(key).add_probe(
                Gst.PadProbeType.BUFFER, probe, key == "sink"
            )
        stream.detail["decoding"] = "V4L2, PTS sink to src, including queueing"

    def summary(self):
        with self.lock:
            return dict(
                decode_ms=desc(self.decoding), pending=len(self.pending), **self.stats
            )


def eligible(path, state):
    """Yalnız aynı modelin doğrulanmış 900 s temel koşusundan sonra 5 Hz'e izin ver."""
    key = "base-stable"
    if key not in state.get("finished", {}):
        return False
    item = state["finished"][key]
    d = path / item["folder"]
    if d.resolve().parent != path.resolve() or set(item["sha256"]) != {
        "summary.json",
        "frames.jsonl",
    }:
        return False
    if any(
        not (d / n).is_file() or (d / n).is_symlink() or digest(d / n) != s
        for n, s in item["sha256"].items()
    ):
        return False
    report = json.loads((d / "summary.json").read_text())
    if item["sha256"]["frames.jsonl"] != report.get("frames_sha"):
        return False
    rows = (d / "frames.jsonl").read_text().splitlines()
    if len(rows) != 1800:
        return False
    for i, line in enumerate(rows):
        sample = json.loads(line)
        if (
            sample["index"] != i
            or sample["dropped"]
            or not 0 <= sample["e2e_ms"] <= 500
            or abs(sample["pts"] - report["first_pts"] - i / 2) > 0.021
        ):
            return False
    c = report["counts"]
    return (
        report["policy"] == "base"
        and report["seconds"] == 900
        and report["complete"]
        and report["hz"] == 2
        and c["processed"] == 1800
        and not c.get("late_after")
        and not c.get("missing_source_frames")
        and not c.get("no_sample")
        and report["stages"]["e2e_ms"]["p99"] < 500
        and report["stages"]["age_ms"]["n"] == 1800
        and report["age_drift_ms"] < 250
    )


def profile_nodes(session):
    """Ayrı kısa ölçüm. Kayda geçen CPU düğümlerini işleç türüne göre ayır."""
    f = Path(session.end_profiling())
    if not f.is_file():
        return {"observed": False}
    rows = json.loads(f.read_text())
    counts = Counter()
    ops = Counter()
    for r in rows:
        if r.get("cat") != "Node" or not r.get("name", "").endswith("_kernel_time"):
            continue
        a = r.get("args", {})
        provider = a.get("provider", "unavailable")
        counts[provider] += 1
        if provider == "CPUExecutionProvider":
            ops[a.get("op_name", "unknown")] += 1
    return {
        "observed": bool(counts),
        "kernel_count": dict(counts),
        "cpu_ops": dict(ops),
        "cpu_observed": bool(ops) if any(k != "unavailable" for k in counts) else None,
    }
