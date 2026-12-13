"""V4L2 HEVC veya açıkça CPU PyAV ile gerçek çözme. Renk dönüşümü ayrı ölçülür."""

from pathlib import Path
import argparse
import sys
import time
import json
import resource

import numpy as np


def clock():
    return time.perf_counter_ns() / 1e6


class Hardware:
    def __init__(self, path, paced=False, scaled=None, dma=False):
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo

        Gst.init(None)
        self.Gst, self.video = Gst, GstVideo
        pipeline = (
            "filesrc name=input ! qtdemux ! h265parse ! v4l2h265dec name=decoder ! "
            "video/x-raw,format=NV12 ! "
        )
        if dma:
            pipeline = pipeline.replace(
                "name=decoder", "name=decoder capture-io-mode=dmabuf-import"
            )
        if scaled:
            w, h = scaled
            pipeline += (
                "tiovxmultiscaler name=scale ! video/x-raw,format=NV12,"
                f"width={int(w)},height={int(h)} ! "
            )
        pipeline += (
            "appsink name=reader max-buffers=2 drop=false enable-last-sample=false sync="
            + ("true" if paced else "false")
        )
        self.graph = Gst.parse_launch(pipeline)
        self.graph.get_by_name("input").set_property("location", str(path))
        self.sink = self.graph.get_by_name("reader")
        self.detail = {
            "backend": self.graph.get_by_name("decoder").get_factory().get_name(),
            "gst": Gst.version_string(),
            "paced": paced,
            "scaler": bool(scaled),
            "dmabuf_import": dma,
        }
        self.ref = None

    def frame(self, sample, small=False):
        import cv2

        buf = sample.get_buffer()
        w, h = self.detail["width"], self.detail["height"]
        sy, suv = self.detail["strides"]
        oy, ouv = self.detail["offset"]
        success, info = buf.map(self.Gst.MapFlags.READ)
        if not success:
            raise RuntimeError("NV12 eşlenemedi")
        try:
            data = info.data
            if len(data) < max(oy + (h - 1) * sy + w, ouv + (h // 2 - 1) * suv + w):
                raise RuntimeError("Eksik düzlem")
            y = np.ndarray((h, w), np.uint8, data, offset=oy, strides=(sy, 1))
            uv = np.ndarray((h // 2, w // 2, 2), np.uint8, data, offset=ouv, strides=(suv, 2, 1))
            if small and w > 640:
                cw = 640
                ch = round(cw * h / w / 2) * 2
                y = cv2.resize(y, (cw, ch), interpolation=cv2.INTER_LINEAR)
                uv = cv2.resize(uv, (cw // 2, ch // 2), interpolation=cv2.INTER_LINEAR)
            return cv2.cvtColorTwoPlane(y, uv, cv2.COLOR_YUV2BGR_NV12)
        finally:
            buf.unmap(info)

    def __iter__(self):
        g = self.Gst
        self.graph.set_state(g.State.PLAYING)
        try:
            while True:
                sample = self.sink.emit("try-pull-sample", 6 * g.SECOND)
                if sample is None:
                    msg = self.graph.get_bus().timed_pop_filtered(
                        g.SECOND, g.MessageType.ERROR | g.MessageType.EOS
                    )
                    if not msg:
                        raise TimeoutError("GStreamer akış zaman aşımı")
                    if msg.type == g.MessageType.ERROR:
                        raise RuntimeError(msg.parse_error()[0].message)
                    break
                buf = sample.get_buffer()
                if buf.pts == g.CLOCK_TIME_NONE:
                    raise ValueError("PTS yok")
                pts = buf.pts / g.SECOND
                if self.ref is None:
                    self.ref = clock() - (
                        (self.graph.get_clock().get_time() - self.graph.get_base_time()) / 1e6
                    )
                    caps = sample.get_caps().get_structure(0)
                    w, h = caps.get_value("width"), caps.get_value("height")
                    m = self.video.buffer_get_video_meta(buf)
                    if not m and buf.get_size() != w * h * 3 // 2:
                        raise ValueError("Dolgulu tampon için VideoMeta yok")
                    self.detail.update(
                        width=w,
                        height=h,
                        size=buf.get_size(),
                        first_pts=pts,
                        strides=list(m.stride[:2]) if m else [w, w],
                        offset=list(m.offset[:2]) if m else [0, w * h],
                        format=caps.get_value("format"),
                    )
                yield pts, sample
        finally:
            self.graph.set_state(g.State.NULL)


def software(path, meta):
    import av

    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        ctx = stream.codec_context
        ctx.thread_count = 2
        if ctx.name != "hevc":
            raise ValueError("Yazılım HEVC çözücüsü bekleniyor")
        meta.update(
            backend="pyav/" + ctx.name,
            threads=2,
            av=av.__version__,
            width=ctx.width,
            height=ctx.height,
        )
        for frame in c.decode(stream):
            yield float(frame.pts * frame.time_base), frame


def run(path, cpu, expected):
    data = {}
    source = software(path, data) if cpu else Hardware(path)
    if not cpu:
        data = source.detail
    gaps = []
    i = 0
    last = old = first = None
    start = clock()
    cpu0 = time.process_time()
    for i, (pts, frame) in enumerate(source, 1):
        t = clock()
        if old is None:
            first = t - start
        else:
            if pts <= old or abs(pts - old - 0.04) > 0.001:
                raise ValueError("PTS sırası veya süreksizlik")
            gaps.append(t - last)
        last, old = t, pts
    if i < 2:
        raise RuntimeError("Ölçüm için en az iki çözülen kare gerekli")
    elapsed = clock() - start
    data.update(
        frames=i,
        pts_end=old,
        first_ms=first,
        elapsed_ms=elapsed,
        decode_fps=i * 1000 / elapsed,
        interarrival_p95_ms=float(np.percentile(gaps, 95)),
        cpu_percent=100000 * (time.process_time() - cpu0) / elapsed,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024),
        missing=expected - i,
    )
    print(json.dumps(data, allow_nan=False))
    if i != expected:
        raise RuntimeError("Kare sayısı uyuşmuyor")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--count", type=int, default=540)
    a = parser.parse_args()
    run(a.path, a.cpu, a.count)
