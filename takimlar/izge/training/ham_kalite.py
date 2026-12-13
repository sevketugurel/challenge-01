"""Yeniden kodlama öncesinde gerçek Y düzleminde bulanıklık ve blok sınırı göstergeleri."""

import argparse
from pathlib import Path

import av
import cv2
import numpy as np
from aday import lines
from envanter import read, save


def raw_probe(im):
    gray = im[144:-144, 96:-96]
    dx = np.abs(np.diff(gray.astype("float32"), axis=1))
    dy = np.abs(np.diff(gray.astype("float32"), axis=0))

    def block(n):
        return round(
            float(
                (dx[:, n - 1 :: n].mean() + dy[n - 1 :: n, :].mean())
                / max(0.01, float(dx.mean() + dy.mean()))
            ),
            3,
        )

    return dict(
        y=round(float(gray.mean()), 2),
        sat=round(float(((gray < 18) | (gray > 235)).mean()), 4),
        edge_var=round(float(cv2.Laplacian(gray, cv2.CV_32F).var()), 2),
        b8=block(8),
        b16=block(16),
    )


def check(mapping, results):
    paths = read(mapping)
    analysis = {}
    for log in sorted((results / "ham").glob("R1-*/observations.jsonl")):
        name = log.parent.name
        rows = [v for v in lines(log) if v["camera_state"] == "ok"]
        requests = []
        for part in np.array_split(rows, min(4, max(1, len(rows) // 3))):
            ordered = sorted(part, key=lambda v: v["global_motion"])
            for level, x in [("lo", ordered[0]), ("hi", ordered[-1])]:
                requests.append((level, x["t"]))
        records = []
        with av.open(paths[name]["path"]) as cont:
            stream = cont.streams.video[0]
            stream.thread_count = 3
            t0 = next(cont.decode(stream)).pts
            for level, t in sorted(requests, key=lambda x: x[1]):
                try:
                    cont.seek(
                        t0 + round(t / float(stream.time_base)),
                        stream=stream,
                        backward=True,
                        any_frame=False,
                    )
                    for j, frame in enumerate(cont.decode(stream)):
                        if frame.pts is None or frame.is_corrupt:
                            continue
                        stamp = float((frame.pts - t0) * frame.time_base)
                        if stamp >= t - 0.02:
                            if abs(stamp - t) < 0.10 and frame.format.name in ("yuv420p", "yuvj420p"):
                                p = frame.planes[0]
                                y = np.frombuffer(p, dtype=np.uint8).reshape(frame.height, p.line_size)[
                                    :, : frame.width
                                ]
                                records.append(dict(level=level, t=stamp, **raw_probe(y)))
                            break
                        if j > 160:
                            break
                except (ValueError, EOFError, OSError):
                    continue
        analysis[name] = records

        def med(k, level=None, records=records):
            arr = [v[k] for v in records if not level or v["level"] == level]
            return round(float(np.median(arr)), 3) if arr else None

        print(name, len(records), med("edge_var", "lo"), med("edge_var", "hi"), med("b8"), med("b16"))
    save(results / "source_quality.json", analysis)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mapping", type=Path)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    check(a.mapping, a.results)
