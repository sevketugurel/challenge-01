"""İzin listesiyle salt okunur yerel envanter. Özel eşleme dışında yol yazılmaz."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VIDEO = set("mp4 mov avi mkv dav ts h264 h265 hevc m4v webm mts 264 265".split())
IMAGE = set("jpg jpeg png webp bmp".split())
LABEL = set("txt json jsonl xml csv yaml yml".split())


def read(f, default=None):
    return json.loads(f.read_text()) if f.exists() else default


def save(f, data):
    f.parent.mkdir(parents=True, exist_ok=True)
    temp = f.with_suffix(f.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    temp.replace(f)


def inspect_file(row, path, single):
    import av
    from PIL import Image

    try:
        dig = hashlib.sha256()
        with path.open("rb") as f:
            for buf in iter(lambda: f.read(1024 * 1024), b""):
                dig.update(buf)
        row["sha256"] = dig.hexdigest()
        if row["kind"] == "image":
            with Image.open(path) as im:
                row.update(w=im.width, h=im.height, codec=im.format)
                im.verify()
        elif row["kind"] == "video":
            with av.open(str(path), mode="r") as c:
                v = c.streams.video[0]
                info = v.codec_context
                seconds = (
                    float(v.duration * v.time_base) if v.duration else (c.duration or 0) / av.time_base
                )
                row.update(
                    w=info.width,
                    h=info.height,
                    codec=info.name,
                    fps=float(v.average_rate or 0),
                    seconds=round(seconds, 4),
                    frames=v.frames or None,
                )
                if single:
                    count = sum(1 for packet in c.demux(v) if packet.size)
                    row["packets"] = count
                    if count == 1:
                        row["kind"] = "snapshot"
                    if count == 0:
                        raise ValueError("empty")
        row["status"] = "ok"
    except (OSError, ValueError, IndexError, EOFError, RuntimeError) as e:
        row["status"] = type(e).__name__
    return row


def inventory(config, out, workers=3):
    # Kimlikler özel eşlemede sabit kalır. İçerik yalnız boyut/zaman değişirse yeniden okunur.
    sources = read(config)
    mapping = read(out / "paths.json", {})
    cached = read(out / "files.json", {})
    lookup = {(x["source"], x["path"]): k for k, x in mapping.items()}
    items, work, summary = {}, [], {}
    seen = set()
    for src in sources:
        key = src["id"]
        if not re.fullmatch(r"[A-Z][A-Z0-9]{1,9}", key) or key in summary:
            raise ValueError("Geçersiz veya tekrarlanan kaynak kimliği")
        info = summary[key] = {
            k: src.get(k, "bilinmiyor")
            for k in ("category", "provenance", "usage", "rights", "annotation")
        }
        info.update(status="ok", inaccessible=0, skipped=0)
        paths = [Path(p).expanduser() for p in src.get("files", [])]
        if "root" in src:
            root = Path(src["root"]).expanduser()
            if not root.is_dir() or root.is_symlink() or not os.access(root, os.R_OK):
                info["status"] = "erişilemedi"
                continue
            paths += sorted(p for pat in src.get("globs", ["*"]) for p in root.glob(pat))
        index = max((int(i[len(key) + 1 :]) for i in mapping if i.startswith(key + "-")), default=0)
        for path in paths:
            ext = path.suffix.lower()[1:]
            kind = (
                "video"
                if ext in VIDEO
                else "image"
                if ext in IMAGE
                else "label"
                if ext in LABEL
                else None
            )
            if (
                not kind
                or kind not in src.get("kinds", ["video", "image"])
                or path.name.startswith(".")
            ):
                continue
            try:
                s = path.lstat()
                if path.is_symlink() or getattr(s, "st_flags", 0) & 0x40000000 or not path.is_file():
                    info["skipped"] += 1
                    continue
                if not os.access(path, os.R_OK):
                    raise PermissionError
            except OSError:
                info["inaccessible"] += 1
                continue
            if str(path) in seen:
                continue
            seen.add(str(path))
            ident = lookup.get((key, str(path)))
            if ident is None:
                index += 1
                ident = f"{key}-{index:05}"
                mapping[ident] = dict(source=key, path=str(path))
            old = cached.get(ident, {})
            rev = [s.st_size, s.st_mtime_ns, s.st_ino]
            if old.get("rev") == rev and old.get("status") == "ok":
                items[ident] = old
            else:
                row = items[ident] = dict(src=key, kind=kind, size=s.st_size, rev=rev, status="ad_only")
                if src.get("read", True):
                    work.append((row, path, src.get("snapshot", False)))
    save(out / "paths.json", mapping)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(lambda args: inspect_file(*args), work):
            pass
    digest = {}
    for ident, row in items.items():
        row.pop("copy_of", None)
        if "sha256" in row:
            first = digest.setdefault(row["sha256"], ident)
            if first != ident:
                row["copy_of"] = first
    for key, info in summary.items():
        rows = [r for r in items.values() if r["src"] == key]
        info.update(
            files=len(rows),
            size=sum(r["size"] for r in rows),
            kinds=dict(Counter(r["kind"] for r in rows)),
            duration_s=round(sum(r.get("seconds", 0) for r in rows if r["kind"] == "video"), 3),
            exact_duplicates=sum("copy_of" in r for r in rows),
            problems=dict(Counter(r["status"] for r in rows if r["status"] != "ok")),
            formats=dict(Counter(f"{r['w']}x{r['h']} {r['codec']}" for r in rows if "w" in r)),
            camera="belirsiz",
            light="belirsiz",
        )
    save(out / "files.json", items)
    save(out / "summary.json", summary)
    print("Dosya", len(items), "yeni/yenilenen", len(work), "tekil özet", len(digest))
    for k, v in summary.items():
        print(k, v["kinds"], v["duration_s"], "kopya", v["exact_duplicates"], v["problems"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    inventory(args.sources, args.out)
