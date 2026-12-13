"""Yalnız izinli açık bölümü hazırla. Kutu etiketleri ve dosya eşlemeleri aktarılmaz."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image
from paket import sha, manifest

HASH = "2cf60a2c1844af2553e62e694a3a5d843ec545dcab30c065345f8e294eddca23"


def rows(root, split):
    meta = root / "veri/acik/zenodo-v1.json"
    if sha(meta) != HASH:
        raise ValueError("Beklenen açık kaynak manifesti yok")
    data = json.loads(meta.read_text())
    if data["source"] != "10.5281/zenodo.20426189" or data["license"] != "CC BY 4.0":
        raise ValueError("Kaynak onaylanamadı")
    return [row for row in data["samples"] if row["split"] == split]


def make_images(root, split, dest):
    items = rows(root, split)
    mapping = json.loads((root / "envanter/paths.json").read_text())
    folder = dest / split
    folder.mkdir(parents=True)
    if len(items) != {"val": 61, "test": 97}[split]:
        raise ValueError("Örnek sayısı hatalı")
    for item in items:
        key = item["id"]
        ref = mapping[key]
        if ref["source"] != "Z1" or item["origin"] != "published_unverified":
            raise ValueError("Bölümde doğrulanamayan veri")
        src = Path(ref["path"])
        if src.is_symlink() or sha(src) != item["sha256"]:
            raise ValueError("Kaynak değişmiş")
        with Image.open(src) as im:
            if (
                im.format != "JPEG"
                or im.getexif()
                or any(not k.startswith("jfif") for k in im.info)
            ):
                raise ValueError("Ek metadata")
        shutil.copyfile(src, folder / (key + ".jpg"))
    shutil.copyfile(root / "veri/test/ATIF.txt", folder / "ATIF.txt")
    print(manifest(dest, split + ".sha256"))


def video(root, dest, size, repeats, group):
    """Açık fotoğrafları kontrollü hızda oynat. Kaynak zaman bilgisi bilinmiyor."""
    items = sorted((r for r in rows(root, "val") if r["group"] == group), key=lambda x: x["index"])
    if not items or repeats < 1:
        raise ValueError("Girdi")
    out = dest / (size + "_g" + str(group) + "_tv.mp4")
    w, h = size.split("x")
    mode = (
        "scale="
        + w
        + ":"
        + h
        + ":force_original_aspect_ratio=decrease:force_divisible_by=2:out_range=tv:out_color_matrix=bt601,pad="
        + w
        + ":"
        + h
        + ":(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "image2pipe",
        "-framerate",
        "25",
        "-vcodec",
        "mjpeg",
        "-i",
        "-",
        "-vf",
        mode,
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-colorspace",
        "smpte170m",
        "-color_primaries",
        "smpte170m",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx265",
        "-preset",
        "veryfast",
        "-x265-params",
        "pools=3:frame-threads=2:log-level=error:bframes=0:keyint=25:repeat-headers=1",
        "-crf",
        "23",
        "-tag:v",
        "hvc1",
        "-an",
        "-map_metadata",
        "-1",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for row in items:
            src = dest / "val" / (row["id"] + ".jpg")
            if sha(src) != row["sha256"]:
                raise ValueError("Kaynak değişmiş")
            data = src.read_bytes()
            for _ in range(repeats):
                ff.stdin.write(data)
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("HEVC oluşturulamadı")
    # V4L2 kabul ettiği kare piksel geometrisini ve BT.601 sinyallemesini gerektiriyor.
    final = out.with_name(out.name.replace("_tv.mp4", "_601.mp4"))
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(out),
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-bsf:v",
            "hevc_metadata=colour_primaries=6:transfer_characteristics=6:"
            "matrix_coefficients=6:video_full_range_flag=0:sample_aspect_ratio=1/1",
            "-color_primaries",
            "smpte170m",
            "-color_trc",
            "smpte170m",
            "-colorspace",
            "smpte170m",
            "-tag:v",
            "hvc1",
            str(final),
        ],
        check=True,
    )
    print(final.name, len(items) * repeats, sha(final))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("part", choices=["test", "val", "video"])
    p.add_argument("--size", choices=["1280x720", "2560x1440", "640x360"], default="1280x720")
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--group", type=int, choices=[5, 9], default=9)
    args = p.parse_args()
    if args.part == "video":
        video(args.root, args.dest, args.size, args.repeat, args.group)
    else:
        make_images(args.root, args.part, args.dest)
