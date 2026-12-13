"""Önceki imzalı açık prova arşivinden yeni, bağımsız ve çevrimdışı kart paketi üret."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

PRIOR = "3de9dcb5ed4e8efc00c4a297f49a2d8e14db7f9f04ae355ab81d1a730fd72fd4"
SRC = Path(__file__).parent
TITLE = "IZGE-ACIK-PROVA-02"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Önceki sürüm satırı doğrulanamadı " + old[:42])
    return text.replace(old, new)


def engine(s):
    s = replace(
        s,
        "from algila import Detector",
        "from algila import Detector\nfrom kart_olc import Session, geometry, patch_size, ms",
    )
    s = replace(
        s,
        "        self.n = 0",
        """        self.pose.session = Session(self.pose.session)
        self.geometry = None
        self.n = 0""",
    )
    s = replace(
        s,
        "            init_ms=self.init_ms,",
        """            init_ms=self.init_ms,
            ti_providers=(self.y.sess if self.board else self.y.session).get_providers(),
            center_providers=self.c.sess.get_providers(),
            posture_providers=self.pose.session.get_providers(),""",
    )
    s = replace(
        s,
        "            y, d = suppress(self.y.detect(img)), {}",
        """            raw = self.y.detect(img)
            post = ms()
            y = suppress(raw)
            d = dict(self.y.detail)
            d["post"] += ms()-post""",
    )
    s = replace(
        s,
        "        views = {}",
        """        views = {}
        times = dict(detector_pre_ms=d["pre"],detector_infer_ms=d["detector"],detector_post_ms=d["post"])
        self.geometry=geometry(img.shape[1],img.shape[0])""",
    )
    s = replace(
        s,
        "            is_flip = which",
        """            start=ms()
            is_flip = which""",
    )
    s = replace(
        s,
        """            grid = self.c.sess.run(["grid"], {"gray": resize(gray)[None, None]})[0][0]
            if self.c.profile:
                self.c.profile.read(self.c.sess)""",
        """            tensor = resize(gray)[None,None]
            ready=ms()
            grid = self.c.sess.run(["grid"], {"gray": tensor})[0][0]
            times["center_"+which+"_infer_ms"]=ms()-ready
            times["center_"+which+"_pre_ms"]=ready-start
            if self.c.profile:
                times["center_"+which+"_dsp_ms"]=self.c.profile.read(self.c.sess)""",
    )
    s = replace(
        s,
        "        poses = []",
        """        poses = []
        self.pose.session.total=0
        cropping=0""",
    )
    s = replace(
        s,
        """            poses.append(int(np.argmax(self.pose.predict(patch(img, box[:4])))))""",
        """            start=ms()
            patch_input=patch(img,box[:4])
            cropping+=ms()-start
            poses.append(int(np.argmax(self.pose.predict(patch_input))))""",
    )
    s = replace(
        s,
        "        self.n += 1",
        """        self.n += 1
        self.geometry.update(views=list(views),pose_patches=[patch_size(img.shape[1],img.shape[0],b) for b in boxes])""",
    )
    s = replace(
        s,
        "            merge_ms=",
        """            **times,
            crop_ms=cropping,
            posture_infer_ms=self.pose.session.total,
            posture_other_ms=1000*(t4-t3)-cropping-self.pose.session.total,
            merge_ms=""",
    )
    return s


def host(s):
    s = replace(
        s,
        "from algila import prepare, decode, digest",
        "from algila import prepare, decode, digest, now",
    )
    s = replace(
        s,
        "        x, a, b = prepare(img, 640)",
        "        tic=now()\n        x, a, b = prepare(img, 640)\n        done=now()",
    )
    s = replace(
        s,
        "        return decode(raw, a, b, 19, 0.40, dynamic=True)",
        """        inferred=now()
        pred=decode(raw,a,b,19,0.40,dynamic=True)
        self.detail=dict(pre=done-tic,detector=inferred-done,post=now()-inferred)
        return pred""",
    )
    return s


def decode(s):
    s = replace(
        s,
        "from coz import Hardware, software",
        "from coz import Hardware\nfrom kart_olc import DecoderClock, measured_av, dimensions",
    )
    s = replace(s, "    decode = {}", "    decode = {}\n    delays=[]")
    s = replace(s, "software(a.video, decode)", "measured_av(a.video, decode, delays)")
    s = replace(
        s,
        "    first = prev =",
        """    dc = None if a.host_ti else DecoderClock(stream)
    first = prev =""",
    )
    s = replace(
        s,
        "            clock_reference_unix_ns=ref_wall,",
        """            decoder_timing=dict(decode_ms=desc(delays)) if a.host_ti else dc.summary(),
            geometry="full_16_9",
            appsink_buffers_supported=False if a.host_ti else bool(stream.sink.find_property("current-level-buffers")),""",
    )
    s = replace(s, "    ref_wall = time.time_ns()\n", "")
    s = replace(
        s,
        """                    n = min(h, round(w / a.aspect))
                    offset = (h - n) // 2
                    img = img[offset : offset + n]""",
        """                    if (w,h)!=(640,360):
                        raise ValueError("Tam 16:9 giriş sağlanmadı")
                    scaled=dimensions(w,h)""",
    )
    s = replace(
        s,
        "                        **parts,",
        """                        **parts,
                        scaled=scaled,
                        geometry=pipe.geometry,
                        track_ms=this.track_ms,
                        temporal_ms=this.temporal_ms,""",
    )
    s = replace(
        s, '    p.add_argument("--aspect", type=float, default=1113 / 355)\n', ""
    )
    s = replace(
        s,
        "            effective_fps=",
        """            missed_slots=max(0,a.seconds*a.hz-count["scheduled"])+count["no_sample"],
            effective_fps=""",
    )
    return s


def link(s):
    s = replace(
        s,
        "from itertools import combinations",
        "from itertools import combinations\nfrom time import perf_counter",
    )
    s = replace(
        s,
        "        ilerle(self.last, t)",
        "        tic=perf_counter()\n        ilerle(self.last, t)",
    )
    s = replace(
        s,
        "        if self.regions:",
        "        middle=perf_counter()\n        self.track_ms=(middle-tic)*1000\n        if self.regions:",
    )
    s = replace(
        s,
        "            return events, sum(v",
        "            self.temporal_ms=1000*(perf_counter()-middle)\n            return events, sum(v",
    )
    s = replace(
        s,
        "        return events, sum(int",
        "        self.temporal_ms=1000*(perf_counter()-middle)\n        return events, sum(int",
    )
    return s


def stills(s):
    s = replace(
        s, "    pred, classes = {}, {}", "    pred, classes, geometry = {}, {}, {}"
    )
    s = replace(
        s,
        "        pred[k] = boxes",
        "        geometry[k]=pipe.geometry\n        pred[k] = boxes",
    )
    s = replace(
        s,
        "        architecture=platform.machine(),",
        "        geometry=geometry,\n        architecture=platform.machine(),",
    )
    return s


def phases(s):
    s = replace(
        s,
        "from surekli import atomic",
        "from surekli import atomic\nfrom kart_olc import eligible",
    )
    s = replace(
        s,
        '        ("tidl", "wide_recall", "val", 0),',
        """        ("recall-val", "recall", "val", 0),
        ("tidl", "wide_recall", "val", 0),
        ("base-flow", "base", "video", 6),
        ("wide-flow", "wide_recall", "video", 6),
        ("strict-flow", "strict", "video", 6),
        ("recall-flow", "recall", "video", 6),
        ("base-stable", "base", "video", 900),
        ("recall-stable", "recall", "video", 900),""",
    )
    s = replace(
        s,
        '        ("five", "wide_recall", "video", 20),',
        '        ("five", "base", "video", 20),',
    )
    s = replace(
        s,
        '        "quick": [',
        """        "flow": ["base-flow","wide-flow","strict-flow","recall-flow"],
        "compare": ["base-val","candidate-val","strict-val","recall-val"],
        "quick": [""",
    )
    s = replace(
        s,
        "        minimum = seconds + 85 if seconds else 80",
        """        if name=="five" and not eligible(out,state):
            print("5 Hz için kararlı 900 saniyelik temel koşu gerekli",flush=True)
            continue
        minimum = seconds + 85 if seconds else 80""",
    )
    s = replace(
        s,
        "            result = json.loads((dest / names[0]).read_text())",
        """            result = json.loads((dest / names[0]).read_text())
            info=result["model"] if kind=="video" else result["engine"]
            if not a.host_ti and (not info["ti_partitions"] or info["ti_dsp_calls"]!=info["detections"]):
                raise ValueError("Eksik TI alt grafik ölçümü")""",
    )
    return s


def options(s, name):
    key = "opts" if name in ("algila", "durus") else "so"
    return replace(
        s,
        key + " = ort.SessionOptions()",
        f'{key} = ort.SessionOptions()\n        from kart_profil import configure\n        configure({key},"{name}")',
    )


def build(archive, folder):
    os.umask(0o077)

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    if sha(archive.read_bytes()) != PRIOR:
        raise ValueError("Önceki açık arşiv özgün değil")
    folder.mkdir(parents=True, exist_ok=False)
    root = folder / TITLE
    root.mkdir()
    with zipfile.ZipFile(archive) as old:
        for i in old.namelist():
            p = Path(i)
            if p.parts[0] != "IZGE-ACIK-PROVA-01" or ".." in p.parts:
                raise ValueError("Arşiv yolu")
            q = root / Path(*p.parts[1:])
            q.parent.mkdir(parents=True, exist_ok=True)
            with q.open("xb") as out:
                out.write(old.read(i))
    for line in (root / "SHA256SUMS").read_text().splitlines():
        x, n = line.split("  ", 1)
        if sha((root / n).read_bytes()) != x:
            raise ValueError("Girdi özeti")
    for p in ("kart_olc.py", "kart_profil.py", "kart_test.py"):
        (root / p).write_bytes((SRC / p).read_bytes())
    changes = dict(
        motor01=engine,
        yerel_ti=host,
        surekli=decode,
        iliskiler=link,
        tam_kare=stills,
        oturum=phases,
    )
    for f in sorted(root.glob("*.py")):
        n = f.stem
        txt = f.read_text()
        if n in changes:
            txt = changes[n](txt)
        if n in ("algila", "durus", "merkez_olc", "yerel_ti"):
            txt = options(txt, n)
        if n == "merkez_olc":
            txt = replace(
                txt,
                'sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))\n',
                "",
            )
        compile(txt, f.name, "exec")
        f.write_text(txt)
    (root / "KULLANIM.md").write_text((SRC / "kart_not.md").read_text())
    data = dict(
        source=PRIOR,
        frames="native",
        video="2560x1440 to 640x360, no crop",
        rules=dict(A0="base", A1="wide_recall", A2="strict", A3="recall"),
        target_hz=2,
        default_policy="base",
        prior_decision="karar.json",
        software={p.name: sha(p.read_bytes()) for p in sorted(root.glob("*.py"))},
        models={p.name: sha(p.read_bytes()) for p in sorted(root.glob("*.onnx"))},
        source_code=sha(Path(__file__).read_bytes()),
    )
    (root / "kart02.json").write_text(json.dumps(data, indent=2))
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text(
        "".join(f"{sha(f.read_bytes())}  {f.relative_to(root)}\n" for f in files)
    )
    output = folder / (TITLE + ".zip")
    with zipfile.ZipFile(output, "x") as z:
        for f in [*files, root / "SHA256SUMS"]:
            i = zipfile.ZipInfo(
                f.relative_to(folder).as_posix(), date_time=(2026, 12, 13, 10, 0, 0)
            )
            i.external_attr = 0o100600 << 16
            z.writestr(i, f.read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=7)
    print(len(files), sha(output.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.archive, args.folder)
