"""Açık kart provasına yalnız dört doğrulanmış işlev ile sanal A5 yükünü ekler."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import zipfile
from kart_paket import replace

SOURCE = Path(__file__).parent
PARENT = "5ecd327b841fed1e3f3ad29aa9d498ad2ee8202c2fe3f1cf35d7a54df26e42b7"
NAME = "IZGE-ACIK-PROVA-02-A5"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def function(module, name):
    source = (SOURCE / module).read_text()
    (node,) = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    return ast.get_source_segment(source, node)


def rules():
    items = {k: function("alan_motor.py", k) for k in ("roi", "signal", "merge")}
    items["standalone"] = function("ayri_sure.py", "standalone")
    code = '''"""Sadece uygulama kuralları. Tüm konumlar dışarıdan alınır."""
from time import perf_counter

import numpy as np

from merkez import iou
from komsuluk import projection, distance
from politika import project
'''
    code += "\n\n\n" + "\n\n\n".join(items.values()) + "\n"
    return code, {k: sha(s.encode()) for k, s in items.items()}


def phases(s):
    s = replace(
        s,
        '        ("control-val", "wide_recall", "val", 0),',
        """        ("control-val", "wide_recall", "val", 0),
        ("density-base","base","video",20),
        *[(f"regional{i}-flow","base","video",20) for i in (1,2,3)],
        *[(f"regional{i}-stable","base","video",900) for i in (1,2,3)],""",
    )
    s = replace(
        s,
        '        "research": [',
        """        "density":["density-base","regional1-flow","regional2-flow","regional3-flow"],
        "research": [""",
    )
    s = replace(
        s,
        '            if x[0] not in ("five",',
        '            if not x[0].startswith(("regional","density")) and x[0] not in ("five",',
    )
    s = replace(
        s,
        '            path = ROOT / "g5.mp4"',
        '''            if name.startswith("regional"):
                args.extend(["--regions",str(int(name[8]))])
            path = ROOT / "g5.mp4"''',
    )
    return s


def stream(s):
    s = replace(
        s,
        "    pipe = load(a)",
        """    if a.regions and (a.policy!="base" or a.hz!=2):
        raise ValueError("Sanal A5 deneyi yalnız 2 Hz ve temel modelle çalışır")
    pipe = load(a)
    if a.regions:
        from kart_bolge import regional, TARGETS""",
    )
    s = replace(
        s,
        "            policy=a.policy,",
        """            policy="regional" if a.regions else a.policy,
            synthetic_regions=TARGETS[:a.regions] if a.regions else [],
            cost_only=bool(a.regions),""",
    )
    s = replace(
        s,
        "                    boxes, classes, parts = pipe.run(img, a.policy)",
        """                    if a.regions:
                        boxes,classes,parts=regional(pipe,img,a.regions)
                        count["regional_calls"]+=parts["regional_calls"]
                        count["regional_added"]+=parts["regional_added"]
                    else:
                        boxes, classes, parts = pipe.run(img, a.policy)""",
    )
    s = replace(
        s,
        "    run(p.parse_args())",
        """    p.add_argument("--regions",type=int,choices=[0,1,2,3],default=0)
    run(p.parse_args())""",
    )
    return s


def package(archive, out):
    if sha(archive.read_bytes()) != PARENT:
        raise ValueError("Öncül arşiv değişti")
    out.mkdir(parents=True, exist_ok=False)
    root = out / NAME
    root.mkdir()
    with zipfile.ZipFile(archive) as z:
        for path in z.namelist():
            p = Path(path)
            if p.parts[0] != "IZGE-ACIK-PROVA-02" or ".." in p.parts:
                raise ValueError("Arşiv yolu")
            q = root / Path(*p.parts[1:])
            q.parent.mkdir(exist_ok=True, parents=True)
            with q.open("xb") as f:
                f.write(z.read(path))
    src, sigs = rules()
    if sigs != {
        "roi": "5f4cbc5fe457ce8574ab3dc5edd952da86c863527aafbb6cfd24c20714b166b5",
        "signal": "4218f8baa85a3f58cb32f971d2b897a9870beefed0e38adea7fa00b106cbf2aa",
        "merge": "0b52234298a584e9cfbfdd9e83ea078181cd4cb98e6366d9ee948d74bf6a1a4d",
        "standalone": "4e1f990254338e292d1147e250dd7f5a1e8b41b49f46ec6587feb09007695154",
    }:
        raise ValueError("Doğrulanmamış A5 kuralı")
    (root / "kart_kural.py").write_text(src)
    for item in ("kart_bolge.py", "kart_bolge_test.py"):
        (root / item).write_bytes((SOURCE / item).read_bytes())
    for item, fn in (("oturum.py", phases), ("surekli.py", stream)):
        f = root / item
        f.write_text(fn(f.read_text()))
    for f in root.glob("*.py"):
        compile(f.read_text(), f.name, "exec")
    (root / "KULLANIM.md").write_text(
        (root / "KULLANIM.md").read_text() + (SOURCE / "kart_a5.md").read_text()
    )
    config = root / "kart02.json"
    meta = json.loads(config.read_text())
    meta["software"] = {p.name: sha(p.read_bytes()) for p in sorted(root.glob("*.py"))}
    meta.update(
        previous_bundle=PARENT,
        region_builder=sha(Path(__file__).read_bytes()),
        rules_sha=sigs,
        regional_cost="synthetic only",
    )
    config.write_text(json.dumps(meta, indent=2))
    items = sorted(f for f in root.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    manifest = root / "SHA256SUMS"
    manifest.write_text(
        "".join(
            sha(f.read_bytes()) + "  " + str(f.relative_to(root)) + "\n" for f in items
        )
    )
    target = out / (NAME + ".zip")
    with zipfile.ZipFile(target, "x") as z:
        for f in [*items, manifest]:
            entry = zipfile.ZipInfo(
                f.relative_to(out).as_posix(), date_time=(2026, 12, 13, 10, 0, 0)
            )
            entry.external_attr = 0o100600 << 16
            z.writestr(entry, f.read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=7)
    print(len(items), sha(target.read_bytes()))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    package(a.archive, a.out)
