"""Yalnız açık A5 provasına bağımsız A6 ekle. Eski arşiv ve koşular aynı kalır."""

import argparse
from pathlib import Path
import json
import os
import zipfile
from kart_bolge_paket import sha, function, SOURCE, replace

PARENT = "2446fe97628e1fdf2d8d96eafc835e7ccedb90174100865d23414cbd775f7ac1"
TITLE = "IZGE-ACIK-PROVA-02-A6"
SIG = {
    "single": "fd81258b26e8536854e687286a1003d980864ee23ae2f5893e6831dd4b0cdc20",
    "geo": "d5baf48518b996a46386fe66167f58d54bef259345e119072b875e8f323d146e",
    "dims": "0f5526d56837028c3c89f25374bd0b0f09904387b8b7b3ee2e35b53ed2c92515",
    "crop_geom": "cec4e2444fbf91b6c5500e5a69f5966d50a251cb5328449f8d517feabc063a3d",
}


def patch_session(s):
    s = replace(
        s,
        '        ("density-base","base","video",20),',
        """        ("density-base","base","video",20),
        ("bir","base","video",20),
        ("bir-stable","base","video",900),""",
    )
    s = replace(
        s,
        'startswith(("regional","density"))',
        'startswith(("regional","density","bir"))',
    )
    return replace(
        s,
        '            if name.startswith("regional"):',
        """            if name in ("bir","bir-stable"):
                args.extend(["--regions","3","--shared"])
            if name.startswith("regional"):""",
    )


def patch_stream(s):
    s = replace(
        s,
        "    if a.regions and (a.policy",
        """    if a.shared and a.regions!=3:
        raise ValueError("A6 yalnız üç sanal diziyle karşılaştırılır")
    if a.regions and (a.policy""",
    )
    s = replace(
        s,
        "        from kart_bolge import regional, TARGETS",
        """        from kart_bolge import regional, TARGETS
        if a.shared:
            from kart_bir import shared as regional""",
    )
    s = replace(
        s,
        'policy="regional" if a.regions',
        'policy="A6" if a.shared else "regional" if a.regions',
    )
    return replace(
        s,
        '    p.add_argument("--regions",',
        '    p.add_argument("--shared",action="store_true")\n    p.add_argument("--regions",',
    )


def build(origin, d):
    if sha(origin.read_bytes()) != PARENT:
        raise ValueError("A5 dosya özeti uyuşmuyor")
    d.mkdir(exist_ok=False, parents=True)
    root = d / TITLE
    with zipfile.ZipFile(origin) as z:
        for name in z.namelist():
            p = Path(name)
            if p.parts[0] != "IZGE-ACIK-PROVA-02-A5" or ".." in p.parts:
                raise ValueError("Arşiv yolu")
            f = root / Path(*p.parts[1:])
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("xb") as w:
                w.write(z.read(name))
    rules = root / "kart_kural.py"
    definitions = (
        "\n\ndef check(ok,msg):\n    if not ok:\n        raise ValueError(msg)\n"
    )
    for name, sig in SIG.items():
        txt = function("bir_gecis.py" if name == "single" else "alan_motor.py", name)
        if sha(txt.encode()) != sig:
            raise ValueError("A6 kuralı değişti")
        definitions += "\n\n" + txt + "\n"
    rules.write_text(rules.read_text() + definitions)
    for name, fun in [("oturum.py", patch_session), ("surekli.py", patch_stream)]:
        p = root / name
        p.write_text(fun(p.read_text()))
    for name in ("kart_bir.py", "kart_bir_test.py"):
        (root / name).write_bytes((SOURCE / name).read_bytes())
    for f in root.glob("*.py"):
        compile(f.read_text(), f.name, "exec")
    f = root / "KULLANIM.md"
    f.write_text((SOURCE / "kart_a6.md").read_text() + "\n" + f.read_text())
    f = root / "kart02.json"
    m = json.loads(f.read_text())
    m.update(
        a5=PARENT,
        shared_builder=sha(Path(__file__).read_bytes()),
        max_shared=1,
        software={k.name: sha(k.read_bytes()) for k in sorted(root.glob("*.py"))},
    )
    m["rules_sha"].update(SIG)
    f.write_text(json.dumps(m, indent=2))
    items = sorted(f for f in root.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    manifest = root / "SHA256SUMS"
    manifest.write_text(
        "".join(
            sha(p.read_bytes()) + "  " + str(p.relative_to(root)) + "\n" for p in items
        )
    )
    path = d / (TITLE + ".zip")
    with zipfile.ZipFile(path, "x") as z:
        for p in [*items, manifest]:
            item = zipfile.ZipInfo(
                str(p.relative_to(d)), date_time=(2026, 12, 13, 10, 0, 0)
            )
            item.external_attr = 0o100600 << 16
            z.writestr(item, p.read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=7)
    print(len(items), sha(path.read_bytes()))


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    build(args.archive, args.dest)
