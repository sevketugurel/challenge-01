"""Açık akış deneyi için sınırlı kaynak listesi. Özel dosya ve öğretmen içermez."""

import argparse
from pathlib import Path
import shutil

from paket import TEAM, manifest


def package(dest):
    dest.mkdir(parents=True)
    for folder, names in [
        ("src", ("akis", "komsuluk", "ti_uyum", "durus", "yama", "merkez")),
        ("training/o1", ("algila", "coz", "canli", "iliskiler", "dilim", "merkez_olc", "birlesim")),
    ]:
        for name in names:
            p = TEAM / folder / (name + ".py")
            if not p.is_file() or p.is_symlink():
                raise ValueError("Kaynak yok")
            compile(p.read_text(), name, "exec")
            (dest / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest / p)
    print(manifest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    package(p.parse_args().dest)
