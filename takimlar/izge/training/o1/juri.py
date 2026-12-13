"""Ölçüm betiklerinin değişmediğini doğrula ve asgari jüri ekini üret."""

from pathlib import Path
import argparse
import re
import subprocess
from paket import manifest, TEAM

UPSTREAM = "4b76cf77bb9aae4140ffec2facc717f4a0ac3b27"


def add(target):
    target.mkdir(parents=True)
    for name in ["olcum/kontrol.py", "olcum/calistir.py", "sablon/README.md", "sablon/LICENSE"]:
        raw = Path(name).read_bytes()
        if raw != subprocess.check_output(["git", "show", UPSTREAM + ":" + name]):
            raise ValueError("Resmî referans uyuşmuyor")
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
    for name in ["requirements.txt", "apt.txt", "README.md"]:
        raw = (TEAM / name).read_text()
        if name.endswith(".txt") and any(line.split("#")[0].strip() for line in raw.splitlines()):
            raise ValueError("Bu prova kartta paket kurmaz")
        if name == "README.md":
            # Sadece tam kaynak paketindeki yerel geliştirme eklerine giden bağlantıları düz yaz.
            raw = re.sub(r"\[([^]]+)\]\(((?:training|docs|model)/[^)]+)\)", r"\1 (`\2`)", raw)
        dst = target / TEAM / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw)
    print(manifest(target, "JURI.sha256"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    add(parser.parse_args().out)
