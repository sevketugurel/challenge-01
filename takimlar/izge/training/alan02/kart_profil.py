"""Üç ağ için ayrı yerleşim denetimi. Süre ölçümünde profil toplama kapalıdır."""

import os
from pathlib import Path

_TEMP = None


def configure(opts, name):
    if _TEMP is not None:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(_TEMP / name)


def main():
    import argparse
    import json
    import platform
    import sys
    import tempfile
    import time

    import cv2
    from motor01 import Pipeline
    from oturum import authorized, integrity
    from kart_olc import profile_nodes

    global _TEMP
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--host-ti", type=Path)
    p.add_argument("--authorized-until")
    p.add_argument("--center-artifacts", type=Path)
    p.add_argument("--posture-artifacts", type=Path)
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    board = platform.machine() == "aarch64" and sys.platform == "linux"
    if board == bool(a.host_ti) or (
        not board and (a.center_artifacts or a.posture_artifacts)
    ):
        raise ValueError("Donanım ve model kaynağı uyuşmuyor")
    until = authorized(a.authorized_until)
    if board and (not until or not 90 < until - time.time() < 86400):
        raise ValueError("Geçerli kart oturumu ve en az 90 saniye gerekli")
    if root in a.out.resolve().parents or a.out.exists():
        raise ValueError("Paket dışındaki yeni dosyaya kaydedin")
    sig = integrity()
    with tempfile.TemporaryDirectory() as tmp:
        _TEMP = Path(tmp)
        pipe = Pipeline(
            root / "merkez.onnx",
            root / "durus.onnx",
            a.host_ti,
            a.center_artifacts,
            a.posture_artifacts,
        )
        for f in sorted((root / "val").glob("Z1-*.jpg"))[:3]:
            if until and until - time.time() < 15:
                raise TimeoutError("Yetki bitiyor")
            pipe.run(cv2.imread(str(f)), "recall")
        if pipe.pose_calls == 0:
            raise ValueError("Duruş ağına girdi yok")
        info = dict(
            bundle=sig,
            backend="board" if board else "host",
            model=pipe.profile(),
            detector=profile_nodes(pipe.y.sess if board else pipe.y.session),
            center=profile_nodes(pipe.c.sess),
            posture=profile_nodes(pipe.pose.session),
        )
        _TEMP = None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as fp:
        json.dump(info, fp, indent=2)
    print(info["backend"], info["model"]["detections"], info["model"]["ti_dsp_calls"])


if __name__ == "__main__":
    import kart_profil

    kart_profil.main()
