"""TI 11.0 için derleme önkoşulları ve gerçek derleme girişi. Kart ayarı değiştirmez."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
from yama import tensor


def inspect(model, data, limit=32):
    import onnxruntime as ort

    meta = json.loads((data / "manifest.json").read_text())
    src = data / "train.npz"
    if (
        meta["source"] != "10.5281/zenodo.20426189"
        or hashlib.sha256(src.read_bytes()).hexdigest() != meta["train"]["sha256"]
    ):
        raise ValueError("Kalibrasyon yalnız onaylı açık eğitim bölümünden alınır")
    with np.load(src, allow_pickle=False) as z:
        rng = np.random.default_rng(17)
        take = np.hstack(
            [rng.choice(np.flatnonzero(z["y"] == y), limit // 2, replace=False) for y in (0, 1)]
        )
        rng.shuffle(take)
        x = tensor(z["x"][take])
    cpusession = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    shape = cpusession.get_inputs()[0].shape
    if shape != [1, 1, 80, 80] or not np.all(np.isfinite(cpusession.run(None, {"gray": x[:1]})[0])):
        raise RuntimeError("Girdi ya da CPU denemesi başarısız")
    prerequisites = dict(
        linux_x86_64=platform.system() == "Linux" and platform.machine() == "x86_64",
        target_am67a=os.environ.get("SOC", "").lower() == "am67a",
        tools_configured=bool(os.environ.get("TIDL_TOOLS_PATH"))
        and Path(os.environ.get("TIDL_TOOLS_PATH", "")).is_dir(),
        provider="TIDLCompilationProvider" in ort.get_available_providers(),
    )
    summary = dict(
        onnx_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        shape=shape,
        calibration_train_only=len(x),
        prerequisites=prerequisites,
        compiled=False,
    )
    return summary, x


def compile_model(model, calibration, dest, summary):
    import onnxruntime as ort

    if not all(summary["prerequisites"].values()):
        raise RuntimeError(
            "Linux x86_64, 11.0 TIDL araçları, AM67A SOC ve TI derleme sağlayıcısı gerekli"
        )
    if dest.exists():
        raise FileExistsError("Yeni bir çıktı dizini gerekli")
    dest.mkdir(parents=True)
    opts = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(dest.resolve()),
        "tensor_bits": 8,
        "debug_level": 1,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(calibration),
        "advanced_options:calibration_iterations": 3,
    }
    sess = ort.InferenceSession(
        str(model),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[opts, {}],
    )
    if "TIDLCompilationProvider" not in sess.get_providers():
        raise RuntimeError("Sessiz CPU geri dönüşü")
    sess.disable_fallback()
    for x in calibration:
        sess.run(None, {"gray": x[None]})
    del sess
    if not any(
        p.is_file() and p.stat().st_size > 0 and p.suffix == ".bin" for p in dest.rglob("*")
    ):
        raise RuntimeError("Derlenmiş alt grafikler doğrulanamadı")
    summary.update(
        compiled=True,
        soc="am67a",
        tensor_bits=8,
        binaries={
            p.relative_to(dest).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(dest.rglob("*.bin"))
            if p.is_file()
        },
    )
    (dest / "izge.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--compile", type=Path)
    a = parser.parse_args()
    status, images = inspect(a.model, a.data)
    if a.compile:
        compile_model(a.model, images, a.compile, status)
    print(json.dumps(status))
