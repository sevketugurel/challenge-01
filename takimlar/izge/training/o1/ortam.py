"""O1 çalışma ortamını anonim olarak kaydet. Seri numarası, ağ ve hesap okunmaz."""

import json
import platform
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone
import cv2
import onnxruntime as ort
import numpy as np


def clean(f):
    return f.read_bytes().replace(b"\0", b" ").decode().strip()


def evidence():
    dev = Path("/proc/device-tree")
    mem = {
        line.split(":")[0]: int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith(("MemAvailable:", "MemTotal:"))
    }
    packages = {}
    for name in [
        "t3-gem-o1-edgeai",
        "t3-onnxruntime",
        "arm-tidl-j722s",
        "t3-edgeai-firmware",
        "t3-gstreamer",
    ]:
        r = subprocess.run(
            ["dpkg-query", "-W", "-f=" + chr(36) + "{Version}", name],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            packages[name] = r.stdout.strip()
    gst = {}
    for name in ["v4l2h265dec", "h265parse", "qtdemux", "appsink", "videorate"]:
        gst[name] = subprocess.run(["gst-inspect-1.0", name], capture_output=True).returncode == 0
    dsps = [
        clean(n / "state")
        for n in Path("/sys/class/remoteproc").glob("remoteproc*")
        if "dsp" in clean(n / "name")
    ]
    return dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        device=clean(dev / "model"),
        chipset=clean(dev / "compatible"),
        os=platform.freedesktop_os_release()["PRETTY_NAME"],
        arch=platform.machine(),
        python=platform.python_version(),
        packages=packages,
        available_providers=ort.get_available_providers(),
        ort=ort.__version__,
        numpy=np.__version__,
        opencv=cv2.__version__,
        gst=gst,
        runtime_libraries=[p.name for p in sorted(Path("/usr/lib").glob("*tidl*.so"))],
        dsp_states=dsps,
        ram_kib=mem,
        free_bytes=shutil.disk_usage(Path.cwd()).free,
        cpu_count=__import__("os").cpu_count(),
        arm_compiler_claim=False,
        local_artifacts=any(
            p.is_file()
            for p in (
                Path("takimlar/izge/model/tidl/izge.json"),
                Path("derleme/durus/izge.json"),
                Path("derleme/merkez/izge.json"),
                Path("main/takimlar/izge/model/tidl/izge.json"),
            )
        ),
        video_role="HEVC playback of permitted public stills, not a live camera",
    )


if __name__ == "__main__":
    print(json.dumps(evidence(), indent=2))
