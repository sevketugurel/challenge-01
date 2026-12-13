"""Kırpılmış sığır için sınırlı duruş deneyi. Test bölümü seçime girmez."""

import argparse
import hashlib
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from durus import scores
from envanter import read, save
from torch import nn
from yama import CLASSES, SIZE, tensor


def model():
    seq = []
    ch = 1
    for dim in (12, 24, 36, 48):
        seq.extend(
            (nn.Conv2d(ch, dim, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU())
        )
        ch = dim
    seq.extend([nn.AvgPool2d(5), nn.Flatten(), nn.Linear(ch, 2)])
    return nn.Sequential(*seq)


def geometry(ratio, y):
    options = []
    for th in np.arange(0.4, 2.61, 0.02):
        for sign in (-1, 1):
            p = (sign * (ratio - th) > 0).astype(int)
            options.append((scores(y, p)["balanced"], round(float(th), 5), sign))
    _, th, sign = max(options)
    return th, sign


def load_data(folder, fold):
    meta = read(folder / "manifest.json")
    file = folder / (fold + ".npz")
    if (
        hashlib.sha256(file.read_bytes()).hexdigest() != meta[fold]["sha256"]
        or tuple(meta["classes"]) != CLASSES
    ):
        raise ValueError("Özet veya sınıf sırası uyuşmadı")
    with np.load(file, allow_pickle=False) as ar:
        return {k: ar[k] for k in ar.files}


def infer(net, x, batch, device):
    net.eval()
    with torch.inference_mode():
        logits = torch.cat([net(x[j : j + batch].to(device)).cpu() for j in range(0, len(x), batch)])
    return logits.numpy()


def train(data, out, config, device, resume=False, limit=None, exclude_width=None):
    cfg = read(config)
    if cfg["size"] != SIZE:
        raise ValueError("Girdi boyutu")
    seed = cfg["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    a = load_data(data, "train")
    b = load_data(data, "val")
    if set(a["group"]) & set(b["group"]):
        raise ValueError("Gruplar çakışıyor")
    if exclude_width is not None:
        a = {k: v[a["width"] != exclude_width] for k, v in a.items()}
        b = {k: v[b["width"] == exclude_width] for k, v in b.items()}
    th, sign = geometry(a["ratio"], a["y"])
    ref = scores(b["y"], sign * (b["ratio"] - th) > 0)
    x = torch.from_numpy(tensor(a["x"]))
    y = torch.from_numpy(a["y"])
    test = torch.from_numpy(tensor(b["x"]))
    net = model().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    weights = len(y) / (2 * np.bincount(a["y"], minlength=2))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    history = []
    best = -1.0
    run = dict(
        config=cfg,
        data_hash=hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest(),
        exclude_width=exclude_width,
        geometry=[th, sign],
        arch="conv4_v1",
    )
    if resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["run"] != run:
            raise ValueError("Deney kimliği değişti")
        history, best = ck["history"], ck["best"]
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
    elif last.exists() or (out / "best.pt").exists():
        raise FileExistsError("Önceki koşu var. --resume veya yeni çıktı klasörü kullanın")
    print(
        "train/val",
        len(x),
        len(test),
        "parametre",
        sum(p.numel() for p in net.parameters()),
        "geometri",
        ref["balanced"],
        "cihaz",
        device,
        flush=True,
    )
    bs = cfg["batch"]
    for epoch in range(len(history), min(cfg["epochs"], limit or cfg["epochs"])):
        start = time.perf_counter()
        g = torch.Generator().manual_seed(seed + epoch)
        net.train()
        losses = []
        for indices in torch.randperm(len(x), generator=g).split(bs):
            image = x[indices]
            flip = torch.rand((len(image), 1, 1, 1), generator=g) < 0.5
            image = torch.where(flip, image.flip(-1), image)
            # Aynı sınıfta ışık, küçük kontrast ve yansıma değişimleri.
            jitter = torch.rand((len(image), 2, 1, 1), generator=g) - 0.5
            image = (image * (1 + 0.4 * jitter[:, :1]) + 0.20 * jitter[:, 1:]).clamp(-1, 1)
            opt.zero_grad(set_to_none=True)
            val = loss_fn(net(image.to(device)), y[indices].to(device))
            val.backward()
            opt.step()
            losses.append(val.detach().cpu().item())
        pred = infer(net, test, bs, device).argmax(1)
        result = scores(b["y"], pred)
        result.update(
            epoch=epoch + 1,
            loss=round(float(np.mean(losses)), 5),
            elapsed=round(time.perf_counter() - start, 3),
        )
        history.append(result)
        print(result["epoch"], result["balanced"], result["loss"], result["elapsed"], flush=True)
        if result["balanced"] > best:
            best = result["balanced"]
            torch.save(dict(run=run, epoch=epoch + 1, model=net.state_dict()), out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
        torch.save(
            dict(
                run=run, history=history, best=best, model=net.state_dict(), optimizer=opt.state_dict()
            ),
            out / "last.tmp",
        )
        (out / "last.tmp").replace(last)
        save(
            out / "track.json",
            dict(
                run=run,
                device=device,
                torch=str(torch.__version__),
                geometry=ref,
                history=history,
                best=best,
            ),
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("durus.json"))
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--exclude-width", type=int)
    a = p.parse_args()
    train(a.data, a.out, a.config, a.device, a.resume, a.limit, a.exclude_width)
