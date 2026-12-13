"""Yedek yalnız bağımsız yardımcıları içerir. Özel örnek listeleri dışarıda bırakıldı."""

import hashlib
import cv2
import numpy as np
import onnxruntime as ort
from yama import patch


def crop(im, box):
    x, y, u, v = np.asarray(box) * [im.shape[1], im.shape[0], im.shape[1], im.shape[0]]
    w = max(u - x, v - y) * 1.25
    center = np.asarray([(x + u) / 2, (y + v) / 2])
    start = center - w / 2
    mat = np.float32([[1, 0, -start[0]], [0, 1, -start[1]]]) * (256 / w)
    result = cv2.warpAffine(im, mat, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return result, start, w


def predict(session, images):
    pixels = np.asarray(images, dtype=np.float32)[:, :, :, ::-1]
    x = (pixels - np.float32([123.675, 116.28, 103.53])) / np.float32([58.395, 57.12, 57.375])
    a, b = session.run(None, {"input": np.ascontiguousarray(x.transpose(0, 3, 1, 2))})
    points = np.stack([a.argmax(2), b.argmax(2)], axis=2) / 512.0
    scores = np.minimum(a.max(2), b.max(2))
    return points, scores


def measure(imaging, pose, posture, box):
    im, start, w = crop(imaging, box)
    pts, cf = predict(pose, [im, cv2.flip(im, 1)])
    a = pts[0, :5, :]
    order = [1, 0, 2, 3, 4]
    b = pts[1, order, :].copy()
    b[:, 0] = 255 / 256 - b[:, 0]
    # İki yönde de kutunun içinde ve yeterince yakın projeksiyonlar aranır.
    xy = ((a + b) * 0.5 * w + start) / [imaging.shape[1], imaging.shape[0]]
    scale = min(box[2] - box[0], box[3] - box[1])
    inside = (
        (xy[:, 0] >= box[0] - 0.04 * scale)
        & (xy[:, 0] <= box[2] + 0.04 * scale)
        & (xy[:, 1] >= box[1] - 0.04 * scale)
        & (xy[:, 1] <= box[3] + 0.04 * scale)
    )
    dist = np.linalg.norm(a - b, axis=1)
    score = np.minimum(cf[0, :5], cf[1, order])
    reliable = inside & (dist <= 0.06) & (score >= 0.35)
    ok = bool(reliable[2] and (reliable[0] or reliable[1]))
    vector = (a[4] + b[4] - a[3] - b[3]) * 0.5
    orientation = None
    if reliable[3] and reliable[4] and 0.18 <= np.linalg.norm(vector) <= 0.85:
        orientation = round(float(np.degrees(np.arctan2(vector[1], vector[0])) % 180), 2)
    roi = patch(imaging, box)
    pr = posture.predict(roi)
    alt = posture.predict(cv2.flip(roi, 1))
    return dict(
        xy=xy.round(5).tolist(),
        scores=score.astype(float).round(3).tolist(),
        dist=dist.round(4).tolist(),
        good=reliable.tolist(),
        head=ok,
        neck=bool(reliable[3]),
        axis_deg=orientation,
        posture=int(pr.argmax()),
        posture_score=round(float(pr.max()), 4),
        same=bool(pr.argmax() == alt.argmax()),
        origin="pseudo_pose_unverified",
    )


def path(root, k):
    if "/" in k:
        return root / "kare" / (k + ".jpg")
    return root / "arsiv" / (k + ".jpg")


def pose_session(pose_path):
    expected = "1cfd1c86e0d9e5d5f95178bcd95ee9a4e8386a624cd3c57519f27ff58cac7f28"
    if hashlib.sha256(pose_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Poz modeli imzası değişti")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(pose_path), opts, providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[1:] == [3, 256, 256]
    return session
