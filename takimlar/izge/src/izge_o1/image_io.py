"""Ekransız (headless) ve çevrimdışı görüntü okuma, ön işleme ve çizim yardımcıları.

Öncelik sırası:
1. OpenCV (cv2) — T3 Gemstone O1 Edge AI 11.0 referans ortamında hazır gelir.
2. Pillow (PIL) — OpenCV kurulu olmayan geliştirme ortamları için yedek.
3. Saf Python/NumPy P6 PPM okuyucu/yazıcı — sıfır harici görsel kütüphanesiyle duman testi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

try:
    from PIL import Image, ImageDraw  # type: ignore
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm")


def _read_ppm_p6(path: Path) -> np.ndarray:
    """Saf Python ile ikili P6 PPM görüntüsünü RGB uint8 (H, W, 3) olarak okur."""
    raw = path.read_bytes()
    idx = 0
    tokens: list[bytes] = []
    n = len(raw)

    while len(tokens) < 4 and idx < n:
        ch = raw[idx : idx + 1]
        if ch in (b" ", b"\t", b"\r", b"\n"):
            idx += 1
            continue
        if ch == b"#":
            nl = raw.find(b"\n", idx)
            idx = n if nl == -1 else nl + 1
            continue
        start = idx
        while idx < n and raw[idx : idx + 1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
            idx += 1
        tokens.append(raw[start:idx])

    if len(tokens) < 4 or tokens[0] != b"P6":
        raise ValueError(f"Desteklenmeyen PPM başlığı: {path}")

    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    if maxval != 255:
        raise ValueError(f"Yalnızca 8-bit (maxval=255) P6 PPM desteklenir: {path}")

    # Header sonrası tek ayırıcı boşluk/yeni satırı atla
    if idx < n and raw[idx : idx + 1] in (b" ", b"\t", b"\r", b"\n"):
        idx += 1

    expected = height * width * 3
    payload = raw[idx : idx + expected]
    if len(payload) < expected:
        raise ValueError(
            f"Eksik PPM piksel verisi ({path}): beklenen={expected} bayt, okunan={len(payload)} bayt"
        )
    return np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3)).copy()


def _write_ppm_p6(path: Path, rgb: np.ndarray) -> None:
    """RGB uint8 dizisini ikili P6 PPM olarak yazar."""
    h, w, c = rgb.shape
    if c != 3:
        raise ValueError(f"RGB görüntü 3 kanallı olmalıdır, alınan şekil: {rgb.shape}")
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def load_image_rgb(path: Path) -> np.ndarray:
    """Görüntüyü diskten RGB uint8 (H, W, 3) biçiminde okur."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {image_path}")

    if cv2 is not None:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if Image is not None:
        with Image.open(image_path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    if image_path.suffix.lower() == ".ppm":
        return _read_ppm_p6(image_path)

    raise RuntimeError(
        f"Görüntü okunamadı ({image_path}): cv2 ve PIL bulunamadı (yalnızca P6 .ppm yedeği etkin)."
    )


def resize_rgb_bilinear(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """RGB görüntüyü doğrudan (width, height) hedef çözünürlüğüne çift doğrusal ölçekler."""
    if rgb.shape[0] == height and rgb.shape[1] == width:
        return rgb.copy()

    # torchvision resize(antialias=False): half-pixel centres, replicated border.
    src_h, src_w, _ = rgb.shape
    def coordinates(source, target):
        centers = (np.arange(target, dtype=np.float32) + 0.5) * np.float32(source / target) - 0.5
        return np.clip(centers, 0, source - 1)
    y_coords = coordinates(src_h, height)
    x_coords = coordinates(src_w, width)
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (y_coords - y0)[:, None, None]
    wx = (x_coords - x0)[None, :, None]

    top = rgb[y0][:, x0] * (1.0 - wx) + rgb[y0][:, x1] * wx
    bottom = rgb[y1][:, x0] * (1.0 - wx) + rgb[y1][:, x1] * wx
    out = top * (1.0 - wy) + bottom * wy
    return out.astype(np.float32)


def preprocess_rfdetr(rgb: np.ndarray, input_width: int, input_height: int) -> np.ndarray:
    """RF-DETR standart ön işlemesi: RGB -> doğrudan yeniden boyutlandır -> ImageNet normalize -> NCHW."""
    resized = resize_rgb_bilinear(rgb, width=input_width, height=input_height)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def _draw_rect_numpy(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    h, w, _ = canvas.shape
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return
    t = max(1, thickness)
    canvas[y1 : min(y1 + t, h), x1 : x2 + 1] = color
    canvas[max(0, y2 - t + 1) : y2 + 1, x1 : x2 + 1] = color
    canvas[y1 : y2 + 1, x1 : min(x1 + t, w)] = color
    canvas[y1 : y2 + 1, max(0, x2 - t + 1) : x2 + 1] = color


_INSTANCE_PALETTE_RGB = (
    (16, 224, 136),
    (56, 189, 248),
    (251, 191, 36),
    (244, 114, 182),
    (167, 139, 250),
    (251, 113, 133),
    (52, 211, 153),
    (96, 165, 250),
)


def _blend_instance_masks_rgb(rgb: np.ndarray, detections: list[dict[str, Any]], alpha: float = 0.42) -> np.ndarray:
    """Blend semi-transparent per-instance segmentation masks and crisp 2px contours onto RGB canvas."""
    blended = rgb.astype(np.float32).copy()
    h, w = rgb.shape[:2]
    for idx, det in enumerate(detections):
        mask = det.get("mask")
        if mask is None or not isinstance(mask, np.ndarray) or mask.shape[:2] != (h, w):
            continue
        if not np.any(mask):
            continue
        color = np.asarray(_INSTANCE_PALETTE_RGB[idx % len(_INSTANCE_PALETTE_RGB)], dtype=np.float32)
        blended[mask] = blended[mask] * (1.0 - alpha) + color * alpha
        # Pure-NumPy 2px morphological boundary contour (zero external dependency)
        eroded = mask.copy()
        eroded[1:, :] &= mask[:-1, :]
        eroded[:-1, :] &= mask[1:, :]
        eroded[:, 1:] &= mask[:, :-1]
        eroded[:, :-1] &= mask[:, 1:]
        contour = mask & (~eroded)
        blended[contour] = np.minimum(255.0, color * 1.15)
    return np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)


def render_annotated_image(
    rgb: np.ndarray,
    detections: list[dict[str, Any]],
    output_path: Path,
    banner_text: str | None = None,
) -> Path:
    """Segmentasyon maskelerini, tespit kutularını ve özet bandını ekransız biçimde görsele çizip kaydeder."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    canvas_rgb = _blend_instance_masks_rgb(rgb, detections)
    box_rgb = (0, 210, 120)
    text_bg_rgb = (18, 24, 30)
    text_fg_rgb = (255, 255, 255)

    if cv2 is not None:
        bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        thickness = max(2, int(round(min(h, w) / 380.0)))
        font_scale = max(0.42, min(0.80, min(h, w) / 920.0))
        bg_bgr = (text_bg_rgb[2], text_bg_rgb[1], text_bg_rgb[0])
        fg_bgr = (text_fg_rgb[2], text_fg_rgb[1], text_fg_rgb[0])

        for idx, det in enumerate(detections):
            c_rgb = _INSTANCE_PALETTE_RGB[idx % len(_INSTANCE_PALETTE_RGB)]
            box_bgr = (c_rgb[2], c_rgb[1], c_rgb[0])
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            cv2.rectangle(bgr, (x1, y1), (x2, y2), box_bgr, max(1, thickness - 1))
            posture = det.get("posture_proxy")
            p_tag = f"/{posture[:1].upper()}" if posture in ("standing", "lying") else ""
            label = f"#{idx + 1} {det['score']:.2f}{p_tag}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ly = max(th + 6, y1)
            cv2.rectangle(bgr, (x1, ly - th - 6), (min(w - 1, x1 + tw + 6), ly + baseline), bg_bgr, -1)
            cv2.putText(
                bgr,
                label,
                (x1 + 3, ly - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                fg_bgr,
                1,
                cv2.LINE_AA,
            )

        if banner_text:
            (bw, bh), bbase = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(bgr, (0, 0), (min(w, bw + 14), min(h, bh + bbase + 12)), bg_bgr, -1)
            cv2.putText(
                bgr,
                banner_text,
                (7, bh + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                fg_bgr,
                1,
                cv2.LINE_AA,
            )

        ok = cv2.imwrite(str(out_path), bgr)
        if not ok:
            raise RuntimeError(f"İşaretli görsel OpenCV ile yazılamadı: {out_path}")
        return out_path

    if Image is not None and ImageDraw is not None:
        pil_img = Image.fromarray(canvas_rgb, mode="RGB")
        draw = ImageDraw.Draw(pil_img)
        w, h = pil_img.size
        thickness = max(2, int(round(min(h, w) / 380.0)))

        for idx, det in enumerate(detections):
            c_rgb = _INSTANCE_PALETTE_RGB[idx % len(_INSTANCE_PALETTE_RGB)]
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            draw.rectangle([x1, y1, x2, y2], outline=c_rgb, width=max(1, thickness - 1))
            posture = det.get("posture_proxy")
            p_tag = f"/{posture[:1].upper()}" if posture in ("standing", "lying") else ""
            label = f"#{idx + 1} {det['score']:.2f}{p_tag}"
            tx = max(0, x1)
            ty = max(0, y1 - 14)
            draw.rectangle([tx, ty, min(w - 1, tx + len(label) * 7 + 6), min(h - 1, ty + 14)], fill=text_bg_rgb)
            draw.text((tx + 3, ty + 1), label, fill=text_fg_rgb)

        if banner_text:
            draw.rectangle([0, 0, min(w - 1, len(banner_text) * 7 + 12), min(h - 1, 18)], fill=text_bg_rgb)
            draw.text((6, 3), banner_text, fill=text_fg_rgb)

        pil_img.save(out_path)
        return out_path

    # Saf NumPy yedeği (P6 PPM olarak kaydeder)
    canvas = canvas_rgb.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        _draw_rect_numpy(canvas, x1, y1, x2, y2, box_rgb, thickness=2)
    if out_path.suffix.lower() != ".ppm":
        out_path = out_path.with_suffix(".ppm")
    _write_ppm_p6(out_path, canvas)
    return out_path
