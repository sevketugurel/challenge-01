"""Yedek yalnız bağımsız yardımcıları içerir. Özel örnek listeleri dışarıda bırakıldı."""

import json


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
