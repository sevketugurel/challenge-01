"""Resmî sonuç sözleşmesi. Ölçülen yalnızca ayrı duruş alt görevidir."""

import argparse
import json
from pathlib import Path

from durus import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--tidl", type=Path)
    a = p.parse_args()
    if not a.model.is_file():
        p.error("Yerel durus.onnx gerekli. Kurulum ve kaynak bilgisi README'de.")
    result, detail, providers = evaluate(a.test_seti, a.model, a.tidl)
    a.cikti.mkdir(parents=True, exist_ok=True)
    for name, content in [("sonuc", result), ("denetim", dict(providers=providers, metrics=detail))]:
        (a.cikti / (name + ".json")).write_text(
            json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
        )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
