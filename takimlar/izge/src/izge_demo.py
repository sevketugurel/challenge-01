#!/usr/bin/env python3
"""İzge T3 Gemstone O1 tek girişli çıkarım ve jüri değerlendirme betiği.

Örnekler:
  Tek kare çıkarımı:
    python3 src/izge_demo.py predict --model model/rfdetr_large_cow.onnx \
      --image /yol/kare.jpg --output-json /tmp/sonuc.json --output-image /tmp/isaretli.jpg

  Jüri test seti değerlendirmesi:
    python3 src/izge_demo.py evaluate --model model/rfdetr_large_cow.onnx \
      --test-set test-seti --output-dir /tmp/cikti
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from izge_o1.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
