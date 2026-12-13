#!/usr/bin/env bash
# Tek komutla yerel klip inceleme aracını açar. tkinter içeren ilk Python'u seçer; ek paket kurmaz.
# Kullanım:  ./src/izle.sh      (klip dosyalarını pencereden kendiniz seçersiniz; hiçbir yol kaydedilmez)
cd "$(dirname "$0")" || exit 1
command -v ffmpeg >/dev/null || { echo "HATA: ffmpeg yok (macOS: brew install ffmpeg)" >&2; exit 1; }
for p in python3 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 python3.13 python3.12 python3.11 /usr/bin/python3; do
  if command -v "$p" >/dev/null && "$p" -c "import tkinter" 2>/dev/null; then exec "$p" izleme_araci.py "$@"; fi
done
echo "HATA: tkinter içeren bir Python bulunamadı (python.org sürümü veya: brew install python-tk)." >&2; exit 1
