# src/

Kart üzerinde (ve yerel doğrulamada) çevrimdışı, ekransız çalışan tek girişli çıkarım ve değerlendirme kodu bu klasördedir.

- `izge_demo.py`: Tek giriş noktası (`predict`, `evaluate`, `inspect-model`).
- `izge_o1/runtime.py`: ONNX Runtime oturum yükleyici, SHA256 doğrulama, CPU/TIDL sağlayıcı seçimi ve yükleme/sıcak gecikme ölçümü.
- `izge_o1/postprocess.py`: Sabit RF-DETR ONNX export varyantı (`dets=normalized cxcywh`, `labels=logits`) çözücüsü, kaynak piksel `xyxy` dönüşümü ve tek sınıflı etiket indeksi tanılaması.
- `izge_o1/image_io.py`: Ekransız görüntü okuma, RF-DETR ön işleme ve işaretli görsel üretimi (`cv2` -> `PIL` -> saf Python P6 PPM).
- `izge_o1/dataset.py`: Etiketli `test-seti/` yükleyici (YOLO `goruntuler/`+`etiketler/` veya `etiketler.csv`) ve sayım MAE/RMSE metrikleri.
- `izge_o1/cli.py`: Birleşik komut satırı akışı; hem tek kare demosunu hem `degerlendir.sh` jüri ölçümünü çalıştırır.
