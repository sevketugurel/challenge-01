# İzge · T3 Gemstone O1 Segmentasyon ve Karşılaştırma Kılavuzu (Runbook)

Bu kılavuz, **T3 Gemstone O1** kartınızda (**T3 Gemstone OS Minimal v2026.1 · Ubuntu 22.04 + t3-gem-o1-edgeai 11.0**) internet, kamera ve ekran olmadan **örneklem segmentasyonu (instance segmentation)** modellerini (`YOLO26x-seg`, `YOLO11x-seg`, `RF-DETR-Seg-Large`) tek komutla çalıştırmak, jüri provasını yürütmek ve sonuçları MLflow 3.9'a (`Runs` + `Registered Models` + `Traces` + maskeli gerçek kareler) aktarmak içindir.

## 1. Doğrulanmış Segmentasyon ONNX Modelleri

Kutu tabanlı modeller yerine tüm hat **piksel maskeli segmentasyon** üzerine kuruludur:

| Model | ONNX Dosyası | Giriş | Sınıf İndeksi (`cow`) | Ön İşleme | Doğrulanmış ONNX SHA256 |
|---|---|---:|---:|---|---|
| **YOLO26x-seg** | `yolo26x-seg.onnx` | `704×704` | `19` | Letterbox (114), `/255` | `365ce5949946e2a75ddf0842e0932b02e66a664ea36dd252c7f15f310d327fc9` |
| **YOLO11x-seg** | `yolo11x-seg.onnx` | `704×704` | `19` | Letterbox (114), `/255` | `48c14e234c859c97f59b8ecaf9acfb8294dea7823eb8ca109f51c28903440ca6` |
| **RF-DETR-Seg-Large** | `rfdetr-seg-large.onnx` | `504×504` | `21` | Doğrudan ölçekleme + ImageNet norm | `46954b76746683a4fd1f613510f3296006eff71efcc89f78e751cff130ce224b` |

## 2. O1 Randevusunda Tek Komutla Segmentasyon Karşılaştırması

Hazır karşılaştırma kitini (`izge-o1-seg-benchmark.tar.gz`) kartta açıp klasöre geçin. Üç segmentasyon paketi, ortak lisanslı test kareleri ve eğitim grubu kalibrasyon görüntüleri arşivdedir. Tek komut:

```bash
sudo bash benchmark/karsilastir.sh
```

Komut sırasıyla `YOLO26x-seg`, `YOLO11x-seg` ve `RF-DETR-Seg-Large` için **CPU** ve **TIDL** kulvarlarını ayrı süreçlerde çalıştırır:
- Isınma sonrasında her kare üçer kez ölçülür (çözülmüş RGB görüntüden maske çözümü ve sayıma kadar uçtan uca süre).
- Her model/sağlayıcı kulvarı için yarı saydam renkli **segmentasyon maskesi + kontur + duruş vekili (`S`/`L`) + skor** çizilmiş gerçek kare görselleri `sonuclar/<oturum>/<kulvar>/annotated/` altına kaydedilir.
- `TIDLExecutionProvider` kulvarı, ONNX Runtime profil kaydında fiili `TIDLExecutionProvider` çekirdek yürütmesi doğrulanmadıkça hız/doğruluk metriği yayımlamaz (`status="unavailable"` yazar).

### MLflow 3.9 Eşitlemesi (Runs + Models + Traces + Maskeli Kareler)

Kart çevrimdışıysa `sonuclar/<oturum>` klasörünü geliştirme bilgisayarına kopyaladıktan sonra çalıştırın (veya kartta ağ varsa `MLFLOW_TRACKING_URI` ile doğrudan verin):

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python3 benchmark/sync_mlflow.py sonuclar/<oturum>
```

- **Deney adı:** `Izge-Gemstone-O1-Benchmark`
- **Registered Models:** `Izge-O1-YOLO26x-seg`, `Izge-O1-YOLO11x-seg`, `Izge-O1-RF-DETR-Seg-Large` (SHA256 etiketli `instance_segmenter` sürümleri).
- **Traces:** Her kulvar için kök `CHAIN` izi ve her kare için tam segmentasyon örneklerini (`bbox_xyxy`, `score`, `mask_area_px`, `posture_proxy`, `mask_coverage_pct`, `latency_ms`) içeren `segment_frame` alt adımları kaydedilir ve okuma doğrulaması (`get_trace`) yapılır.

## 3. Tek Kare Segmentasyon Demosu (`ilk-demo.sh`)

```bash
IZGE_MODEL_PATH="$HOME/izge-model/yolo26x-seg.onnx" \
  bash "$HOME/izge-o1/takimlar/izge/ilk-demo.sh" \
  "$HOME/izge-o1/takimlar/izge/test-seti/goruntuler/barncam-01-02_frame_43.jpg"
```

`RF-DETR-Seg-Large` ile çalıştırmak için:

```bash
IZGE_MODEL_PATH="$HOME/izge-model/rfdetr-seg-large.onnx" \
IZGE_CLASS_INDEX=21 \
IZGE_INPUT_SIZE=504 \
IZGE_EXPECTED_SHA256="46954b76746683a4fd1f613510f3296006eff71efcc89f78e751cff130ce224b" \
  bash "$HOME/izge-o1/takimlar/izge/ilk-demo.sh" \
  "$HOME/izge-o1/takimlar/izge/test-seti/goruntuler/barncam-01-02_frame_43.jpg"
```

## 4. Resmî Jüri Provası (`olcum/calistir.py`)

```bash
cd "$HOME/izge-o1"
sudo env IZGE_MODEL_PATH="$HOME/izge-model/yolo26x-seg.onnx" IZGE_PROVIDER=cpu \
  python3 olcum/calistir.py --takim izge
```

## 5. TIDL Derleme Komutu (`training/compile_tidl.py`)

```bash
source /opt/t3-edgeai-env
sudo -E python3 "$HOME/izge-o1/takimlar/izge/training/compile_tidl.py" \
  --model "$HOME/izge-model/yolo26x-seg.onnx" \
  --preprocess yolo \
  --input-size 704 \
  --calibration-dir "$HOME/izge-o1-benchmark/calibration" \
  --artifacts-dir "$HOME/izge-tidl-yolo26x-seg" \
  --report-json "$HOME/izge-o1-sonuc/tidl_yolo26x_seg_report.json"
```
