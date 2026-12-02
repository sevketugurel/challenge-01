# İzge · İlk T3 Gemstone O1 Oturumu Kılavuzu (Runbook)

Bu kılavuz, **kendi T3 Gemstone O1** kartınızda (**T3 Gemstone OS Minimal v2026.1 · Ubuntu 22.04 + t3-gem-o1-edgeai 11.0**) internet, kamera ve ekran olmadan ilk hazırlık demosunu ve jüri provasını tek adımda çalıştırmak içindir.

## 1. Dosya yerleşimi

Yerel upstream kopyasındaki `olcum/` ve `takimlar/izge/` klasörlerini kartta `$HOME/izge-o1/` altına aynı yapıyla kopyalayın. Özel ONNX ağırlığını açık teslim klasörüne koymadan, kartta ayrı bir dizinde tutun:

- Takım kodu ve resmî ölçüm betikleri: `$HOME/izge-o1/` (`olcum/`, `takimlar/izge/`)
- Özel ONNX ağırlığı (yalnız yerel diskte): `$HOME/izge-model/rfdetr-large.onnx`
  - Mac'teki hazır kopya: `<izge-repo>/artifacts/gemstone-o1-local/rfdetr-large.onnx`
  - Doğrulanmış ONNX SHA256: `510495a5c92a5559ff57cb2473773d2b76ba20775572dde3485ff3bf39d0fb48`
  - Kaynak PyTorch checkpoint SHA256 (`experiments/rfdetr_det/cow.model.lock.json`): `7a4cc3e72b48407e522add9576dc3b1fc1cb7669f013805d5e607dd8ed91465f`

## 2. Kendi O1 oturumunuz için kesin tek komut (tek kare demosu)

Aşağıdaki tek komut, çevrimdışı ve ekransız olarak yerel ONNX modelinin SHA256 özetini doğrular, `/opt/t3-edgeai-env` varsa yükler, ısınma + 3 sıcak ileri geçişle gerçek sınıf skorlarını, kaynak piksel `xyxy` kutularını, sayım JSON'unu ve işaretli görseli üretir:

```bash
IZGE_MODEL_PATH="$HOME/izge-model/rfdetr-large.onnx" \
  bash "$HOME/izge-o1/takimlar/izge/ilk-demo.sh" \
  "$HOME/izge-o1/takimlar/izge/test-seti/goruntuler/barncam-01-02_frame_43.jpg"
```

Üretilen dosyalar (`$HOME/izge-o1-sonuc/`):
- `kare.json`: `model.model_sha256`, `model.sha256_verified`, `model.providers_active`, `model.tidl_provider_available`, `model.tidl_artifacts_ready`, `model.tidl_subgraph_count`, `model.tidl_active`, `model.input_resolution` (`[704, 704]`), `model.score_threshold` (`0.3`), `model.load_ms`, `warmup_ms`, `timing_ms` (`inference_mean_ms`, `inference_p95_ms`, `total_ms`), `count`, `detections` (`class_id=0`, `class_name="cow"`, `score`, `bbox_xyxy`) ve `label_diagnostics`.
- `kare.jpg`: kaynak çözünürlükte kutu, skor ve üst özet şeridi çizilmiş görsel.

Özel bir ahır karesi deneyecekseniz hem girdiyi hem çıktı klasörünü (`IZGE_DEMO_OUT`) yerel ve özel bir dizinde tutun; çıktı görsellerini hiçbir harici hizmete yüklemeyin:

```bash
IZGE_MODEL_PATH="$HOME/izge-model/rfdetr-large.onnx" \
IZGE_DEMO_OUT="$HOME/izge-ozel-sonuc" \
  bash "$HOME/izge-o1/takimlar/izge/ilk-demo.sh" "$HOME/izge-ozel-kare/kare.jpg"
```

`ilk-demo.sh` göreceli yolları da mevcut çalışma dizininden güvenle çözer.

## 3. Resmî jüri provası (`olcum/calistir.py`)

`olcum/calistir.py` takım klasörünü geçici çalışma kopyasına kopyaladığı için `IZGE_MODEL_PATH` mutlaka **mutlak yol** olmalıdır. O1'de varsayılan ağ izolasyonu (`unshare --net`) ile çalıştırın:

```bash
cd "$HOME/izge-o1"
sudo env IZGE_MODEL_PATH="$HOME/izge-model/rfdetr-large.onnx" IZGE_PROVIDER=cpu \
  python3 olcum/calistir.py --takim izge
```

Beklenen doğrulama ölçütleri:
- Süreç çıkış kodu `0`
- `sonuclar/<tarih-saat>/izge/durum.json` içinde `"durum": "basarili"`
- `sonuclar/<tarih-saat>/izge/cikti/sonuc.json` içinde `"metrik_adi": "count_mae"`, `"metrik_degeri": 1.5`, `"ornek_sayisi": 2`
- `sonuclar/<tarih-saat>/izge/cikti/rapor.json` içinde kare başına gerçek etiket (`14` ve `5`), tahmin (`17` ve `5`), gerçek sınıf skorları ve kaynak `xyxy` kutuları.

Not: Referans ortamda `requirements.txt` yorumlardan oluşur; sistemde `numpy`, `t3-onnxruntime` ve `cv2`/`PIL` paketlerinin hazır olduğu varsayılır (`kurulum.sh` bunları `kurulum.log` içine yazar).

## 4. TIDL derleme denemesi ve SDK uyumlu alternatif ölçümü (O1 / Edge AI 11.0)

`TIDLExecutionProvider` sağlayıcısının listede görünmesi katmanların hızlandırıcıda çalıştığını kanıtlamaz. Fiili TIDL kanıtı için derlenmiş `*_net.bin` alt grafları, O1 üzerinde yürütme ve aynı karede CPU paritesi gerekir:

```bash
source /opt/t3-edgeai-env
sudo -E python3 "$HOME/izge-o1/takimlar/izge/training/compile_tidl.py" \
  --model "$HOME/izge-model/rfdetr-large.onnx" \
  --calibration-dir "$HOME/izge-o1/takimlar/izge/test-seti/goruntuler" \
  --artifacts-dir "$HOME/izge-tidl-artifacts" \
  --report-json "$HOME/izge-o1-sonuc/tidl_compile_report.json"
```

RF-DETR Large grafındaki `GridSample` (4), `LayerNormalization` (52), `Erf` (12), `Sin`/`Cos` (8), `GatherElements` (2), `TopK` (1) ve `Where` (8) operatörlerinden biri TIDL 11.0'da tıkanırsa, somut hata `tidl_compile_report.json` içine yazılır. Bu durumda CPU'da bırakılacak operatörlerle `--deny-list GridSample,GatherElements,TopK,Where` denenebilir; yine de verimli alt graf oluşmazsa SDK uyumlu CNN alternatifi (ör. TI Edge AI 11.0 örneklerindeki YOLOX-nano/s) ana RF-DETR metrikleriyle karıştırılmadan ayrı ölçülür:

```bash
sudo -E python3 "$HOME/izge-o1/takimlar/izge/training/benchmark_sdk_fallback.py" \
  --model /opt/edgeai-test-data/models/yolox_s_lite.onnx \
  --label yolox_s_lite_sdk \
  --provider tidl \
  --tidl-artifacts /opt/edgeai-test-data/models/yolox_s_lite_tidl \
  --image "$HOME/izge-o1/takimlar/izge/test-seti/goruntuler/barncam-01-02_frame_43.jpg" \
  --output-json "$HOME/izge-o1-sonuc/sdk_fallback_tidl.json"
```

## 5. Kalan engeller ve açık konular

1. **Fiziksel O1 üzerinde çalışma ve hız ölçümü yapılmadı:** Şimdiye kadar yalnızca Mac CPU ve ARM64 Linux (Docker) üzerinde doğrulandı; gerçek O1 CPU gecikmesi ve bellek kullanımı kart oturumunda ölçülecektir.
2. **TIDL derleme ve hızlandırıcı kanıtı eksik:** Geliştirme makinesinde `TIDLCompilationProvider` yoktur (`env_unavailable`); RF-DETR Large'ın AM67A Edge AI 11.0 TIDL'de kaç alt graf oluşturduğu ve olası operatör engeli O1/x86 TI SDK ortamında sınanmalıdır.
3. **Kamuya açık ağırlık dağıtımı (`model/indir.txt`):** Özel ağırlık kopyası açık klasöre konulmamıştır; nihai jüri tesliminden önce izinli HuggingFace veya Kaggle bağlantısı + SHA256 `model/indir.txt`'ye eklenmelidir.
4. **Geniş etiketli test seti ve canlı demo videosu:** `test-seti/` şu an ilk çalıştırma için 2 lisanslı Zenodo karesi içerir; teslim öncesi genişletilmiş etiketli test seti, takım GitHub hesapları ve kendi O1 + kamerayla çekilmiş 30–90 sn canlı video eklenecektir.
