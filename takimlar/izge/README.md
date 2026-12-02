# İzge · T3 Gemstone O1 İlk Hazırlık Demosu

Sabit ahır kamerasından alınan gerçek karelerde sığırları tamamen kart üzerinde, çevrimdışı ve ekransız biçimde tespit edip sayan tek girişli çıkarım ve jüri değerlendirme hattı.

## Problem ve kullanım senaryosu

Büyükbaş hayvancılık işletmelerinde ahır içi sürü sayımı ve gözlemi için sürekli buluta video göndermek bant genişliği, bağlantı kopması ve işletme gizliliği açısından uygun değildir. İzge, yerel ahır görüntüsünü doğrudan **T3 Gemstone O1 (TI AM67A / J722S)** üzerinde işleyerek gerçek sınıf skorlarını, kaynak görüntü piksel koordinatlarını (`xyxy`), kare başına sayımı ve işaretli görseli ağ bağlantısı veya ekran olmadan üretir.

Bu aşama ilk hazırlık demosudur: tek bir birleşik giriş noktası (`src/izge_demo.py`) hem tek yerel kare demosunu (`ilk-demo.sh`) hem de Jüri Heyeti'nin çalıştıracağı değerlendirme betiğini (`degerlendir.sh`) aynı çıkarım motoruyla yürütür.

## Donanım düzeneği

- **Hedef kart ve referans imaj:** T3 Gemstone O1, **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** + **t3-gem-o1-edgeai 11.0** (`t3-onnxruntime`, `arm-tidl-j722s`).
- **İlk hazırlık çalışma modu:** Çevrimdışı, ekransız, yerel dosya girdisi (`predict` / `evaluate`); kamera veya monitör gerektirmez.
- **Canlı saha düzeneği (sonraki aşama):** Takımın kendi O1 kartına bağlanacak sabit ahır kamerası (USB UVC / MIPI CSI) ile 30–90 saniyelik kesintisiz canlı gösterim.

![Düzenek](docs/duzenek.svg)

## Kurulum ve çalıştırma

Referans ortam: **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0**.

Kurulum tamamlandıktan sonra uygulama ve değerlendirme betiği internet bağlantısı olmadan çalışır. Referans ortam `numpy`, OpenCV ve `t3-onnxruntime` paketlerini sistemde hazır sunduğundan `requirements.txt` ve `apt.txt` ek paket kurmaz (PyPI `onnxruntime` kurulup sistemdeki `t3-onnxruntime` paketini gölgelemesin diye). Ayrıntılı dosya aktarımı ve komutlar [ilk oturum kılavuzundadır](RUNBOOK.md).

```bash
# Tek komutla yerel model + tek gerçek kare (sayım JSON + işaretli görsel)
IZGE_MODEL_PATH="$HOME/izge-model/rfdetr-large.onnx" \
  bash "$HOME/izge-o1/takimlar/izge/ilk-demo.sh" \
  "$HOME/izge-o1/takimlar/izge/test-seti/goruntuler/barncam-01-02_frame_43.jpg"

# Jüri değerlendirmesi (repo kök dizininden, internetsiz; degerlendir.sh çalışır)
cd "$HOME/izge-o1"
sudo env IZGE_MODEL_PATH="$HOME/izge-model/rfdetr-large.onnx" IZGE_PROVIDER=cpu \
  python3 olcum/calistir.py --takim izge
```

## Model

- **Mimari:** RF-DETR Large (`rfdetr==1.11.2`, DINOv2 ViT omurga + Deformable Attention kod çözücü), tek sınıf `cow`, sabit giriş boyutu `704×704` RGB (`[1, 3, 704, 704]`), maskesiz kutu tespiti.
- **Model biçimi:** ONNX (IR v8, opset 17, FP32; giriş `input [1,3,704,704]`, çıkışlar `dets [1,300,4]` normalize `cxcywh` ve `labels [1,300,2]` ham logit).
- **Tek sınıflı etiket indeksi doğrulaması:** İki logit kanalından **kanal 0 = `cow`**, **kanal 1 = arka plan (`__background__`)** olarak PyTorch referansı ve ONNX çıktısında doğrulanmıştır (sabit gerçek karede kanal 0 en yüksek skor `0,907409` / 13 tespit, kanal 1 en yüksek skor `0,010625` / 0 tespit). Skor eşiği `0,30`.
- **Model dosyaları:** Özel ince ayarlı kaynak ağırlık (`checkpoint_best_total.pth`, SHA256 `7a4cc3e72b48407e522add9576dc3b1fc1cb7669f013805d5e607dd8ed91465f`) ve bu ağırlıktan dışa aktarılan ONNX (`rfdetr-large.onnx`, SHA256 `510495a5c92a5559ff57cb2473773d2b76ba20775572dde3485ff3bf39d0fb48`) açık teslim klasörüne konulmamıştır; yerel testlerde `IZGE_MODEL_PATH` veya `--model` ile verilir. Nihai jüri tesliminde kamuya açık ağırlık bağlantısı `model/indir.txt` dosyasına eklenecektir.
- **Görev türü:** Nesne tespiti ve kare başına sığır sayımı.
- **Başarım metriği ve gerekçesi:** `count_mae` (kare başına mutlak sayım hatası ortalaması: $\frac{1}{N}\sum | \hat{y}_i - y_i |$). Ahır sayımında bir karenin doğrudan kaç hayvan içerdiği operasyonel karar ölçütüdür; `rapor.json` ve `ek_metrikler` ayrıca `count_rmse`, `count_bias`, `exact_match_rate` ile her karedeki gerçek sınıf skorlarını ve kaynak piksel `xyxy` kutularını saklar. Test verisi veya etiketi eksikse kod metrik uydurmaz ve hata ile durur.
- **Eğitim verisi:** CBVD-5 (CC0) + Zenodo CowAnalysis (CC BY 4.0) public gündüz verisi; eğitim 3073 RGB + 911 gri kopya, doğrulama 451, test 413 kare. Özel çiftlik/AHIR3 verisi eğitimde kullanılmamıştır. Referans kilit: İzge deposu `experiments/rfdetr_det/cow.model.lock.json` ve `docs/VERIFICATION.md`.
- **Test verisi:** `test-seti/` altında lisans ve yeniden dağıtım hakkı belgelenmiş 2 gerçek etiketli örnek (`barncam-01-02_frame_43.jpg` [14 inek] ve `barncam-01-10_frame_55.jpg` [5 inek]; YOLO `goruntuler/` + `etiketler/` + `siniflar.txt` biçimi). Kaynak: Nilmini Pusweli (HAMK), Zenodo `20426189`, CC BY 4.0; kayıt grubu bazlı test bölmesinden seçilmiştir, eğitimde yer almaz. Ayrıntı: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** Kaggle T4 üzerinde `rfdetr==1.11.2` ile ince ayar (EMA, 18. epokta erken durdurma, val mAP50:95 `0,551`). ONNX aktarımı ve PyTorch parite betiği [training/export_and_parity.py](training/export_and_parity.py) içindedir.
- **Hızlandırıcıya derleme (destek vs fiili kanıt ayrımı):**
  - *Yazılım desteği:* `src/izge_o1/runtime.py` `TIDLExecutionProvider` yapılandırmasını ve `*_net.bin` alt graf varlığını denetler; `training/compile_tidl.py` TI Edge AI 11.0 `TIDLCompilationProvider` ile derleme dener; derleme operatör engelinde tıkanırsa `training/benchmark_sdk_fallback.py` SDK uyumlu CNN alternatifini ana metriklerle karıştırmadan ayrı ölçer.
  - *Fiili kanıt durumu:* Bu geliştirme makinesinde `TIDLCompilationProvider` yoktur (`compile_tidl.py` `env_unavailable`, çıkış `5` döndü). Dışa aktarılan RF-DETR Large ONNX grafında 1654 düğüm / 40 benzersiz operatör bulunur; bunlar arasında AM67A TIDL 11.0 için bilinen engel adayları vardır (`GridSample`: 4, `LayerNormalization`: 52, `Erf`: 12, `Sin`/`Cos`: 8, `GatherElements`: 2, `TopK`: 1, `Where`: 8). O1 kartında fiili TIDL derlemesi ve CPU parite karşılaştırması henüz yapılmamıştır; bu nedenle mevcut tüm sonuçlar yalnız `CPUExecutionProvider` kanıtıdır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Şu an %100 CPU (`CPUExecutionProvider`, `tidl_active: false`, `tidl_subgraph_count: 0`). O1 üzerinde `training/compile_tidl.py` çalıştırıldığında gerçek alt graf sayısı ve CPU'da kalan katmanlar rapora işlenecektir.
- **Hazır model kullanıldıysa:** Ön eğitim ağırlığı `rf-detr-large-2026.pth` (COCO, Apache-2.0) üzerine ince ayar yapılmıştır.

## Sonuçlar

Aşağıdaki ölçümler aynı ONNX dosyası (`sha256=510495a5...0fb48`, `704×704`, `class_index=0`, `threshold=0,30`, `CPUExecutionProvider`) ve aynı çıkarım kodu (`src/izge_demo.py`) ile üretilmiştir. Fiziksel O1 kartı üzerinde ölçüm henüz yapılmamıştır.

| Ölçüm / Ortam | Değer |
|---|---|
| `count_mae` (`test-seti/`, 2 lisanslı kare: GT 14 & 5, tahmin 17 & 5) | `1,5` (`count_rmse=2,12132`, `exact_match_rate=0,5`) |
| Mac CPU — `olcum/calistir.py --takim izge --internet-acik` | `basarili`, `1,55 FPS`, ort. `634,734 ms` / p95 `647,563 ms`, yükleme `188,551 ms` |
| ARM64 Linux (Docker, ağ kapalı) — `olcum/calistir.py` provası | `basarili`, `0,20 FPS`, ort. `4975,318 ms` / p95 `5256,145 ms`, yükleme `446,389 ms` |
| PyTorch `RFDETRLarge` ↔ ONNX CPU paritesi (sabit gerçek 2560×1440 kare) | `13` / `13` tespit, en büyük kutu farkı `0,004944 px` (ham float `0,000456 px`), skor farkı `1,73e-06` |
| Gerçek ONNX sıfır tespit (`tests/fixtures/blank.ppm`, 16×12) | `0` tespit (`max_score ch0=0,050682`, `ch1=0,005055`), işaretli görsel üretildi |
| Birim testleri (`tests/test_izge_o1.py`) + resmî `olcum/kontrol.py` | `11/11` test geçti; `izge: uygun` (0 hata, 0 uyarı) |

TIDL hızlandırıcılı koşu ve TI SDK uyumlu CNN alternatifi (ör. YOLOX-nano/s) için yerel cache'te hazır SDK-uyumlu ONNX bulunmadığından ayrı TIDL/alternatif hız ölçümü henüz yapılmamıştır; O1 oturumunda `training/compile_tidl.py` ve gerekirse `training/benchmark_sdk_fallback.py` ile ayrı ölçülecektir.

## Demo videosu

Takımın kendi T3 Gemstone O1 kartı ve bağlı kamera ile çekilecek 30–90 saniyelik, kesintisiz ve kurgusuz canlı çalışma videosu nihai teslimde eklenecektir.

## Bu yarışmadaki katkı

İzge projesindeki RF-DETR Large inek dedektörünü (`experiments/rfdetr_det`) T3 Gemstone O1 için tamamen çevrimdışı ve ekransız çalışan tek girişli ONNX çıkarım motoruna, SHA256 bütünlük ve tek sınıflı etiket indeksi doğrulamasına, gerçek etiketli sayım MAE jüri değerlendirme betiğine (`degerlendir.sh`) ve TIDL/CPU kanıt ayrımına sahip hazırlık paketine dönüştürdük.

## Kullanılan yapay zekâ araçları

- **Gemini 4 Neon (High):** Şablon ve `olcum/` denetimi, tek girişli ONNX runtime/CLI ve kabuk betiklerindeki hataların giderilmesi (`ilk-demo.sh` göreceli yol çözümü, `runtime.py` derlenmiş TIDL `*_net.bin` ayrımı, `kurulum.sh` dış model yolu denetimi, `export_and_parity.py` `supervision`-bağımsız PyTorch referans yolu), yerel PyTorch↔ONNX parite ve `olcum/calistir.py` uçtan uca doğrulaması, birim test genişletmesi ve Türkçe belgelerin hazırlanması.
- **Codex:** İlk ONNX dışa aktarımı, ön işleme parite denemeleri, lisanslı Zenodo örnek seçimi ve ARM64 Linux Docker provası.

## Takım ve lisans

- **Takım:** `izge`
- **Takım Kaptanı:** nihai teslim öncesinde GitHub kullanıcı adı eklenecektir
- **Üyeler:** nihai teslim öncesinde GitHub kullanıcı adları eklenecektir
- **Danışman:** yok
- **Lisans:** Bu klasördeki kodlar referans repodaki MIT lisansına tabidir; bkz. [LICENSE](LICENSE).
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - RF-DETR (`rfdetr==1.11.2`): Apache-2.0
  - NumPy: BSD-3-Clause
  - ONNX Runtime / `t3-onnxruntime`: MIT
  - OpenCV: Apache-2.0
  - Pillow: HPND
  - Eğitim verisi: CBVD-5 (CC0) ve Zenodo CowAnalysis (CC BY 4.0)
  - Test örnekleri: Nilmini Pusweli (HAMK), Zenodo `20426189`, CC BY 4.0 — bkz. [test-seti/README.md](test-seti/README.md)
