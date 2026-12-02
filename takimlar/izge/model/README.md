# model/

Bu klasör, kart üzerinde çalıştırılacak ONNX model dosyalarının ve varsa derlenmiş TI Edge AI 11.0 TIDL çıktılarının yerleştirileceği alandır.

## Model Sözleşmesi (Sabit RF-DETR Export Varyantı)

- **Giriş tensörü:** `input`, şekil `[1, 3, H, W]` (`float32`, RGB, ImageNet ortalaması `[0.485, 0.456, 0.406]` ve standart sapması `[0.229, 0.224, 0.225]`).
- **Çıkış 1 (`dets`):** `[1, Q, 4]`, normalize `[cx, cy, w, h]` (`[0, 1]` aralığında).
- **Çıkış 2 (`labels`):** `[1, Q, C]`, ham sınıf logitleri (sigmoid öncesi).

## Özel Ağırlık ve Gizlilik Kuralı

- Özel eğitimli `checkpoint_best_total.pth` ve bu ağırlıktan üretilen `.onnx` kopyası ilk hazırlık demosunda bu açık klasöre kopyalanmaz; yalnızca operatörün yerel diskinde tutulur.
- `degerlendir.sh` ve `src/izge_demo.py`, model yoksa eksik ağırlık hatasıyla (`exit 2`) durur; sahte çıktı veya uydurma metrik üretmez.
- Nihai jüri tesliminde, herkese açık lisans/dağıtım onayı tamamlanan ONNX dosyası HuggingFace veya Kaggle bağlantısı ve 64 karakterlik SHA256 özetiyle `model/indir.txt` dosyasına işlenir.

## TIDL Desteği ve Fiili Kanıt Ayrımı

- **Yazılım desteği:** `src/izge_o1/runtime.py`, `TIDLExecutionProvider` oturum yapılandırmasını ve `model/tidl_artifacts/` denetimini destekler; `training/compile_tidl.py` TI Edge AI 11.0 `TIDLCompilationProvider` ile derleme dener.
- **Fiili kanıt durumu:** RF-DETR Large (DINOv2 ViT + Deformable Attention) için O1 kartında fiili TIDL derleme/koşu kanıtı henüz üretilmemiştir. Derleme operatör engelinde tıkanırsa somut hata kaydedilir ve TI SDK uyumlu alternatif model `training/benchmark_sdk_fallback.py` ile ayrı ölçülür.
