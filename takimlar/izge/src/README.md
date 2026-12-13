# Çalışma yolları

- `degerlendir.py` ve `durus.py` sabit boyutlu açık test kırpımlarını çevrimdışı puanlar. TIDL sağlayıcısı isteğe bağlıdır.
- `saha.Kamera.update(t, bgr)` bir kamera ve kayıt için bir kare işler. Zaman birimi saniye, resim türü OpenCV BGR. Kare yoksa `None` gönderilir. Yeni kayıt açıldığında yeni `Kamera` gerekir. `--raw` PyAV ile ölçülen başlangıç yoludur. `--opencv` yalnız OpenCV ve NumPy ile kayıt çözücüsünü karşılaştırır.
- `gozlem.Gozlemci` ardışık karelerde yerel hareket, konum değişimi, komşuluk ve görünürlük göstergeleri üretir.
- `akis.Akis.update` sayısal ölçümleri, `akis.TasmaAkisi.guncelle` ise doğrulanmış sınır üzerinden elle veya sensörle elde edilen örnek durumları alır. İki sinyal türü birbirine dönüştürülmez.
- `dogrulanmis.degerlendir` bir olayla yalnız gerçek üretim zamanı üzerinden eşleştirir. Kayıt süreleri çakışmamalıdır.
- Önceki `deney1.py` ve `tasma_dedektoru.py` çevrimdışı aralık hesabına aittir. `izle.sh` mevcut elle inceleme aracını başlatır.

Kullanım ve ölçümler için [çalıştırma adımları](../training/README.md) ve [saha notları](../docs/saha/README.md).
