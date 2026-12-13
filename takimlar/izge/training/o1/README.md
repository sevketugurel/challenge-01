# İzge · O1 ölçümleri ve tekrar

12 Aralık 2026 tarihli geliştirme provası. Kartta yalnız [izinli açık veri](https://doi.org/10.5281/zenodo.20426189) kullanıldı. Saha incelemesi Mac üzerinde yapıldı. Üç farklı ölçüm birimi var. Duruşta tek kırpım, tespitte tek kutu, video izlemede zaman damgalı örnek sayılır. Hiçbiri tek başına acil durum başarısı göstermez.

## Tekrar çalıştırma

Hazır Director ZIP'i model ve 500 açık test kırpımını içerir. Kaynak deposunun kendisi ağırlık içermez. Aşağıdaki komutlar açılmış ZIP'in kökünde çalışır. Python ortamında NumPy, OpenCV ve ONNX Runtime bulunmalıdır. Resmî ön kontrol yalnız Python standart kütüphanesini kullanır.

```bash
G=takimlar/izge/training/o1
python3 olcum/kontrol.py --takim izge
bash "$G/prova.sh" yerel
bash "$G/prova.sh" cpu
```

Küçük kart paketinde de aynı girişler vardır. Her çalıştırma ayrı çıktı dizini oluşturur. Sadece yetkili oturumda ve atanmış O1'de, temiz bir çalışma dizininde çalıştırın. Director arşivi ve özel kalibrasyon kart girdisi değildir. Kurulu TI ortamını kullanın. Paket kurma veya ağ açma seçeneği kullanılmaz.

```bash
G=takimlar/izge/training/o1
bash "$G/prova.sh" kart
python3 olcum/kontrol.py --takim izge
sudo python3 olcum/calistir.py --takim izge
```

İsteğe bağlı açık akış ekini aynı köke açarsanız aşağıdaki deneyler de çalışır. Betik SHA-256 listelerini denetler. Her video komutu tek deneme yapar. `coz-cpu` için mevcut PyAV ortamını etkinleştirin. Son video komutu aynı açık klibin iki kopyasını oynatır.

```bash
bash "$G/prova.sh" qdq
bash "$G/prova.sh" tam
bash "$G/prova.sh" coz-cpu
bash "$G/prova.sh" coz
bash "$G/prova.sh" algila val
bash "$G/prova.sh" algila test
for hz in 1 2 5 10; do bash "$G/prova.sh" video "$hz" 1 9; done
bash "$G/prova.sh" video 5 1 5
bash "$G/prova.sh" video 2 2 9
```

## Bulgular

- O1 Obsidian, AM67A/J722S, aarch64, Ubuntu 22.04.5, Python 3.10.12, TI Edge AI 11.0, TI ORT 1.15.0, çalışan iki DSP. OS dağıtımının özel imaj etiketi ayrıca doğrulanmadı.
- Duruş ağı 80×80 tek kanallı ve iki çıkışlıdır. Tüm 979 açık test kırpımında dengeli doğruluk %83,004, ayakta duyarlılığı %98,30, yatıyor duyarlılığı %67,71. Bunların içinden seçilen sabit 500 örnekle çevrimdışı jüri provası %81,758 verdi. 500 ile 979 toplanmaz.
- Aynı 500 örnekte tek CPU iş parçacığıyla başlangıç 31,52 ms, ilk çağrı 3,34 ms. 20 ısınma ve sabit girdide 100 tekrar sonrası aynı örnek medyanı 2,51 ms. Ayrı 500 kırpımda çıkarım medyanı 2,845 ms, P95 2,963 ms, P99 3,043 ms, uçtan uca 227,45 kırpım/sn. Tepe RSS 142,2 MiB. CPU QDQ medyanı 2,264 ms. İzge için TIDL hız oranı ölçülmedi.
- Aynı JPEG dosyalarının çözümü ve griye dönüşümü eşleşti. 80×80 ölçeklemede 187/979 kırpım farklılaştı. Doğal girdilerle FP32 sınıfı aynı kaldı, INT8'de bir karar değişti. Piksel özeti eşlenmiş tekrarın iki modelinde de Mac ile O1 logitleri birebir aynıydı. FP32 ile QDQ birbirine karşı 977/979 kararda anlaştı.
- [TI Model Zoo](https://github.com/TexasInstruments/edgeai-modelzoo) YOLOX Nano ve S modellerinde kart günlüğü bir alt grafiğe taşınan 283/283 düğüm gösterdi. 100 ölçümde medyanlar 10,475 ve 34,876 ms, DSP bölümleri 8,817 ve 32,711 ms. Ön işleme, birleştirme, takip ve duruş CPU'da kalır. Bu modeller için kullanım kapsamı geliştirme ve denemedir. Yeniden dağıtım ve üretim koşulları ayrıca incelenmelidir.
- COCO sığır etiketi çıktı dizininde 19, kategori kodu 21. Girdi RGB, NCHW, uint8, köşeden 114 dolgulu. Aynı YOLOX-S ONNX dosyasının standart CPU çıktısı değişken uzunlukta. 61 açık doğrulama karesinde 0,65 IoU ile ek tek sınıf bastırma yapıldığında 301 CPU kutusu ve 265 kart kutusundan 261'i eşleşti. CPU saha sonuçları kart ölçümü sayılamaz.

| O1, 97 açık kare | Eşleşen / 979 | F1 |
|---|---:|---:|
| YOLOX Nano, TIDL | 117 | 0,213 |
| YOLOX-S, TIDL | 284 | 0,438 |
| İzge Merkez, CPU | 434 | 0,561 |
| S ve Merkez birlikte | 595 | 0,684 |

Birleştirmede önce S kutuları (0,40), sonra onlarla IoU değeri 0,50'nin altında kalan Merkez kutuları (0,35) alınır. Tekil sonuçlar görüldükten sonra denendiğinden birleşim keşif sonucudur. Tespit ve duruş birlikte 494/979 hayvanda doğru. 384 hayvan bulunamadı. Yalnız eşleşen kutularda duruş doğruluğu 494/595. Bağımsız yeni kamera grubu gerekir.

## Akış ve saha kararı

HEVC için 54 açık fotoğraf onar kare, geniş görüntüde yedi fotoğraf 75'er kare yinelendi. 2560×1440, 25 FPS ilk klibin tamamında 540 kare kayıpsız çözüldü. Donanım 133,12, iki iş parçacıklı CPU 25,13 kare/sn. 20 saniyelik zamanlanmış tekrarlar, sensör ve ağ gecikmesi içermez. PTS ölçümü ayrı tutulan ilk beklemeden sonra başlar. Süre tablosu ilk oynatma sürümüne aittir. Kaynak sınırı kontrolü ayrıca sınandı.

| Hibrit akış | İşlenen | PTS → sonuç P95 | Geç sonuç |
|---|---:|---:|---:|
| 1 Hz | 20/20 | 143,74 ms | 0 |
| 2 Hz | 40/40 | 142,57 ms | 0 |
| 5 Hz | 100/100 | 143,97 ms | 0 |
| 10 Hz | 200/200 | 7.080,71 ms | 200 |
| İki kopya × 2 Hz | 40 + 40 | 173,40 ve 144,74 ms | 0 |

İlk bekleme 2 Hz'de 869 ms. Aynı deneyde tüm duvar süresiyle 1,92 FPS, CPU %56,13 ve tepe RSS 318,27 MiB. 5 Hz'de eşzamanlı S ve Merkez çalışması sıralı sürümün P95 değerini 343,4 ms'den 144,0 ms'ye indirdi. 10 Hz'de bayat örneklerin 63'ü atıldığında kalan 137 sonuç da gecikti. 1 Hz'de aynı 129 kutuyla iki yapay bildirim görüldü. Bağımsız fotoğraf değişimlerinde izler kapatılınca ikisi de kalktı. Geniş açıda yalnız bilinen dolgu kenarlarını çıkarmak 7 görüntüde eşleşmeyi 11/116'dan 61/116'ya yükseltti. Yatan hayvanlarda yalnız 5/32 eşleşti.

## Derleme ve eğitim

[TI 11.0 araçları](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_08_00/README.md) için önceden hazırlanmış Linux x86_64, Ubuntu 22.04, Python 3.10 ve TI derleme sağlayıcısı gerekir. Mac ARM64 ve kart aarch64 üzerinde İzge derlenmedi. Derleme paketi iki ONNX ağı ve yalnız eğitimden alınan 32'şer kalibrasyon girişini taşır. Aşağıdaki adımlar hazır TI araç deposu kökünden çalışır. `IZGE_CAL` açılmış kalibrasyon klasörüdür.

```bash
export SOC=am67a
source ./setup_env.sh "$SOC"
cd "$IZGE_CAL"
sha256sum -c SHA256SUMS
python3 derle.py durus --compile derleme/durus
python3 derle.py merkez --compile derleme/merkez
```

Bir sonraki yetkili çalışmada gereken derleme çıktısını prova kökünün `derleme/` altına koyun. `bash "$G/prova.sh" tidl` ve akış eki ile `bash "$G/prova.sh" merkez-tidl` komutları model, ikili özet ve değişen TI zamanlarını kontrol eder. Kısmi yerleşimi değerlendirmek için ayrıca düğüm toplamı ve CPU'da kalan işlemler günlükte doğrulanmalıdır.

[Deney defteri](../komsu_kaggle.ipynb) iki eğitim kolunu aynı başlangıçla karşılaştırır. Eğitim ve doğrulama grupları ayrıdır. 229 eğitim karesi ve 61 doğrulama karesi kullanılır. Kaggle'a yükleme yapılmadı. Dört tur sonunda ağırlıklı kolun yatan duyarlılığı %44,03, kalabalık duyarlılığı %49,43 oldu. Başlangıç değerleri %44,40 ve %50,57 olduğundan değişiklik benimsenmedi. Bir sonraki öncelik örtülü hayvanları ayırmaya yönelik, farklı kameralarla sınanabilen insan düzeltmeleridir.
