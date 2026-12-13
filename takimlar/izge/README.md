# İzge · Ahırda bölgesel hareket ve duruş incelemesi

## Problem ve kullanım senaryosu

Sabit bir kamerada uzun süreli hareketsizliği, hareket sonrasındaki sakinliği ve kalıcı yer değişikliği belirtilerini inceleme kuyruğuna alır. Görüntüdeki bölge, bir hayvanın doğrulanmış durağı ya da kimliği sayılmaz. Sistem acil durum tanısı koymaz.

Jüri provasında bağımsız olarak ölçülen görev, önceden kırpılmış tek hayvanın **ayakta veya yatıyor** sınıflandırmasıdır. Bu alt görevde tam karede nesne bulma, olay yakalama ve alarm başarımı ölçülmez.

## Donanım düzeneği

Hedef T3 Gemstone O1, AM67A, T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04 ve Edge AI 11.0. Kamera kesintisi, donan kare veya sıra dışı zaman damgası geçerli gözlem olarak işlenmez. İlk hedef tek kamera ve 2 Hz gözlemdir. Geliştirme ölçümleri Apple M1 Pro, 16 GiB ve macOS üzerinde yapıldı. O1 üzerinde çevrimdışı resmî araçlarla yapılan 500 örneklik CPU duruş provasında dengeli doğruluk %81,758 oldu. Aynı model 979 açık test kırpımında %83,004 verdi. [O1 ölçümleri ve tekrar adımları](training/o1/README.md).

## Kurulum ve çalıştırma

Yollar depo köküne göredir. Özel medya, düzeltilmemiş ön etiketler, ONNX ve test görüntüleri kaynak ağacından ayrı tutulur. [Tekrar üretim](training/README.md) bölümündeki yerel adımları tamamlayın. Prova komutu, yalnızca açık veriden üretilen sınıflandırıcıyı ve 500 test kırpımını yeni bir yerel takım kopyasına yerleştirir. Kaynak klasörü tek başına teslim paketi değildir.

```bash
bash takimlar/izge/training/acik.sh prova prova
python3 olcum/kontrol.py --takim izge --takimlar-dizini .yerel/prova/takimlar
```

Hazırlanmış takım kopyası referans karta alındıktan sonra, kartta depo kökünden resmî çalışma komutu aşağıdadır. Bu komut geliştirme bilgisayarında kart kurulumu yapmaz.

```bash
sudo python3 olcum/calistir.py --takim izge
```

`degerlendir.sh` resmî üç dizin değişkenini kullanır. Dış ağ bağlantısı kurmaz. Yerelde doğrudan çağrı ve zaman serisi hattı [eğitim ve deneme komutlarında](training/README.md) yer alır.

## Model

Dört evrişim katmanı, ortalama havuzlama ve iki sınıflı doğrusal çıkış. 26.366 parametre, tek kanallı 80×80 kırpım, statik ONNX opset 13. Yerel PyTorch deneyi 8 tur, tohum 17, AdamW ve 64 örneklik gruplar kullandı. Doğrulama dengeli doğruluğuyla dördüncü tur seçildi. Eğitim ve yeniden başlatma [training](training/README.md) altında.

[Açık veri ve atıf](https://doi.org/10.5281/zenodo.20426189) CC BY 4.0 kapsamındadır. Oturum gruplarına göre yeniden ayrıldı, yakın tekrarlar elendi, kutular kırpılıp griye çevrildi ve en-boy oranı korundu. Yayıncının sınıfları kullanıldı. Tek tek kutuların insan tarafından doğrulandığı varsayılmadı. PyTorch ve NumPy BSD, OpenCV Apache 2.0, ONNX Apache 2.0, ONNX Runtime MIT lisanslıdır. Öğretmenler yalnız çevrimdışı araştırmada kullanıldı. [Model ve hızlandırıcı notları](model/README.md).

## Sonuçlar

Sınıfların örnek sayıları farklı olduğu için her sınıfın duyarlılığına eşit ağırlık veren dengeli doğruluk kullanıldı. Tam ayrılmış bölümdeki 97 görüntüden 979 kutu elde edildi. İki sınıflı karışıklık matrisi gerçek sınıflar satır olacak şekilde 521/9 ve 145/304. En büyük hata yatan hayvanın ayakta görünmesidir.

| Kapsam | Örnek | Dengeli doğruluk |
|---|---:|---:|
| Kutu oranı karşılaştırması, test | 979 | %67,26 |
| ONNX CPU, tam test | 979 | %83,00 |
| ONNX CPU, sabit jüri alt kümesi | 500 | %81,76 |

Sınıflandırıcı ve merkez tabanlı dedektör O1 işlemcisinde, TI YOLOX-S ve Nano referans ağları ise TIDL üzerinde çalıştı. İzge ağlarının TIDL başarımı, güç tüketimi ve acil olay başarımı ölçülmedi. Saha görüntüleri yalnız yerelde işlendi. [Gerçek kayıt deneyi](docs/saha/README.md).

## Demo videosu

Özel görüntüler yayımlanmadı. Yerel incelemede sessiz, işaretli klipler bulunur. Paylaşıma uygun demo ve paylaşım onayı bekliyor.

## Bu yarışmadaki katkı

Ham kayıtlar ve genel, yayımlanmış modeller kullanıldı. Önceki hayvancılık sistemlerinin uygulaması, tahminleri veya ağırlıkları bu deneyin kaynağı değildir. Yarışma için PTS temelli akış, bölgesel gözlem, aday sıralama, veri denetimi, açık veri eğitimi ve ölçüm bağlantısı geliştirildi.

## Kullanılan yapay zekâ araçları

OpenAI Codex yerel kod geliştirme, deney çalıştırma, hata analizi ve belgelemede kullanıldı. Özel görsel içerik yalnız yerel modellerle işlendi. Kart deneyleri izinli açık örneklerle sınırlıydı. Otomatik öneriler gözlemci doğrusu olarak kullanılmadı.

## Takım ve lisans

İzge. Kaynak kodu [MIT lisansı](LICENSE) altındadır. Veri ve üçüncü taraf ağırlıkların kendi koşulları geçerlidir.
