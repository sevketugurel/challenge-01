# İZGE · O1 çevrimdışı açık prova 02

Bu paket yalnızca izinli açık örnekleri ve bunlardan üretilen İZGE modellerini içerir. İzinli oturumdan önce hiçbir komutu kart üzerinde çalıştırmayın. Kartta mevcut TI YOLOX-S 8220 kurulumu, derlenmiş yapıtları, GStreamer donanım çözücüsü, TI ölçekleyicisi ve Python ortamı gerekir. Paket bunları kurmaz. Açık görüntü hakları ve değişiklikler ATIF.txt içinde açıklanır.

## Önce süreyi ve dizini doğrulayın

Arşivi atanan O1 üzerinde ayrı, yeni bir klasöre açın. `BITIS` değişkenini yeni rezervasyonun doğrulanmış saat dilimli ISO 8601 bitiş anına ayarlayın. Çalışma klasörü arşiv köküdür. Aşağıdaki işlemler çevrimdışı, yetkisiz hesap yükseltmeden çalışır. Eski rezervasyonun tarihini kullanmayın. `OUT` her yetkili oturum için farklı bir dizin olmalı. Kesilen işlemi aynı oturum içinde aynı dizinle yeniden başlatın.

```bash
set -eu
umask 077
: "${BITIS:?Yetkili bitiş zamanı gerekli}"
OUT="$(mktemp -d ../o1-02.XXXXXXXX)"
sha256sum -c SHA256SUMS
python3 -B oturum.py "$OUT" --authorized-until "$BITIS" --phases flow
python3 -B oturum.py "$OUT" --authorized-until "$BITIS" --phases base-stable
python3 -B oturum.py "$OUT" --authorized-until "$BITIS" --phases compare,interrupt,restart
python3 -B kart_profil.py "$OUT/yerlesim.json" --authorized-until "$BITIS"
```

`flow` dört ayrı altı saniyelik 2 Hz koşudur. Başlangıçta her süreçte model yeniden açılır. `base-stable` ile 900 saniyelik akışa öncelik verin. Ayrı koşular aynı anda çalıştırılmaz. `compare` yalnız 61 açık doğrulama karesiyle dört ayrı sürümü dener. `interrupt` altı gözlemi kontrollü biçimde atlar. `restart` yeni süreçte çevrimdışı açılıştır. `kart_profil.py` bellek ve zaman ölçümlerinden ayrı üç açık karede ORT çekirdek olaylarını ve TI alt grafik sayaçlarını toplar. Eksik CPU düğümü kaydı tam hızlandırmayı kanıtlamaz. Doğrudan alt betikleri kullanmayın.

## Süre yeterliyse ayrı deneyler

```bash
python3 -B oturum.py "$OUT" --authorized-until "$BITIS" --phases recall-stable
python3 -B oturum.py "$OUT" --authorized-until "$BITIS" --phases strict-stable
python3 -B oturum.py "$OUT" --authorized-until "$BITIS" --phases five
```

Yalnız özet dosyaları doğrulanan ve 2 Hz’de 1.800 örneği kayıpsız, hiçbir zaman 500 ms sınırını aşmadan, yaş farkı 250 ms'nin altında bitiren temel koşu `five` için izin verir. `five` yalnız A0 ile kısa araştırmadır. 10 Hz devre dışıdır. Yeterli süre yoksa süreç bekleyen aşamalar için 2 döndürür. Tamamlanan aşamaların sonuçlarını düzenli olarak yerel güvenli bir dizine alın. Her akışın `summary.json` ve `frames.jsonl` dosyaları ile her açık kare koşusunun `report.json` ve `pred.json` dosyaları, ayrıca `durum.json` gereklidir. Ham çalışma günlükleri inceleme paketine konmaz.

Ayrı ve gerçekten uyumlu İZGE INT8 yapıtları varsa `--phases tidl --acceleration "$DERLEME"` ile önceki adayın doğrulama kolu çalışır. Yalnızca uyumlu yapıtların yollarını `kart_profil.py` çalıştırmasına `--center-artifacts` ve/veya `--posture-artifacts` ile verin. Yeni bir çıktı dosyası kullanın. Derleme olmadan varsayılan merkez ve duruş kolları CPU'da kalır.

## Geometri ve sonuçlar

`base` önceki eşik ve birleştirmedir. `wide_recall` yalnız görüntü oranı 2,5'i aşarsa ikinci merkez geçişi uygular. `strict` ve `recall` koşulsuz olarak çift geçiş kullanır. `recall` ile `wide_recall` arasındaki tek değişiklik oran kısıtıdır. Girdi video 2560 × 1440 HEVC'dir. 640 × 360'a ölçeklenir, ek kırpma yoktur. İçerik ardışık tekrarlanan açık fotoğraflardır. 16:9 tuvalin sınırları ve hayvan şekilleri gerçek saha dağılımını kanıtlamaz. Eski ortadan kırpılmış hızlar bu koşuyla doğrudan kıyaslanamaz. Giriş oranı, ölçekleyici, YOLOX dolgusu, merkez ağı ve duruş kırpımları ölçüm başına saklanır.

`decoder_timing` yazılımda paket başına PyAV çözme çağrısını kapsar. Kartta aynı PTS'nin V4L2 giriş ve çıkış noktaları arasındaki süreyi sayaçla eşler. Bu değer iç kuyrukları kapsar. Tüm örneklerin gecikmesi `e2e_ms`, hedef video zamanından iz ve karar işlemlerinin sonuna kadar ölçülür. Dosyadan yapılan deney fiziksel kameranın ve ağın gecikmesini ölçmez. `stages` içindeki üst toplamlar ve alt süreler birbirine eklenmez. `age_ms` ve `appsink_buffers` birikmeyi izler. Desteği bulunmayan sayaç belirsiz kalır.
