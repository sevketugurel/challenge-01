# Deney 1 — taşma süresi hipotezi ve yerel kullanım

## Hipotez (saha kanıtı BEKLİYOR; doğrulanmış değil)
Bir hayvanın kendi durak sınırını aşması kısa sürede düzelebilir. Kesintisiz taşma süresi, kısa geçiş ile incelemeye değer uzamış taşmayı ayıran bir ilk işaret olabilir.
Bu araç hipotezi **sınamak** içindir. Örnekteki eşik (30 sn) ve boşluk (15 sn) kurgusaldır; saha önerisi değildir ve bir eşik taraması yapılmadı.

## Durum modeli (kısaca; ayrıntı: `src/tasma_dedektoru.py`)
- Her (kayıt, durak) ayrı izlenir. Süre zaman damgasından hesaplanır, kare sayısından değil.
- `ici`: sayaç sıfırlanır ve alarm yeniden silahlanır. Kısa taşma böylece unutulur.
- `disi`: bitişik taşma parçaları birleşir. Kesintisiz süre eşiğe ulaştığı anda (t0 + eşik) **tek alarm**; taşma sürerken tekrar alarm yok.
- `gozlenemiyor` veya iki gözlem arasında `maks_bosluk`'tan uzun boşluk (örnek modu): süreklilik kopar, sayaç sıfırlanır; boşluk taşma sayılmaz.
- Boşluk sonrası yeni taşma yeni bir sayaçla başlar, ama alarm işareti ancak `ici` görülünce silinir: aynı taşmanın boşluktan sonra tekrar bildirilmesi önlenir (bedeli: boşlukta sınırın içine girip çıkan ve `ici` hiç görülmeyen taşma yeni alarm üretmez).
- Dedektör olay etiketlerini görmez; etiketler yalnız değerlendirme adımında kullanılır.

## Kurgusal örneği çalıştırın
```
python3 src/deney1.py --gozlem docs/deney1/ornek/gozlem.csv --etiket docs/deney1/ornek/etiket.json --esik 30 --maks-bosluk 15
python3 -W error -m unittest discover -s src/tests     # 42 test
```
Elle beklenen alarmlar: `docs/deney1/BEKLENEN.md`.

## Kendi iki kaydınızla: hangi asgari bilgiyi gireceksiniz?
Bir müdahale klibi (klipA) ve benzer bir kendiliğinden düzelen klip (klipB) için, izlediğiniz **tek bir hayvanın durağı** başına:
1. **Durum geçişleri** (`bos/gozlem.csv`): hayvan durak sınırının içindeyken `ici`, aştığında `disi`, görünmediğinde/karar veremediğinizde `gozlenemiyor` ve geçiş saniyesi (klip başına göre). Son satır klibin bitişi.
2. **Klip uzunluğu** (`son`, saniye) — `bos/etiket.json`.
3. **Yalnız müdahale klibinde:** ilk görünür belirtinin saniyesi (`bas`), belirtinin bittiği/klibin bittiği saniye (`son`) ve varsa insanın ilk göründüğü saniye (`insan`).
4. Durak sınırını görüntüden seçemiyorsanız o klip için `"durak_siniri":"gorunmuyor"` yazın: araç bu kamerada hipotezi **değerlendirilemedi** olarak raporlar.
Dosya adı, çiftlik kimliği veya gerçek saat gerekmez. Klip kodları serbesttir.

Boş şablonlar doldurulmadıkça araç "doldurulmamış (null) alan" hatası verir (sessizce sonuç üretmez). Kopyalayıp doldurun:
```
cp docs/deney1/bos/gozlem.csv  ~/yerel_gozlem.csv
cp docs/deney1/bos/etiket.json ~/yerel_etiket.json   # düzenleyin
python3 src/deney1.py --mod gecis --gozlem ~/yerel_gozlem.csv --etiket ~/yerel_etiket.json --esik 30
```
`--esik` değerini siz seçin (30 yalnız örnektir). Çıktıda alarm insandan **önce mi** (ve kaç saniye önce) görürsünüz. klipB'de alarm çıkarsa özet "klipte_eslesmeyen" gösterir: kendiliğinden düzelen klibi gereksiz alarmlıyor demektir.
Tek bir klip çifti genel başarımı kanıtlamaz; yalnız bir sonraki deneyi aday gösterir.

## Zaman ve gerçek akış
`alarmla(..., ufuk=T)` tüm girdiyi tüketip hesaplamayı T anıyla sınırlar. Bu çevrimdışı bir kontroldür. `deney1.py` içindeki `canli` alanı eski dosya biçimiyle uyum için korunmuştur. Örneğin 42 + 30 = 72 saniye teorik eşiktir.

`akis.TasmaAkisi.guncelle` tek gözlem alır. 72 anında yeni ölçüm yoksa ve ilk destekleyici ölçüm 73 anında gelirse `threshold_at=72`, `emitted=73` olur. Uzun boşluk veya bilinmeyen durum sürekliliği keser. Eşit veya geriye giden zaman damgası reddedilir. Gerçek görüntü hattı `saha.Kamera.update` aynı anda bir kare alır. [Deney notları](../saha/README.md) üretim ve değerlendirme ayrımını açıklar.

## Yerel video inceleme aracı (tek komut)
```
./src/izle.sh            # takimlar/izge içinden; tkinter'lı Python'u ve ffmpeg'i kendisi bulur, ek paket kurmaz
```
Pencerede "Klip A aç" / "Klip B aç" ile kendi videolarınızı seçersiniz (yol, ad, kare, ses kaydedilmez). **İşaretleme MANUELDİR; otomatik hareket/taşma algılama yoktur.**
Tuşlar: Boşluk oynat/duraklat · ←/→ ±1 sn (Shift ±5) · ,/. ±0,2 sn · `r` durak sınırını çiz · `n` sınır seçilemiyor · `1-9` durak · `i` içeride · `d` dışarıda · `g` gözlenemiyor · `b` ilk belirti · `h` insan ilk göründü · `u`/⌫ geri al · Tab klip A↔B · `s` dışa aktar (yalnız saniyeler) · `q` çık.
Sağ panel iki klibi tek görünümde gösterir; eksik/seçilemeyen her şey "değerlendirilemedi" yazar. Eşik kutusu (varsayılan 30 sn) örnektir.
