# Deney 1 — elle beklenen alarmlar (kod çalıştırılmadan ÖNCE yazıldı). Tamamen KURGUSAL veri.
Ayarlar (yalnız örnek için, saha önerisi DEĞİL): --esik 30 sn, --maks-bosluk 15 sn, mod=ornek, örnekleme 10 sn.
Kayıt K1 (kesintisiz, [0,200) sn), kamera tek, iki durak: A ve B.

Durak A:  t=0..30 ici | 40,50 disi | 60,70 ici | 80..130 disi | 140,150 gozlenemiyor | 160..190 disi
- 40–60 kısa taşma: süre 20 sn < 30 → ici gelince sıfırlanır, ALARM YOK.
- 80'den itibaren kesintisiz taşma; t0=80, eşik t0+30=110 → TEK ALARM t=110.
- 140–160 gözlenemiyor: süre sayacı sıfırlanır; alarm "verildi" işareti ici gelene kadar korunur.
- 160–190 yine disi (t0=160, 190'da 30 sn dolmuş görünse de): ici görülmediği için yeniden alarm YOK.
Durak B:  t=0..50 ici | 60,70 disi | (80,90,100 satırı YOK) | 110,120 disi | 130..190 ici
- 70 örneği en çok 15 sn tutulur: kapsam [70,85). Öncesi: [60,85) = 25 sn < 30 → alarm yok.
- 85–110 kapsamsız: 70→110 boşluğu 40 sn > 15 → süreklilik KOPAR (kesintisiz taşma sayılmaz).
- 110,120 disi: kapsam [110,130), ici 130'da biter: 20 sn < 30 → ALARM YOK.
- Boşluk köprülenseydi 60→130 = 70 sn olur ve yanlışlıkla alarm çıkardı; doğru davranış alarm vermemek.

BEKLENEN ALARMLAR: yalnız (K1, A, 110). Başka alarm yok.
Etiket (yalnız değerlendirmede): olay E1: K1/A [80,200), insan ilk görüldüğü an 125.
Beklenen metrik: etiketli olay 1, yakalanan 1 (recall 1.0), yanlış alarm 0, gözlenebilir kesintisiz süre 200 sn → 0.0 yanlış alarm/kamera-saat, medyan gecikme 110−80 = 30 sn, insandan önce: EVET, kazanılan süre 125−110 = 15 sn.
