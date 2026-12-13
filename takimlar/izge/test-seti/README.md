# Açık test alt kümesi

[Resmî sınıflandırma biçimi](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) kullanılır. Klasörler ve dosyalar `training/acik.sh prova` komutuyla yerel takım kopyasında oluşur.

```text
test-seti/
  siniflar.txt
  goruntuler/
    ayakta/*.png
    yatiyor/*.png
```

Girdi 80×80 gri hayvan kırpımıdır. 97 ayrılmış görüntüden elde edilen 979 kırpım anonim kimliğin ve sabit 17 tohumunun SHA-256 sırasına konur. İlk 500 örnek model çıktısına bakılmadan seçilir. Eğitim ve kalibrasyon dosyaları burada bulunmaz. [Veri kaynağı](https://doi.org/10.5281/zenodo.20426189) CC BY 4.0 kapsamındadır. Dış paylaşım öncesinde kişisel veri ve izin denetimi ayrıca gerekir.
