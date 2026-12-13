# Model dosyaları

[O1 uygulama ve ölçüm notları](../training/o1/README.md) CPU provası, iki ayrı kalibrasyon girişi ve TI çalışma kanıtını açıklar.

Prova için `durus.onnx` yerelde üretilir. Eğitim girdisi bir açık veri kümesidir. Özel uyarlama kontrol noktaları, genel öğretmen dosyaları ve çiftlik görüntüleri bu klasöre girmez. Dışarıda barındırılan onaylı bir dosya olmadığından `indir.txt` etkin değil. Şablondaki örnek korunur. İleride bir bağlantı kullanılacaksa resmî biçimde dosya adı, izinli açık adres ve SHA-256 gerekir.

`durus.py` tek örnekli, 1×1×80×80 float giriş ve iki logit bekler. Sınıf sırası `ayakta`, `yatiyor`. Gri kırpımın kenarları 127 ile doldurulur, giriş (piksel − 127,5) / 127,5 ile normalize edilir. Model grafiği Conv, Relu, AveragePool, Flatten ve Gemm içerir.

## Hızlandırıcı

[TI Edge AI 11.0 araçları](https://github.com/TexasInstruments/edgeai-tidl-tools/tree/11_00_08_00) ve [ONNX sağlayıcısı örneği](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_08_00/examples/osrt_python/ort/onnxrt_ep.py) temel alındı. Kurulu kart sürümüyle eşleştirilmiş Linux x86_64 derleme ortamında, TI sağlayıcısı ve `SOC=am67a` ile `TIDL_TOOLS_PATH` ayarlı olmalıdır.

```bash
export PYTHONPATH=takimlar/izge/src:takimlar/izge/training
python3 takimlar/izge/training/tidl.py .yerel/sonuclar/model/durus.onnx .yerel/veri/egitim
python3 takimlar/izge/training/tidl.py .yerel/sonuclar/model/durus.onnx .yerel/veri/egitim --compile .yerel/derleme/tidl
```

Derleme için 32 eğitim kırpımı kullanılır. Program önce CPU imzasını ve sağlayıcıyı sınar. Derleme çıktısı ile model özetini eşleştirip alt grafik sınırlarını ve CPU'ya kalan işlemleri TI günlüğünden kontrol edin. Gerçek derleme sonrasında çıktılar hazırlanmış takımın `model/tidl/` dizinine girer. Bu dizin varsa `degerlendir.sh` TI sağlayıcısı ister. Tek başına sağlayıcı adı donanımda yapılan iş miktarını kanıtlamaz. Aksi durumda açıkça CPU yolu çalışır. Karttaki TI ONNX Runtime, PyPI sürümüyle değiştirilmez.

## Çevrimdışı genel modeller

- [D-FINE](https://huggingface.co/ustc-community/dfine-xlarge-obj2coco) ve [RT-DETRv2](https://huggingface.co/PekingU/rtdetr_v2_r101vd) Apache 2.0 lisanslı COCO öğretmenleridir. Kesin sürümler `training/ogretmen.py` içinde sabittir. Yalnız yerel safetensors dosyaları açılır.
- [MMPose](https://github.com/open-mmlab/mmpose) ve [AP-10K](https://github.com/AlexTheBad/AP-10K) poz deneyi içindir. [RTMPose-m arşivi](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip) içindeki ONNX imzası kodda kontrol edilir. Ana akış bu modeli gerektirmez.
