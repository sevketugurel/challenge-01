# Dönüşüm ve tek kare doğrulaması

İzge eğitim kilidi RF-DETR 1.11.2 kullanır. Bu bilgisayarda CPU üzerinde sabit girişli ONNX dışa aktarın. Torch, torchvision, RF-DETR ve ONNX dışa aktarım bağımlılıkları geliştirme ortamında bulunmalıdır.

    python export_and_parity.py --checkpoint /path/checkpoint_best_total.pth --image /path/kare.png --output /tmp/izge-export

Betik kaynak checkpoint özetini doğrular ve gerçek bir pozitif karede PyTorch ve ONNX sayımını, kutuları ve skorları karşılaştırır. Kartta eğitim ortamı kurulmaz. TIDL derleme ve alternatif model denemeleri henüz fiziksel kartta doğrulanmamıştır.
