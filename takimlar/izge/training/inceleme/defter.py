"""Kaggle çalışma defterini yerel oluştur. Harici çalıştırma veya aktarım yapmaz."""

from pathlib import Path
import argparse
import json
import ast
import os
from ortak01 import write


def notebook(path):
    cells = []

    def add(kind, text):
        i = len(cells)
        cell = dict(
            cell_type=kind,
            id=f"izge-det-{i:02}",
            metadata={},
            source=text.splitlines(keepends=True),
        )
        if kind == "code":
            ast.parse(text)
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    def md(title):
        return add("markdown", title)

    def code(text):
        return add("code", text)

    md("""# İzge · Tek sınıflı sığır dedektörü

Yalnız [açık eğitim ve doğrulama gruplarını](https://zenodo.org/records/20426189) takın. Eğitim kaynağı Nilmini Pusweli, CC BY 4.0. Bu defter dosya yüklemez. Kaggle oturumu kullanıcı izni gerektirir. İnternet kapalı ve ücretsiz çalışma ortamı kullanılır.

İlk girdi üç kolu, ikinci girdi iki ağırlık ortalaması kolunu taşır. Bir oturuma yalnız bir girdi bağlayın. Çıktı klasörünü sonraki oturuma girdi olarak bağlayıp IZGE_RESUME ile last.pt dosyalarının üst klasörünü belirtin.""")
    code("""from pathlib import Path
import sys
import os
import hashlib
import json
import shutil
import subprocess
import importlib.metadata as meta
base = Path(os.environ.get('IZGE_INPUT', '/kaggle/input'))
folders = [p.parent for p in base.rglob('train_config.json')]
if len(folders) != 1:
    raise RuntimeError('Tam bir İzge eğitim paketi bağlayın.')
data = folders[0]
out = Path(os.environ.get('IZGE_OUTPUT', '/kaggle/working/izge'))
out.mkdir(parents=True, exist_ok=True)
checks = (data/'SHA256SUMS').read_text().splitlines()
for line in checks:
    digest, name = line.split('  ', 1)
    if Path(name).name != name or hashlib.sha256((data/name).read_bytes()).hexdigest() != digest:
        raise RuntimeError('Dosya doğrulaması başarısız')
config = json.loads((data/'train_config.json').read_text())
if config['source'] != '10.5281/zenodo.20426189' or set(config['train']['groups']) & set(config['val']['groups']):
    raise RuntimeError('Kaynak grupları')
if config['train']['n'] != 229 or config['val']['n'] != 61:
    raise RuntimeError('Sabit örnek sayıları')
print('Gruplar', config['train']['groups'], config['val']['groups'])
""")
    md("""## Sürümleri ve veri sınırını denetle

Kayıtlı sürüm bulunmuyorsa uygun çevrimdışı Python ortamı ve aynı paket sürümleri gerekir. GPU çalışma zamanı için PyTorch'un CUDA eki kabul edilir. Standart, headless ve contrib OpenCV dağıtımları aynı sürümde ve tek kurulum olmalıdır.""")
    code("""import torch

def version(name):
    try:
        return meta.version(name).split('+')[0]
    except meta.PackageNotFoundError:
        return None
for line in (data/'requirements-kaggle.txt').read_text().splitlines():
    if not line or line.startswith('#'):
        continue
    name, required = line.split('==')
    if name.startswith('opencv'):
        found = [v for v in map(version, ['opencv-python-headless','opencv-python','opencv-contrib-python-headless','opencv-contrib-python']) if v]
        if len(found) != 1:
            raise RuntimeError('Tek OpenCV sürümü gerekli')
        actual = found[0]
    else:
        actual = version(name)
    if required != actual:
        raise RuntimeError((name, required, actual))
device = os.environ.get('IZGE_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
def run(name,*args):
    subprocess.run([sys.executable,'-B',str(data/name),*map(str,args)],check=True)
run('veri_kontrol.py', data, out/'quality.json')
print('Aygıt', device)
""")
    md("""## Eğitim ve kesinti sonrası devam

Kayıp, doğrulama, kaynak grubu ve çakışma sayısı her dönemde diske yazılır. Altıncı dönem raporlanır. Doğrulamada karşılaştırılan seçenekler nihai test değildir.""")
    code("""resume = os.environ.get('IZGE_RESUME')
if resume:
    for arm in config['arms']:
        src = Path(resume)/arm/'last.pt'
        dst = out/arm/'last.pt'
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
run('egit01.py',data,out,'--device',device)
for arm in config['arms']:
    report = json.loads((out/arm/'training.json').read_text())
    final = report['history'][-1]
    print(arm, {k:final['val'][k] for k in ['tp','fp','miss','precision','recall','f1','lying_recall','overlap_recall']})
""")
    md("""## Sabit ONNX ve kalibrasyon

CNN çıkışı 5 kanallı ızgaradır. Yerel maksimumlar, kutu çözme ve NMS CPU'da çalışır. TIDL derlemesi ayrı bir TI 11.0 Linux x86_64 ortamındadır. Bu kontrol yalnızca CPU eşdeğerliğini değerlendirir.""")
    code("""run('donusum.py',data,out,out/'export')
for arm in config['arms']:
    folder=out/'export'/arm
    run(str((folder/'derle.py').resolve()),'merkez')
    info=json.loads((folder/'verification.json').read_text())
    print(arm,info['shape'],info['operators'],info['max_abs_error'])
""")
    write(
        path,
        dict(
            nbformat=4,
            nbformat_minor=5,
            metadata=dict(
                kernelspec=dict(display_name="Python 3", name="python3", language="python"),
                language_info=dict(name="python", version="3.11"),
            ),
            cells=cells,
        ),
    )


def test(path, folder, out):
    os.environ.update(
        IZGE_DEVICE="cpu", IZGE_INPUT=str(folder.resolve()), IZGE_OUTPUT=str(out.resolve())
    )
    ns = {}
    for i, c in enumerate(json.loads(path.read_text())["cells"]):
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), f"cell{i}", "exec"), ns)
    print("Yerel defter sonuna kadar çalıştı")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.input:
        test(a.path, a.input, a.out)
    else:
        notebook(a.path)
