"""Test için PROGRAMATİK basit hareketli sahne (geçici dizin; commit edilmez). Gerçek çiftlik videosu kullanılmaz.
160x120, 5 kare/sn. Gri çerçeve = durak sınırı (x 40..120, y 30..90). Beyaz kare = hayvan.
  t∈[10,15)  kısa taşma (hayvan sınırın dışında)   t∈[42,97) uzun taşma   t∈[110,120) görünürlük kaybı (hayvan yok)
"""
import shutil, subprocess

W, H, FPS = 160, 120, 5
SINIR = (40, 30, 120, 90)

def hayvan_merkezi(t):
    if 110 <= t < 120:
        return None
    return (140, 60) if (10 <= t < 15 or 42 <= t < 97) else (80, 60)

def uret(yol, sure=130):
    ff = shutil.which("ffmpeg")
    p = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p", yol], stdin=subprocess.PIPE)
    x0, y0, x1, y1 = SINIR
    for n in range(sure * FPS):
        t = n / FPS
        k = bytearray(W * H * 3)
        for x in range(x0, x1):
            for y in (y0, y1 - 1):
                k[(y * W + x) * 3:(y * W + x) * 3 + 3] = b"\x80\x80\x80"
        for y in range(y0, y1):
            for x in (x0, x1 - 1):
                k[(y * W + x) * 3:(y * W + x) * 3 + 3] = b"\x80\x80\x80"
        c = hayvan_merkezi(t)
        if c:
            for y in range(c[1] - 10, c[1] + 10):
                for x in range(c[0] - 10, c[0] + 10):
                    k[(y * W + x) * 3:(y * W + x) * 3 + 3] = b"\xff\xff\xff"
        p.stdin.write(bytes(k))
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("sentetik video üretilemedi")
