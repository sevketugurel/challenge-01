"""Ağ kapalı, geçici profil. Deneme yanıtları değerlendirme klasörüne yazılmaz."""

from pathlib import Path
import tempfile
import argparse
import shutil
from playwright.sync_api import sync_playwright
from ikinci import ingest
from kutu_al import ingest as boxes
from klip01 import join as join_motion
from dondur import read, check


def run(root):
    browser_path = (
        shutil.which("chromium")
        or shutil.which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as scratch:
        b = pw.chromium.launch(
            executable_path=browser_path,
            headless=True,
            args=[
                "--disable-background-networking",
                "--disable-sync",
                "--disable-component-update",
            ],
        )
        ctx = b.new_context(
            offline=True, accept_downloads=True, viewport={"width": 1440, "height": 1000}
        )
        ctx.route(
            "**/*", lambda r: r.continue_() if r.request.url.startswith("file:") else r.abort()
        )
        pg = ctx.new_page()
        errors = []
        protocols = set()
        pg.on("pageerror", lambda e: errors.append(type(e).__name__))
        pg.on("request", lambda r: protocols.add(r.url.split(":")[0]))
        pg.set_default_timeout(3500)
        pg.goto((root / "kor/index.html").resolve().as_uri())
        for i in range(48):
            for suffix in ["", "b"]:
                img = pg.locator("#photo")
                check(img.get_attribute("src") == f"G{i + 1:02d}{suffix}.jpg", "Görüntü sırası")
                check(
                    img.evaluate("async i=>{await i.decode();return i.naturalWidth}") > 0, "Görüntü"
                )
                if not suffix:
                    pg.locator("#wide").click()
            check(pg.locator("#save").is_disabled(), "Eksik yanıt")
            pg.keyboard.press(str(i % 4 + 1))
            if i < 47:
                pg.keyboard.press("ArrowRight")
        pg.reload()
        check(pg.locator("#save").is_enabled(), "Kaldığı yer")

        def save(name, func):
            with pg.expect_download() as result:
                pg.locator("#save").click()
            x = Path(scratch) / name
            result.value.save_as(x)
            out = x.with_suffix(".audit")
            func(root, x, out)
            return read(out)

        result = save("review", lambda a, b, c: ingest(a, b, c, None))
        check(set(result["by_arm"]) == {"diagnostic", "natural"}, "Ayrı değerlendirme")
        print("İkinci kör inceleme 48/48, 96 görünüm, devam, indirme ve iki ayrı analiz geçti.")
        pg.goto((root / "kutu/index.html").resolve().as_uri())
        for i in range(50):
            pg.locator("#ok:enabled").wait_for()
            check(pg.evaluate("im.naturalWidth===1600"), "Kare boyutu")
            if i == 0:
                initial = pg.evaluate("boxes().length")
                pg.locator("#add").click()
                z = pg.locator("#photo").bounding_box()

                def pt(x, y):
                    return (z["x"] + x * z["width"], z["y"] + y * z["height"])

                pg.mouse.move(*pt(0.17, 0.23))
                pg.mouse.down()
                pg.mouse.move(*pt(0.41, 0.55), steps=4)
                pg.mouse.up()
                check(pg.evaluate("boxes().length") == initial + 1, "Çizim")
                pg.keyboard.press("2")
                pg.keyboard.press("3")
                check(
                    pg.evaluate("sel().visibility==='partial' && sel().posture==='lying'"),
                    "Nitelik",
                )
                pg.mouse.move(*pt(0.41, 0.55))
                pg.mouse.down()
                pg.mouse.move(*pt(0.56, 0.61), steps=3)
                pg.mouse.up()
                check(pg.evaluate("sel().box[2] > .54"), "Boyut")
                pg.locator("#remove").click()
                pg.locator("#undo").click()
                check(pg.evaluate("boxes().length") == initial + 1, "Silme ve geri alma")
                pg.locator("#ok").click()
                pg.reload()
                pg.locator("#ok:enabled").wait_for()
                check(pg.evaluate("rec().status==='checked'"), "Onay durumu")
                pg.locator("#next").click()
            elif i == 1:
                pg.locator("#unclear").click()
            elif i < 49:
                pg.locator("#next").click()
        data = save("boxes", boxes)
        check(
            data["audit"]["checked"] == data["audit"]["insufficient"] == 1
            and data["audit"]["pending"] == 48,
            "Kontrol dışı kutular",
        )
        if (root / "hareket/index.html").is_file():
            pg.goto((root / "hareket/index.html").resolve().as_uri())
            for i in range(12):
                vid = pg.locator("#film")
                check(vid.get_attribute("src") == f"T{i + 1:02d}.mp4", "Video sırası")
                duration = vid.evaluate(
                    """async v=>{if(!v.readyState)await new Promise((ok,no)=>{v.onloadedmetadata=ok;v.onerror=no});v.pause();return v.duration}"""
                )
                check(duration >= 19, "Video süresi")
                pg.locator("#choices button").nth(i % 7).click()
                if i < 11:
                    pg.locator("#next").click()
            result = save("clip", lambda a, b, c: join_motion(a.parent / "hareket", b, c))
            check(len(result) == 12, "Klip")
            print("Hareket 12/12, oynatma bilgisi, geçici yanıt ve ayrı içe alma geçti.")
        check(not errors and protocols == {"file"}, "Harici istek veya JS hatası")
        ctx.close()
        b.close()
        print(
            "50/50 kutu görüntüsü, düzenleme, onay ayrımı ve içe alma geçti. Ağ isteği 0. Deneme yanıtları geçiciydi."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
