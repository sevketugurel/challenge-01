"""Yalnız geçici çevrimdışı profilde önerisiz kutu arayüzünü ve girdi doğrulamayı sına."""

from pathlib import Path
import shutil
import tempfile
import argparse
from playwright.sync_api import sync_playwright
from dondur import check, read
from kor_kutu import assess


def test(root):
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as driver:
        b = driver.chromium.launch(
            executable_path=shutil.which("chromium")
            or shutil.which("google-chrome")
            or str(
                Path(Path.cwd().anchor)
                / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            ),
            headless=True,
            args=["--disable-background-networking"],
        )
        ctx = b.new_context(offline=True)
        pg = ctx.new_page()
        issues = []
        pg.on("pageerror", lambda e: issues.append("js"))
        pg.on(
            "request",
            lambda r: issues.append("network")
            if r.url.startswith(("http:", "https:"))
            else None,
        )
        pg.goto((root / "kutu/index.html").resolve().as_uri())
        for i in range(10):
            pg.locator("#ok:enabled").wait_for()
            check(
                pg.evaluate(
                    "im.naturalWidth===1600 && im.naturalHeight===900 && boxes().length===0 && data[names[i]].extra.length===0"
                ),
                "Boş ön kayıt",
            )
            check(not pg.locator("#more").is_visible(), "Öneri görünürlüğü")
            if i == 0:
                pg.locator("#add").click()
                rect = pg.locator("#photo").bounding_box()
                x, y = rect["x"], rect["y"]
                pg.mouse.move(x + 50, y + 75)
                pg.mouse.down()
                pg.mouse.move(x + 220, y + 225, steps=4)
                pg.mouse.up()
                check(pg.evaluate("boxes().length===1"), "Ekleme")
                pg.locator("#ok").click()
            else:
                pg.locator("#unclear").click()
        with pg.expect_download() as down:
            pg.locator("#save").click()
        trial = Path(tmp) / "trial.json"
        down.value.save_as(trial)
        check(len(read(trial)["records"]) == 10, "Kayıt uzunluğu")
        assess(root, trial, Path(tmp) / "control")
        b.close()
        check(not issues, "Tarayıcı veya dış istek")
        print(
            "10/10 boş giriş, 0 ek öneri, çizim ve geçici içe alma başarılı. Ağ isteği 0. Test etiketi saklanmadı."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    test(parser.parse_args().folder)
