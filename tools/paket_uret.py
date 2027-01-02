"""Microsoft Store paketi (MSIX). Çalıştırma: python tools/paket_uret.py [derleme klasörü, varsayılan cmake-build-dagitim]

Önce dağıtım derlemesi gerekir (KIVILCIM_CUDA_DAGITIM=ON). Çıktı: <derleme>/paket/icerik/ ve Sirca_<sürüm>_x64.msix.
Paket imzasızdır: mağazaya yüklenince Microsoft imzalar.

Sürüm: mağaza 0 ile başlayan paket sürümünü kabul etmez, son bölümü de kendisi kullanır. Programın a.b.c sürümü
1.(100a + b).c.0 olur: 0.9.0 -> 1.9.0.0, 1.0.0 -> 1.100.0.0. Sıra korunur, güncelleme her zaman büyük kalır.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simge_uret import CLOSE, WIDE, cut
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "cmake-build-dagitim"
OUTPUT = BUILD / "paket"
STAGE = OUTPUT / "icerik"
KIT = Path("C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64")
PROGRAM = BUILD / "kivilcim-ui"
# nvrtc64_*.alt.dll programın bağlandığı dosya değil, yalnızca yer kaplar.
LIBRARIES = ["nvrtc64_*_0.dll", "nvrtc-builtins64_*.dll", "onnxruntime.dll", "DirectML.dll"]
SCALES = (100, 125, 150, 200, 400)
TARGET_SIZES = (16, 20, 24, 30, 32, 36, 40, 48, 60, 64, 72, 80, 96, 256)


def package_version():
    text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    major, minor, patch = map(int, re.search(r"VERSION (\d+)\.(\d+)\.(\d+)", text).groups())
    return f"1.{100 * major + minor}.{patch}.0"


def write_assets(folder):
    folder.mkdir()
    wide, close = cut(WIDE), cut(CLOSE)

    def save(side, name):
        (close if side <= 48 else wide).resize((side, side), Image.LANCZOS).save(folder / f"{name}.png")

    for logo, base in (("StoreLogo", 50), ("Square44x44Logo", 44), ("Square150x150Logo", 150)):
        for scale in SCALES:
            save(round(base * scale / 100), f"{logo}.scale-{scale}")
    for side in TARGET_SIZES:
        for form in ("", "_altform-unplated", "_altform-lightunplated"):
            save(side, f"Square44x44Logo.targetsize-{side}{form}")


def run(*command):
    result = subprocess.run([str(part) for part in command], capture_output=True, cwd=OUTPUT)
    if result.returncode != 0:
        sys.exit((result.stdout + result.stderr).replace(b"\0", b"").decode("utf-8", "replace"))


def main():
    cache = (BUILD / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
    if "KIVILCIM_CUDA_DAGITIM:BOOL=ON" not in cache:
        sys.exit(f"{BUILD} dağıtım derlemesi değil (KIVILCIM_CUDA_DAGITIM=ON gerekir)")
    if not (PROGRAM / "resources/kus/kus.kvlcm-model").is_file():
        sys.exit("kuş modeli yok: python tools/kus_model_uret.py")
    if STAGE.exists():
        shutil.rmtree(STAGE)   # yalnızca bu betiğin ürettiği klasör
    STAGE.mkdir(parents=True)

    shutil.copy2(PROGRAM / "CudaVisionEngine.exe", STAGE)
    for pattern in LIBRARIES:
        files = [file for file in PROGRAM.glob(pattern) if ".alt." not in file.name]
        if len(files) != 1:
            sys.exit(f"{pattern}: bir dosya bekleniyor, {len(files)} bulundu")
        shutil.copy2(files[0], STAGE)
    shutil.copytree(PROGRAM / "resources", STAGE / "resources")

    identity = json.loads((ROOT / "paket/kimlik.json").read_text(encoding="utf-8"))
    version = package_version()
    manifest = (ROOT / "paket/AppxManifest.xml.in").read_text(encoding="utf-8")
    for key, value in {"AD": identity["ad"], "YAYINCI_ADI": identity["yayinci_adi"], "YAYINCI": identity["yayinci"], "SURUM": version}.items():
        manifest = manifest.replace(f"@{key}@", value)
    (STAGE / "AppxManifest.xml").write_text(manifest, encoding="utf-8")
    write_assets(STAGE / "Assets")

    # resources.pri: Windows ekran ölçeğine göre doğru simgeyi seçer. Yalnızca Assets dizinlenir.
    index = OUTPUT / "dizin"
    if index.exists():
        shutil.rmtree(index)
    index.mkdir()
    shutil.copytree(STAGE / "Assets", index / "Assets")
    shutil.copy2(STAGE / "AppxManifest.xml", index)
    run(KIT / "makepri.exe", "createconfig", "/cf", OUTPUT / "priconfig.xml", "/dq", "tr-TR", "/o")
    # Tek paket: ölçekler ayrı kaynak paketlerine bölünmez.
    config = (OUTPUT / "priconfig.xml").read_text(encoding="utf-8-sig")
    (OUTPUT / "priconfig.xml").write_text(re.sub(r"<packaging>.*?</packaging>", "", config, flags=re.S), encoding="utf-8")
    run(KIT / "makepri.exe", "new", "/pr", index, "/cf", OUTPUT / "priconfig.xml", "/mn", index / "AppxManifest.xml", "/of", STAGE / "resources.pri", "/o")

    package = OUTPUT / f"Sirca_{version}_x64.msix"
    run(KIT / "makeappx.exe", "pack", "/d", STAGE, "/p", package, "/o")
    print(f"{package}  {package.stat().st_size / 2**20:.0f} MB")
    if not identity["partner_center"]:
        print("UYARI: deneme kimliği. Mağazaya yüklemeden önce paket/kimlik.json Partner Center değerleriyle doldurulmalı.")


if __name__ == "__main__":
    main()
