"""Üçüncü taraf lisans metinlerini resources/lisanslar/ altında toplar (Ayarlar › Hakkında bunları gösterir).

Çalıştırma: python tools/lisans_topla.py [FetchContent klasörü, varsayılan cmake-build-debug/_deps]
Bileşen sürümü değişince yeniden çalıştır; listenin kendisi kivilcim-ui/src/Dialogs/AboutView.cpp içindedir.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cmake-build-debug/_deps"
TARGET = ROOT / "resources/lisanslar"
IMGUI = ROOT / "kivilcim-ui/include/ImGUI"

MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def read(path):
    return path.read_text(encoding="utf-8", errors="replace").strip() + "\n"


def tail(path, marker):
    """Tek dosyalık kütüphanelerde lisans dosyanın sonundadır."""
    text = read(path)
    return text[text.rindex(marker):].replace("*/", "").strip() + "\n"


def write(name, *parts):
    text = ("\n" + "-" * 72 + "\n\n").join(part.replace("\r\n", "\n") for part in parts)
    (TARGET / name).write_text(text, encoding="utf-8", newline="\n")


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    write("sirca.txt", "Sırça / Kıvılcım\nSource code: https://github.com/icanverse/CudaVisionEngine\n", read(ROOT / "LICENSE"))
    write("imgui.txt",
          "Dear ImGui\nThe MIT License (MIT)\n\nCopyright (c) 2014-2026 Omar Cornut\n\n" + MIT,
          "stb_rectpack, stb_textedit, stb_truetype (in Dear ImGui)\n\n" + tail(IMGUI / "imstb_truetype.h", "This software is available under 2 licenses"),
          "OpenGL loader (in Dear ImGui)\nThe MIT License\n\nCopyright 2013-2020 The Khronos Group Inc.\n\n" + MIT)
    write("texteditor.txt", "ImGuiColorTextEdit\n", read(IMGUI / "extras/TextEditor_LICENSE.txt"))
    write("node_editor.txt", "imgui-node-editor\n", read(IMGUI / "extras/node-editor/LICENSE"))
    write("glfw.txt", "GLFW\n", read(DEPS / "glfw-src/LICENSE.md"))
    write("libraw.txt",
          "LibRaw is used unmodified under the CDDL 1.0 option.\n"
          "Source code: https://github.com/LibRaw/LibRaw/releases/tag/0.22.3\n",
          read(DEPS / "libraw-src/COPYRIGHT"), read(DEPS / "libraw-src/LICENSE.CDDL"))
    write("libwebp.txt", "libwebp\n", read(DEPS / "libwebp-src/COPYING"), read(DEPS / "libwebp-src/PATENTS"))
    write("stb.txt", "stb_image, stb_image_write, stb_image_resize\n\n" + tail(ROOT / "third_party/stb/stb_image.h", "This software is available under 2 licenses"))
    write("miniaudio.txt", "miniaudio\n\n" + tail(ROOT / "third_party/miniaudio/miniaudio.h", "This software is available as a choice of the following licenses"))
    write("fontlar.txt", "Inter\n\n" + read(ROOT / "resources/font/Inter/OFL.txt"), "JetBrains Mono\n\n" + read(ROOT / "resources/font/JetBrains_Mono/OFL.txt"))
    write("lensfun.txt", "Lensfun lens database, unmodified\nSource: https://github.com/lensfun/lensfun (data/db)\n", read(ROOT / "resources/lensfun/COPYING.CC_BY-SA_3.0"))
    write("e5.txt",
          "multilingual-e5-small (converted to int8 for the bird assistant)\n"
          "Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, Furu Wei\n"
          "Source: https://huggingface.co/intfloat/multilingual-e5-small\n"
          "The model card declares the MIT license.\n\n" + MIT)
    write("onnxruntime.txt", "ONNX Runtime 1.24.4\n", read(DEPS / "onnxruntime-src/LICENSE"), read(DEPS / "onnxruntime-src/ThirdPartyNotices.txt"))
    write("directml.txt", "DirectML 1.15.4 (DirectML.dll, unmodified)\n", read(DEPS / "directml-src/LICENSE.txt"))
    write("birefnet.txt",
          "BiRefNet_lite (downloaded on request, unmodified)\n"
          "Source: https://huggingface.co/onnx-community/BiRefNet_lite-ONNX (ONNX export of https://github.com/ZhengPeng7/BiRefNet)\n\n"
          "MIT License\n\nCopyright (c) 2024 ZhengPeng\n\n" + MIT)
    # depth_anything.txt elle eklendi (Apache-2.0 metni depoda başka yerde yok); burada yeniden üretilmez.
    write("nvidia.txt",
          "NVIDIA CUDA Runtime and NVRTC\n\n"
          "This application includes the CUDA runtime library and distributes the NVRTC libraries\n"
          "(nvrtc64_*.dll, nvrtc-builtins64_*.dll) as redistributable portions of the NVIDIA CUDA Toolkit.\n"
          "They may only be accessed by this application and are governed by the CUDA Toolkit End User\n"
          "License Agreement: https://docs.nvidia.com/cuda/eula/\n\n"
          "NVIDIA, CUDA and GeForce RTX are trademarks and/or registered trademarks of NVIDIA Corporation.\n")


if __name__ == "__main__":
    main()
