"""Arayüz çevirilerini denetler.

    python tools/dil_denetle.py [en_US]

Kaynak koddaki tr("...") metinlerini resources/dil/<dil>.kvlcm-dil ile karşılaştırır:
  - çevirisi olmayan metin                      (hata)
  - printf işaretleri uyuşmayan çeviri          (hata: yanlış biçim programı çökertebilir)
  - {} sayısı uyuşmayan kalıp, bozuk satır      (hata)
  - kaynakta geçmeyen anahtar                   (uyarı)
Hata varsa çıkış kodu 1'dir.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = [path for path in ROOT.glob("kivilcim-*") if path.is_dir()]
EXTENSIONS = {".h", ".cpp", ".cu", ".cuh"}
LITERAL = r'"((?:[^"\\\n]|\\.)*)"'
JOINED = rf'{LITERAL}(?:\s*{LITERAL})*'
ENTRY = re.compile(rf'^\s*{LITERAL}\s*=\s*{LITERAL}\s*$')
PRINTF = re.compile(r'%(?:%|[-+ #0]*\d*(?:\.\d+)?(?:ll|l|z)?[diufgsxXc])')


def specifiers(text):
    return [found for found in PRINTF.findall(text) if found != "%%"]   # %50 -> 50%: yüzde işaretinin yeri değişebilir


def sources():
    yield ROOT / "main.cpp"
    for module in MODULES:
        for path in sorted(module.rglob("*")):
            if path.suffix in EXTENSIONS and "third_party" not in path.parts:
                yield path


def without_comments(text):
    pattern = re.compile(rf'{LITERAL}|//[^\n]*|/\*.*?\*/', re.S)
    return pattern.sub(lambda m: m.group(0) if m.group(0)[0] == '"' else "\n" * m.group(0).count("\n"), text)


def joined(text):
    return "".join(re.findall(LITERAL, text))


def main():
    code = sys.argv[1] if len(sys.argv) > 1 else "en_US"
    table_path = ROOT / "resources" / "dil" / f"{code}.kvlcm-dil"
    errors, warnings, table = [], [], {}
    for number, line in enumerate(table_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        entry = ENTRY.match(line)
        if not entry:
            errors.append(f"{table_path.name}:{number}: okunamadı: {line}")
            continue
        key, value = entry.groups()
        if key in table:
            errors.append(f"{table_path.name}:{number}: iki kez: {key}")
        table[key] = value
        if "{}" not in key and specifiers(key) != specifiers(value):
            errors.append(f"{table_path.name}:{number}: printf işaretleri farklı: {key}  =>  {value}")
        if key.count("{}") != len(set(re.findall(r"\{\d\}", value))) + value.count("{}"):
            errors.append(f"{table_path.name}:{number}: {{}} sayısı farklı: {key}  =>  {value}")

    used, everything = {}, []
    for path in sources():
        text = without_comments(path.read_text(encoding="utf-8", errors="replace"))
        for match in re.finditer(rf'\btr\(\s*({JOINED})', text):
            whole = joined(match.group(1))
            visible = whole if whole in table else whole.split("##")[0]   # "Ad##menu" kendi çevirisini alabilir
            if visible.strip():
                used.setdefault(visible, f"{path.relative_to(ROOT).as_posix()}:{text.count(chr(10), 0, match.start()) + 1}")
        everything += [joined(match.group(0)) for match in re.finditer(JOINED, text)]

    # Programla gelen materyal ve sunum şablonu yazıları
    for path in sorted((ROOT / "resources").rglob("*")):
        if path.suffix not in {".kvlcm-materyal", ".kvlcm-sunum"}:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = re.match(rf'\s*(?:SAYFA|METIN)\s+{LITERAL}', line) or re.match(r'(?:NAME|EXPOSE(?:\s+\S+){4})\s+(.+?)\s*$', line)
            if match and re.search(r"[^\W\d_]", match.group(1)):
                used.setdefault(match.group(1), f"{path.relative_to(ROOT).as_posix()}:{number}")

    for key, place in used.items():
        if key not in table:
            errors.append(f"{place}: çevirisi yok: {key}")
    haystack = "\n".join(everything)
    for key in table:
        pieces = [piece for piece in key.split("{}") if len(piece.strip()) > 2]
        if key not in used and any(piece not in haystack and piece.strip(" '.()?:,;") not in haystack for piece in pieces):
            warnings.append(f"kaynakta yok: {key}")

    for line in warnings:
        print("uyarı:", line)
    for line in errors:
        print("HATA:", line)
    print(f"{len(table)} çeviri, {len(used)} tr() metni, {len(errors)} hata, {len(warnings)} uyarı")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
