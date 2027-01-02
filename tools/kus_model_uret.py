"""Kuş yardımcının modelini üretir.

    python tools/kus_model_uret.py <multilingual-e5-small klasörü> <çıktı.kvlcm-model>

Kaynak model: https://huggingface.co/intfloat/multilingual-e5-small (MIT). Klasörde model.safetensors ve
tokenizer.json olmalıdır. Yapılanlar:
  - sözcük tablosundan küçük harfli Türkçe / İngilizce metinde geçemeyecek parçalar atılır,
  - ağırlıklar satır başına ölçekli int8 yazılır,
  - resources/kus/ozellikler.kvlcm-kus örnekleriyle özellik sınıflandırıcısı eğitilir ve dosyaya eklenir.
Katalogdaki örnekler değişince yeniden çalıştırılır. Yalnızca numpy gerekir. Okuyan: Kassist::LanguageModel.
"""
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "resources" / "kus" / "ozellikler.kvlcm-kus"
MAGIC = b"KVLCMKUS"
VERSION = 2
LETTERS = set("abcdefghijklmnopqrstuvwxyzçğıöşüâîû0123456789\u2581")
MAX_TOKENS = 96
LAYERS, HEADS, WIDTH = 12, 12, 384
OUT_OF_SCOPE = "-"


def lower(text):
    turkish = any(c in "çğıöşüİ" for c in text)
    return text.replace("İ", "i").replace("I", "ı" if turkish else "i").lower()


def read_catalog():
    examples, current = [], None
    for line in CATALOG.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "OZELLIK":
            current = words[1]
        elif words[0] == "OGREN":
            current = None  # örnekleri modele girmez, programda öğrenilir
        elif words[0] == "KAPSAM_DISI":
            current = OUT_OF_SCOPE
        elif words[0] == "ORNEK" and current is not None:
            examples += [(current, lower(text)) for text in re.findall(r'"([^"]*)"', line)]
    return examples


class Model:
    def __init__(self, folder):
        data = (folder / "model.safetensors").read_bytes()
        size = struct.unpack("<Q", data[:8])[0]
        self.weights = {}
        for name, info in json.loads(data[8:8 + size]).items():
            if name != "__metadata__" and info["dtype"] == "F32":
                self.weights[name] = np.frombuffer(data, np.float32, int(np.prod(info["shape"])),
                                                   8 + size + info["data_offsets"][0]).reshape(info["shape"])
        tokens = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]
        self.unknown = tokens["unk_id"]
        self.vocabulary = tokens["vocab"]
        self.unknown_score = min(score for _, score in self.vocabulary) - 10
        # İlk dört parça özeldir (<s>, <pad>, </s>, <unk>) ve yerinde kalır.
        self.kept = [i for i, (piece, _) in enumerate(self.vocabulary)
                     if i < 4 or all(c in LETTERS or (not c.isalnum() and ord(c) < 0x2100) for c in piece)]
        self.index = {self.vocabulary[i][0]: i for i in self.kept[4:]}
        self.longest = max(map(len, self.index))
        x = np.linspace(-6, 6, 24001)
        self.erf = x, np.array([math.erf(v) for v in x], np.float32)

    def tokens(self, text):
        text = "\u2581" + "\u2581".join(text.split())
        best = [(-math.inf, 0, 0)] * (len(text) + 1)
        best[0] = (0.0, 0, 0)
        for i in range(len(text)):
            for j in range(i + 1, min(len(text), i + self.longest) + 1):
                found = self.index.get(text[i:j])
                if found is None and j > i + 1:
                    continue
                score = best[i][0] + (self.unknown_score if found is None else self.vocabulary[found][1])
                if score > best[j][0]:
                    best[j] = (score, i, self.unknown if found is None else found)
        result, j = [], len(text)
        while j:
            result.append(best[j][2])
            j = best[j][1]
        return [0] + result[::-1][:MAX_TOKENS - 2] + [2]

    def embed(self, text):
        w, ids = self.weights, self.tokens("query: " + text)
        count = len(ids)

        def norm(x, name):
            return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-12) * w[name + ".weight"] + w[name + ".bias"]

        def dense(x, name):
            return x @ w[name + ".weight"].T + w[name + ".bias"]

        x = norm(w["embeddings.word_embeddings.weight"][ids] + w["embeddings.position_embeddings.weight"][:count] +
                 w["embeddings.token_type_embeddings.weight"][0], "embeddings.LayerNorm")
        for layer in range(LAYERS):
            p = f"encoder.layer.{layer}."
            q, k, v = (dense(x, p + "attention.self." + n).reshape(count, HEADS, -1).transpose(1, 0, 2) for n in ("query", "key", "value"))
            a = q @ k.transpose(0, 2, 1) / math.sqrt(WIDTH // HEADS)
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            x = norm(x + dense((a @ v).transpose(1, 0, 2).reshape(count, WIDTH), p + "attention.output.dense"), p + "attention.output.LayerNorm")
            h = dense(x, p + "intermediate.dense")
            h = 0.5 * h * (1 + np.interp(h / math.sqrt(2), *self.erf).astype(np.float32))
            x = norm(x + dense(h, p + "output.dense"), p + "output.LayerNorm")
        mean = x.mean(0)
        return mean / np.linalg.norm(mean)


def train(features, labels, count, decay=0.02, steps=400):
    """Sınıf ağırlıklı çok sınıflı lojistik bağlanım (Adam)."""
    weights = [np.zeros((features.shape[1], count)), np.zeros(count)]
    first, second = ([np.zeros_like(p) for p in weights] for _ in range(2))
    target = np.eye(count)[labels]
    share = (1 / np.bincount(labels, minlength=count))[labels]
    share /= share.sum()
    for step in range(1, steps + 1):
        z = features @ weights[0] + weights[1]
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        error = (p - target) * share[:, None]
        for i, gradient in enumerate((features.T @ error + decay * weights[0], error.sum(0))):
            first[i] = 0.9 * first[i] + 0.1 * gradient
            second[i] = 0.999 * second[i] + 0.001 * gradient ** 2
            weights[i] -= 0.02 * (first[i] / (1 - 0.9 ** step)) / (np.sqrt(second[i] / (1 - 0.999 ** step)) + 1e-8)
    return weights


def quantized(matrix):
    scale = np.maximum(np.abs(matrix).max(1), 1e-12) / 127
    return scale.astype("<f4").tobytes() + np.round(matrix / scale[:, None]).astype(np.int8).tobytes()


def floats(values):
    return np.asarray(values).astype("<f4").tobytes()


def text(value):
    data = value.encode("utf-8")
    return struct.pack("<B", len(data)) + data


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model = Model(Path(sys.argv[1]))
    w = model.weights
    examples = read_catalog()
    names = list(dict.fromkeys(name for name, _ in examples))
    features = np.stack([model.embed(sentence) for _, sentence in examples])
    mean, deviation = features.mean(0), features.std(0) + 1e-6
    head, bias = train((features - mean) / deviation, np.array([names.index(name) for name, _ in examples]), len(names))
    # Ölçekleme sınıflandırıcıya katılır: puan = v · head + bias
    head = (head / deviation[:, None]).T
    bias = bias - head @ mean

    out = [MAGIC, struct.pack("<6I", VERSION, len(model.kept), WIDTH, LAYERS, HEADS, MAX_TOKENS), floats([model.unknown_score])]
    for i in model.kept:
        piece, score = model.vocabulary[i]
        out.append(text(piece) + floats([score]))
    out.append(quantized(w["embeddings.word_embeddings.weight"][model.kept]))
    out.append(quantized(w["embeddings.position_embeddings.weight"][:MAX_TOKENS] + w["embeddings.token_type_embeddings.weight"][0]))

    def norm(name):
        out.append(floats(w[name + ".weight"]) + floats(w[name + ".bias"]))

    def dense(name):
        out.append(struct.pack("<2I", *w[name + ".weight"].shape) + quantized(w[name + ".weight"]) + floats(w[name + ".bias"]))

    norm("embeddings.LayerNorm")
    for layer in range(LAYERS):
        p = f"encoder.layer.{layer}."
        for name in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            dense(p + name)
        norm(p + "attention.output.LayerNorm")
        dense(p + "intermediate.dense")
        dense(p + "output.dense")
        norm(p + "output.LayerNorm")
    out.append(struct.pack("<I", len(names)))
    for i, name in enumerate(names):
        out.append(text(name) + floats(head[i]) + floats([bias[i]]))
    # Örneklerin vektörleri: eklentilerin sözleri programda bunlara karşı öğrenilir (LanguageModel::learn).
    out.append(struct.pack("<I", len(examples)) + quantized(features))
    out.append(np.array([names.index(name) for name, _ in examples], "<u4").tobytes())
    out.append(MAGIC)
    data = b"".join(out)
    Path(sys.argv[2]).write_bytes(data)
    print(f"{len(examples)} örnek, {len(names)} özellik, {len(model.kept)} parça, {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
