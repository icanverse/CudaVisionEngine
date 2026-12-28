#include "Assistant/LanguageModel.h"

#include <emmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace Kassist {

namespace {

constexpr std::string_view MAGIC = "KVLCMKUS";
constexpr std::uint32_t VERSION = 1;
constexpr std::uint32_t BEGIN = 0, END = 2, UNKNOWN = 3;     // özel parçalar
constexpr std::string_view SPACE = "\xE2\x96\x81";           // U+2581: sözcük başı
constexpr float ACTIVATION_LIMIT = 2047.0f;                  // girdi 12 bit: int32 toplam taşmaz

// Satır başına ölçekli int8 matris (satır = çıktı).
struct Matrix {
    std::uint32_t rows = 0;
    std::uint32_t columns = 0;
    std::vector<float> scale;
    std::vector<std::int8_t> data;
};

struct Dense {
    Matrix weight;
    std::vector<float> bias;
};

struct Norm {
    std::vector<float> weight;
    std::vector<float> bias;
};

struct Layer {
    Dense query, key, value, attention;
    Norm attentionNorm;
    Dense expand, shrink;
    Norm outputNorm;
};

// Bellekteki dosyayı sınır denetimiyle okur.
class Reader {
public:
    explicit Reader(std::vector<char> bytes) : content(std::move(bytes)) {}

    bool raw(void* target, std::size_t size) {
        if (failed || size > content.size() - position) {
            failed = true;
            return false;
        }
        std::memcpy(target, content.data() + position, size);
        position += size;
        return true;
    }
    std::uint32_t integer() {
        std::uint32_t value = 0;
        raw(&value, sizeof(value));
        return value;
    }
    std::string text() {
        std::uint8_t length = 0;
        raw(&length, 1);
        std::string value(length, '\0');
        raw(value.data(), length);
        return failed ? std::string() : value;
    }
    std::vector<float> floats(std::size_t count) {
        if (failed || count > (content.size() - position) / sizeof(float)) {
            failed = true;
            return {};
        }
        std::vector<float> values(count);
        raw(values.data(), count * sizeof(float));
        return values;
    }
    Matrix matrix(std::uint32_t rows, std::uint32_t columns) {
        Matrix result;
        result.rows = rows;
        result.columns = columns;
        result.scale = floats(rows);
        const std::size_t size = static_cast<std::size_t>(rows) * columns;
        if (failed || size > content.size() - position) {
            failed = true;
            return {};
        }
        result.data.resize(size);
        raw(result.data.data(), size);
        return result;
    }
    // Beklenen boyutta değilse dosya bozuktur.
    Dense dense(std::uint32_t rows, std::uint32_t columns) {
        if (integer() != rows || integer() != columns) failed = true;
        Dense result;
        if (failed) return result;
        result.weight = matrix(rows, columns);
        result.bias = floats(rows);
        return result;
    }
    Norm norm(std::uint32_t width) {
        Norm result;
        result.weight = floats(width);
        result.bias = floats(width);
        return result;
    }

    bool failed = false;

private:
    std::vector<char> content;
    std::size_t position = 0;
};

float dot(const std::int8_t* a, const std::int16_t* b, std::uint32_t count) {
    __m128i sum = _mm_setzero_si128();
    std::uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i low = _mm_srai_epi16(_mm_unpacklo_epi8(bytes, bytes), 8);    // işaretli genişletme
        const __m128i high = _mm_srai_epi16(_mm_unpackhi_epi8(bytes, bytes), 8);
        sum = _mm_add_epi32(sum, _mm_madd_epi16(low, _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
        sum = _mm_add_epi32(sum, _mm_madd_epi16(high, _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8))));
    }
    alignas(16) std::int32_t lanes[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), sum);
    std::int64_t total = static_cast<std::int64_t>(lanes[0]) + lanes[1] + lanes[2] + lanes[3];
    for (; i < count; ++i) total += static_cast<std::int32_t>(a[i]) * b[i];
    return static_cast<float>(total);
}

// input: count × columns, output: count × rows
std::vector<float> apply(const Dense& dense, const std::vector<float>& input, std::size_t count) {
    const std::uint32_t rows = dense.weight.rows;
    const std::uint32_t columns = dense.weight.columns;
    std::vector<float> output(count * rows);
    std::vector<std::int16_t> quantized(columns);
    for (std::size_t t = 0; t < count; ++t) {
        const float* source = input.data() + t * columns;
        float peak = 1e-9f;
        for (std::uint32_t i = 0; i < columns; ++i) peak = std::max(peak, std::fabs(source[i]));
        const float scale = peak / ACTIVATION_LIMIT;
        for (std::uint32_t i = 0; i < columns; ++i) quantized[i] = static_cast<std::int16_t>(std::lrint(source[i] / scale));
        for (std::uint32_t row = 0; row < rows; ++row) {
            const std::int8_t* weights = dense.weight.data.data() + static_cast<std::size_t>(row) * columns;
            output[t * rows + row] = dot(weights, quantized.data(), columns) * dense.weight.scale[row] * scale + dense.bias[row];
        }
    }
    return output;
}

void normalize(std::vector<float>& values, const Norm& norm, std::size_t count) {
    const std::size_t width = norm.weight.size();
    for (std::size_t t = 0; t < count; ++t) {
        float* row = values.data() + t * width;
        float mean = 0.0f;
        for (std::size_t i = 0; i < width; ++i) mean += row[i];
        mean /= static_cast<float>(width);
        float variance = 0.0f;
        for (std::size_t i = 0; i < width; ++i) variance += (row[i] - mean) * (row[i] - mean);
        const float scale = 1.0f / std::sqrt(variance / static_cast<float>(width) + 1e-12f);
        for (std::size_t i = 0; i < width; ++i) row[i] = (row[i] - mean) * scale * norm.weight[i] + norm.bias[i];
    }
}

void add(std::vector<float>& target, const std::vector<float>& other) {
    for (std::size_t i = 0; i < target.size(); ++i) target[i] += other[i];
}

void softmax(float* values, std::size_t count) {
    const float peak = *std::max_element(values, values + count);
    float sum = 0.0f;
    for (std::size_t i = 0; i < count; ++i) sum += values[i] = std::exp(values[i] - peak);
    for (std::size_t i = 0; i < count; ++i) values[i] /= sum;
}

std::size_t characterLength(unsigned char lead) {
    return lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
}

} // namespace

struct LanguageModel::Network {
    struct Piece {
        std::uint32_t id;
        float score;
    };
    struct Label {
        std::string name;
        std::vector<float> weights;
        float bias = 0.0f;
    };

    std::uint32_t width = 0;
    std::uint32_t heads = 0;
    std::uint32_t maximumTokens = 0;
    float unknownScore = 0.0f;
    std::size_t longestPiece = 0;                          // bayt
    std::vector<std::string> pieces;                       // görünümlerin sahibi
    std::unordered_map<std::string_view, Piece> index;
    Matrix words, positions;
    Norm inputNorm;
    std::vector<Layer> layers;
    std::vector<Label> labels;

    [[nodiscard]] std::vector<float> attention(const Layer& layer, const std::vector<float>& x, std::size_t count) const {
        const std::vector<float> query = apply(layer.query, x, count);
        const std::vector<float> key = apply(layer.key, x, count);
        const std::vector<float> value = apply(layer.value, x, count);
        const std::size_t size = width / heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(size));
        std::vector<float> mixed(count * width, 0.0f);
        std::vector<float> weights(count);
        for (std::size_t head = 0; head < heads; ++head) {
            for (std::size_t t = 0; t < count; ++t) {
                const float* q = query.data() + t * width + head * size;
                for (std::size_t s = 0; s < count; ++s) {
                    const float* k = key.data() + s * width + head * size;
                    float sum = 0.0f;
                    for (std::size_t i = 0; i < size; ++i) sum += q[i] * k[i];
                    weights[s] = sum * scale;
                }
                softmax(weights.data(), count);
                float* target = mixed.data() + t * width + head * size;
                for (std::size_t s = 0; s < count; ++s) {
                    const float* v = value.data() + s * width + head * size;
                    for (std::size_t i = 0; i < size; ++i) target[i] += weights[s] * v[i];
                }
            }
        }
        return apply(layer.attention, mixed, count);
    }
};

LanguageModel::LanguageModel() = default;
LanguageModel::~LanguageModel() = default;

bool LanguageModel::loaded() const { return network != nullptr; }

bool LanguageModel::load(const std::filesystem::path& file, std::string& error) {
    network.reset();
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    if (!stream) {
        error = "model dosyası açılamadı";
        return false;
    }
    std::vector<char> bytes(static_cast<std::size_t>(stream.tellg()));
    stream.seekg(0);
    if (!stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        error = "model dosyası okunamadı";
        return false;
    }
    if (bytes.size() < 64 || std::string_view(bytes.data(), MAGIC.size()) != MAGIC ||
        std::string_view(bytes.data() + bytes.size() - MAGIC.size(), MAGIC.size()) != MAGIC) {
        error = "model dosyası bozuk ya da eksik";
        return false;
    }

    Reader reader(std::move(bytes));
    char magic[8];
    reader.raw(magic, sizeof(magic));
    if (reader.integer() != VERSION) {
        error = "model dosyasının sürümü farklı";
        return false;
    }
    auto loadedNetwork = std::make_unique<Network>();
    Network& n = *loadedNetwork;
    const std::uint32_t vocabulary = reader.integer();
    n.width = reader.integer();
    const std::uint32_t layerCount = reader.integer();
    n.heads = reader.integer();
    n.maximumTokens = reader.integer();
    if (vocabulary < 4 || vocabulary > 1'000'000 || n.width == 0 || n.width > 4096 || layerCount == 0 || layerCount > 64 ||
        n.heads == 0 || n.width % n.heads != 0 || n.maximumTokens < 8 || n.maximumTokens > 4096) {
        error = "model dosyası bozuk (başlık)";
        return false;
    }
    reader.raw(&n.unknownScore, sizeof(float));
    std::vector<float> scores(vocabulary);
    n.pieces.reserve(vocabulary);
    for (std::uint32_t i = 0; i < vocabulary && !reader.failed; ++i) {
        n.pieces.push_back(reader.text());
        reader.raw(&scores[i], sizeof(float));
    }
    if (!reader.failed) {
        n.index.reserve(vocabulary);
        for (std::uint32_t i = 4; i < vocabulary; ++i) {
            n.index.emplace(n.pieces[i], Network::Piece{i, scores[i]});
            n.longestPiece = std::max(n.longestPiece, n.pieces[i].size());
        }
    }
    n.words = reader.matrix(vocabulary, n.width);
    n.positions = reader.matrix(n.maximumTokens, n.width);
    n.inputNorm = reader.norm(n.width);
    const std::uint32_t inner = n.width * 4;
    for (std::uint32_t i = 0; i < layerCount && !reader.failed; ++i) {
        Layer layer;
        layer.query = reader.dense(n.width, n.width);
        layer.key = reader.dense(n.width, n.width);
        layer.value = reader.dense(n.width, n.width);
        layer.attention = reader.dense(n.width, n.width);
        layer.attentionNorm = reader.norm(n.width);
        layer.expand = reader.dense(inner, n.width);
        layer.shrink = reader.dense(n.width, inner);
        layer.outputNorm = reader.norm(n.width);
        n.layers.push_back(std::move(layer));
    }
    const std::uint32_t labelCount = reader.integer();
    for (std::uint32_t i = 0; i < labelCount && !reader.failed; ++i) {
        Network::Label label;
        label.name = reader.text();
        label.weights = reader.floats(n.width);
        reader.raw(&label.bias, sizeof(float));
        n.labels.push_back(std::move(label));
    }
    if (reader.failed || n.labels.empty()) {
        error = "model dosyası bozuk";
        return false;
    }
    network = std::move(loadedNetwork);
    return true;
}

std::vector<std::uint32_t> LanguageModel::tokenize(std::string_view lowerText) const {
    if (network == nullptr) return {};
    // Boşluklar tek işarete iner; metin de sözcük işaretiyle başlar.
    std::string text;
    bool gap = true;
    for (const char c : lowerText) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            gap = true;
            continue;
        }
        if (gap) text += SPACE;
        gap = false;
        text += c;
    }
    // En yüksek toplam puanlı bölünme (Viterbi)
    struct Step {
        float score = -std::numeric_limits<float>::infinity();
        std::size_t from = 0;
        std::uint32_t id = UNKNOWN;
    };
    std::vector<Step> best(text.size() + 1);
    best[0].score = 0.0f;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (best[i].score == -std::numeric_limits<float>::infinity()) continue;
        const std::size_t single = std::min(i + characterLength(static_cast<unsigned char>(text[i])), text.size());
        const std::size_t last = std::min(text.size(), i + network->longestPiece);
        bool known = false;
        for (std::size_t j = i + 1; j <= last; ++j) {
            const auto found = network->index.find(std::string_view(text).substr(i, j - i));
            if (found == network->index.end()) continue;
            if (j == single) known = true;
            const float score = best[i].score + found->second.score;
            if (score > best[j].score) best[j] = {score, i, found->second.id};
        }
        if (!known && best[i].score + network->unknownScore > best[single].score) {
            best[single] = {best[i].score + network->unknownScore, i, UNKNOWN};
        }
    }
    std::vector<std::uint32_t> ids;
    for (std::size_t j = text.size(); j > 0; j = best[j].from) ids.push_back(best[j].id);
    ids.push_back(BEGIN);
    std::reverse(ids.begin(), ids.end());
    if (ids.size() > network->maximumTokens - 1) ids.resize(network->maximumTokens - 1);
    ids.push_back(END);
    return ids;
}

std::vector<float> LanguageModel::embed(std::string_view lowerText) const {
    if (network == nullptr) return {};
    const Network& n = *network;
    const std::vector<std::uint32_t> ids = tokenize("query: " + std::string(lowerText));   // modelin beklediği ön ek
    const std::size_t count = ids.size();
    std::vector<float> x(count * n.width);
    for (std::size_t t = 0; t < count; ++t) {
        const std::int8_t* word = n.words.data.data() + static_cast<std::size_t>(ids[t]) * n.width;
        const std::int8_t* position = n.positions.data.data() + t * n.width;
        for (std::uint32_t i = 0; i < n.width; ++i) {
            x[t * n.width + i] = static_cast<float>(word[i]) * n.words.scale[ids[t]] + static_cast<float>(position[i]) * n.positions.scale[t];
        }
    }
    normalize(x, n.inputNorm, count);
    for (const Layer& layer : n.layers) {
        add(x, n.attention(layer, x, count));
        normalize(x, layer.attentionNorm, count);
        std::vector<float> hidden = apply(layer.expand, x, count);
        for (float& value : hidden) value = 0.5f * value * (1.0f + std::erf(value * 0.70710678f));   // GELU
        add(x, apply(layer.shrink, hidden, count));
        normalize(x, layer.outputNorm, count);
    }
    std::vector<float> result(n.width, 0.0f);
    for (std::size_t t = 0; t < count; ++t) {
        for (std::uint32_t i = 0; i < n.width; ++i) result[i] += x[t * n.width + i];
    }
    float length = 0.0f;
    for (const float value : result) length += value * value;
    length = std::sqrt(std::max(length, 1e-20f));
    for (float& value : result) value /= length;
    return result;
}

std::vector<LanguageModel::Score> LanguageModel::classify(std::string_view lowerText) const {
    if (network == nullptr) return {};
    const std::vector<float> vector = embed(lowerText);
    std::vector<float> values;
    for (const Network::Label& label : network->labels) {
        float sum = label.bias;
        for (std::size_t i = 0; i < vector.size(); ++i) sum += vector[i] * label.weights[i];
        values.push_back(sum);
    }
    softmax(values.data(), values.size());
    std::vector<Score> result;
    for (std::size_t i = 0; i < values.size(); ++i) result.push_back({network->labels[i].name, values[i]});
    std::sort(result.begin(), result.end(), [](const Score& a, const Score& b) { return a.probability > b.probability; });
    return result;
}

} // namespace Kassist
