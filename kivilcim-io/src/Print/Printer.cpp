#include "Print/Printer.h"

#include "Platform/Locale.h"

#include "stb_image_resize.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winspool.h>
#endif

namespace Kio {

Printer::~Printer() { cancel(); }

bool Printer::fail(const char* text) {
    cancel();
    error = text;
    return false;
}

#ifdef _WIN32

namespace {

constexpr float ENLARGE_DPI = 300.0f;      // küçük görüntü bu yoğunluğa kadar yumuşak büyütülür, gerisini yazıcı yapar
constexpr int BAND = 512;                  // görüntü bu kadar satırlık parçalarla gönderilir

std::wstring wide(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring result(size, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), size);
    return result;
}

std::string narrow(const wchar_t* text) {
    if (text == nullptr || *text == 0) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    std::string result(size, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, result.data(), size, nullptr, nullptr);
    result.pop_back();
    return result;
}

std::vector<unsigned char> withOrientation(std::vector<unsigned char> settings, bool landscape) {
    auto* mode = reinterpret_cast<DEVMODEW*>(settings.data());
    mode->dmFields |= DM_ORIENTATION;
    mode->dmOrientation = landscape ? DMORIENT_LANDSCAPE : DMORIENT_PORTRAIT;
    return settings;
}

} // namespace

std::vector<PrinterInfo> Printer::list() {
    std::vector<PrinterInfo> result;
    DWORD size = 0, count = 0;
    constexpr DWORD FLAGS = PRINTER_ENUM_LOCAL | PRINTER_ENUM_CONNECTIONS;
    EnumPrintersW(FLAGS, nullptr, 2, nullptr, 0, &size, &count);
    if (size == 0) return result;
    std::vector<unsigned char> buffer(size);
    if (EnumPrintersW(FLAGS, nullptr, 2, buffer.data(), size, &size, &count) == 0) return result;
    wchar_t standard[512] = {};
    DWORD length = 512;
    if (GetDefaultPrinterW(standard, &length) == 0) standard[0] = 0;
    const auto* printers = reinterpret_cast<const PRINTER_INFO_2W*>(buffer.data());
    for (DWORD i = 0; i < count; ++i) {
        PrinterInfo info;
        info.name = narrow(printers[i].pPrinterName);
        info.isDefault = wcscmp(printers[i].pPrinterName, standard) == 0;
        const std::wstring port = printers[i].pPortName != nullptr ? printers[i].pPortName : L"";
        info.asksFile = port == L"PORTPROMPT:" || port == L"FILE:";
        result.push_back(std::move(info));
    }
    std::stable_sort(result.begin(), result.end(), [](const PrinterInfo& a, const PrinterInfo& b) { return a.isDefault && !b.isDefault; });
    return result;
}

Printer::Printer(const std::string& nameUtf8) : name(nameUtf8) {
    if (name.empty()) return;
    std::wstring device = wide(name);
    HANDLE handle = nullptr;
    if (OpenPrinterW(device.data(), &handle, nullptr) == 0) return;
    const LONG size = DocumentPropertiesW(nullptr, handle, device.data(), nullptr, nullptr, 0);
    if (size > 0) {
        settings.resize(size);
        if (DocumentPropertiesW(nullptr, handle, device.data(), reinterpret_cast<DEVMODEW*>(settings.data()), nullptr, DM_OUT_BUFFER) != IDOK) settings.clear();
    }
    ClosePrinter(handle);
}

bool Printer::openSettings() {
    if (!isValid()) return false;
    std::wstring device = wide(name);
    HANDLE handle = nullptr;
    if (OpenPrinterW(device.data(), &handle, nullptr) == 0) return false;
    std::vector<unsigned char> edited = settings;
    const LONG answer = DocumentPropertiesW(GetActiveWindow(), handle, device.data(), reinterpret_cast<DEVMODEW*>(edited.data()),
                                            reinterpret_cast<DEVMODEW*>(settings.data()), DM_IN_BUFFER | DM_OUT_BUFFER | DM_IN_PROMPT);
    ClosePrinter(handle);
    if (answer != IDOK) return false;
    settings = std::move(edited);
    return true;
}

int Printer::chosenCopies() const {
    if (!isValid()) return 1;
    const auto* mode = reinterpret_cast<const DEVMODEW*>(settings.data());
    return (mode->dmFields & DM_COPIES) != 0 ? std::max<int>(mode->dmCopies, 1) : 1;
}

PrintPaper Printer::paper(bool landscape) const {
    PrintPaper result;
    if (landscape) {
        std::swap(result.width, result.height);
        std::swap(result.right, result.bottom);
    }
    if (!isValid()) return result;
    const std::vector<unsigned char> mode = withOrientation(settings, landscape);
    const HDC context = CreateICW(L"WINSPOOL", wide(name).c_str(), nullptr, reinterpret_cast<const DEVMODEW*>(mode.data()));
    if (context == nullptr) return result;
    const float dotX = 25.4f / std::max(GetDeviceCaps(context, LOGPIXELSX), 1), dotY = 25.4f / std::max(GetDeviceCaps(context, LOGPIXELSY), 1);
    result.width = GetDeviceCaps(context, PHYSICALWIDTH) * dotX;
    result.height = GetDeviceCaps(context, PHYSICALHEIGHT) * dotY;
    result.left = GetDeviceCaps(context, PHYSICALOFFSETX) * dotX;
    result.top = GetDeviceCaps(context, PHYSICALOFFSETY) * dotY;
    result.right = result.left + GetDeviceCaps(context, HORZRES) * dotX;
    result.bottom = result.top + GetDeviceCaps(context, VERTRES) * dotY;
    result.dpi = static_cast<float>(GetDeviceCaps(context, LOGPIXELSX));
    DeleteDC(context);
    return result;
}

bool Printer::begin(const std::string& title, const std::string& outputUtf8, bool landscape, int copies, int& copiesLeft) {
    cancel();
    error.clear();
    copiesLeft = 1;
    if (!isValid()) return fail(Kcore::tr("Yazıcı açılamadı."));
    std::vector<unsigned char> mode = withOrientation(settings, landscape);
    auto* chosen = reinterpret_cast<DEVMODEW*>(mode.data());
    const std::wstring printer = wide(name);
    copies = std::max(copies, 1);
    const int most = DeviceCapabilitiesW(printer.c_str(), nullptr, DC_COPIES, nullptr, chosen);
    const bool driverCopies = copies <= most;
    chosen->dmFields |= DM_COPIES;
    chosen->dmCopies = static_cast<short>(driverCopies ? copies : 1);
    if (!driverCopies) copiesLeft = copies;

    const HDC context = CreateDCW(L"WINSPOOL", printer.c_str(), nullptr, chosen);
    if (context == nullptr) return fail(Kcore::tr("Yazıcı açılamadı."));
    device = context;
    const std::wstring document = wide(title), output = wide(outputUtf8);
    DOCINFOW info{};
    info.cbSize = sizeof(info);
    info.lpszDocName = document.c_str();
    info.lpszOutput = output.empty() ? nullptr : output.c_str();
    if (StartDocW(context, &info) <= 0) {
        DeleteDC(context);
        device = nullptr;
        return fail(Kcore::tr("Baskı başlatılamadı. Yazıcının açık ve bağlı olduğunu kontrol edin."));
    }
    SetStretchBltMode(context, HALFTONE);
    SetBrushOrgEx(context, 0, 0, nullptr);
    return true;
}

bool Printer::beginSheet() {
    return device != nullptr && (StartPage(static_cast<HDC>(device)) > 0 || fail(Kcore::tr("Yazıcı sayfayı kabul etmedi.")));
}

bool Printer::endSheet() {
    return device != nullptr && (EndPage(static_cast<HDC>(device)) > 0 || fail(Kcore::tr("Yazıcı sayfayı kabul etmedi.")));
}

bool Printer::draw(const std::vector<float>& rgba, int width, int height, const ImageExporter::CropRect& crop, const PrintPlacement& placement) {
    if (device == nullptr) return false;
    if (width <= 0 || height <= 0 || rgba.size() < static_cast<std::size_t>(width) * height * 4) return fail(Kcore::tr("Görüntü hazır değil."));
    const HDC context = static_cast<HDC>(device);

    // Basılan bölge: sayfanın kırpması içinde yerleşimin bölgesi (piksel, y aşağı).
    const float cropWidth = crop.right - crop.left, cropHeight = crop.bottom - crop.top;
    const int x0 = std::clamp(static_cast<int>(std::lround((crop.left + cropWidth * placement.left) * width)), 0, width - 1);
    const int y0 = std::clamp(static_cast<int>(std::lround((crop.top + cropHeight * placement.top) * height)), 0, height - 1);
    const int x1 = std::clamp(static_cast<int>(std::lround((crop.left + cropWidth * placement.right) * width)), x0 + 1, width);
    const int y1 = std::clamp(static_cast<int>(std::lround((crop.top + cropHeight * placement.bottom) * height)), y0 + 1, height);
    const int sourceWidth = x1 - x0, sourceHeight = y1 - y0;
    std::vector<unsigned char> source(static_cast<std::size_t>(sourceWidth) * sourceHeight * 3);
    for (int y = 0; y < sourceHeight; ++y) {
        const float* in = rgba.data() + (static_cast<std::size_t>(height - 1 - (y0 + y)) * width + x0) * 4;
        unsigned char* out = source.data() + static_cast<std::size_t>(y) * sourceWidth * 3;
        for (int x = 0; x < sourceWidth; ++x, in += 4, out += 3) {
            const float alpha = std::clamp(in[3], 0.0f, 1.0f);      // kâğıt beyazdır
            for (int c = 0; c < 3; ++c) out[2 - c] = static_cast<unsigned char>(std::lround(std::clamp(in[c] * alpha + 1.0f - alpha, 0.0f, 1.0f) * 255.0f));
        }
    }

    const float dotsX = GetDeviceCaps(context, LOGPIXELSX) / 25.4f, dotsY = GetDeviceCaps(context, LOGPIXELSY) / 25.4f;
    const int left = static_cast<int>(std::lround(placement.x * dotsX)) - GetDeviceCaps(context, PHYSICALOFFSETX);
    const int top = static_cast<int>(std::lround(placement.y * dotsY)) - GetDeviceCaps(context, PHYSICALOFFSETY);
    const int targetWidth = std::max(1, static_cast<int>(std::lround(placement.width * dotsX)));
    const int targetHeight = std::max(1, static_cast<int>(std::lround(placement.height * dotsY)));

    const auto samples = [](int pixels, int target, float millimeters) {
        return std::max(1, std::min(target, std::max(pixels, static_cast<int>(std::lround(millimeters / 25.4f * ENLARGE_DPI)))));
    };
    const int sentWidth = samples(sourceWidth, targetWidth, placement.width), sentHeight = samples(sourceHeight, targetHeight, placement.height);
    std::vector<unsigned char> sent;
    if (sentWidth == sourceWidth && sentHeight == sourceHeight) {
        sent = std::move(source);
    } else {
        sent.resize(static_cast<std::size_t>(sentWidth) * sentHeight * 3);
        if (stbir_resize_uint8_srgb(source.data(), sourceWidth, sourceHeight, 0, sent.data(), sentWidth, sentHeight, 0, 3, STBIR_ALPHA_CHANNEL_NONE, 0) == 0) {
            return fail(Kcore::tr("Görüntü yazıcı boyutuna getirilemedi."));
        }
    }

    const int stride = (sentWidth * 3 + 3) / 4 * 4;
    std::vector<unsigned char> band(static_cast<std::size_t>(stride) * BAND);
    for (int y = 0; y < sentHeight; y += BAND) {
        const int rows = std::min(BAND, sentHeight - y);
        for (int row = 0; row < rows; ++row) {
            std::memcpy(band.data() + static_cast<std::size_t>(row) * stride, sent.data() + static_cast<std::size_t>(y + row) * sentWidth * 3, static_cast<std::size_t>(sentWidth) * 3);
        }
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = sentWidth;
        info.bmiHeader.biHeight = -rows;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 24;
        info.bmiHeader.biCompression = BI_RGB;
        const int from = static_cast<int>(static_cast<long long>(y) * targetHeight / sentHeight);
        const int to = static_cast<int>(static_cast<long long>(y + rows) * targetHeight / sentHeight);
        if (StretchDIBits(context, left, top + from, targetWidth, to - from, 0, 0, sentWidth, rows, band.data(), &info, DIB_RGB_COLORS, SRCCOPY) == 0) {
            return fail(Kcore::tr("Görüntü yazıcıya gönderilemedi."));
        }
    }
    return true;
}

bool Printer::finish() {
    if (device == nullptr) return false;
    const bool ended = EndDoc(static_cast<HDC>(device)) > 0;
    DeleteDC(static_cast<HDC>(device));
    device = nullptr;
    return ended || fail(Kcore::tr("Baskı tamamlanamadı."));
}

void Printer::cancel() {
    if (device == nullptr) return;
    AbortDoc(static_cast<HDC>(device));
    DeleteDC(static_cast<HDC>(device));
    device = nullptr;
}

#else

std::vector<PrinterInfo> Printer::list() { return {}; }
Printer::Printer(const std::string& nameUtf8) : name(nameUtf8) {}
bool Printer::openSettings() { return false; }
int Printer::chosenCopies() const { return 1; }
PrintPaper Printer::paper(bool) const { return {}; }
bool Printer::begin(const std::string&, const std::string&, bool, int, int&) { return fail(Kcore::tr("Yazıcı açılamadı.")); }
bool Printer::beginSheet() { return false; }
bool Printer::draw(const std::vector<float>&, int, int, const ImageExporter::CropRect&, const PrintPlacement&) { return false; }
bool Printer::endSheet() { return false; }
bool Printer::finish() { return false; }
void Printer::cancel() {}

#endif

} // namespace Kio
