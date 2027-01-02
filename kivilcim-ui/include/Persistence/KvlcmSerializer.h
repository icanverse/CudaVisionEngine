#pragma once
#include <filesystem>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm> // string temizliği için
#include <cctype>
#include <iomanip>

#include "Data/LayerData.h"
#include "Data/LegacyAdjustments.h"
#include "Data/PreferenceData.h"
#include "Data/ProjectData.h"
#include "Data/RegionData.h"
#include "Data/ToolData.h"

namespace Kivilcim {
    class KvlcmSerializer {
    private:
        // Yardımcı fonksiyon: String sonundaki \r ve boşlukları temizler
        static void trimLine(std::string& line) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
        }

        // Metni boşluksuz tek sözcüğe çevirir (%XX); decodeToken geri çevirir.
        static std::string encodeToken(const std::string& text) {
            constexpr char DIGITS[] = "0123456789ABCDEF";
            std::string result;
            for (const char c : text) {
                const unsigned char byte = static_cast<unsigned char>(c);
                if (byte > 0x20 && byte < 0x7F && c != '%') {
                    result += c;
                } else {
                    result += '%';
                    result += DIGITS[byte >> 4];
                    result += DIGITS[byte & 0xF];
                }
            }
            return result;
        }
        static std::string decodeToken(const std::string& token) {
            const auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
            std::string result;
            for (std::size_t i = 0; i < token.size(); ++i) {
                if (token[i] == '%' && i + 2 < token.size() && digit(token[i + 1]) >= 0 && digit(token[i + 2]) >= 0) {
                    result += static_cast<char>(digit(token[i + 1]) * 16 + digit(token[i + 2]));
                    i += 2;
                } else {
                    result += token[i];
                }
            }
            return result;
        }

        // Yollar UTF-8'dir; geçerli UTF-8 değilse (eski ANSI kayıt) sistem kod sayfasıyla açılır.
        // Kui::FileDialogs::fromUtf8 ile aynı kural (bu başlık kivilcim-graphics'te de kullanılıyor).
        static std::filesystem::path toPath(const std::string& text) {
            std::size_t i = 0;
            bool valid = true;
            while (i < text.size() && valid) {
                const unsigned char c = static_cast<unsigned char>(text[i]);
                int length = c < 0x80 ? 1 : ((c & 0xE0) == 0xC0 && c >= 0xC2) ? 2 : (c & 0xF0) == 0xE0 ? 3
                           : ((c & 0xF8) == 0xF0 && c <= 0xF4) ? 4 : 0;
                if (length == 0 || i + length > text.size()) { valid = false; break; }
                for (int k = 1; k < length; ++k) {
                    if ((static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80) valid = false;
                }
                i += length;
            }
            if (!valid) return std::filesystem::path(text);
            return std::filesystem::path(std::u8string(text.begin(), text.end()));
        }

        static std::ifstream readFile(const std::string& filepath) {
            return std::ifstream(toPath(filepath));
        }

        static std::ofstream writeFile(const std::string& filepath) {
            std::ofstream file(toPath(filepath));
            if (!file.is_open()) std::cout << "Kütüphane Dosyası Açılamadı\n";
            return file;
        }

        static bool checkFileExtension(const std::string& expectedExtension, const std::string& filepath) {
            if (std::filesystem::path(filepath).extension() == expectedExtension) return true;
            std::cout << "[UNEXPECTED FILE EXTENSION] Dosya beklenen uzantıda değil\n";
            return false;
        }

    public:

       // ==========================================
        // 1. PREFERENCES (AYARLAR) YÖNETİMİ
        // ==========================================
        static void savePreferences(const std::string& expectedExtension, const std::string& filepath, const std::vector<Kdata::PreferenceData>& users) {
            if (!checkFileExtension(expectedExtension, filepath)) return;

            std::ofstream file = writeFile(filepath);
            file << "### .kvlcm-user-pref ###\n## ~bu dosyayi manuel duzenlemeyiniz ##\n\n";

            for (const auto& user : users) {
                // Sadece değişiklik varsa değil, ilk kurulumda da yazabilmek için kontrolü yumuşatabilirsin
                // Veya çağırdığın yerde isPreferencesChanged değerini true yaparsın.

                file << "PREFERENCES_BEGIN\n";
                file << "USER_ID: " << user.userID << "\n";
                file << "USER_NAME: " << user.userName << "\n";
                file << "LANG: " << user.language << "\n";
                file << "THEME: " << static_cast<int>(user.theme) << "\n";

                file << "HW_ACCEL: " << user.enableHardwareAcceleration << "\n";
                file << "HW_CUDA: " << user.enableHardwareCuda << "\n";
                file << "HW_OPENCL: " << user.enableHardwareOpenCL << "\n";
                file << "HW_CPU: " << user.enableHardwareCPU << "\n";

                file << "SH_MEM: " << user.enableSharedMemory << "\n";
                file << "RAM_LIMIT: " << user.ram_limit << "\n";
                file << "VRAM_LIMIT: " << user.vram_limit << "\n";

                file << "CACHE_PATH: " << user.cache_path << "\n";
                file << "EXP_PATH: " << user.default_export_path << "\n";
                file << "PRINT_PROFILE: " << user.printProfilePath << "\n";

                file << "AUTO_SAVE: " << user.enableAutoSave << "\n";
                file << "AUTO_SAVE_MIN: " << user.autoSaveIntervalMinutes << "\n";
                file << "SCRIPT_LANGUAGE: " << user.scriptLanguage << "\n";
                file << "INTERFACE_SIZE: " << user.interfaceSize << "\n";

                // Donanım Önbelleği Kaydı
                file << "HW_CPU_MODEL: " << user.hw_cpuModel << "\n";
                file << "HW_GPU_MODEL: " << user.hw_gpuModel << "\n";
                file << "HW_TOTAL_RAM: " << user.hw_totalRamMB << "\n";
                file << "HW_TOTAL_VRAM: " << user.hw_totalVramMB << "\n";
                file << "HW_CUDA_CORES: " << user.hw_cudaCores << "\n";
                file << "PREFERENCES_END\n\n";
            }
        }

        static bool loadPreferences(const std::string& filepath, Kdata::PreferenceData& outPref) {
            std::ifstream file = readFile(filepath);
            if (!file.is_open()) return false; // Dosya yoksa ilk çalıştırma demektir!

            std::string line;
            bool inPref = false;

            while (std::getline(file, line)) {
                trimLine(line);
                if (line == "PREFERENCES_BEGIN") {
                    inPref = true;
                    continue;
                }
                if (line == "PREFERENCES_END") {
                    inPref = false;
                    continue;
                }

                if (inPref) {
                    if (line.find("USER_ID: ") == 0) outPref.userID = std::stoi(line.substr(9));
                    else if (line.find("USER_NAME: ") == 0) outPref.userName = line.substr(11);
                    else if (line.find("LANG: ") == 0) outPref.language = line.substr(6);
                    else if (line.find("THEME: ") == 0) outPref.theme = (line.substr(7) == "1") ? Kdata::UITheme::LIGHT : Kdata::UITheme::DARK;

                    else if (line.find("HW_ACCEL: ") == 0) outPref.enableHardwareAcceleration = (line.substr(10) == "1");
                    else if (line.find("HW_CUDA: ") == 0) outPref.enableHardwareCuda = (line.substr(9) == "1");
                    else if (line.find("HW_OPENCL: ") == 0) outPref.enableHardwareOpenCL = (line.substr(11) == "1");
                    else if (line.find("HW_CPU: ") == 0) outPref.enableHardwareCPU = (line.substr(8) == "1");

                    else if (line.find("SH_MEM: ") == 0) outPref.enableSharedMemory = (line.substr(8) == "1");
                    else if (line.find("RAM_LIMIT: ") == 0) outPref.ram_limit = std::stoi(line.substr(11));
                    else if (line.find("VRAM_LIMIT: ") == 0) outPref.vram_limit = std::stoi(line.substr(12));

                    else if (line.find("CACHE_PATH: ") == 0) outPref.cache_path = line.substr(12);
                    else if (line.find("EXP_PATH: ") == 0) outPref.default_export_path = line.substr(10);
                    else if (line.find("PRINT_PROFILE: ") == 0) outPref.printProfilePath = line.substr(15);

                    else if (line.find("AUTO_SAVE: ") == 0) outPref.enableAutoSave = (line.substr(11) == "1");
                    else if (line.find("SCRIPT_LANGUAGE: ") == 0) outPref.scriptLanguage = std::stoi(line.substr(17)) == 1 ? 1 : 0;
                    else if (line.find("INTERFACE_SIZE: ") == 0) outPref.interfaceSize = std::clamp(std::stoi(line.substr(16)), 0, 2);
                    else if (line.find("AUTO_SAVE_MIN: ") == 0) outPref.autoSaveIntervalMinutes = std::stoi(line.substr(15));

                    else if (line.find("HW_CPU_MODEL: ") == 0) outPref.hw_cpuModel = line.substr(14);
                    else if (line.find("HW_GPU_MODEL: ") == 0) outPref.hw_gpuModel = line.substr(14);
                    else if (line.find("HW_TOTAL_RAM: ") == 0) outPref.hw_totalRamMB = std::stoi(line.substr(14));
                    else if (line.find("HW_TOTAL_VRAM: ") == 0) outPref.hw_totalVramMB = std::stoi(line.substr(15));
                    else if (line.find("HW_CUDA_CORES: ") == 0) outPref.hw_cudaCores = std::stoi(line.substr(15));
                }
            }
            return true;
        }
        // ==========================================
        // 2. LİBRARY (KÜTÜPHANE) YÖNETİMİ
        // ==========================================
        // Önce geçici dosyaya yazılır, tamamlanınca asıl dosyanın yerine geçer: yarıda kalan kayıt listeyi bozmaz.
        // keepBackup: yerine geçmeden önce diskteki sağlam liste "<dosya>.yedek" olarak saklanır.
        static bool saveLibrary(const std::string& expectedExtension, const std::string& filepath,
                                const std::vector<Kdata::ProjectData>& projects, bool keepBackup = true) {
            if (!checkFileExtension(expectedExtension, filepath)) return false;
            const std::string temporary = filepath + ".tmp";
            std::ofstream file = writeFile(temporary);
            if (!file.is_open()) return false;

            file << "### .kvlcm-project-library ###\n## ~bu dosyayı manuel düzenlemeyiniz ##\n\n";

            for (const auto& project : projects) {
                file << "PROJECT_BEGIN\n";
                file << "ID: " << project.id << "\n";
                file << "NAME: " << project.name << "\n";
                file << "DATE: " << project.date << "\n";
                file << "IS_FAV: " << project.isFavorite << "\n";
                file << "IS_TRASHED: " << project.isTrashed << "\n";
                file << "TRASHED_AT: " << project.trashedAt << "\n";
                file << "CREATED_AT: " << project.createdAt << "\n";
                file << "LAST_OPENED_AT: " << project.lastOpenedAt << "\n";

                file << "ORIGINAL_IMAGE_SIZE: \n" << "o_w: " << project.size.x << "\no_h: " << project.size.y << "\n";
                file << "ORIGINAL_CHANELS: " << project.channels << "\n";
                file << "ORIGINAL_FILE_SIZE: " << project.fileSize << "\n";

                file << "CANVAS_SCALE: \n" << "p_w: " << project.projectWidth << "\np_h: " << project.projectHeight
                     << "\ndim: " << project.dimMetric << "\nori: " << project.orientation << "\n";

                file << "RESOLUTION: \n" << "res: " << project.resolution << "\nres_metric: " << project.resMetric
                     << "\noriginal_size: " << project.keepOriginalSize << "\n";

                file << "BACKGROUND \n" << "bg_mode: " << project.bgContentMode << "\n"
                     << "[R]: " << project.bgColor[0] << "\n"
                     << "[G]: " << project.bgColor[1] << "\n"
                     << "[B]: " << project.bgColor[2] << "\n";

                file << "IMAGE_PATH ~" << (project.imagePath.empty() ? "NONE" : project.imagePath) << "\n";
                file << "DEPENDENCY_PATH ~" << (project.kvlcmDir.empty() ? "NONE" : project.kvlcmDir) << "\n";
                file << "PROJECT_END\n\n";
            }
            file.flush();
            const bool written = file.good();
            file.close();
            if (!written) return false;

            std::error_code error;
            if (keepBackup && std::filesystem::exists(toPath(filepath), error)) {
                std::filesystem::copy_file(toPath(filepath), toPath(libraryBackup(filepath)),
                                           std::filesystem::copy_options::overwrite_existing, error);
            }
            error.clear();
            std::filesystem::rename(toPath(temporary), toPath(filepath), error);
            if (error) return false;
            std::cout << "[KvlcmProjectParser] " << projects.size() << " proje library diske kaydedildi.\n";
            return true;
        }

        static std::string libraryBackup(const std::string& filepath) { return filepath + ".yedek"; }

        // MISSING: dosya yok (ilk açılış). UNREADABLE: var ama açılamadı. DAMAGED: okunabilen projeler döner ama
        // dosya yarım ya da içinde geçersiz değer var.
        enum class LibraryState { OK, MISSING, UNREADABLE, DAMAGED };

        // KÜTÜPHANEYİ OKUMA FONKSİYONU
        static std::vector<Kdata::ProjectData> loadLibrary(const std::string& filepath, LibraryState* state = nullptr) {
            std::vector<Kdata::ProjectData> loadedProjects;
            const auto report = [state](LibraryState value) { if (state != nullptr) *state = value; };
            std::ifstream file = readFile(filepath);
            if (!file.is_open()) {
                std::error_code error;
                const bool exists = std::filesystem::exists(toPath(filepath), error);
                report(exists || error ? LibraryState::UNREADABLE : LibraryState::MISSING);
                return loadedProjects;
            }

            std::string line;
            bool damaged = false;
            bool hasHeader = false;
            bool inProject = false;
            // Eski kayitlarda arka plan modu da "res: " anahtariyla yaziliyordu;
            // BACKGROUND blogunun icindeki "res: " arka plan modu olarak okunur.
            bool inBackground = false;
            Kdata::ProjectData temp(0, "", "");

            while (std::getline(file, line)) {
                trimLine(line);
                if (line.find("### .kvlcm-project-library") == 0) hasHeader = true;
                if (line.empty() || line[0] == '#') continue;

                if (line == "PROJECT_BEGIN") {
                    if (inProject) damaged = true;
                    inProject = true;
                    inBackground = false;
                    temp = Kdata::ProjectData(0, "", "");
                    continue;
                }
                if (line == "PROJECT_END" && inProject) {
                    loadedProjects.push_back(temp);
                    inProject = false;
                    continue;
                }

                // Tek bir bozuk değer programın açılmasını engellemez: o alan varsayılanda kalır.
                if (inProject) try {
                    if (line.find("BACKGROUND") == 0) inBackground = true;
                    else if (line.find("ID: ") == 0) temp.id = std::stoi(line.substr(4));
                    else if (line.find("IS_TRASHED: ") == 0) temp.isTrashed = (line.substr(12) == "1");
                    else if (line.find("TRASHED_AT: ") == 0) temp.trashedAt = std::stoll(line.substr(12));
                    else if (line.find("CREATED_AT: ") == 0) temp.createdAt = std::stoll(line.substr(12));
                    else if (line.find("LAST_OPENED_AT: ") == 0) temp.lastOpenedAt = std::stoll(line.substr(16));
                    else if (line.find("NAME: ") == 0) temp.name = line.substr(6);
                    else if (line.find("DATE: ") == 0) temp.date = line.substr(6);
                    else if (line.find("IS_FAV: ") == 0) temp.isFavorite = (line.substr(8) == "1");
                    else if (line.find("o_w: ") == 0) temp.size.x = std::stoi(line.substr(5));
                    else if (line.find("o_h: ") == 0) temp.size.y = std::stoi(line.substr(5));
                    else if (line.find("p_w: ") == 0) temp.projectWidth = std::stoi(line.substr(5));
                    else if (line.find("p_h: ") == 0) temp.projectHeight = std::stoi(line.substr(5));
                    else if (line.find("dim: ") == 0) temp.dimMetric = std::stoi(line.substr(5));
                    else if (line.find("ori: ") == 0) temp.orientation = std::stoi(line.substr(5));
                    else if (line.find("res: ") == 0) {
                        if (inBackground) temp.bgContentMode = std::stoi(line.substr(5));
                        else temp.resolution = std::stoi(line.substr(5));
                    }
                    else if (line.find("bg_mode: ") == 0) temp.bgContentMode = std::stoi(line.substr(9));
                    else if (line.find("res_metric: ") == 0) temp.resMetric = std::stoi(line.substr(12));
                    else if (line.find("original_size: ") == 0) temp.keepOriginalSize = (line.substr(15) == "1");
                    else if (line.find("[R]: ") == 0) temp.bgColor[0] = std::stof(line.substr(5));
                    else if (line.find("[G]: ") == 0) temp.bgColor[1] = std::stof(line.substr(5));
                    else if (line.find("[B]: ") == 0) temp.bgColor[2] = std::stof(line.substr(5));
                    else if (line.find("IMAGE_PATH ~") == 0) {
                        std::string path = line.substr(12);
                        // Eski sürümler ANSI yazıyordu; UTF-8'e çeviri arayüzde yapılır (LeftPanel).
                        temp.imagePath = (path == "NONE") ? "" : path;
                    }
                    else if (line.find("DEPENDENCY_PATH ~") == 0) {
                        std::string path = line.substr(17);
                        temp.kvlcmDir = (path == "NONE") ? "" : path;
                    }
                } catch (const std::exception&) {
                    damaged = true;
                }
            }
            if (inProject) damaged = true;                                // son proje yarım kalmış
            if (!hasHeader && loadedProjects.empty()) damaged = true;     // boş ya da başka içerikli dosya
            report(file.bad() ? LibraryState::UNREADABLE : damaged ? LibraryState::DAMAGED : LibraryState::OK);
            return loadedProjects;
        }

        static void findProjectEnd(int projectId, int2& index, const std::string& filepath) {
            std::ifstream file = readFile(filepath);
            std::string line;
            std::string targetIdStr = "ID: " + std::to_string(projectId);
            bool insideTargetProject = false;
            std::streampos lastBeginPos = 0;

            while (std::getline(file, line)) {
                trimLine(line);
                std::streampos currentPos = file.tellg();

                if (line == "PROJECT_BEGIN") {
                    lastBeginPos = currentPos - static_cast<std::streampos>(line.length() + 1);
                }

                if (!insideTargetProject && line == targetIdStr) {
                    index.x = static_cast<long long>(lastBeginPos);
                    insideTargetProject = true;
                }

                if (insideTargetProject && line == "PROJECT_END") {
                    index.y = static_cast<long long>(currentPos);
                    break;
                }
            }
            file.close();
        }

        static bool deleteFromLibrary(int projectId, const std::string& filepath, const std::vector<Kdata::ProjectData>& projects) {
            int2 index = {-1, -1};
            findProjectEnd(projectId, index, filepath);

            if (index.x == -1 || index.y == -1) return false;

            std::ifstream inFile = readFile(filepath);
            std::string tempFilepath = filepath + ".tmp";
            std::ofstream outFile = writeFile(tempFilepath);

            if (!outFile.is_open()) return false;

            std::string line;
            while (true) {
                std::streampos lineStartPos = inFile.tellg();
                if (!std::getline(inFile, line)) break;
                std::streampos lineEndPos = inFile.tellg();

                bool isInsideTargetRange = (lineStartPos >= index.x && lineEndPos <= index.y);
                if (!isInsideTargetRange) outFile << line << "\n";
            }
            inFile.close();
            outFile.close();

            try {
                std::filesystem::remove(toPath(filepath));
                std::filesystem::rename(toPath(tempFilepath), toPath(filepath));
                return true;
            } catch (const std::filesystem::filesystem_error& e) { return false; }
        }

        // ==========================================
        // 3. PROJECT SNAPSHOT (BİNARY CHUNK MİMARİSİ)
        // ==========================================
        // V2: katman türü, karışım, kilit, arka plan bilgisi ve çalışma alanı ayarları da yazılır.
        // Katman içerikleri (piksel, derinlik) ayrı dosyalardadır (Kui::ProjectStore).
        // crop: tahribatsız kırpma (CROP satırı). Ayar maskeleri L_ADJUSTMENT_MASK satırıyla
        // ayarının hemen ardından yazılır: id yumuşatma şekilSayısı {işlem noktaSayısı x y ...}.
        // Ayarlar (Faz 2a): L_ADJUST_V2: id görünür kimlik anahtar=değer ... ; eski L_ADJUSTMENT okunur.
        // Kullanılan eklentiler: PLUGIN: kimlik sürüm (layerData.usedPlugins).
        //
        // UYUMLULUK KURALI: 1.0'dan sonra eklenen her satır yeni bir "L_..." ya da "ANAHTAR:" adıyla yazılır; bu sürüm
        // tanımadığı adı görünce belgeyi açmaz (LoadReport::newer) ve ezmez. Var olan satırın anlamı değişirse ya da
        // sonuna atlanamayacak alan eklenirse KVLCM_V sayısı artırılır.
        static bool saveProjectData(const std::string& filepath, const Kdata::ProjectData& project,
                                    const Kdata::LayerData& layerData, const Kdata::AdjustmentContext& adjustments,
                                    const Kdata::CropData* crop = nullptr) {
            std::ofstream file(toPath(filepath), std::ios::binary | std::ios::out);
            if (!file.is_open()) return false;

            const char magic[8] = {'K','V','L','C','M','_','V','2'};
            file.write(magic, 8);

            std::stringstream meta;
            meta << "### .kvlcm-project SNAPSHOT ###\n";
            meta << "PROJECT_META_BEGIN\n";
            meta << "ID: " << project.id << "\n";
            meta << "CANVAS_W: " << project.projectWidth << "\n";
            meta << "CANVAS_H: " << project.projectHeight << "\n";
            meta << "CANVAS_RES: " << project.resolution << "\n";
            meta << "BG_MODE: " << project.bgContentMode << "\n";
            meta << "PROJECT_META_END\n\n";

            meta << "ADJUSTMENTS: " << adjustments.brightness << " " << adjustments.contrast << " "
                 << adjustments.temperature << " " << adjustments.tint << " " << adjustments.hue << " "
                 << adjustments.saturation << " " << adjustments.lightness << " " << adjustments.exposure << " "
                 << adjustments.gamma << " " << adjustments.shadows << " " << adjustments.highlights << " "
                 << adjustments.blur << " " << adjustments.sharpen << "\n\n";

            if (crop != nullptr && crop->isCropped()) {
                meta << std::setprecision(7) << "CROP: " << crop->left << " " << crop->top << " "
                     << crop->right << " " << crop->bottom << "\n\n" << std::setprecision(6);
            }

            for (const auto& [pluginId, pluginVersion] : layerData.usedPlugins) {
                meta << "PLUGIN: " << pluginId << " " << pluginVersion << "\n";
            }
            if (!layerData.usedPlugins.empty()) meta << "\n";

            meta << "LAYER_COUNT: " << layerData.layers.size() << "\n\n";

            for (const auto& layer : layerData.layers) {
                meta << "LAYER_BEGIN\n";
                meta << "L_ID: " << layer.id << "\n";
                meta << "L_NAME: " << layer.name << "\n";
                meta << "L_TYPE: " << static_cast<int>(layer.type) << "\n";
                meta << "L_BLEND: " << static_cast<int>(layer.blendMode) << "\n";
                meta << "L_VISIBLE: " << layer.isVisible << "\n";
                meta << "L_LOCKED: " << layer.isLocked << "\n";
                meta << "L_BACKGROUND: " << layer.isBackground << "\n";
                meta << "L_OPACITY: " << layer.opacity << "\n";
                // Grup üyeliği, kırpma ve piksel maskesi (içerik maske_<id>.png); eski sürümler bu satırları atlar.
                if (layer.parentId >= 0) meta << "L_PARENT: " << layer.parentId << "\n";
                if (layer.type == Kdata::LayerType::GROUP) meta << "L_EXPANDED: " << layer.isExpanded << "\n";
                if (layer.isClipped) meta << "L_CLIPPED: 1\n";
                if (layer.isRetouch) meta << "L_RETOUCH: 1\n";
                if (layer.liquify != nullptr && !layer.liquify->isIdentity()) meta << "L_LIQUIFY: " << layer.liquify->encode() << "\n";
                static const auto defaultStyles = Kutil::LayerStyles::defaults();
                for (int kind = 0; kind < Kutil::STYLE_COUNT; ++kind) {
                    const Kutil::StyleEffect& effect = layer.styles.effects[kind];
                    if (!(effect == defaultStyles[kind])) meta << "L_STYLE: " << Kutil::LayerStyles::encode(static_cast<Kutil::StyleKind>(kind), effect) << "\n";
                }
                if (const Kdata::LightEffectTag& effect = layer.lightEffect; !effect.package.empty()) {
                    meta << "L_ISIK: " << effect.package;
                    for (const float value : effect.color) meta << " " << value;
                    for (const float value : effect.color2) meta << " " << value;
                    meta << " " << effect.power << "\n";
                }
                if (layer.styles.fillOpacity < 1.0f) meta << "L_FILL: " << layer.styles.fillOpacity << "\n";
                if (layer.pixelMask.exists()) meta << "L_MASK: " << layer.pixelMask.id << " " << layer.pixelMask.enabled << "\n";
                for (const auto& adjustment : layer.adjustments) {
                    if (adjustment.kind.empty() || adjustment.kind.find_first_of(" \t\r\n") != std::string::npos) continue;
                    meta << std::setprecision(7) << "L_ADJUST_V2: " << adjustment.id << " " << adjustment.isVisible << " "
                         << adjustment.kind;
                    for (const Kdata::AdjustmentParam& param : adjustment.params) {
                        if (param.key.empty() || param.key.find_first_of(" \t\r\n=") != std::string::npos) continue;
                        meta << " " << param.key << "=";
                        if (param.text.empty()) meta << param.value;
                        else meta << '~' << encodeToken(param.text);   // metin değeri (eğri, renk, LUT)
                    }
                    meta << "\n" << std::setprecision(6);
                    if (adjustment.pixelMask.exists()) {
                        meta << "L_ADJUST_PIXEL_MASK: " << adjustment.id << " " << adjustment.pixelMask.id << " "
                             << adjustment.pixelMask.enabled << "\n";
                    }
                    if (!adjustment.maskShapes.empty()) {
                        meta << std::setprecision(7) << "L_ADJUSTMENT_MASK: " << adjustment.id << " "
                             << adjustment.maskFeather << " " << adjustment.maskShapes.size();
                        for (const Kutil::SelectionShape& shape : adjustment.maskShapes) {
                            meta << " " << static_cast<int>(shape.operation) << " " << shape.points.size();
                            for (const Kutil::RoiPoint& point : shape.points) meta << " " << point.x << " " << point.y;
                        }
                        meta << "\n" << std::setprecision(6);
                    }
                }
                if (layer.type == Kdata::LayerType::TEXT) {
                    // Metin katmanı: piksel hali kaydedilmez, açılışta yeniden üretilir.
                    const Kdata::TextContent& text = layer.text;
                    const Kdata::TextStyle& style = text.style;
                    meta << std::setprecision(7) << "L_TEXT: " << text.x << " " << text.y << " " << style.fontSize << " "
                         << style.color[0] << " " << style.color[1] << " " << style.color[2] << " " << style.color[3] << " "
                         << static_cast<int>(style.alignment) << " " << style.isBold << " " << style.isItalic << " "
                         << 0 << "\n";   // son alan eski fontIndex (uyumluluk)
                    meta << "L_TEXT_STYLE: " << style.isUnderline << " " << style.isStrikethrough << " "
                         << style.letterSpacing << " " << style.lineSpacing << " "
                         << style.hasOutline << " " << style.outlineWidth << " " << style.outlineColor[0] << " "
                         << style.outlineColor[1] << " " << style.outlineColor[2] << " " << style.outlineColor[3] << " "
                         << style.hasShadow << " " << style.shadowOffsetX << " " << style.shadowOffsetY << " "
                         << style.shadowBlur << " " << style.shadowColor[0] << " " << style.shadowColor[1] << " "
                         << style.shadowColor[2] << " " << style.shadowColor[3] << "\n" << std::setprecision(6);
                    if (!style.fontFamily.empty()) meta << "L_TEXT_FONT: " << style.fontFamily << "\n";
                    if (text.boxWidth > 0.0f) meta << std::setprecision(7) << "L_TEXT_BOX: " << text.boxWidth << "\n" << std::setprecision(6);
                    std::string escaped;
                    for (char c : text.text) {
                        if (c == '\\') escaped += "\\\\";
                        else if (c == '\n') escaped += "\\n";
                        else if (c != '\r') escaped += c;
                    }
                    meta << "L_TEXT_CONTENT: " << escaped << "\n";
                }
                if (layer.type == Kdata::LayerType::SMART && layer.smart.source != nullptr) {
                    // Özgün görsel nesne_<id>.png dosyasındadır.
                    const Kdata::Transform& placement = layer.smart.placement;
                    meta << std::setprecision(9) << "L_SMART: " << placement.posX << " " << placement.posY << " " << placement.scaleX << " "
                         << placement.scaleY << " " << placement.rotation << " " << layer.smart.source->name << "\n" << std::setprecision(6);
                }
                if (layer.type == Kdata::LayerType::SHAPE) {
                    // Şekil katmanı da ayarlarından yeniden çizilir.
                    const Kdata::ShapeContent& shape = layer.shape;
                    const Kdata::ShapeStyle& style = shape.style;
                    meta << std::setprecision(7) << "L_SHAPE: " << static_cast<int>(shape.type) << " " << static_cast<int>(style.drawMode)
                         << " " << style.thickness << " " << style.cornerRadius << " " << style.smooth << " " << shape.closed << " "
                         << style.color[0] << " " << style.color[1] << " " << style.color[2] << " " << style.color[3] << "\n";
                    meta << std::setprecision(9) << "L_SHAPE_POINTS: " << shape.points.size();
                    for (const Kutil::RoiPoint& point : shape.points) meta << " " << point.x << " " << point.y;
                    meta << "\n";
                    if (shape.type == Kdata::ShapeType::GRADIENT) {
                        meta << std::setprecision(7) << "L_GRADIENT: " << static_cast<int>(shape.gradient.kind) << " " << shape.gradient.stops.size();
                        for (const Kutil::GradientStop& stop : shape.gradient.stops) {
                            meta << " " << stop.position << " " << stop.color[0] << " " << stop.color[1] << " " << stop.color[2] << " " << stop.color[3];
                        }
                        meta << "\n";
                    }
                    meta << std::setprecision(6);
                }
                if (layer.type == Kdata::LayerType::LIGHT) {
                    // Işık katmanı: ayarlar yazılır, aydınlatma açılışta yeniden üretilir.
                    const Klight::LightingSettings& lighting = layer.lighting;
                    meta << std::setprecision(7) << "L_LIGHT_DEPTH: " << layer.lightDepthLayerId << "\n";
                    meta << "L_LIGHTING: " << lighting.ambientColor[0] << " " << lighting.ambientColor[1] << " "
                         << lighting.ambientColor[2] << " " << lighting.ambientIntensity << " " << lighting.reliefHeight << " "
                         << lighting.specularStrength << " " << lighting.shininess << " " << lighting.shadows << " "
                         << lighting.shadowStrength << " " << lighting.shadowSoftness << " "
                         << lighting.surfaceSmoothing << " " << lighting.portrait << " " << lighting.keepEdges << "\n";
                    for (const Klight::LightSource& light : lighting.lights) {
                        meta << "L_LIGHT_SOURCE: " << static_cast<int>(light.type) << " " << light.enabled << " "
                             << light.color[0] << " " << light.color[1] << " " << light.color[2] << " " << light.intensity << " "
                             << light.x << " " << light.y << " " << light.height << " " << light.radius << " "
                             << light.azimuth << " " << light.elevation << " " << light.targetX << " " << light.targetY << " "
                             << light.coneAngle << " " << light.coneSoftness << "\n";
                    }
                    meta << std::setprecision(6);
                }
                if (layer.type == Kdata::LayerType::MATERIAL) {
                    // Materyal katmanı: dosya yolu, grafiğin kopyası (tek satır, kaçışlı), ayarlar,
                    // maske ve dışarı açık değerler. Sonuç açılışta yeniden üretilir.
                    const Kdata::MaterialLayerSettings& m = layer.material;
                    const auto escape = [](const std::string& text) {
                        std::string escaped;
                        for (char c : text) {
                            if (c == '\\') escaped += "\\\\";
                            else if (c == '\n') escaped += "\\n";
                            else if (c != '\r') escaped += c;
                        }
                        return escaped;
                    };
                    meta << std::setprecision(7);
                    if (!m.filePath.empty()) meta << "L_MAT_FILE: " << m.filePath << "\n";
                    meta << "L_MAT_SETTINGS: " << static_cast<int>(m.projection) << " " << m.depthLayerId << " " << m.relief << " "
                         << m.scale << " " << m.rotation << " " << m.offsetX << " " << m.offsetY << " " << m.time << "\n";
                    meta << "L_MAT_MASK: " << m.maskFeather << " " << m.maskShapes.size();
                    for (const Kutil::SelectionShape& shape : m.maskShapes) {
                        meta << " " << static_cast<int>(shape.operation) << " " << shape.points.size();
                        for (const Kutil::RoiPoint& point : shape.points) meta << " " << point.x << " " << point.y;
                    }
                    meta << "\n";
                    for (const Kdata::MaterialValue& value : m.values) {
                        meta << "L_MAT_VALUE: " << value.node << " " << value.input << " " << value.x << " " << value.y << " " << value.z << "\n";
                    }
                    meta << "L_MAT_GRAPH: " << escape(m.graphText) << "\n" << std::setprecision(6);
                }
                // Dönüşüm; dayanak ve bükme yalnızca varsa (eski sürümler satırı yok sayar).
                meta << std::setprecision(8) << "L_TRANSFORM: " << layer.transform.posX << " " << layer.transform.posY << " "
                                        << layer.transform.scaleX << " " << layer.transform.scaleY << " "
                                        << layer.transform.rotation << " " << layer.transform.pivotX << " " << layer.transform.pivotY << "\n";
                if (layer.transform.warp.active) {
                    const Kutil::WarpMesh& warp = layer.transform.warp;
                    meta << "L_WARP: " << warp.left << " " << warp.top << " " << warp.right << " " << warp.bottom;
                    for (const Kutil::RoiPoint& point : warp.points) meta << " " << point.x << " " << point.y;
                    meta << "\n";
                }
                meta << std::setprecision(6);
                meta << "MASK_ACTIVE: " << layer.layerMask.isActive << "\n";
                if(layer.layerMask.isActive) {
                    meta << "MASK_BOUNDS: " << layer.layerMask.boundsWidth << " " << layer.layerMask.boundsHeight << "\n";
                }
                meta << "LAYER_END\n\n";
            }

            std::string metaStr = meta.str();
            uint32_t metaSize = static_cast<uint32_t>(metaStr.size());
            file.write(reinterpret_cast<const char*>(&metaSize), sizeof(uint32_t));
            file.write(metaStr.c_str(), metaSize);

            for (const auto& layer : layerData.layers) {
                if (layer.layerMask.isActive && layer.layerMask.d_maskData != nullptr) {
                    uint32_t pixelDataSize = layer.layerMask.boundsWidth * layer.layerMask.boundsHeight;
                    if (pixelDataSize > 0) {
                        file.write(reinterpret_cast<const char*>(&pixelDataSize), sizeof(uint32_t));
                        file.write(reinterpret_cast<const char*>(layer.layerMask.d_maskData), pixelDataSize);
                    }
                }
            }
            file.close();
            return static_cast<bool>(file);   // disk dolduysa false
        }

        // newer: daha yeni bir sürümün yazdığı içerik var (kayıt okunmaz). damaged: eksik ya da bozuk satır var;
        // loadProject true dönerse okunabilen kısım yüklenmiştir.
        struct LoadReport {
            bool newer = false;
            bool damaged = false;
        };

        // "ANAHTAR: değer" satırının anahtarı; satır o biçimde değilse boş (ör. satır sonu içeren katman adının devamı).
        static std::string lineKey(const std::string& line) {
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos || colon < 2 || line[0] < 'A' || line[0] > 'Z') return {};
            for (std::size_t i = 0; i < colon; ++i) {
                const char c = line[i];
                if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return {};
            }
            return line.substr(0, colon);
        }

        // V1 ve V2 okunur. outAdjustments verilirse V2'deki ayarlar yazılır.
        static bool loadProject(const std::string& filepath, Kdata::ProjectData& outProject, Kdata::LayerData& outLayerData,
                                Kdata::AdjustmentContext* outAdjustments = nullptr,
                                Kdata::CropData* outCrop = nullptr, LoadReport* outReport = nullptr) {
            LoadReport localReport;
            LoadReport& report = outReport != nullptr ? *outReport : localReport;
            report = LoadReport{};
            report.damaged = true;   // sonuna kadar okununca netleşir
            std::ifstream file(toPath(filepath), std::ios::binary | std::ios::in);
            if (!file.is_open()) return false;

            char magic[8] = {};
            file.read(magic, 8);
            const std::string version(magic, 8);
            if (version != "KVLCM_V1" && version != "KVLCM_V2") {
                // Sonraki sürümler: KVLCM_V3 ... KVLCM_V9, KVLCM_VA ...
                if (version.compare(0, 7, "KVLCM_V") == 0 && std::isalnum(static_cast<unsigned char>(version[7])) && version[7] > '2') {
                    report.newer = true;
                    report.damaged = false;
                }
                return false;
            }
            const bool checkKeys = version == "KVLCM_V2";

            uint32_t metaSize = 0;
            file.read(reinterpret_cast<char*>(&metaSize), sizeof(uint32_t));
            const std::streamoff metaStart = file.tellg();
            file.seekg(0, std::ios::end);
            const std::streamoff fileSize = file.tellg();
            if (!file || metaStart < 0 || static_cast<std::streamoff>(metaSize) > fileSize - metaStart) return false;   // yarım dosya
            file.seekg(metaStart);

            std::string metaStr;
            metaStr.resize(metaSize);
            file.read(&metaStr[0], metaSize);

            std::istringstream metaParser(metaStr);
            std::string line;
            bool inLayer = false;
            Kdata::Layer tempLayer;
            outLayerData.layers.clear();
            outLayerData.usedPlugins.clear();
            bool broken = false;
            long long layerCount = -1;
            // Bilinen en büyük numaradan büyüğü sonraki sürümlerin türüdür.
            const auto knownNumber = [&report](int value, int last) { if (value > last) report.newer = true; };

            while (std::getline(metaParser, line)) {
                trimLine(line);
                if(line.empty()) continue;

                // Tek bozuk satır belgenin kalanını okutmazlık etmez.
                try {
                if (line.find("ADJUSTMENTS: ") == 0 && outAdjustments != nullptr) {
                    std::istringstream values(line.substr(13));
                    Kdata::AdjustmentContext& a = *outAdjustments;
                    values >> a.brightness >> a.contrast >> a.temperature >> a.tint >> a.hue >> a.saturation
                           >> a.lightness >> a.exposure >> a.gamma >> a.shadows >> a.highlights >> a.blur >> a.sharpen;
                }
                else if (line.find("PLUGIN: ") == 0) {
                    std::istringstream values(line.substr(8));
                    std::string pluginId;
                    std::string pluginVersion;
                    values >> pluginId >> pluginVersion;
                    if (!pluginId.empty()) outLayerData.usedPlugins.emplace_back(pluginId, pluginVersion);
                }
                else if (line.find("CROP: ") == 0 && outCrop != nullptr) {
                    std::istringstream values(line.substr(6));
                    Kdata::CropData crop;
                    values >> crop.left >> crop.top >> crop.right >> crop.bottom;
                    if (values && crop.right > crop.left && crop.bottom > crop.top) *outCrop = crop;
                }
                else if (line.find("CANVAS_W: ") == 0) outProject.projectWidth = std::stoi(line.substr(10));
                else if (line.find("CANVAS_H: ") == 0) outProject.projectHeight = std::stoi(line.substr(10));
                else if (line.find("LAYER_COUNT: ") == 0) layerCount = std::stoll(line.substr(13));

                else if (line == "LAYER_BEGIN") {
                    if (inLayer) broken = true;
                    inLayer = true;
                    tempLayer = Kdata::Layer();
                }
                else if (line == "LAYER_END" && inLayer) {
                    outLayerData.layers.push_back(tempLayer);
                    inLayer = false;
                }
                else if (inLayer) {
                    if (line.find("L_ID: ") == 0) tempLayer.id = std::stoi(line.substr(6));
                    else if (line.find("L_NAME: ") == 0) tempLayer.name = line.substr(8);
                    else if (line.find("L_OPACITY: ") == 0) tempLayer.opacity = std::stof(line.substr(11));
                    else if (line.find("L_TYPE: ") == 0) {
                        const int type = std::stoi(line.substr(8));
                        knownNumber(type, static_cast<int>(Kdata::LayerType::SMART));
                        tempLayer.type = static_cast<Kdata::LayerType>(type);
                    }
                    else if (line.find("L_BLEND: ") == 0) {
                        const int mode = std::stoi(line.substr(9));
                        knownNumber(mode, Kdata::BLEND_MODE_COUNT - 1);
                        tempLayer.blendMode = static_cast<Kdata::BlendMode>(std::clamp(mode, 0, Kdata::BLEND_MODE_COUNT - 1));
                    }
                    else if (line.find("L_PARENT: ") == 0) tempLayer.parentId = std::stoi(line.substr(10));
                    else if (line.find("L_EXPANDED: ") == 0) tempLayer.isExpanded = (line.substr(12) == "1");
                    else if (line.find("L_RETOUCH: ") == 0) tempLayer.isRetouch = (line.substr(11) == "1");
                    else if (line.find("L_LIQUIFY: ") == 0) {
                        Kutil::WarpField field;
                        if (Kutil::WarpField::decode(line.substr(11), field)) tempLayer.liquify = std::make_shared<const Kutil::WarpField>(std::move(field));
                        else broken = true;
                    }
                    else if (line.find("L_STYLE: ") == 0) {
                        knownNumber(std::atoi(line.c_str() + 9), Kutil::STYLE_COUNT - 1);
                        if (!Kutil::LayerStyles::decode(line.substr(9), tempLayer.styles)) broken = true;
                    }
                    else if (line.find("L_ISIK: ") == 0) {
                        std::istringstream values(line.substr(8));
                        Kdata::LightEffectTag effect;
                        values >> effect.package;
                        for (float& value : effect.color) values >> value;
                        for (float& value : effect.color2) values >> value;
                        values >> effect.power;
                        if (values) tempLayer.lightEffect = effect;
                        else broken = true;
                    }
                    else if (line.find("L_FILL: ") == 0) tempLayer.styles.fillOpacity = std::clamp(std::stof(line.substr(8)), 0.0f, 1.0f);
                    else if (line.find("L_CLIPPED: ") == 0) tempLayer.isClipped = (line.substr(11) == "1");
                    else if (line.find("L_MASK: ") == 0) {
                        std::istringstream values(line.substr(8));
                        int enabled = 1;
                        values >> tempLayer.pixelMask.id >> enabled;
                        tempLayer.pixelMask.enabled = enabled != 0;
                    }
                    else if (line.find("L_TRANSFORM: ") == 0) {
                        std::istringstream values(line.substr(13));
                        Kdata::Transform transform;
                        values >> transform.posX >> transform.posY >> transform.scaleX >> transform.scaleY >> transform.rotation;
                        if (values) {
                            Kdata::Transform pivoted = transform;
                            if (values >> pivoted.pivotX >> pivoted.pivotY) transform = pivoted;   // eski dosyada dayanak yok
                            transform.warp = tempLayer.transform.warp;
                            tempLayer.transform = transform;
                        }
                    }
                    else if (line.find("L_WARP: ") == 0) {
                        std::istringstream values(line.substr(8));
                        Kutil::WarpMesh warp;
                        warp.active = true;
                        values >> warp.left >> warp.top >> warp.right >> warp.bottom;
                        for (Kutil::RoiPoint& point : warp.points) values >> point.x >> point.y;
                        if (values && warp.right > warp.left && warp.bottom > warp.top) tempLayer.transform.warp = warp;
                    }
                    else if (line.find("L_ADJUST_PIXEL_MASK: ") == 0) {
                        std::istringstream values(line.substr(21));
                        int adjustmentId = 0, maskId = 0, enabled = 1;
                        values >> adjustmentId >> maskId >> enabled;
                        for (Kdata::LayerAdjustment& adjustment : tempLayer.adjustments) {
                            if (adjustment.id == adjustmentId) adjustment.pixelMask = {maskId, enabled != 0};
                        }
                    }
                    else if (line.find("L_VISIBLE: ") == 0) tempLayer.isVisible = (line.substr(11) == "1");
                    else if (line.find("L_LOCKED: ") == 0) tempLayer.isLocked = (line.substr(10) == "1");
                    else if (line.find("L_BACKGROUND: ") == 0) tempLayer.isBackground = (line.substr(14) == "1");
                    else if (line.find("L_ADJUST_V2: ") == 0) {
                        std::istringstream values(line.substr(13));
                        Kdata::LayerAdjustment adjustment;
                        int visible = 1;
                        values >> adjustment.id >> visible >> adjustment.kind;
                        adjustment.isVisible = visible != 0;
                        std::string token;
                        while (values >> token) {
                            const std::size_t equals = token.find('=');
                            if (equals == std::string::npos || equals == 0) continue;
                            try {
                                const std::string key = token.substr(0, equals);
                                if (equals + 1 < token.size() && token[equals + 1] == '~') {
                                    adjustment.params.push_back({key, 0.0f, decodeToken(token.substr(equals + 2))});
                                } else {
                                    adjustment.params.push_back({key, std::stof(token.substr(equals + 1)), {}});
                                }
                            } catch (const std::exception&) {
                                // bozuk değer atlanır
                            }
                        }
                        if (!adjustment.kind.empty()) tempLayer.adjustments.push_back(adjustment);
                    }
                    else if (line.find("L_ADJUSTMENT: ") == 0) {
                        // Faz 2a öncesi biçim: tür numarası + 13 sabit alan.
                        std::istringstream values(line.substr(14));
                        int id = 0;
                        int type = 0;
                        int visible = 1;
                        Kdata::AdjustmentContext a;
                        values >> id >> type >> visible
                               >> a.brightness >> a.contrast >> a.temperature >> a.tint >> a.hue >> a.saturation
                               >> a.lightness >> a.exposure >> a.gamma >> a.shadows >> a.highlights >> a.blur >> a.sharpen;
                        Kdata::LayerAdjustment adjustment = Kdata::LegacyAdjustments::fromContext(type, a);
                        adjustment.id = id;
                        adjustment.isVisible = visible != 0;
                        if (values && !adjustment.kind.empty()) tempLayer.adjustments.push_back(adjustment);
                    }
                    else if (line.find("L_LIGHT_DEPTH: ") == 0) tempLayer.lightDepthLayerId = std::stoi(line.substr(15));
                    else if (line.find("L_LIGHTING: ") == 0) {
                        std::istringstream values(line.substr(12));
                        Klight::LightingSettings& lighting = tempLayer.lighting;
                        int shadows = 1;
                        values >> lighting.ambientColor[0] >> lighting.ambientColor[1] >> lighting.ambientColor[2]
                               >> lighting.ambientIntensity >> lighting.reliefHeight >> lighting.specularStrength
                               >> lighting.shininess >> shadows >> lighting.shadowStrength >> lighting.shadowSoftness;
                        values >> lighting.surfaceSmoothing;   // eski dosyalarda yok: varsayılan kalır
                        lighting.shadows = shadows != 0;
                        int portrait = 0;
                        lighting.portrait = (values >> portrait) && portrait != 0;
                        int keepEdges = 0;              // eski dosyalarda yok: kapalı, görünüm değişmez
                        lighting.keepEdges = (values >> keepEdges) && keepEdges != 0;
                    }
                    else if (line.find("L_LIGHT_SOURCE: ") == 0) {
                        std::istringstream values(line.substr(16));
                        Klight::LightSource light;
                        int type = 0, enabled = 1;
                        values >> type >> enabled >> light.color[0] >> light.color[1] >> light.color[2] >> light.intensity
                               >> light.x >> light.y >> light.height >> light.radius >> light.azimuth >> light.elevation
                               >> light.targetX >> light.targetY >> light.coneAngle >> light.coneSoftness;
                        knownNumber(type, static_cast<int>(Klight::LightType::SPOT));
                        light.type = static_cast<Klight::LightType>(type);
                        light.enabled = enabled != 0;
                        if (values || values.eof()) tempLayer.lighting.lights.push_back(light);
                    }
                    else if (line.find("L_SMART: ") == 0) {
                        std::istringstream values(line.substr(9));
                        Kdata::Transform& placement = tempLayer.smart.placement;
                        values >> placement.posX >> placement.posY >> placement.scaleX >> placement.scaleY >> placement.rotation;
                        auto source = std::make_shared<Kdata::SmartSource>();   // pikselleri ProjectStore doldurur
                        if (values.get() == ' ') std::getline(values, source->name);
                        tempLayer.smart.source = std::move(source);
                    }
                    else if (line.find("L_SHAPE: ") == 0) {
                        std::istringstream values(line.substr(9));
                        Kdata::ShapeContent& shape = tempLayer.shape;
                        Kdata::ShapeStyle& style = shape.style;
                        int type = 0, mode = 0, smooth = 0, closed = 0;
                        values >> type >> mode >> style.thickness >> style.cornerRadius >> smooth >> closed
                               >> style.color[0] >> style.color[1] >> style.color[2] >> style.color[3];
                        knownNumber(type, static_cast<int>(Kdata::ShapeType::GRADIENT));
                        shape.type = static_cast<Kdata::ShapeType>(std::clamp(type, 0, static_cast<int>(Kdata::ShapeType::GRADIENT)));
                        style.drawMode = mode != 0 ? Kdata::ShapeDrawMode::FILL : Kdata::ShapeDrawMode::STROKE;
                        style.smooth = smooth != 0;
                        shape.closed = closed != 0;
                    }
                    else if (line.find("L_GRADIENT: ") == 0) {
                        std::istringstream values(line.substr(12));
                        int kind = 0;
                        std::size_t count = 0;
                        values >> kind >> count;
                        knownNumber(kind, static_cast<int>(Kutil::GradientKind::ANGULAR));
                        Kutil::GradientStyle& gradient = tempLayer.shape.gradient;
                        gradient.kind = static_cast<Kutil::GradientKind>(std::clamp(kind, 0, static_cast<int>(Kutil::GradientKind::ANGULAR)));
                        std::vector<Kutil::GradientStop> stops;
                        Kutil::GradientStop stop;
                        while (stops.size() < count && values >> stop.position >> stop.color[0] >> stop.color[1] >> stop.color[2] >> stop.color[3]) {
                            stops.push_back(stop);
                        }
                        if (!stops.empty()) gradient.stops = std::move(stops);
                    }
                    else if (line.find("L_SHAPE_POINTS: ") == 0) {
                        std::istringstream values(line.substr(16));
                        std::size_t count = 0;
                        values >> count;
                        tempLayer.shape.points.clear();
                        Kutil::RoiPoint point;
                        while (tempLayer.shape.points.size() < count && values >> point.x >> point.y) tempLayer.shape.points.push_back(point);
                    }
                    else if (line.find("L_TEXT: ") == 0) {
                        std::istringstream values(line.substr(8));
                        Kdata::TextContent& text = tempLayer.text;
                        Kdata::TextStyle& style = text.style;
                        int alignment = 0, bold = 0, italic = 0;
                        values >> text.x >> text.y >> style.fontSize >> style.color[0] >> style.color[1] >> style.color[2]
                               >> style.color[3] >> alignment >> bold >> italic;
                        style.alignment = static_cast<Kdata::TextAlignment>(alignment);
                        style.isBold = bold != 0;
                        style.isItalic = italic != 0;
                    }
                    else if (line.find("L_TEXT_STYLE: ") == 0) {
                        std::istringstream values(line.substr(14));
                        Kdata::TextStyle& style = tempLayer.text.style;
                        int underline = 0, strike = 0, outline = 0, shadow = 0;
                        values >> underline >> strike >> style.letterSpacing >> style.lineSpacing
                               >> outline >> style.outlineWidth >> style.outlineColor[0] >> style.outlineColor[1]
                               >> style.outlineColor[2] >> style.outlineColor[3]
                               >> shadow >> style.shadowOffsetX >> style.shadowOffsetY >> style.shadowBlur
                               >> style.shadowColor[0] >> style.shadowColor[1] >> style.shadowColor[2] >> style.shadowColor[3];
                        style.isUnderline = underline != 0;
                        style.isStrikethrough = strike != 0;
                        style.hasOutline = outline != 0;
                        style.hasShadow = shadow != 0;
                    }
                    else if (line.find("L_TEXT_BOX: ") == 0) tempLayer.text.boxWidth = std::stof(line.substr(12));
                    else if (line.rfind("L_TEXT_FONT:", 0) == 0) {
                        tempLayer.text.style.fontFamily = line.size() > 13 ? line.substr(13) : std::string();
                    }
                    else if (line.rfind("L_TEXT_CONTENT:", 0) == 0) {
                        // Satır sonu temizliğinden etkilenmemesi için ham satırdan ("L_TEXT_CONTENT: " sonrası) okunur.
                        const std::string raw = line.size() > 16 ? line.substr(16) : std::string();
                        std::string text;
                        for (std::size_t i = 0; i < raw.size(); ++i) {
                            if (raw[i] == '\\' && i + 1 < raw.size()) {
                                text += raw[i + 1] == 'n' ? '\n' : raw[i + 1];
                                ++i;
                            } else {
                                text += raw[i];
                            }
                        }
                        tempLayer.text.text = text;
                    }
                    else if (line.rfind("L_MAT_GRAPH:", 0) == 0) {
                        const std::string raw = line.size() > 13 ? line.substr(13) : std::string();
                        std::string text;
                        for (std::size_t i = 0; i < raw.size(); ++i) {
                            if (raw[i] == '\\' && i + 1 < raw.size()) {
                                text += raw[i + 1] == 'n' ? '\n' : raw[i + 1];
                                ++i;
                            } else {
                                text += raw[i];
                            }
                        }
                        tempLayer.material.graphText = text;
                    }
                    else if (line.find("L_MAT_FILE: ") == 0) tempLayer.material.filePath = line.substr(12);
                    else if (line.find("L_MAT_SETTINGS: ") == 0) {
                        std::istringstream values(line.substr(16));
                        Kdata::MaterialLayerSettings& m = tempLayer.material;
                        int projection = 0;
                        values >> projection >> m.depthLayerId >> m.relief >> m.scale >> m.rotation >> m.offsetX >> m.offsetY >> m.time;
                        knownNumber(projection, static_cast<int>(Kdata::MaterialProjection::DEPTH));
                        m.projection = static_cast<Kdata::MaterialProjection>(projection);
                    }
                    else if (line.find("L_MAT_MASK: ") == 0) {
                        std::istringstream values(line.substr(12));
                        float feather = 0.0f;
                        std::size_t shapeCount = 0;
                        values >> feather >> shapeCount;
                        std::vector<Kutil::SelectionShape> shapes;
                        for (std::size_t s = 0; values && s < shapeCount; ++s) {
                            int operation = 0;
                            std::size_t pointCount = 0;
                            values >> operation >> pointCount;
                            Kutil::SelectionShape shape;
                            shape.operation = static_cast<Kutil::SelectionOperation>(operation);
                            for (std::size_t k = 0; values && k < pointCount; ++k) {
                                Kutil::RoiPoint point;
                                values >> point.x >> point.y;
                                shape.points.push_back(point);
                            }
                            shapes.push_back(std::move(shape));
                        }
                        if (values || values.eof()) {
                            tempLayer.material.maskShapes = std::move(shapes);
                            tempLayer.material.maskFeather = feather;
                        }
                    }
                    else if (line.find("L_MAT_VALUE: ") == 0) {
                        std::istringstream values(line.substr(13));
                        Kdata::MaterialValue value;
                        values >> value.node >> value.input >> value.x >> value.y >> value.z;
                        if (values || values.eof()) tempLayer.material.values.push_back(value);
                    }
                    else if (line.find("L_ADJUSTMENT_MASK: ") == 0) {
                        std::istringstream values(line.substr(19));
                        int adjustmentId = 0;
                        float feather = 0.0f;
                        std::size_t shapeCount = 0;
                        values >> adjustmentId >> feather >> shapeCount;

                        std::vector<Kutil::SelectionShape> shapes;
                        for (std::size_t s = 0; values && s < shapeCount; ++s) {
                            int operation = 0;
                            std::size_t pointCount = 0;
                            values >> operation >> pointCount;
                            Kutil::SelectionShape shape;
                            shape.operation = static_cast<Kutil::SelectionOperation>(operation);
                            for (std::size_t k = 0; values && k < pointCount; ++k) {
                                Kutil::RoiPoint point;
                                values >> point.x >> point.y;
                                shape.points.push_back(point);
                            }
                            shapes.push_back(std::move(shape));
                        }

                        if (values || values.eof()) {
                            for (Kdata::LayerAdjustment& adjustment : tempLayer.adjustments) {
                                if (adjustment.id == adjustmentId) {
                                    adjustment.maskShapes = std::move(shapes);
                                    adjustment.maskFeather = feather;
                                    break;
                                }
                            }
                        }
                    }
                    else if (line.find("MASK_ACTIVE: ") == 0) tempLayer.layerMask.isActive = (line.substr(13) == "1");
                    else if (line.find("MASK_BOUNDS: ") == 0) {
                        std::istringstream boundsStream(line.substr(13));
                        boundsStream >> tempLayer.layerMask.boundsWidth >> tempLayer.layerMask.boundsHeight;
                    }
                    else if (checkKeys && line.compare(0, 2, "L_") == 0 && !lineKey(line).empty() && line.find("L_TEXT_FONT:") != 0 &&
                             line.find("L_TEXT_CONTENT:") != 0 && line.find("L_MAT_GRAPH:") != 0 && line.find("L_NAME:") != 0) {
                        std::cerr << "[KvlcmSerializer] Taninmayan katman satiri: " << lineKey(line) << "\n";
                        report.newer = true;
                    }
                }
                else if (checkKeys) {
                    const std::string key = lineKey(line);
                    const bool known = key.empty() || key == "ID" || key == "CANVAS_RES" || key == "BG_MODE" || key == "ADJUSTMENTS" || key == "CROP";
                    if (!known) {
                        std::cerr << "[KvlcmSerializer] Taninmayan belge satiri: " << key << "\n";
                        report.newer = true;
                    }
                }
                } catch (const std::exception&) {
                    std::cerr << "[KvlcmSerializer] Bozuk satir atlandi: " << line.substr(0, 60) << "\n";
                    broken = true;
                }
            }
            if (inLayer || (layerCount >= 0 && layerCount != static_cast<long long>(outLayerData.layers.size()))) broken = true;
            report.damaged = broken && !report.newer;
            if (report.newer) return false;

            for (auto& layer : outLayerData.layers) {
                if (layer.layerMask.isActive) {
                    uint32_t pixelDataSize = 0;
                    file.read(reinterpret_cast<char*>(&pixelDataSize), sizeof(uint32_t));
                    if (!file || static_cast<std::streamoff>(pixelDataSize) > fileSize - static_cast<std::streamoff>(file.tellg())) {
                        layer.layerMask.isActive = false;
                        report.damaged = true;
                        break;
                    }

                    if (pixelDataSize > 0) {
                        layer.layerMask.d_maskData = new unsigned char[pixelDataSize];
                        file.read(reinterpret_cast<char*>(layer.layerMask.d_maskData), pixelDataSize);
                    }
                }
            }

            file.close();
            return true;
        }
    };
}