#pragma once
#include <filesystem>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm> // string temizliği için

#include "Data/LayerData.h"
#include "Data/PreferenceData.h"
#include "Data/ProjectData.h"

namespace Kivilcim {
    class KvlcmSerializer {
    private:
        // Yardımcı fonksiyon: String sonundaki \r ve boşlukları temizler
        static void trimLine(std::string& line) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
        }

        static std::ifstream readFile(const std::string& filepath) {
            return std::ifstream(filepath);
        }

        static std::ofstream writeFile(const std::string& filepath) {
            std::ofstream file(filepath);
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

                file << "AUTO_SAVE: " << user.enableAutoSave << "\n";
                file << "AUTO_SAVE_MIN: " << user.autoSaveIntervalMinutes << "\n";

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

                    else if (line.find("AUTO_SAVE: ") == 0) outPref.enableAutoSave = (line.substr(11) == "1");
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
        static void saveLibrary(const std::string& expectedExtension, const std::string& filepath, const std::vector<Kdata::ProjectData>& projects) {
            if (!checkFileExtension(expectedExtension, filepath)) return;
            std::ofstream file = writeFile(filepath);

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
            std::cout << "[KvlcmProjectParser] " << projects.size() << " proje library diske kaydedildi.\n";
        }

        // KÜTÜPHANEYİ OKUMA FONKSİYONU
        static std::vector<Kdata::ProjectData> loadLibrary(const std::string& filepath) {
            std::vector<Kdata::ProjectData> loadedProjects;
            std::ifstream file = readFile(filepath);
            if (!file.is_open()) return loadedProjects;

            std::string line;
            bool inProject = false;
            // Eski kayitlarda arka plan modu da "res: " anahtariyla yaziliyordu;
            // BACKGROUND blogunun icindeki "res: " arka plan modu olarak okunur.
            bool inBackground = false;
            Kdata::ProjectData temp(0, "", "");

            while (std::getline(file, line)) {
                trimLine(line);
                if (line.empty() || line[0] == '#') continue;

                if (line == "PROJECT_BEGIN") {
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

                if (inProject) {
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
                        temp.imagePath = (path == "NONE") ? "" : path;
                    }
                    else if (line.find("DEPENDENCY_PATH ~") == 0) {
                        std::string path = line.substr(17);
                        temp.kvlcmDir = (path == "NONE") ? "" : path;
                    }
                }
            }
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
                std::filesystem::remove(filepath);
                std::filesystem::rename(tempFilepath, filepath);
                return true;
            } catch (const std::filesystem::filesystem_error& e) { return false; }
        }

        // ==========================================
        // 3. PROJECT SNAPSHOT (BİNARY CHUNK MİMARİSİ)
        // ==========================================
        static bool saveProjectData(const std::string& filepath, const Kdata::ProjectData& project, const Kdata::LayerData& layerData) {
            std::ofstream file(filepath, std::ios::binary | std::ios::out);
            if (!file.is_open()) return false;

            const char magic[8] = {'K','V','L','C','M','_','V','1'};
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

            meta << "LAYER_COUNT: " << layerData.layers.size() << "\n\n";

            for (const auto& layer : layerData.layers) {
                meta << "LAYER_BEGIN\n";
                meta << "L_ID: " << layer.id << "\n";
                meta << "L_NAME: " << layer.name << "\n";
                meta << "L_TYPE: " << static_cast<int>(layer.type) << "\n";
                meta << "L_BLEND: " << static_cast<int>(layer.blendMode) << "\n";
                meta << "L_VISIBLE: " << layer.isVisible << "\n";
                meta << "L_OPACITY: " << layer.opacity << "\n";
                meta << "L_TRANSFORM: " << layer.transform.posX << " " << layer.transform.posY << " "
                                        << layer.transform.scaleX << " " << layer.transform.scaleY << " "
                                        << layer.transform.rotation << "\n";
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
            return true;
        }

        static bool loadProject(const std::string& filepath, Kdata::ProjectData& outProject, Kdata::LayerData& outLayerData) {
            std::ifstream file(filepath, std::ios::binary | std::ios::in);
            if (!file.is_open()) return false;

            char magic[8];
            file.read(magic, 8);
            if (std::string(magic, 8) != "KVLCM_V1") return false;

            uint32_t metaSize = 0;
            file.read(reinterpret_cast<char*>(&metaSize), sizeof(uint32_t));

            std::string metaStr;
            metaStr.resize(metaSize);
            file.read(&metaStr[0], metaSize);

            std::istringstream metaParser(metaStr);
            std::string line;
            bool inLayer = false;
            Kdata::Layer tempLayer;
            outLayerData.layers.clear();

            while (std::getline(metaParser, line)) {
                trimLine(line);
                if(line.empty()) continue;

                if (line.find("CANVAS_W: ") == 0) outProject.projectWidth = std::stoi(line.substr(10));
                else if (line.find("CANVAS_H: ") == 0) outProject.projectHeight = std::stoi(line.substr(10));

                else if (line == "LAYER_BEGIN") {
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
                    else if (line.find("MASK_ACTIVE: ") == 0) tempLayer.layerMask.isActive = (line.substr(13) == "1");
                    else if (line.find("MASK_BOUNDS: ") == 0) {
                        std::istringstream boundsStream(line.substr(13));
                        boundsStream >> tempLayer.layerMask.boundsWidth >> tempLayer.layerMask.boundsHeight;
                    }
                }
            }

            for (auto& layer : outLayerData.layers) {
                if (layer.layerMask.isActive) {
                    uint32_t pixelDataSize = 0;
                    file.read(reinterpret_cast<char*>(&pixelDataSize), sizeof(uint32_t));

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