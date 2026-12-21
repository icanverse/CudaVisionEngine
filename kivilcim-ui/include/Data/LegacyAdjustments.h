#ifndef KIVILCIM_UI_DATA_LEGACYADJUSTMENTS_H
#define KIVILCIM_UI_DATA_LEGACYADJUSTMENTS_H

#include "Data/LayerData.h"

#include <string>
#include <vector>

namespace Kdata {

    // Faz 2a öncesi kayıtların ayarlarını kimlik + anahtar/değer biçimine çevirir.
    // Eski biçim: L_ADJUSTMENT satırında tür numarası (AdjustmentTool sırası) ve 13 sabit alan
    // (AdjustmentContext). Kimlik ve anahtarlar Krender'in yerleşik manifestindekilerle aynıdır.
    namespace LegacyAdjustments {

        // Eski AdjustmentTool sırası: 0 yok, 1 parlaklık/kontrast, 2 ton/doygunluk, 3 renk dengesi,
        // 4 pozlama/gama, 5 gölge/ışık, 6 bulanıklık/netlik.
        inline const char* kindOf(int legacyType) {
            switch (legacyType) {
                case 1: return "ayar.parlaklik_kontrast";
                case 2: return "ayar.ton_doygunluk";
                case 3: return "ayar.renk_dengesi";
                case 4: return "ayar.pozlama_gama";
                case 5: return "ayar.golge_isik";
                case 6: return "ayar.bulaniklik_netlik";
                default: return "";
            }
        }

        // Türün kullandığı alanlar, yerleşik tanımın anahtarlarıyla.
        inline std::vector<AdjustmentParam> paramsOf(int legacyType, const AdjustmentContext& a) {
            switch (legacyType) {
                case 1: return {{"parlaklik", a.brightness}, {"kontrast", a.contrast}};
                case 2: return {{"aci", a.hue}, {"doygunluk", a.saturation}, {"aciklik", a.lightness}};
                case 3: return {{"sicaklik", a.temperature}, {"ton", a.tint}};
                case 4: return {{"pozlama", a.exposure}, {"gama", a.gamma}};
                case 5: return {{"golge", a.shadows}, {"isik", a.highlights}};
                case 6: return {{"bulaniklik", a.blur}, {"netlik", a.sharpen}};
                default: return {};
            }
        }

        // Türün alanlarından biri etkisiz değerinden farklı mı (katmansız eski genel ayarların taşınması).
        inline bool changed(int legacyType, const AdjustmentContext& a) {
            const AdjustmentContext n{};
            switch (legacyType) {
                case 1: return a.brightness != n.brightness || a.contrast != n.contrast;
                case 2: return a.hue != n.hue || a.saturation != n.saturation || a.lightness != n.lightness;
                case 3: return a.temperature != n.temperature || a.tint != n.tint;
                case 4: return a.exposure != n.exposure || a.gamma != n.gamma;
                case 5: return a.shadows != n.shadows || a.highlights != n.highlights;
                case 6: return a.blur != n.blur || a.sharpen != n.sharpen;
                default: return false;
            }
        }

        inline LayerAdjustment fromContext(int legacyType, const AdjustmentContext& a) {
            LayerAdjustment adjustment;
            adjustment.kind = kindOf(legacyType);
            adjustment.params = paramsOf(legacyType, a);
            return adjustment;
        }

    } // namespace LegacyAdjustments

} // namespace Kdata

#endif // KIVILCIM_UI_DATA_LEGACYADJUSTMENTS_H
