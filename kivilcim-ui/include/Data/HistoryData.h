#pragma once

namespace Kdata {

    struct HistoryData {
        int currentStepIndex = -1;      // Şu anki geçmiş adımı
        int totalSteps = 0;             // Toplam kaydedilmiş adım sayısı
        int maxHistorySize = 50;        // RAM'i şişirmemek için maksimum limit
        
        unsigned long long revision = 0;   // her yeni adımda, geri almada ve yinelemede artar
        bool canUndo = false;
        bool canRedo = false;
    };

}