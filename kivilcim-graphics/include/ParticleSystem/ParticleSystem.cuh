#pragma once
#include <cuda_runtime.h>
#include <vector>

namespace Kgraphics {

    // Parcaciklarin tuvale nasil karistirilacagi.
    enum class ParticleBlendMode {
        ADDITIVE = 0,   // Koyu zemin: isik eklenir, kivilcim parlar
        MULTIPLY = 1    // Acik zemin: zemin parcacik rengiyle carpilir, turuncu murekkep gibi koyulasir
    };

} // namespace Kgraphics

struct Particle {
    float3 size;
    float3 initialPosition;
    float3 position;
    float3 color;
    float3 velocity;
    float3 acceleration;
    float intensity;
    float lifetime;      // 1.0 (canlı) -> 0.0 (ölü)
};

class ParticleSystem {
private:
    int numParticles;
    Particle* d_particles; // VRAM'deki parçacık havuzu


public:
    ParticleSystem(int count);
    ~ParticleSystem();

    void update(float deltaTime, float timeTracker);
    void draw(unsigned char* vram, int width, int height,
              Kgraphics::ParticleBlendMode blendMode = Kgraphics::ParticleBlendMode::ADDITIVE);

    // Çizim için veriyi dışarıya (veya OpenGL'e) açan getter
    Particle* getDevicePointer() { return d_particles; }
};


__global__ void updateKernel(Particle* particles, int numParticles, float deltaTime);
__global__ void drawKernel(Particle* particles, int numParticles, unsigned char* vram, int width, int height);

__global__ void pBehaviorLayer(Particle* particles, int numParticles,
                               float timeTracker, float windForce,
                               bool isDynamicDim, bool isPulse);

__global__ void pKinematicLayer(Particle* particles, int numParticles,
                                float deltaTime, float timeTracker,
                                bool isInfinite, bool isDeadParticleRand);

__global__ void pRenderLayer(Particle* particles, int numParticles,
                             unsigned char* vram, int width, int height,
                             int blendMode, int renderMode);