#ifndef CUDAVISIONENGINE_RENDERER_CUH
#define CUDAVISIONENGINE_RENDERER_CUH

#pragma once
#include "Scene.cuh"

class Renderer3D {
private:
    int width;
    int height;
    int channels;

    // Isinin hicbir nesneye carpmadigi pikseller bu renkle doldurulur (0-1 araligi).
    float clearColor[3] = {0.0f, 0.0f, 0.0f};

public:
    Renderer3D(int w, int h, int c);
    ~Renderer3D();

    // Sahne zemini; tema degisince ana dongu tarafindan guncellenir.
    void setClearColor(float red, float green, float blue);

    void render(float* d_data, const Scene& scene, float time);
};

#endif
