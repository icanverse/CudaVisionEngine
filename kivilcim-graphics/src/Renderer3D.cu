#include "../include/Renderer3D.cuh"
#include <iostream>

__global__ void renderMultiObjectMesh(float* d_data, int width, int height, int channels,
                                      Object3D* d_objects, int numObjects,
                                      PointLight* d_lights, int numLights,
                                      Camera cam, float time);

// Tuvali duz renkle doldurur; ray tracer yalnizca carpan pikselleri yazdigi icin zemin bu renk olur.
__global__ void fillBackground(float* d_data, int width, int height, int channels,
                               float red, float green, float blue) {
    int dx = threadIdx.x + blockIdx.x * blockDim.x;
    int dy = threadIdx.y + blockIdx.y * blockDim.y;
    if (dx >= width || dy >= height) return;

    int index = (dy * width + dx) * channels;
    d_data[index] = red;
    if (channels > 1) d_data[index + 1] = green;
    if (channels > 2) d_data[index + 2] = blue;
}

Renderer3D::Renderer3D(int w, int h, int c) : width(w), height(h), channels(c) {
    std::cout << "[Renderer3D] Grafik Motor Katmani Baslatildi (" << w << "x" << h << ")" << std::endl;
}

Renderer3D::~Renderer3D() {
}

void Renderer3D::setClearColor(float red, float green, float blue) {
    clearColor[0] = red;
    clearColor[1] = green;
    clearColor[2] = blue;
}

void Renderer3D::render(float* d_data, const Scene& scene, float time) {
    int numObjects = scene.getObjects().size();
    int numLights = scene.getLights().size();

    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    // Zemin her karede temizlenir (sahnede obje olmasa da tema rengi gorunsun)
    fillBackground<<<gridSize, blockSize>>>(d_data, width, height, channels,
                                            clearColor[0], clearColor[1], clearColor[2]);

    // Sahnede obje yoksa çizilmez
    if (numObjects == 0) return;

    // listeleri (vector) ham dizilere (Array)'e çevireceğiz :: CPU -> GPU
    Object3D* d_objects;
    PointLight* d_lights;

    cudaMalloc((void**)&d_objects, numObjects * sizeof(Object3D));
    cudaMemcpy(d_objects, scene.getObjects().data(), numObjects * sizeof(Object3D), cudaMemcpyHostToDevice);

    if (numLights > 0) {
        cudaMalloc((void**)&d_lights, numLights * sizeof(PointLight));
        cudaMemcpy(d_lights, scene.getLights().data(), numLights * sizeof(PointLight), cudaMemcpyHostToDevice);
    } else {
        d_lights = nullptr;
    }

    renderMultiObjectMesh<<<gridSize, blockSize>>>(d_data, width, height, channels,
                                                    d_objects, numObjects,
                                                    d_lights, numLights,
                                                    scene.getCamera(), time);

    cudaDeviceSynchronize();

    cudaFree(d_objects);
    if (numLights > 0) cudaFree(d_lights);
}