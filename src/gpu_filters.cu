#include "gpu_filters.hpp"
#include "common.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace {
inline void cudaCheck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ int dClampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__global__ void medianKernelShared(
    const float* __restrict__ in,
    float* __restrict__ out,
    int width,
    int height,
    int ksize
) {
    extern __shared__ float tile[];
    int radius = ksize / 2;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * blockDim.x;
    int by = blockIdx.y * blockDim.y;
    int x = bx + tx;
    int y = by + ty;

    int tileW = blockDim.x + 2 * radius;
    int tileH = blockDim.y + 2 * radius;

    for (int yy = ty; yy < tileH; yy += blockDim.y) {
        for (int xx = tx; xx < tileW; xx += blockDim.x) {
            int gx = dClampInt(bx + xx - radius, 0, width - 1);
            int gy = dClampInt(by + yy - radius, 0, height - 1);
            tile[yy * tileW + xx] = in[gy * width + gx];
        }
    }
    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    float vals[49];
    int n = 0;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            int lx = tx + radius + dx;
            int ly = ty + radius + dy;
            vals[n++] = tile[ly * tileW + lx];
        }
    }

    int mid = n / 2;
    for (int i = 0; i <= mid; ++i) {
        int minIdx = i;
        for (int j = i + 1; j < n; ++j) {
            if (vals[j] < vals[minIdx]) {
                minIdx = j;
            }
        }
        float tmp = vals[i];
        vals[i] = vals[minIdx];
        vals[minIdx] = tmp;
    }
    out[y * width + x] = vals[mid];
}

__global__ void nlmKernelShared(
    const float* __restrict__ in,
    float* __restrict__ out,
    int width,
    int height,
    int searchRadius,
    int patchRadius,
    float h2
) {
    extern __shared__ float tile[];
    int halo = searchRadius + patchRadius;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * blockDim.x;
    int by = blockIdx.y * blockDim.y;
    int x = bx + tx;
    int y = by + ty;

    int tileW = blockDim.x + 2 * halo;
    int tileH = blockDim.y + 2 * halo;

    for (int yy = ty; yy < tileH; yy += blockDim.y) {
        for (int xx = tx; xx < tileW; xx += blockDim.x) {
            int gx = dClampInt(bx + xx - halo, 0, width - 1);
            int gy = dClampInt(by + yy - halo, 0, height - 1);
            tile[yy * tileW + xx] = in[gy * width + gx];
        }
    }
    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    int centerX = tx + halo;
    int centerY = ty + halo;
    int patchArea = (2 * patchRadius + 1) * (2 * patchRadius + 1);

    double sumW = 0.0;
    double sumV = 0.0;
    for (int sy = -searchRadius; sy <= searchRadius; ++sy) {
        for (int sx = -searchRadius; sx <= searchRadius; ++sx) {
            double dist2 = 0.0;
            for (int py = -patchRadius; py <= patchRadius; ++py) {
                for (int px = -patchRadius; px <= patchRadius; ++px) {
                    float a = tile[(centerY + py) * tileW + (centerX + px)];
                    float b = tile[(centerY + sy + py) * tileW + (centerX + sx + px)];
                    float d = a - b;
                    dist2 += d * d;
                }
            }
            dist2 /= static_cast<double>(patchArea);
            double w = exp(-dist2 / static_cast<double>(h2));
            float v = tile[(centerY + sy) * tileW + (centerX + sx)];
            sumW += w;
            sumV += w * static_cast<double>(v);
        }
    }
    out[y * width + x] = static_cast<float>(sumV / (sumW + 1e-12));
}

void validateFloatImage(const cv::Mat& img) {
    if (img.empty() || img.type() != CV_32F || img.channels() != 1) {
        throw std::runtime_error("Expected non-empty single-channel CV_32F image.");
    }
}
}

cv::Mat gpuMedianFilter(const cv::Mat& imgFloat01, int kernelSize, int blockX, int blockY) {
    validateFloatImage(imgFloat01);
    if (kernelSize <= 1 || kernelSize % 2 == 0 || kernelSize > 7) {
        throw std::runtime_error("GPU median kernel size must be odd in [3,7].");
    }
    if (blockX <= 0 || blockY <= 0) {
        throw std::runtime_error("Invalid CUDA block size.");
    }

    const int width = imgFloat01.cols;
    const int height = imgFloat01.rows;
    const size_t bytes = static_cast<size_t>(width) * height * sizeof(float);

    float* dIn = nullptr;
    float* dOut = nullptr;
    cudaCheck(cudaMalloc(&dIn, bytes), "cudaMalloc dIn");
    cudaCheck(cudaMalloc(&dOut, bytes), "cudaMalloc dOut");
    cudaCheck(cudaMemcpy(dIn, imgFloat01.ptr<float>(), bytes, cudaMemcpyHostToDevice), "H2D");

    int radius = kernelSize / 2;
    size_t shmem = static_cast<size_t>(blockX + 2 * radius) * (blockY + 2 * radius) * sizeof(float);
    dim3 block(blockX, blockY);
    dim3 grid((width + blockX - 1) / blockX, (height + blockY - 1) / blockY);

    medianKernelShared<<<grid, block, shmem>>>(dIn, dOut, width, height, kernelSize);
    cudaCheck(cudaGetLastError(), "medianKernel launch");
    cudaCheck(cudaDeviceSynchronize(), "medianKernel sync");

    cv::Mat out(height, width, CV_32F);
    cudaCheck(cudaMemcpy(out.ptr<float>(), dOut, bytes, cudaMemcpyDeviceToHost), "D2H");
    cudaFree(dIn);
    cudaFree(dOut);
    return out;
}

cv::Mat gpuNlmFilter(
    const cv::Mat& imgFloat01,
    int searchRadius,
    int patchRadius,
    float h,
    int blockX,
    int blockY
) {
    validateFloatImage(imgFloat01);
    if (searchRadius < 1 || patchRadius < 0 || h <= 0.0f) {
        throw std::runtime_error("Invalid NLM parameters.");
    }
    if (blockX <= 0 || blockY <= 0) {
        throw std::runtime_error("Invalid CUDA block size.");
    }

    const int width = imgFloat01.cols;
    const int height = imgFloat01.rows;
    const size_t bytes = static_cast<size_t>(width) * height * sizeof(float);

    float* dIn = nullptr;
    float* dOut = nullptr;
    cudaCheck(cudaMalloc(&dIn, bytes), "cudaMalloc dIn");
    cudaCheck(cudaMalloc(&dOut, bytes), "cudaMalloc dOut");
    cudaCheck(cudaMemcpy(dIn, imgFloat01.ptr<float>(), bytes, cudaMemcpyHostToDevice), "H2D");

    int halo = searchRadius + patchRadius;
    size_t shmem = static_cast<size_t>(blockX + 2 * halo) * (blockY + 2 * halo) * sizeof(float);
    dim3 block(blockX, blockY);
    dim3 grid((width + blockX - 1) / blockX, (height + blockY - 1) / blockY);
    float h2 = h * h;

    nlmKernelShared<<<grid, block, shmem>>>(dIn, dOut, width, height, searchRadius, patchRadius, h2);
    cudaCheck(cudaGetLastError(), "nlmKernel launch");
    cudaCheck(cudaDeviceSynchronize(), "nlmKernel sync");

    cv::Mat out(height, width, CV_32F);
    cudaCheck(cudaMemcpy(out.ptr<float>(), dOut, bytes, cudaMemcpyDeviceToHost), "D2H");
    cudaFree(dIn);
    cudaFree(dOut);
    return out;
}
