#pragma once

#include <string>
#include <vector>

struct DenoiseParams {
    int medianKernel = 3;
    int nlmSearchRadius = 7;
    int nlmPatchRadius = 1;
    float nlmH = 0.10f;
    int blockX = 16;
    int blockY = 16;
    int warmupRuns = 2;
    int benchmarkRuns = 10;
};

struct MetricResult {
    double psnr = 0.0;
    double ssim = 0.0;
};

struct TimingResult {
    double ms = 0.0;
};

struct BenchmarkResult {
    TimingResult cpuMedian;
    TimingResult gpuMedian;
    TimingResult cpuNlm;
    TimingResult gpuNlm;
};

inline int clampInt(int v, int lo, int hi) {
    return (v < lo) ? lo : (v > hi ? hi : v);
}

inline std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) {
        return b;
    }
    if (a.back() == '\\' || a.back() == '/') {
        return a + b;
    }
    return a + "\\" + b;
}
