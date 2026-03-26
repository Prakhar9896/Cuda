#include "common.hpp"
#include "cpu_filters.hpp"
#include "gpu_filters.hpp"
#include "io.hpp"
#include "metrics.hpp"
#include "noise.hpp"

#include <chrono>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::high_resolution_clock;

TimingResult benchmarkRuns(const std::function<void()>& fn, int warmups, int runs) {
    for (int i = 0; i < warmups; ++i) {
        fn();
    }
    auto t0 = Clock::now();
    for (int i = 0; i < runs; ++i) {
        fn();
    }
    auto t1 = Clock::now();
    double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return TimingResult{ totalMs / runs };
}

void printUsage() {
    std::cout
        << "Usage:\n"
        << "  med_denoise <input_image> <output_dir> [options]\n\n"
        << "Options:\n"
        << "  --median-k <odd int>         (default 3)\n"
        << "  --search-r <int>             (default 7)\n"
        << "  --patch-r <int>              (default 1)\n"
        << "  --h <float>                  (default 0.10)\n"
        << "  --block-x <int>              (default 16)\n"
        << "  --block-y <int>              (default 16)\n"
        << "  --warmup <int>               (default 2)\n"
        << "  --runs <int>                 (default 10)\n"
        << "  --gauss-sigma <float>        (default 0.05)\n"
        << "  --sp-prob <float>            (default 0.02)\n"
        << "  --rician-sigma <float>       (default 0.05)\n";
}

void parseArgs(int argc, char** argv, std::string& inPath, std::string& outDir, DenoiseParams& p,
               float& gaussSigma, float& spProb, float& ricianSigma) {
    if (argc < 3) {
        printUsage();
        throw std::runtime_error("Not enough arguments.");
    }
    inPath = argv[1];
    outDir = argv[2];
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto needVal = [&](const std::string& flag) {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + flag);
            }
        };
        if (a == "--median-k") { needVal(a); p.medianKernel = std::stoi(argv[++i]); }
        else if (a == "--search-r") { needVal(a); p.nlmSearchRadius = std::stoi(argv[++i]); }
        else if (a == "--patch-r") { needVal(a); p.nlmPatchRadius = std::stoi(argv[++i]); }
        else if (a == "--h") { needVal(a); p.nlmH = std::stof(argv[++i]); }
        else if (a == "--block-x") { needVal(a); p.blockX = std::stoi(argv[++i]); }
        else if (a == "--block-y") { needVal(a); p.blockY = std::stoi(argv[++i]); }
        else if (a == "--warmup") { needVal(a); p.warmupRuns = std::stoi(argv[++i]); }
        else if (a == "--runs") { needVal(a); p.benchmarkRuns = std::stoi(argv[++i]); }
        else if (a == "--gauss-sigma") { needVal(a); gaussSigma = std::stof(argv[++i]); }
        else if (a == "--sp-prob") { needVal(a); spProb = std::stof(argv[++i]); }
        else if (a == "--rician-sigma") { needVal(a); ricianSigma = std::stof(argv[++i]); }
        else {
            throw std::runtime_error("Unknown argument: " + a);
        }
    }
}

void runSingleNoiseCase(
    const std::string& name,
    const cv::Mat& clean,
    const cv::Mat& noisy,
    const std::string& outDir,
    const DenoiseParams& p
) {
    std::cout << "\n=== Noise: " << name << " ===\n";

    cv::Mat cpuMedian = cpuMedianFilter(noisy, p.medianKernel);
    cv::Mat gpuMedian = gpuMedianFilter(noisy, p.medianKernel, p.blockX, p.blockY);
    cv::Mat cpuNlm = cpuNlmFilter(noisy, p.nlmSearchRadius, p.nlmPatchRadius, p.nlmH);
    cv::Mat gpuNlm = gpuNlmFilter(noisy, p.nlmSearchRadius, p.nlmPatchRadius, p.nlmH, p.blockX, p.blockY);

    saveFloat01AsImage(joinPath(outDir, name + "_noisy.png"), noisy);
    saveFloat01AsImage(joinPath(outDir, name + "_cpu_median.png"), cpuMedian);
    saveFloat01AsImage(joinPath(outDir, name + "_gpu_median.png"), gpuMedian);
    saveFloat01AsImage(joinPath(outDir, name + "_cpu_nlm.png"), cpuNlm);
    saveFloat01AsImage(joinPath(outDir, name + "_gpu_nlm.png"), gpuNlm);

    MetricResult mNoisy = computeMetrics(clean, noisy);
    MetricResult mCpuMed = computeMetrics(clean, cpuMedian);
    MetricResult mGpuMed = computeMetrics(clean, gpuMedian);
    MetricResult mCpuNlm = computeMetrics(clean, cpuNlm);
    MetricResult mGpuNlm = computeMetrics(clean, gpuNlm);

    auto tCpuMedian = benchmarkRuns([&]() { (void)cpuMedianFilter(noisy, p.medianKernel); }, p.warmupRuns, p.benchmarkRuns);
    auto tGpuMedian = benchmarkRuns([&]() { (void)gpuMedianFilter(noisy, p.medianKernel, p.blockX, p.blockY); }, p.warmupRuns, p.benchmarkRuns);
    auto tCpuNlm = benchmarkRuns([&]() { (void)cpuNlmFilter(noisy, p.nlmSearchRadius, p.nlmPatchRadius, p.nlmH); }, p.warmupRuns, p.benchmarkRuns);
    auto tGpuNlm = benchmarkRuns([&]() { (void)gpuNlmFilter(noisy, p.nlmSearchRadius, p.nlmPatchRadius, p.nlmH, p.blockX, p.blockY); }, p.warmupRuns, p.benchmarkRuns);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Noisy      : PSNR=" << mNoisy.psnr << " SSIM=" << mNoisy.ssim << "\n";
    std::cout << "CPU Median : PSNR=" << mCpuMed.psnr << " SSIM=" << mCpuMed.ssim << "\n";
    std::cout << "GPU Median : PSNR=" << mGpuMed.psnr << " SSIM=" << mGpuMed.ssim << "\n";
    std::cout << "CPU NLM    : PSNR=" << mCpuNlm.psnr << " SSIM=" << mCpuNlm.ssim << "\n";
    std::cout << "GPU NLM    : PSNR=" << mGpuNlm.psnr << " SSIM=" << mGpuNlm.ssim << "\n";

    std::cout << std::setprecision(3);
    std::cout << "Median timing: CPU=" << tCpuMedian.ms << " ms  GPU=" << tGpuMedian.ms
              << " ms  speedup=" << (tCpuMedian.ms / tGpuMedian.ms) << "x\n";
    std::cout << "NLM timing   : CPU=" << tCpuNlm.ms << " ms  GPU=" << tGpuNlm.ms
              << " ms  speedup=" << (tCpuNlm.ms / tGpuNlm.ms) << "x\n";
}
}

int main(int argc, char** argv) {
    try {
        std::string inputPath;
        std::string outputDir;
        DenoiseParams params;
        float gaussSigma = 0.05f;
        float spProb = 0.02f;
        float ricianSigma = 0.05f;

        parseArgs(argc, argv, inputPath, outputDir, params, gaussSigma, spProb, ricianSigma);
        std::filesystem::create_directories(outputDir);

        cv::Mat clean = loadGrayscaleFloat01(inputPath);
        saveFloat01AsImage(joinPath(outputDir, "clean.png"), clean);

        cv::Mat noisyGaussian = addGaussianNoise(clean, gaussSigma, 1234u);
        cv::Mat noisySP = addSaltPepperNoise(clean, spProb, 5678u);
        cv::Mat noisyRician = addRicianNoise(clean, ricianSigma, 9012u);

        runSingleNoiseCase("gaussian", clean, noisyGaussian, outputDir, params);
        runSingleNoiseCase("saltpepper", clean, noisySP, outputDir, params);
        runSingleNoiseCase("rician", clean, noisyRician, outputDir, params);

        std::cout << "\nDone. Outputs saved to: " << outputDir << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
