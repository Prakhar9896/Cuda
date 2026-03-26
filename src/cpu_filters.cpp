#include "cpu_filters.hpp"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
void validateFloatImage(const cv::Mat& img) {
    if (img.empty() || img.type() != CV_32F || img.channels() != 1) {
        throw std::runtime_error("Expected non-empty single-channel CV_32F image.");
    }
}
}

cv::Mat cpuMedianFilter(const cv::Mat& imgFloat01, int kernelSize) {
    validateFloatImage(imgFloat01);
    if (kernelSize <= 1 || kernelSize % 2 == 0) {
        throw std::runtime_error("Median kernel size must be odd and > 1.");
    }

    int r = kernelSize / 2;
    cv::Mat out(imgFloat01.size(), CV_32F);
    std::vector<float> window(kernelSize * kernelSize);

    for (int y = 0; y < imgFloat01.rows; ++y) {
        float* dst = out.ptr<float>(y);
        for (int x = 0; x < imgFloat01.cols; ++x) {
            int idx = 0;
            for (int dy = -r; dy <= r; ++dy) {
                int yy = clampInt(y + dy, 0, imgFloat01.rows - 1);
                const float* srcRow = imgFloat01.ptr<float>(yy);
                for (int dx = -r; dx <= r; ++dx) {
                    int xx = clampInt(x + dx, 0, imgFloat01.cols - 1);
                    window[idx++] = srcRow[xx];
                }
            }
            auto mid = window.begin() + window.size() / 2;
            std::nth_element(window.begin(), mid, window.end());
            dst[x] = *mid;
        }
    }
    return out;
}

cv::Mat cpuNlmFilter(const cv::Mat& imgFloat01, int searchRadius, int patchRadius, float h) {
    validateFloatImage(imgFloat01);
    if (searchRadius < 1 || patchRadius < 0 || h <= 0.0f) {
        throw std::runtime_error("Invalid NLM parameters.");
    }

    cv::Mat out(imgFloat01.size(), CV_32F);
    float h2 = h * h;
    int patchArea = (2 * patchRadius + 1) * (2 * patchRadius + 1);

    for (int y = 0; y < imgFloat01.rows; ++y) {
        float* dst = out.ptr<float>(y);
        for (int x = 0; x < imgFloat01.cols; ++x) {
            double sumW = 0.0;
            double sumV = 0.0;

            for (int sy = -searchRadius; sy <= searchRadius; ++sy) {
                int yy = clampInt(y + sy, 0, imgFloat01.rows - 1);
                for (int sx = -searchRadius; sx <= searchRadius; ++sx) {
                    int xx = clampInt(x + sx, 0, imgFloat01.cols - 1);

                    double dist2 = 0.0;
                    for (int py = -patchRadius; py <= patchRadius; ++py) {
                        int y1 = clampInt(y + py, 0, imgFloat01.rows - 1);
                        int y2 = clampInt(yy + py, 0, imgFloat01.rows - 1);
                        const float* r1 = imgFloat01.ptr<float>(y1);
                        const float* r2 = imgFloat01.ptr<float>(y2);
                        for (int px = -patchRadius; px <= patchRadius; ++px) {
                            int x1 = clampInt(x + px, 0, imgFloat01.cols - 1);
                            int x2 = clampInt(xx + px, 0, imgFloat01.cols - 1);
                            float d = r1[x1] - r2[x2];
                            dist2 += d * d;
                        }
                    }
                    dist2 /= static_cast<double>(patchArea);
                    double w = std::exp(-dist2 / h2);
                    sumW += w;
                    sumV += w * imgFloat01.ptr<float>(yy)[xx];
                }
            }
            dst[x] = static_cast<float>(sumV / (sumW + 1e-12));
        }
    }
    return out;
}
