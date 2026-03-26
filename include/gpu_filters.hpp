#pragma once

#include <opencv2/core.hpp>

cv::Mat gpuMedianFilter(
    const cv::Mat& imgFloat01,
    int kernelSize,
    int blockX,
    int blockY
);

cv::Mat gpuNlmFilter(
    const cv::Mat& imgFloat01,
    int searchRadius,
    int patchRadius,
    float h,
    int blockX,
    int blockY
);
