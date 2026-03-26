#pragma once

#include <opencv2/core.hpp>

cv::Mat cpuMedianFilter(const cv::Mat& imgFloat01, int kernelSize);
cv::Mat cpuNlmFilter(
    const cv::Mat& imgFloat01,
    int searchRadius,
    int patchRadius,
    float h
);
