#pragma once

#include <opencv2/core.hpp>
#include <string>

cv::Mat loadGrayscaleFloat01(const std::string& path);
void saveFloat01AsImage(const std::string& path, const cv::Mat& imgFloat01);
