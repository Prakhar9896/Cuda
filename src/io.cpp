#include "io.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

cv::Mat loadGrayscaleFloat01(const std::string& path) {
    cv::Mat gray8 = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray8.empty()) {
        throw std::runtime_error("Failed to load image: " + path);
    }
    cv::Mat f;
    gray8.convertTo(f, CV_32F, 1.0 / 255.0);
    return f;
}

void saveFloat01AsImage(const std::string& path, const cv::Mat& imgFloat01) {
    if (imgFloat01.empty() || imgFloat01.type() != CV_32F) {
        throw std::runtime_error("saveFloat01AsImage expects non-empty CV_32F image.");
    }
    cv::Mat clipped, out8;
    cv::max(imgFloat01, 0.0f, clipped);
    cv::min(clipped, 1.0f, clipped);
    clipped.convertTo(out8, CV_8U, 255.0);
    if (!cv::imwrite(path, out8)) {
        throw std::runtime_error("Failed to save image: " + path);
    }
}
