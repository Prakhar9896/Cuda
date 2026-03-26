#include "noise.hpp"

#include <opencv2/imgproc.hpp>
#include <random>
#include <stdexcept>

namespace {
void validateFloatImage(const cv::Mat& img) {
    if (img.empty() || img.type() != CV_32F || img.channels() != 1) {
        throw std::runtime_error("Expected non-empty single-channel CV_32F image.");
    }
}
}

cv::Mat addGaussianNoise(const cv::Mat& imgFloat01, float sigma, unsigned int seed) {
    validateFloatImage(imgFloat01);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, sigma);

    cv::Mat out = imgFloat01.clone();
    for (int y = 0; y < out.rows; ++y) {
        float* row = out.ptr<float>(y);
        for (int x = 0; x < out.cols; ++x) {
            row[x] += dist(gen);
            row[x] = std::min(1.0f, std::max(0.0f, row[x]));
        }
    }
    return out;
}

cv::Mat addSaltPepperNoise(const cv::Mat& imgFloat01, float probability, unsigned int seed) {
    validateFloatImage(imgFloat01);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    cv::Mat out = imgFloat01.clone();
    const float pHalf = probability * 0.5f;
    for (int y = 0; y < out.rows; ++y) {
        float* row = out.ptr<float>(y);
        for (int x = 0; x < out.cols; ++x) {
            float r = dist(gen);
            if (r < pHalf) {
                row[x] = 0.0f;
            } else if (r < probability) {
                row[x] = 1.0f;
            }
        }
    }
    return out;
}

cv::Mat addRicianNoise(const cv::Mat& imgFloat01, float sigma, unsigned int seed) {
    validateFloatImage(imgFloat01);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, sigma);

    cv::Mat out(imgFloat01.size(), CV_32F);
    for (int y = 0; y < imgFloat01.rows; ++y) {
        const float* in = imgFloat01.ptr<float>(y);
        float* dst = out.ptr<float>(y);
        for (int x = 0; x < imgFloat01.cols; ++x) {
            float n1 = dist(gen);
            float n2 = dist(gen);
            float v = std::sqrt((in[x] + n1) * (in[x] + n1) + n2 * n2);
            dst[x] = std::min(1.0f, std::max(0.0f, v));
        }
    }
    return out;
}
