#pragma once

#include <opencv2/core.hpp>

cv::Mat addGaussianNoise(const cv::Mat& imgFloat01, float sigma, unsigned int seed);
cv::Mat addSaltPepperNoise(const cv::Mat& imgFloat01, float probability, unsigned int seed);
cv::Mat addRicianNoise(const cv::Mat& imgFloat01, float sigma, unsigned int seed);
