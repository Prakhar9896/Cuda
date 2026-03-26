#pragma once

#include <opencv2/core.hpp>
#include "common.hpp"

double computePSNR(const cv::Mat& refFloat01, const cv::Mat& testFloat01);
double computeSSIM(const cv::Mat& refFloat01, const cv::Mat& testFloat01);
MetricResult computeMetrics(const cv::Mat& refFloat01, const cv::Mat& testFloat01);
