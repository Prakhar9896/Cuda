#include "metrics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
void validateSameFloatImage(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty() || a.type() != CV_32F || b.type() != CV_32F ||
        a.size() != b.size() || a.channels() != 1 || b.channels() != 1) {
        throw std::runtime_error("Metrics expect same-size single-channel CV_32F images.");
    }
}
}

double computePSNR(const cv::Mat& refFloat01, const cv::Mat& testFloat01) {
    validateSameFloatImage(refFloat01, testFloat01);
    double mse = 0.0;
    const int n = refFloat01.rows * refFloat01.cols;
    for (int y = 0; y < refFloat01.rows; ++y) {
        const float* a = refFloat01.ptr<float>(y);
        const float* b = testFloat01.ptr<float>(y);
        for (int x = 0; x < refFloat01.cols; ++x) {
            double d = static_cast<double>(a[x] - b[x]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(n);
    if (mse <= 1e-15) {
        return 99.0;
    }
    return 10.0 * std::log10(1.0 / mse);
}

double computeSSIM(const cv::Mat& refFloat01, const cv::Mat& testFloat01) {
    validateSameFloatImage(refFloat01, testFloat01);
    const double c1 = 0.01 * 0.01;
    const double c2 = 0.03 * 0.03;

    const int n = refFloat01.rows * refFloat01.cols;
    double meanA = 0.0;
    double meanB = 0.0;
    for (int y = 0; y < refFloat01.rows; ++y) {
        const float* a = refFloat01.ptr<float>(y);
        const float* b = testFloat01.ptr<float>(y);
        for (int x = 0; x < refFloat01.cols; ++x) {
            meanA += a[x];
            meanB += b[x];
        }
    }
    meanA /= n;
    meanB /= n;

    double varA = 0.0;
    double varB = 0.0;
    double covAB = 0.0;
    for (int y = 0; y < refFloat01.rows; ++y) {
        const float* a = refFloat01.ptr<float>(y);
        const float* b = testFloat01.ptr<float>(y);
        for (int x = 0; x < refFloat01.cols; ++x) {
            double da = a[x] - meanA;
            double db = b[x] - meanB;
            varA += da * da;
            varB += db * db;
            covAB += da * db;
        }
    }
    varA /= (n - 1);
    varB /= (n - 1);
    covAB /= (n - 1);

    double num = (2.0 * meanA * meanB + c1) * (2.0 * covAB + c2);
    double den = (meanA * meanA + meanB * meanB + c1) * (varA + varB + c2);
    return num / den;
}

MetricResult computeMetrics(const cv::Mat& refFloat01, const cv::Mat& testFloat01) {
    MetricResult m;
    m.psnr = computePSNR(refFloat01, testFloat01);
    m.ssim = computeSSIM(refFloat01, testFloat01);
    return m;
}
