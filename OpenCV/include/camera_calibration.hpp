#pragma once

#include <filesystem>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace calibration {

struct Options {
    int cameraIndex = 0;
    cv::Size pattern{9, 6}; // 内角点列数、行数
    double squareMm = 25;
    std::filesystem::path images;
    std::filesystem::path output;
};

struct Parameters {
    cv::Size imageSize;
    cv::Mat cameraMatrix;
    cv::Mat distCoeffs; // 普通针孔镜头，k1, k2, p1, p2, k3
    double rms = 0;
    int views = 0;
};

// 读取并校验参数。已知当前帧分辨率时，避免误用其他成像模式的内参。
Parameters load(const std::filesystem::path& file, cv::Size expectedSize = {});
void print(const Parameters& params);
int runLive(cv::VideoCapture& camera, const Options& options);
int runOffline(const Options& options);

} // namespace calibration
