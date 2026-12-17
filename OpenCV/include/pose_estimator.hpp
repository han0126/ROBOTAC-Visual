#pragma once

#include "board_detector.hpp"
#include "camera_calibration.hpp"

#include <cmath>
#include <filesystem>
#include <optional>
#include <vector>

namespace pose {

struct Settings {
    double widthMm = 400, heightMm = 250;
    double pitchDeg = 0, rollDeg = 0, yawDeg = 0;
    double maxRmsPx = 3;
    // 以板中心为原点，X 向右，Y 向下，Z 指向板后方。
    std::optional<cv::Vec3d> hoopOffsetMm;
};

Settings loadSettings(const std::filesystem::path& file);

struct Position {
    cv::Vec3d cameraMm; // 光心为原点，右、下、前
    cv::Vec3d levelMm;  // 原点不变，已补偿安装角，Y 竖直向下
    cv::Point2d pixel;

    double horizontalMm() const { return std::hypot(levelMm[0], levelMm[2]); }
    double relativeHeightMm() const { return -levelMm[1]; }
    double rangeMm() const { return cv::norm(cameraMm); }
};

struct Estimate {
    Position board;
    std::optional<Position> hoop;
    cv::Matx33d boardToCamera;
    double rmsPx;
};

class Estimator {
public:
    Estimator(const calibration::Parameters& camera, const Settings& settings);
    cv::Size imageSize() const { return camera_.imageSize; }
    std::optional<Estimate> estimate(const board::Corners& corners, cv::Size frameSize) const;

private:
    calibration::Parameters camera_;
    Settings settings_;
    std::vector<cv::Point3d> model_;
    cv::Matx33d cameraToLevel_;
};

} // namespace pose
