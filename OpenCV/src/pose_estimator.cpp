#include "pose_estimator.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <opencv2/opencv.hpp>

namespace pose {
namespace {

cv::Matx33d cameraToLevel(const Settings& s) {
    // 先绕相机光轴横滚，再绕右轴俯仰，最后绕竖直向下的轴偏航。
    const double p = s.pitchDeg * CV_PI / 180.0;
    const double r = s.rollDeg * CV_PI / 180.0;
    const double y = s.yawDeg * CV_PI / 180.0;
    const cv::Matx33d roll(std::cos(r), -std::sin(r), 0,
                           std::sin(r),  std::cos(r), 0,
                           0, 0, 1);
    const cv::Matx33d pitch(1, 0, 0,
                            0, std::cos(p), -std::sin(p),
                            0, std::sin(p),  std::cos(p));
    const cv::Matx33d yaw(std::cos(y), 0, std::sin(y),
                          0, 1, 0,
                          -std::sin(y), 0, std::cos(y));
    return yaw * pitch * roll;
}

bool finite(const cv::Vec3d& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

} // namespace

Settings loadSettings(const std::filesystem::path& file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open pose config " + file.string());
    std::ostringstream data;
    data << input.rdbuf();
    cv::FileStorage yaml(data.str(), cv::FileStorage::READ | cv::FileStorage::MEMORY);
    auto number = [&](const char* name) {
        const auto node = yaml[name];
        if (!(node.isReal() || node.isInt()) || !std::isfinite(node.real()))
            throw std::runtime_error(std::string("Missing or invalid setting: ") + name);
        return node.real();
    };
    Settings s;
    s.widthMm = number("board_width_mm");
    s.heightMm = number("board_height_mm");
    s.pitchDeg = number("pitch_deg");
    s.rollDeg = number("roll_deg");
    if (!yaml["yaw_deg"].empty()) s.yawDeg = number("yaw_deg");
    if (!yaml["max_reprojection_rms_px"].empty()) s.maxRmsPx = number("max_reprojection_rms_px");
    if (s.widthMm <= 0 || s.heightMm <= 0 || s.maxRmsPx <= 0)
        throw std::runtime_error("Board dimensions and RMS limit must be positive");
    if (!yaml["hoop_enabled"].empty()) {
        const double enabled = number("hoop_enabled");
        if (enabled == 1)
            s.hoopOffsetMm = cv::Vec3d(number("hoop_right_mm"), number("hoop_down_mm"), -number("hoop_out_mm"));
        else if (enabled != 0)
            throw std::runtime_error("hoop_enabled must be 0 or 1");
    }
    return s;
}

Estimator::Estimator(const calibration::Parameters& camera, const Settings& settings)
    : camera_(camera), settings_(settings), cameraToLevel_(cameraToLevel(settings)) {
    // 与检测器原图角点 A 左上、B 右上、C 右下、D 左下一一对应。平移向量即板中心。
    const double x = settings.widthMm / 2, y = settings.heightMm / 2;
    model_ = {{-x, -y, 0}, {x, -y, 0}, {x, y, 0}, {-x, y, 0}};
}

std::optional<Estimate> Estimator::estimate(const board::Corners& corners, cv::Size frameSize) const {
    if (frameSize != camera_.imageSize) return {};
    std::vector<cv::Point2d> image;
    for (const auto& p : corners) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.x >= frameSize.width ||
            p.y < 0 || p.y >= frameSize.height) return {};
        image.emplace_back(p);
    }
    if (!cv::isContourConvex(corners) || cv::contourArea(corners, true) <= 0) return {};

    const auto& k = camera_.cameraMatrix;
    const auto& d = camera_.distCoeffs;
    std::vector<cv::Vec3d> rotations, translations;
    cv::solvePnPGeneric(model_, image, k, d, rotations, translations, false, cv::SOLVEPNP_IPPE);

    // 平面解可能有两组。逐个精修，在所有角点都在镜头前、正面可见的解中选像素 RMS 最小者。
    std::optional<Estimate> best;
    for (size_t i = 0; i < rotations.size(); ++i) {
        auto r = rotations[i], t = translations[i];
        if (!finite(r) || !finite(t) || t[2] <= 0) continue;
        cv::solvePnPRefineLM(model_, image, k, d, r, t);
        if (!finite(r) || !finite(t)) continue;
        cv::Matx33d rotation;
        cv::Rodrigues(r, rotation);
        if ((rotation * cv::Vec3d(0, 0, 1)).dot(t) <= 0) continue;
        bool inFront = true;
        for (const auto& p : model_)
            if ((rotation * cv::Vec3d(p) + t)[2] <= 0) inFront = false;
        if (!inFront) continue;

        std::vector<cv::Point2d> projected;
        cv::projectPoints(model_, r, t, k, d, projected);
        const double rms = cv::norm(projected, image, cv::NORM_L2) / std::sqrt(image.size());
        if (!std::isfinite(rms) || rms > settings_.maxRmsPx || (best && rms >= best->rmsPx)) continue;

        // 透视下四点像素均值不一定是物理中心，使用同一位姿和畸变模型投影中心。
        auto position = [&](const cv::Vec3d& local) {
            const auto center = rotation * local + t;
            cv::projectPoints(std::vector<cv::Point3d>{cv::Point3d(local)}, r, t, k, d, projected);
            return Position{center, cameraToLevel_ * center, projected.front()};
        };
        best = Estimate{position({0, 0, 0}), {}, rotation, rms};
        if (settings_.hoopOffsetMm) {
            const auto hoop = position(*settings_.hoopOffsetMm);
            if (hoop.cameraMm[2] > 0) best->hoop = hoop;
        }
    }
    return best;
}

} // namespace pose
