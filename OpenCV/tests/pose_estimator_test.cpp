#include "pose_estimator.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <opencv2/opencv.hpp>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected, const char* message) {
    // 投影后转到检测器的 float 像素坐标，允许 0.1 mm 的数值误差。
    if (!(std::abs(actual - expected) < 0.1)) {
        std::cerr << "Expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error(message);
    }
}

board::Corners project(const calibration::Parameters& cam, cv::Vec3d r, cv::Vec3d t) {
    const std::vector<cv::Point3d> board = {
        {-200, -125, 0}, {200, -125, 0}, {200, 125, 0}, {-200, 125, 0}
    };
    std::vector<cv::Point2d> pixels;
    cv::projectPoints(board, r, t, cam.cameraMatrix, cam.distCoeffs, pixels);
    return {pixels[0], pixels[1], pixels[2], pixels[3]};
}
} // namespace

int main() try {
    calibration::Parameters cam;
    cam.imageSize = {1920, 1080};
    cam.cameraMatrix = cv::Mat(cv::Matx33d(1500, 0, 960, 0, 1500, 540, 0, 0, 1));
    cam.distCoeffs = cv::Mat::zeros(1, 5, CV_64F);
    const pose::Estimator level(cam, {});
    const auto frontal = project(cam, {}, {0, 0, 3000});
    const auto a = level.estimate(frontal, cam.imageSize).value();
    near(a.board.horizontalMm(), 3000, "frontal range");
    near(a.board.relativeHeightMm(), 0, "frontal height");
    check(!a.hoop, "hoop should be off by default");

    pose::Settings mount;
    mount.pitchDeg = 30;
    const auto b = pose::Estimator(cam, mount).estimate(frontal, cam.imageSize).value();
    near(b.board.relativeHeightMm(), 1500, "positive pitch");
    near(b.board.horizontalMm(), 1500 * std::sqrt(3.), "pitch compensation");

    cam.distCoeffs = cv::Mat(cv::Vec<double, 5>(-0.14, 0.025, 0.002, -0.001, 0.01));
    const auto tilted = project(cam, {0, CV_PI / 6, 0}, {600, -420, 2500});
    const pose::Estimator calibrated(cam, {});
    const auto c = calibrated.estimate(tilted, cam.imageSize).value();
    near(c.board.horizontalMm(), std::hypot(600., 2500.), "lateral offset");
    near(c.board.relativeHeightMm(), 420, "positive relative height");
    near(c.board.rangeMm(), std::hypot(600., 420., 2500.), "slant distance");
    check(c.rmsPx < 0.001, "distortion-aware reprojection");

    mount.rollDeg = 30;
    mount.yawDeg = 45;
    mount.hoopOffsetMm = cv::Vec3d(0, 125, -160);
    const auto e = pose::Estimator(cam, mount).estimate(tilted, cam.imageSize).value();
    const double cos30 = std::sqrt(3.) / 2;
    near(e.board.relativeHeightMm(), 1250 - cos30 * (300 - 420 * cos30), "roll before pitch");
    near(cv::norm(e.board.cameraMm - c.board.cameraMm), 0, "mount and hoop must not shift board");
    const auto hoop = e.hoop.value().cameraMm;
    near(hoop[0], 520, "hoop lateral position");
    near(hoop[1], -295, "hoop vertical position");
    near(hoop[2], 2500 - 160 * cos30, "hoop forward position");

    const auto below = project(cam, {0.15, -0.2, 0.08}, {-200, 300, 2700});
    near(calibrated.estimate(below, cam.imageSize).value().board.relativeHeightMm(), -300, "below camera");
    pose::Settings larger;
    larger.widthMm = 800;
    larger.heightMm = 500;
    near(pose::Estimator(cam, larger).estimate(below, cam.imageSize).value().board.cameraMm[2],
         5400, "board scale");
    check(!calibrated.estimate(below, {1280, 720}), "resolution mismatch");
    auto bad = below;
    bad[1].y += 45;
    check(!calibrated.estimate(bad, cam.imageSize), "bad reprojection");
    bad[1] = bad[0];
    check(!calibrated.estimate(bad, cam.imageSize), "duplicate corner");
    bad[1].x = std::numeric_limits<float>::quiet_NaN();
    check(!calibrated.estimate(bad, cam.imageSize), "non-finite corner");
    std::cout << "Board pose checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
