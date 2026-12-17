#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace board {

// 原图像素坐标，依次为左上、右上、右下、左下。
using Corners = std::array<cv::Point2f, 4>;

struct Trace {
    std::filesystem::path dir;
    void save(const std::string& name, const cv::Mat& image) const;
};
std::vector<cv::Rect> searchWindows(const cv::Mat& image, const Trace* trace = nullptr);
std::optional<Corners> locate(const cv::Mat& image, const cv::Rect& detection, const Trace* trace = nullptr);
void draw(cv::Mat& image, const Corners& corners);

} // namespace board
