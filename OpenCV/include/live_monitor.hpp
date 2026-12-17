#pragma once

#include "measurement_filter.hpp"

#include <deque>
#include <fstream>

namespace live {

using Clock = measurement::LiveFilter::Clock;

struct Sample {
    measurement::Reading raw;
    std::optional<measurement::Output> filtered;
    cv::Rect bounds;
    double rmsPx;
};

enum class Gap { Missing, Rejected, SizeMismatch };

struct Frame {
    std::vector<Sample> boards;
    Gap gap = Gap::Missing; // 仅在没有有效测量时使用
};

// 采集时间同时驱动 CSV 和曲线。绘图可以降频，CSV 仍逐帧写入。
class Monitor {
public:
    static constexpr int width = 960, height = 584;
    explicit Monitor(std::filesystem::path directory);
    void start();
    void stop();
    bool recording() const { return csv_.is_open(); }
    bool writeFailed() const { return failed_; }
    const std::filesystem::path& file() const { return file_; }

    void push(const Frame& frame, int frameNumber, Clock::time_point capturedAt);
    cv::Mat render(int sideWidth = 0) const;

private:
    struct Point {
        Clock::time_point time;
        std::optional<Sample> sample;
        bool connected;
    };
    std::deque<Point> history_;
    Gap gap_ = Gap::Missing;
    std::filesystem::path directory_, file_;
    std::ofstream csv_;
    std::optional<Clock::time_point> startTime_;
    Clock::time_point lastFlush_{};
    bool failed_ = false;

    void drawPanel(cv::Mat& canvas, int top, bool height) const;
    void writeFrame(const Frame& frame, int frameNumber, Clock::time_point time, size_t selected);
};

} // namespace live
