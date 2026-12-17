#include "live_monitor.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <opencv2/imgproc.hpp>

namespace live {
namespace {
constexpr int kSeconds = 10;
constexpr int kLeft = 96, kRight = 920;
const cv::Scalar ink(245, 242, 228), muted(178, 164, 145), grid(68, 55, 43);
const cv::Scalar rawColor(88, 162, 255), smoothColor(192, 233, 66), alert(114, 100, 255);

void label(cv::Mat& image, const std::string& text, int x, int y,
           cv::Scalar color, double size = .5, int thickness = 1) {
    cv::putText(image, text, {x, y}, cv::FONT_HERSHEY_SIMPLEX, size, color, thickness, cv::LINE_AA);
}

const char* gapName(Gap gap) {
    switch (gap) {
    case Gap::SizeMismatch: return "size_mismatch";
    case Gap::Rejected: return "pnp_rejected";
    default: return "missing";
    }
}

bool sameTarget(const Sample& a, const Sample& b) {
    if (a.filtered && b.filtered) return a.filtered->trackId == b.filtered->trackId;
    // 关闭滤波时没有轨迹号，仅连接图像位置相近的目标。
    return !a.filtered && !b.filtered && (a.bounds & b.bounds).area() > 0;
}

double seconds(Clock::duration dt) {
    return std::chrono::duration<double>(dt).count();
}
} // namespace

Monitor::Monitor(std::filesystem::path directory) : directory_(std::move(directory)) {}

void Monitor::start() {
    if (recording()) return;
    failed_ = false;
    startTime_.reset();
    try {
        std::filesystem::create_directories(directory_);
        const auto now = std::time(nullptr);
        std::ostringstream name;
        name << "board_" << std::put_time(std::localtime(&now), "%Y%m%d_%H%M%S");
        file_ = directory_ / (name.str() + ".csv");
        for (int n = 1; std::filesystem::exists(file_); ++n)
            file_ = directory_ / (name.str() + "_" + std::to_string(n) + ".csv");

        csv_.clear();
        csv_.imbue(std::locale::classic());
        csv_.open(file_, std::ios::out | std::ios::app);
        csv_ << "elapsed_s,frame,board_index,track_id,plotted,status,raw_distance_m,filtered_distance_m,"
                "raw_height_m,filtered_height_m,reprojection_rms_px\n"
             << std::fixed << std::setprecision(6) << std::flush;
        if (!csv_) throw std::runtime_error("Cannot write CSV header");
        std::cout << "Recording CSV: " << file_ << std::endl;
    } catch (const std::exception& e) {
        if (csv_.is_open()) csv_.close();
        failed_ = true;
        std::cerr << "CSV recording unavailable: " << e.what() << '\n';
    }
}

void Monitor::stop() {
    if (!recording()) return;
    csv_.close();
    failed_ = !csv_;
    if (failed_) std::cerr << "CSV write failed: " << file_ << '\n';
    else std::cout << "Saved CSV: " << file_ << std::endl;
}

void Monitor::writeFrame(const Frame& frame, int frameNumber, Clock::time_point time, size_t selected) {
    if (!startTime_) startTime_ = lastFlush_ = time;
    const double t = seconds(time - *startTime_);
    if (frame.boards.empty())
        csv_ << t << ',' << frameNumber << ",,,0," << gapName(frame.gap) << ",,,,,\n";
    for (size_t i = 0; i < frame.boards.size(); ++i) {
        const auto& s = frame.boards[i];
        const auto& f = s.filtered;
        csv_ << t << ',' << frameNumber << ',' << i + 1 << ',';
        if (f) csv_ << f->trackId;
        csv_ << ',' << int(i == selected) << ',' << (!f ? "raw_only" : f->held ? "hold" : "ok")
             << ',' << s.raw.distanceMm / 1000. << ',';
        if (f) csv_ << f->value.distanceMm / 1000.;
        csv_ << ',' << s.raw.heightMm / 1000. << ',';
        if (f) csv_ << f->value.heightMm / 1000.;
        csv_ << ',' << s.rmsPx << '\n';
    }
    if (seconds(time - lastFlush_) >= 1.) {
        csv_.flush();
        lastFlush_ = time;
    }
    if (!csv_) stop();
}

void Monitor::push(const Frame& frame, int frameNumber, Clock::time_point capturedAt) {
    while (!history_.empty() && seconds(capturedAt - history_.front().time) > kSeconds)
        history_.pop_front();
    gap_ = frame.gap;
    Point point{capturedAt, {}, false};
    size_t selected = 0;
    if (!frame.boards.empty()) {
        // 曲线优先跟随上一帧目标。首次出现或目标切换时选最大的有效篮板。
        const auto& boards = frame.boards;
        for (size_t i = 1; i < boards.size(); ++i)
            if (boards[i].bounds.area() > boards[selected].bounds.area()) selected = i;
        if (!history_.empty() && history_.back().sample && seconds(capturedAt - history_.back().time) < .5) {
            const auto& prev = *history_.back().sample;
            for (size_t i = 0; i < boards.size(); ++i) {
                if (!sameTarget(prev, boards[i])) continue;
                selected = i;
                point.connected = true;
                break;
            }
        }
        point.sample = boards[selected];
    }
    history_.push_back(point);
    if (recording()) writeFrame(frame, frameNumber, capturedAt, selected);
}

void Monitor::drawPanel(cv::Mat& canvas, int top, bool height) const {
    const int y0 = top + 48, y1 = y0 + 156;
    const auto value = [height](measurement::Reading r) {
        return (height ? r.heightMm : r.distanceMm) / 1000.;
    };
    const auto& last = history_.back().sample;
    cv::rectangle(canvas, cv::Rect(16, top, width - 32, 226), {43, 32, 24}, cv::FILLED);
    label(canvas, height ? "Relative height  (m)" : "Horizontal distance  (m)", 35, top + 28, ink, .61, 2);
    auto legend = [&](int x, const char* title, cv::Scalar color, std::optional<double> v) {
        cv::line(canvas, {x, top + 22}, {x + 23, top + 22}, color, 2, cv::LINE_AA);
        label(canvas, title, x + 33, top + 28, muted);
        label(canvas, v ? cv::format("%.3f", *v) : "--", x + 111, top + 28, color, .57, 2);
    };
    legend(510, "Raw", rawColor, last ? std::optional(value(last->raw)) : std::nullopt);
    legend(722, "Filtered", smoothColor, last && last->filtered ?
           std::optional(value(last->filtered->value)) : std::nullopt);

    // 两条曲线共享米制纵轴。取整刻度并留出余量，静止时仍可分辨厘米级抖动。
    double low = INFINITY, high = -INFINITY;
    auto include = [&](double v) { low = std::min(low, v); high = std::max(high, v); };
    for (const auto& p : history_) {
        if (!p.sample) continue;
        include(value(p.sample->raw));
        if (p.sample->filtered) include(value(p.sample->filtered->value));
    }
    if (!std::isfinite(low)) {
        label(canvas, "Waiting for measurements", 344, top + 130, muted, .62);
        return;
    }
    const double wanted = std::max(.01, (high - low) / 3.);
    const double base = std::pow(10., std::floor(std::log10(wanted)));
    const double step = base * std::ceil(wanted / base);
    const double middle = std::round((low + high) / (2 * step)) * step;
    for (int i = 0; i <= 4; ++i) {
        const int y = y0 + i * (y1 - y0) / 4;
        const double v = middle + (2 - i) * step;
        cv::line(canvas, {kLeft, y}, {kRight, y}, std::abs(v) < 1e-8 ? muted : grid);
        label(canvas, cv::format("%6.2f", std::abs(v) < 1e-8 ? 0. : v), 23, y + 5, muted, .47);
    }
    for (int i = 0; i <= kSeconds; i += 2) {
        const int x = kRight - i * (kRight - kLeft) / kSeconds;
        cv::line(canvas, {x, y0}, {x, y1}, grid);
    }
    for (bool filtered : {false, true}) {
        const auto color = filtered ? smoothColor : rawColor;
        std::optional<cv::Point> prev;
        for (const auto& p : history_) {
            if (!p.sample || (filtered && !p.sample->filtered)) {
                prev.reset();
                continue;
            }
            const double v = value(filtered ? p.sample->filtered->value : p.sample->raw);
            const double age = seconds(history_.back().time - p.time);
            const int x = kRight - cvRound(age * (kRight - kLeft) / kSeconds);
            const int y = y0 + cvRound((2 + (middle - v) / step) * (y1 - y0) / 4);
            const cv::Point here(x, y);
            if (prev && p.connected) cv::line(canvas, *prev, here, color, filtered ? 2 : 1, cv::LINE_AA);
            else cv::circle(canvas, here, 2, color, cv::FILLED, cv::LINE_AA);
            if (!filtered && p.sample->filtered && p.sample->filtered->held)
                cv::circle(canvas, here, 4, alert, 2, cv::LINE_AA);
            prev = here;
        }
        if (prev) cv::circle(canvas, *prev, 4, color, cv::FILLED, cv::LINE_AA);
    }
}

cv::Mat Monitor::render(int sideWidth) const {
    cv::Mat canvas(height, width + sideWidth, CV_8UC3, cv::Scalar(29, 21, 15));
    label(canvas, "Board measurements", 25, 35, ink, .78, 2);
    if (history_.empty()) return canvas;
    const auto& last = history_.back().sample;
    std::string status;
    if (!last) {
        status = gap_ == Gap::SizeMismatch ? "Resolution mismatch" :
                 gap_ == Gap::Rejected ? "PnP rejected" : "No board";
    } else if (!last->filtered) status = "Raw only";
    else status = "Track " + std::to_string(last->filtered->trackId) +
                  (last->filtered->held ? "   HOLD" : "   LIVE");
    label(canvas, status, 491, 34, last && last->filtered && last->filtered->held ? alert : muted, .56);
    cv::circle(canvas, {803, 28}, 5, recording() || failed_ ? alert : muted, cv::FILLED, cv::LINE_AA);
    label(canvas, failed_ ? "CSV ERROR" : recording() ? "CSV REC" : "CSV OFF", 818, 34, ink, .55, 2);
    drawPanel(canvas, 54, false);
    drawPanel(canvas, 292, true);
    for (int i = 0; i <= kSeconds; i += 2) {
        const int x = kRight - i * (kRight - kLeft) / kSeconds;
        label(canvas, i == 0 ? "Now" : cv::format("-%d s", i), x - 18, 539, muted, .47);
    }
    label(canvas, "S   Start / stop CSV       G   Hide graph", 26, 572, ink, .49);
    cv::circle(canvas, {713, 567}, 4, alert, 2, cv::LINE_AA);
    label(canvas, "Rejected raw sample", 726, 572, muted, .48);
    return canvas;
}

} // namespace live
