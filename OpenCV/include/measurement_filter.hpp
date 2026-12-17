#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>
#include <opencv2/core.hpp>

namespace measurement {

struct Settings {
    bool enabled = true;
    bool logRaw = false;
    double minCutoffHz = 1.2;
    double beta = 8.0;
    double derivativeCutoffHz = 1.3;
    double distanceToleranceMm = 90, heightToleranceMm = 45;
    double distanceSpeedMmS = 3000, heightSpeedMmS = 1200;
    int confirmFrames = 2;
    double resetAfterMs = 350;
    double matchWidths = 1;
    bool operator==(const Settings&) const = default;
};

Settings loadSettings(const std::filesystem::path& path);
void saveSettings(const std::filesystem::path& path, const Settings& settings);

struct Reading {
    double distanceMm;
    double heightMm;
};

struct Output {
    Reading value;
    bool held;
    std::uint64_t trackId = 0;
};

// 每帧调用一次 beginFrame，每个通过 PnP 校验的篮板调用一次 update。
// 不对丢失的目标生成读数，多个目标按图像位置分别保留历史。
class LiveFilter {
public:
    using Clock = std::chrono::steady_clock;
    explicit LiveFilter(const Settings& settings = {}) : settings_(settings) {}
    const Settings& settings() const { return settings_; }
    void setSettings(const Settings& settings);
    void beginFrame(Clock::time_point now);
    std::optional<Output> update(const cv::Rect& box, Reading raw);
    bool logRaw() const { return settings_.logRaw; }

private:
    struct Track {
        std::uint64_t id;
        cv::Rect box;
        Clock::time_point accepted, lastSeen;
        Reading raw, filtered;
        Reading speed{};
        Reading candidate{};
        int confirmations = 0;
        bool used = true;
    };

    Settings settings_;
    Clock::time_point now_{};
    std::vector<Track> tracks_;
    std::uint64_t nextId_ = 1;

    bool consistent(Reading a, Reading b, double dt) const;
    double smooth(double raw, double previous, double filtered, double& speed, double dt) const;
};

} // namespace measurement
