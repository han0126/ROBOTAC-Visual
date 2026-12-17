#include "measurement_filter.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace measurement {
namespace {

double seconds(LiveFilter::Clock::duration dt) {
    return std::chrono::duration<double>(dt).count();
}

// 一阶低通按实际采样间隔离散化，不依赖相机标称 FPS。
double gain(double hz, double dt) {
    return -std::expm1(-2.0 * std::numbers::pi * hz * dt);
}

// 读写使用同一张字段表，避免调参保存后遗漏其他配置项。
void fields(auto& s, auto visit) {
    visit("enabled", s.enabled);
    visit("log_raw", s.logRaw);
    visit("min_cutoff_hz", s.minCutoffHz);
    visit("beta", s.beta);
    visit("derivative_cutoff_hz", s.derivativeCutoffHz);
    visit("distance_tolerance_mm", s.distanceToleranceMm);
    visit("height_tolerance_mm", s.heightToleranceMm);
    visit("distance_speed_mm_s", s.distanceSpeedMmS);
    visit("height_speed_mm_s", s.heightSpeedMmS);
    visit("confirm_frames", s.confirmFrames);
    visit("reset_after_ms", s.resetAfterMs);
    visit("match_widths", s.matchWidths);
}

std::string readText(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read filter config " + path.string());
    std::ostringstream data;
    data << input.rdbuf();
    return data.str();
}

Settings parseSettings(const std::string& text) {
    cv::FileStorage yaml(text, cv::FileStorage::READ | cv::FileStorage::MEMORY);
    Settings s;
    fields(s, [&]<typename T>(const char* key, T& field) {
        const auto node = yaml[key];
        if (node.empty()) return;
        if (!(node.isReal() || node.isInt()) || !std::isfinite(node.real()) || node.real() < 0)
            throw std::runtime_error(std::string("Invalid filter value: ") + key);
        const double value = node.real();
        if constexpr (std::is_same_v<T, bool>) {
            if (value != 0 && value != 1)
                throw std::runtime_error(std::string(key) + " must be 0 or 1");
        } else if constexpr (std::is_same_v<T, int>) {
            if (value < 2 || value > 100 || value != std::floor(value))
                throw std::runtime_error("confirm_frames must be an integer from 2 to 100");
        }
        field = static_cast<T>(value);
    });
    if (s.minCutoffHz <= 0 || s.derivativeCutoffHz <= 0 || s.resetAfterMs <= 0 || s.matchWidths <= 0)
        throw std::runtime_error("Cutoffs, reset_after_ms and match_widths must be positive");
    return s;
}

} // namespace

Settings loadSettings(const std::filesystem::path& path) {
    return parseSettings(readText(path));
}

void saveSettings(const std::filesystem::path& path, const Settings& settings) {
    // 只替换平铺 YAML 中的数值，保留用户注释和其他字段。
    const bool exists = std::filesystem::exists(path);
    std::string text = exists ? readText(path) : "%YAML:1.0\n---\n";
    cv::FileStorage original;
    if (exists) original.open(text, cv::FileStorage::READ | cv::FileStorage::MEMORY);
    std::map<std::string, std::string> pending;
    fields(settings, [&](const char* key, double value) {
        if (exists && !original[key].empty() && original[key].real() == value) return;
        char buf[64];
        const auto result = std::to_chars(buf, buf + sizeof(buf), value);
        pending.emplace(key, std::string(buf, result.ptr));
    });
    for (size_t start = 0; start < text.size() && !pending.empty();) {
        const size_t end = text.find('\n', start);
        const auto line = text.substr(start, end - start);
        const auto colon = line.find(':');
        const auto field = pending.find(line.substr(0, line.find_first_of(" :\t")));
        if (colon != std::string::npos && field != pending.end()) {
            const auto pos = line.find_first_not_of(" \t", colon + 1);
            if (pos == std::string::npos) throw std::runtime_error("Unexpected YAML field");
            const auto token = line.substr(pos, line.find_first_of(" \t\r#", pos) - pos);
            text.replace(start + pos, token.size(), field->second);
            pending.erase(field);
        }
        if (end == std::string::npos) break;
        start = text.find('\n', start) + 1;
    }
    if (!pending.empty()) {
        std::string extra;
        for (const auto& [key, value] : pending) extra += key + ": " + value + "\n";
        const auto end = text.find("\n...");
        if (end == std::string::npos) text += "\n" + extra;
        else text.insert(end + 1, extra);
    }
    if (parseSettings(text) != settings) throw std::runtime_error("Filter YAML verification failed");
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    auto tmp = path;
    tmp += "." + std::to_string(LiveFilter::Clock::now().time_since_epoch().count()) + ".tmp";
    std::ofstream out(tmp, std::ios::binary);
    out << text;
    out.close();
    if (!out) throw std::runtime_error("Cannot write filter YAML");
    std::filesystem::rename(tmp, path);
}

void LiveFilter::setSettings(const Settings& settings) {
    // 平滑系数变化时保留速度、历史值和轨迹号；门限变化时重新确认待定跳变。
    if (settings.enabled != settings_.enabled) tracks_.clear();
    if (settings.confirmFrames != settings_.confirmFrames ||
        settings.distanceToleranceMm != settings_.distanceToleranceMm ||
        settings.heightToleranceMm != settings_.heightToleranceMm ||
        settings.distanceSpeedMmS != settings_.distanceSpeedMmS ||
        settings.heightSpeedMmS != settings_.heightSpeedMmS) {
        for (auto& track : tracks_) track.confirmations = 0;
    }
    settings_ = settings;
}

void LiveFilter::beginFrame(Clock::time_point now) {
    now_ = now;
    std::erase_if(tracks_, [&](const Track& t) {
        return now <= t.lastSeen || seconds(now - t.accepted) * 1000 >= settings_.resetAfterMs;
    });
    for (auto& t : tracks_) {
        if (!t.used) t.confirmations = 0; // 漏检打断连续确认
        t.used = false;
    }
}

bool LiveFilter::consistent(Reading a, Reading b, double dt) const {
    return std::abs(a.distanceMm - b.distanceMm) <= settings_.distanceToleranceMm + dt * settings_.distanceSpeedMmS
        && std::abs(a.heightMm - b.heightMm) <= settings_.heightToleranceMm + dt * settings_.heightSpeedMmS;
}

double LiveFilter::smooth(double raw, double previous, double filtered, double& speed, double dt) const {
    // 两个轴独立估速。One Euro 的自适应截止频率随运动加快而提高。
    const double velocity = (raw - previous) / dt;
    speed += gain(settings_.derivativeCutoffHz, dt) * (velocity - speed);
    const double hz = settings_.minCutoffHz + settings_.beta * std::abs(speed) / 1000.;
    return filtered + gain(hz, dt) * (raw - filtered);
}

std::optional<Output> LiveFilter::update(const cv::Rect& box, Reading raw) {
    if (box.empty() || !std::isfinite(raw.distanceMm) || !std::isfinite(raw.heightMm) || raw.distanceMm < 0)
        return {};
    if (!settings_.enabled) return Output{raw, false};

    // 每条轨迹每帧最多使用一次，检测顺序变化时不能把两个篮板的数值混合。
    Track* match = nullptr;
    double nearest = settings_.matchWidths;
    for (auto& t : tracks_) {
        if (t.used) continue;
        const auto offset = (box.tl() + box.br()) - (t.box.tl() + t.box.br());
        const double distance = cv::norm(offset) / (2.0 * t.box.width);
        if (distance <= nearest) {
            nearest = distance;
            match = &t;
        }
    }
    if (!match) {
        tracks_.push_back({nextId_++, box, now_, now_, raw, raw});
        return Output{raw, false, tracks_.back().id};
    }

    auto& t = *match;
    t.used = true;
    const double dt = seconds(now_ - t.accepted);
    const double sinceLast = seconds(now_ - t.lastSeen);
    t.lastSeen = now_;
    // 门限只按相邻观测间隔计算，连续异常不放宽门限。低通则按两次有效测量的间隔更新。
    // 两个读数来自同一个位姿，任一轴异常时，整组样本不进入速度估计或低通。
    if (!consistent(raw, t.raw, sinceLast)) {
        if (!t.confirmations || !consistent(raw, t.candidate, sinceLast)) t.confirmations = 0;
        t.candidate = raw;
        if (++t.confirmations < settings_.confirmFrames) return Output{t.filtered, true, t.id};
        // 连续可信的新位置：立即重置，不拖着旧的平滑值追赶。
        t = {t.id, box, now_, now_, raw, raw};
        return Output{raw, false, t.id};
    }

    t.filtered.distanceMm = smooth(raw.distanceMm, t.raw.distanceMm, t.filtered.distanceMm, t.speed.distanceMm, dt);
    t.filtered.heightMm = smooth(raw.heightMm, t.raw.heightMm, t.filtered.heightMm, t.speed.heightMm, dt);
    t.confirmations = 0;
    t.accepted = now_;
    t.raw = raw;
    t.box = box;
    return Output{t.filtered, false, t.id};
}

} // namespace measurement
