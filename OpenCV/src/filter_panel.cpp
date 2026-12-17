#include "filter_panel.hpp"
#include "live_monitor.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>
#include <variant>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace live {
namespace {
using measurement::Settings;
constexpr int left = 20, right = FilterPanel::width - 20;
const cv::Rect toggle{142, 13, 58, 29}, logging{212, 13, 93, 29};
const cv::Rect revert{left, 532, 124, 37}, save{155, 532, 145, 37};
const cv::Scalar ink(245, 242, 228), muted(178, 164, 145), accent(192, 233, 66);
const cv::Scalar orange(88, 162, 255), dark(29, 21, 15), base(82, 65, 51);

struct Slider {
    const char* label;
    int y;
    double low, high, step;
    std::variant<double Settings::*, int Settings::*> field;

    double get(const Settings& s) const {
        return std::visit([&](auto member) -> double { return s.*member; }, field);
    }

    void set(Settings& s, double value) const {
        // 只量化正在操作的参数，不改动其他参数在 YAML 中的精度。
        value = std::clamp(low + std::round((value - low) / step) * step, low, high);
        if (auto member = std::get_if<double Settings::*>(&field))
            s.*(*member) = std::round(value * 100.) / 100.;
        else
            s.*std::get<int Settings::*>(field) = cvRound(value);
    }
};

const Slider sliders[] = {
    {"Min cutoff (Hz)",        109, .1,  10,   .1,  &Settings::minCutoffHz},
    {"Beta",                   145, 0,   40,   .2,  &Settings::beta},
    {"Speed cutoff (Hz)",      181, .1,  10,   .1,  &Settings::derivativeCutoffHz},
    {"Distance margin (mm)",   244, 0,   500,  2,   &Settings::distanceToleranceMm},
    {"Height margin (mm)",     280, 0,   250,  1,   &Settings::heightToleranceMm},
    {"Distance speed (mm/s)",  316, 0,   10000,50,  &Settings::distanceSpeedMmS},
    {"Height speed (mm/s)",    352, 0,   6000, 25,  &Settings::heightSpeedMmS},
    {"Confirm frames",         388, 2,   100,  1,   &Settings::confirmFrames},
    {"Reset after (ms)",       451, 10,  2000, 10,  &Settings::resetAfterMs},
    {"Match widths",           487, .05, 5,    .05, &Settings::matchWidths},
};

void text(cv::Mat& panel, const std::string& str, int x, int y, cv::Scalar color,
          double scale = .46, int thickness = 1) {
    cv::putText(panel, str, {x, y}, cv::FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv::LINE_AA);
}

void button(cv::Mat& panel, cv::Rect box, const std::string& name, bool active) {
    cv::rectangle(panel, box, active ? accent : base, cv::FILLED);
    const auto size = cv::getTextSize(name, cv::FONT_HERSHEY_SIMPLEX, .48, 1, nullptr);
    text(panel, name, box.x + (box.width - size.width) / 2, box.y + (box.height + size.height) / 2,
         active ? dark : ink, .48);
}

} // namespace

FilterPanel::FilterPanel(const Settings& settings, std::filesystem::path path)
    : current_(settings), saved_(settings), path_(std::move(path)) {}

void FilterPanel::draw(cv::Mat& canvas) {
    cv::Mat panel = canvas(cv::Rect(Monitor::width, 0, width, Monitor::height));
    if (!redraw_) {
        cached_.copyTo(panel);
        return;
    }
    panel.setTo(cv::Scalar(43, 32, 24));
    text(panel, "Live filter", left, 34, ink, .63, 2);
    button(panel, toggle, current_.enabled ? "ON" : "OFF", current_.enabled);
    button(panel, logging, "Log raw", current_.logRaw);
    text(panel, "SMOOTHING", left, 73, accent, .44);
    text(panel, "OUTLIER REJECTION", left, 208, accent, .44);
    text(panel, "TRACKING", left, 415, accent, .44);
    for (const auto& s : sliders) {
        const double value = s.get(current_);
        const double ratio = std::clamp((value - s.low) / (s.high - s.low), 0., 1.);
        const int x = left + cvRound(ratio * (right - left));
        const auto color = value == s.get(saved_) ? accent : orange;
        text(panel, s.label, left, s.y - 12, ink);
        const auto number = cv::format("%.5g", value);
        const auto size = cv::getTextSize(number, cv::FONT_HERSHEY_SIMPLEX, .48, 1, nullptr);
        text(panel, number, right - size.width, s.y - 12, color, .48);
        cv::line(panel, {left, s.y}, {right, s.y}, base, 3, cv::LINE_AA);
        cv::line(panel, {left, s.y}, {x, s.y}, color, 3, cv::LINE_AA);
        const bool moving = dragging_ >= 0 && &sliders[dragging_] == &s;
        cv::circle(panel, {x, s.y}, moving ? 8 : 6, color, cv::FILLED, cv::LINE_AA);
    }
    switch (state_) {
    case State::Ready: text(panel, "Drag slider or scroll to adjust", left, 518, muted); break;
    case State::Changed: text(panel, "Unsaved changes", left, 518, orange); break;
    case State::Saved: text(panel, "Saved to YAML", left, 518, accent); break;
    case State::Reverted: text(panel, "Restored saved settings", left, 518, muted); break;
    case State::SaveFailed: text(panel, "Save failed - see console", left, 518, {114, 100, 255}); break;
    }
    button(panel, revert, "Revert  [R]", false);
    button(panel, save, "Save YAML  [W]", true);
    panel.copyTo(cached_);
    redraw_ = false;
}

void FilterPanel::mouse(int event, int x, int y, int flags, void* userdata) {
    static_cast<FilterPanel*>(userdata)->onMouse(event, x - Monitor::width, y, flags);
}

void FilterPanel::cancelDrag() {
    if (dragging_ >= 0) redraw_ = true;
    dragging_ = -1;
    pressed_ = Action::None;
}

void FilterPanel::onMouse(int event, int x, int y, int flags) {
    const cv::Point p(x, y);
    const auto before = current_;
    if (event == cv::EVENT_LBUTTONDOWN) {
        cancelDrag();
        if (toggle.contains(p)) current_.enabled = !current_.enabled;
        else if (logging.contains(p)) current_.logRaw = !current_.logRaw;
        else if (save.contains(p)) pressed_ = Action::Save;
        else if (revert.contains(p)) pressed_ = Action::Revert;
        else if (x >= left - 8 && x <= right + 8) {
            for (int i = 0; i < static_cast<int>(std::size(sliders)); ++i)
                if (std::abs(y - sliders[i].y) <= 9) dragging_ = i;
        }
    }
    if (event == cv::EVENT_MOUSEMOVE && !(flags & cv::EVENT_FLAG_LBUTTON)) cancelDrag();
    if (event == cv::EVENT_MOUSEWHEEL && x >= 0 && x < width) {
        const int delta = cv::getMouseWheelDelta(flags);
        for (const auto& s : sliders) {
            if (y >= s.y - 23 && y <= s.y + 9 && delta)
                s.set(current_, s.get(current_) + (delta > 0 ? s.step : -s.step));
        }
    }
    if (dragging_ >= 0) {
        const auto& s = sliders[dragging_];
        const double fraction = std::clamp(double(x - left) / (right - left), 0., 1.);
        s.set(current_, s.low + fraction * (s.high - s.low));
    }
    if (event == cv::EVENT_LBUTTONUP) {
        if ((pressed_ == Action::Save && save.contains(p)) ||
            (pressed_ == Action::Revert && revert.contains(p))) requested_ = pressed_;
        cancelDrag();
    }
    if (before != current_) {
        state_ = current_ == saved_ ? State::Ready : State::Changed;
        redraw_ = true;
    }
    if (dragging_ >= 0 && event == cv::EVENT_LBUTTONDOWN) redraw_ = true;
}

bool FilterPanel::apply(int key, measurement::LiveFilter& filter) {
    auto action = std::exchange(requested_, Action::None);
    if (key == 'w' || key == 'W') action = Action::Save;
    if (key == 'r' || key == 'R') action = Action::Revert;
    if (action != Action::None) redraw_ = true;
    if (action == Action::Revert) {
        cancelDrag();
        current_ = saved_;
        state_ = State::Reverted;
    }
    const bool changed = current_ != filter.settings();
    if (changed) filter.setSettings(current_);
    if (action == Action::Save) {
        try {
            measurement::saveSettings(path_, current_);
            saved_ = current_;
            state_ = State::Saved;
            std::cout << "Saved filter settings: " << path_ << std::endl;
        } catch (const std::exception& e) {
            state_ = State::SaveFailed;
            std::cerr << "Cannot save filter settings: " << e.what() << '\n';
        }
    }
    return changed || action != Action::None;
}

} // namespace live
