#include "filter_panel.hpp"
#include "live_monitor.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <opencv2/highgui.hpp>

using namespace std::chrono_literals;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::string read(const fs::path& path) {
    std::ifstream f(path);
    return {std::istreambuf_iterator<char>(f), {}};
}

int main() try {
    const fs::path dir = "panel-test";
    fs::create_directories(dir);
    const auto path = dir / "custom.yaml";
    const std::string original = "%YAML:1.0\n---\n# keep\nbeta: 8.0  # inline\nother: 77\nmatch_widths: 1.025\n";
    std::ofstream(path) << original;
    const auto initial = measurement::loadSettings(path);
    measurement::LiveFilter filter(initial);
    live::FilterPanel panel(initial, path);
    auto mouse = [&](int event, int x, int y, int flags = 0) {
        live::FilterPanel::mouse(event, live::Monitor::width + x, y, flags, &panel);
    };
    auto click = [&](int x, int y) {
        mouse(cv::EVENT_LBUTTONDOWN, x, y);
        mouse(cv::EVENT_LBUTTONUP, x, y);
        panel.apply(-1, filter);
    };
    const cv::Rect board{20, 50, 120, 60};
    live::Clock::time_point time{};
    filter.beginFrame(time);
    const auto first = filter.update(board, {3100, 650}).value();
    mouse(cv::EVENT_LBUTTONDOWN, 150, 145);
    mouse(cv::EVENT_MOUSEMOVE, 20, 145, cv::EVENT_FLAG_LBUTTON);
    check(panel.apply(-1, filter) && filter.settings().beta == 0, "Drag not applied immediately");
    mouse(cv::EVENT_LBUTTONUP, 20, 145);
    filter.beginFrame(time += 50ms);
    const auto after = filter.update(board, {3130, 650}).value();
    const double expected = 3130 - 30 * std::exp(-2 * CV_PI * 1.2 * .05);
    check(after.trackId == first.trackId && std::abs(after.value.distanceMm - expected) < 1e-6,
          "New gain should apply without losing history");
    check(!panel.apply('s', filter) && read(path) == original, "CSV key saved the filter");
    click(70, 550);
    check(filter.settings() == initial, "Revert failed");
    click(160, 145);
    click(230, 27);
    click(280, 550);
    check(filter.settings().beta == 20 && filter.settings().logRaw, "Toggle or click failed");
    check(measurement::loadSettings(path) == filter.settings(), "Saved YAML did not round-trip");
    check(read(path).find("# inline") != std::string::npos && read(path).find("other: 77") != std::string::npos,
          "Lost unknown fields or comments");
    check(filter.settings().matchWidths == 1.025, "Unchanged parameter rounded");
    mouse(cv::EVENT_MOUSEWHEEL, 100, 145, 120 << 16);
    panel.apply(-1, filter);
    check(filter.settings().beta == 20.2, "Wheel step");
    panel.apply('R', filter);
    check(filter.settings().beta == 20, "Revert should restore last save");
    mouse(cv::EVENT_LBUTTONDOWN, 100, 109);
    mouse(cv::EVENT_LBUTTONUP, 250, 550);
    check(panel.apply('s', filter) && filter.settings().minCutoffHz != initial.minCutoffHz, "Drag");
    check(measurement::loadSettings(path).minCutoffHz == initial.minCutoffHz, "Release over Save wrote YAML");
    for (int y : {109, 145, 181, 244, 280, 316, 352, 388, 451, 487}) click(300, y);
    click(168, 25);
    panel.apply('w', filter);
    const auto high = measurement::loadSettings(path);
    check(!high.enabled && high.minCutoffHz == 10 && high.beta == 40 && high.derivativeCutoffHz == 10 &&
          high.distanceToleranceMm == 500 && high.heightToleranceMm == 250 && high.distanceSpeedMmS == 10000 &&
          high.heightSpeedMmS == 6000 && high.confirmFrames == 100 && high.resetAfterMs == 2000 &&
          high.matchWidths == 5, "Slider bounds");
    click(168, 25);
    filter.beginFrame(time += 20ms);
    check(filter.update(board, {4200, 400})->trackId != first.trackId, "Stale state after toggling");
    cv::Mat canvas(live::Monitor::height, live::Monitor::width + panel.width, CV_8UC3, cv::Scalar::all(0));
    panel.draw(canvas);
    check(cv::norm(canvas.colRange(0, live::Monitor::width)) == 0 && cv::norm(canvas) > 0, "Plot overwritten");
    const auto originalPanel = canvas.clone();
    canvas.setTo(0);
    panel.draw(canvas);
    check(cv::norm(canvas, originalPanel) == 0, "Cached panel differs");
    click(110, 145);
    panel.draw(canvas);
    check(cv::norm(canvas, originalPanel) > 0, "Slider did not refresh panel");
    const std::string previous = read(path);
    auto bad = high;
    bad.confirmFrames = 0;
    bool rejected = false;
    try { measurement::saveSettings(path, bad); } catch (const std::exception&) { rejected = true; }
    check(rejected && read(path) == previous, "Invalid save damaged original");
    const auto fresh = dir / "created" / "filter.yaml";
    measurement::saveSettings(fresh, initial);
    check(measurement::loadSettings(fresh) == initial, "Default file creation failed");
    live::FilterPanel invalid(filter.settings(), path / "bad.yaml");
    invalid.apply('W', filter);
    check(read(path) == previous, "Write failure damaged original");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
