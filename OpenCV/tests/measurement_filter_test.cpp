#include "measurement_filter.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using namespace std::chrono_literals;
using measurement::LiveFilter;
using measurement::Reading;
const cv::Rect board{100, 80, 120, 90};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Replay {
    LiveFilter filter;
    LiveFilter::Clock::time_point time{};

    measurement::Output next(Reading sample, std::chrono::microseconds dt = 33333us) {
        time += dt;
        filter.beginFrame(time);
        return filter.update(board, sample).value();
    }
};

void noise() {
    Replay replay;
    std::mt19937 rng(42);
    std::normal_distribution<double> jitter(0, 1);
    double dRaw = 0, hRaw = 0, dFiltered = 0, hFiltered = 0;
    constexpr int n = 600;
    for (int i = 0; i < n + 30; ++i) {
        const double d = 20 * jitter(rng), h = 8 * jitter(rng);
        const auto out = replay.next({4000 + d, 800 + h});
        check(!out.held, "Normal noise rejected");
        if (i < 30) continue;
        dRaw += d * d;
        hRaw += h * h;
        dFiltered += std::pow(out.value.distanceMm - 4000, 2);
        hFiltered += std::pow(out.value.heightMm - 800, 2);
    }
    std::cout << "Static RMS (mm), raw -> filtered: D " << std::sqrt(dRaw/n) << " -> "
              << std::sqrt(dFiltered/n) << ", dH " << std::sqrt(hRaw/n) << " -> "
              << std::sqrt(hFiltered/n) << '\n';
    check(dFiltered < 0.40 * dRaw && hFiltered < 0.40 * hRaw, "Insufficient noise reduction");
}

void motion() {
    for (const auto dt : {16667us, 33333us, 66667us}) {
        Replay replay;
        for (int i = 0; i < 10; ++i) replay.next({3000, -200}, dt);
        const double seconds = std::chrono::duration<double>(dt).count();
        double lagD = 0, lagH = 0;
        for (int i = 1; i <= 60; ++i) {
            const Reading raw{3000 + i * seconds * 1000, -200 + i * seconds * 500};
            const auto out = replay.next(raw, dt);
            check(!out.held, "Motion rejected");
            lagD = raw.distanceMm - out.value.distanceMm; // 1000 mm/s = 1 mm/ms
            lagH = (raw.heightMm - out.value.heightMm) * 2;
            check(lagD >= 0 && lagH >= 0 && lagD < 80 && lagH < 100, "Excessive lag during motion");
        }
        std::cout << std::round(1/seconds) << " FPS steady ramp equivalent lag (ms): D "
                  << lagD << ", dH " << lagH << '\n';
        check(lagD < 20 && lagH < 35, "Excessive steady lag");
    }
}

void outliers() {
    Replay replay;
    check(replay.next({4000, 500}).value.distanceMm == 4000, "Startup delay");
    const auto spike = replay.next({5000, 520});
    check(spike.held && spike.value.distanceMm == 4000 && spike.value.heightMm == 500, "Distance spike");
    const auto back = replay.next({4000, 500});
    check(!back.held && back.value.distanceMm == 4000, "Rejected sample leaked into filter");
    for (double d : {4250., 3750., 4250., 3750.})
        check(replay.next({d, 500}).held, "Alternating spikes widened the gate");
    check(!replay.next({4000, 500}).held, "Clean sample should resume immediately");
    check(replay.next({3990, -200}).held, "Height spike");
    check(replay.next({2800, 510}).held, "Inconsistent second jump");
    const auto step = replay.next({2790, 510});
    check(!step.held && step.value.distanceMm == 2790, "Confirmed step should immediately reinitialize");
    check(replay.next({5500, 510}).held, "Expected pending jump");
    replay.filter.beginFrame(replay.time += 33ms); // 整帧漏检
    check(replay.next({5500, 510}).held, "Missing frame must interrupt confirmation");
    const auto recovered = replay.next({6000, -400}, 500ms);
    check(!recovered.held && recovered.value.heightMm == -400, "Expired track reused");
    replay.filter.beginFrame(replay.time += 33ms);
    check(!replay.filter.update(board, {std::numeric_limits<double>::quiet_NaN(), 0}), "Non-finite sample");
}

void association() {
    LiveFilter filter;
    const cv::Rect other{800, 80, 90, 60};
    filter.beginFrame({});
    filter.update(board, {2000, 350});
    filter.update(other, {5700, -100});
    filter.beginFrame(LiveFilter::Clock::time_point{} + 33ms);
    const auto b = filter.update(other, {5710, -110}).value();
    const auto a = filter.update(board, {2020, 355}).value();
    check(!a.held && !b.held && a.value.distanceMm < 2020 && b.value.distanceMm > 5700,
          "Tracks mixed when detection order changed");
    filter.beginFrame(LiveFilter::Clock::time_point{} + 66ms);
    const auto c = filter.update({450, 80, 120, 90}, {3600, 40}).value();
    check(!c.held && c.value.distanceMm == 3600, "New target inherited old track");
}

void configuration() {
    measurement::Settings settings;
    settings.enabled = false;
    Replay bypass{LiveFilter(settings)};
    bypass.next({4000, 300});
    const auto raw = bypass.next({8500, 500});
    check(!raw.held && raw.value.distanceMm == 8500, "Bypass changed raw value");
    settings.enabled = true;
    settings.confirmFrames = 3;
    Replay three{LiveFilter(settings)};
    three.next({3000, 0});
    check(three.next({3250, 0}).held && three.next({3250, 0}).held && !three.next({3250, 0}).held,
          "Custom confirmation count");
    settings.beta = 0;
    Replay fixed{LiveFilter(settings)};
    fixed.next({4000, 100});
    const auto out = fixed.next({4020, 100}, 50ms);
    check(std::abs(out.value.distanceMm - (4020 - 20 * std::exp(-2 * CV_PI * 1.2 * 0.05))) < 1e-6,
          "Wrong time scaling");
}
} // namespace

int main() try {
    noise();
    motion();
    outliers();
    association();
    configuration();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
