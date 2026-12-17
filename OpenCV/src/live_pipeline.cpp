#include "live_pipeline.hpp"
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#if defined(__linux__) && defined(_OPENMP)
#include <omp.h>
#include <sched.h>
#endif

namespace pipeline {
#if defined(__linux__) && defined(_OPENMP)
static bool pinCore(int core) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(core, &mask);
    return sched_setaffinity(0, sizeof(mask), &mask) == 0;
}
#endif

bool pinInference(int threads) {
#if defined(__linux__) && defined(_OPENMP)
    // 仅在进程原本可用全部四核时绑定。避免越过容器或 taskset 的限制。
    cpu_set_t allowed;
    if (threads < 1 || threads > 4 || sched_getaffinity(0, sizeof(allowed), &allowed)) return false;
    for (int i = 0; i < 4; ++i) if (!CPU_ISSET(i, &allowed)) return false;
    int success = 0;
#pragma omp parallel num_threads(threads) reduction(+:success)
    {
        success += pinCore((omp_get_thread_num() + 1) % 4);
    }
    return success == threads;
#else
    return false;
#endif
}

LatestCamera::LatestCamera(cv::VideoCapture& camera, bool pinCapture)
    : worker([this, &camera, pinCapture] {
#if defined(__linux__) && defined(_OPENMP)
        if (pinCapture && !pinCore(0)) std::cerr << "Warning: camera affinity unavailable\n";
#endif
        capture(camera);
    }) {}

LatestCamera::~LatestCamera() {
    stopping = true;
    worker.join();
}

void LatestCamera::capture(cv::VideoCapture& camera) {
    try {
        int failures = 0;
        while (!stopping) {
            Packet frame;
            const bool grabbed = camera.grab();
            frame.grabbed = Clock::now();
            if (!grabbed || !camera.retrieve(frame.image) || frame.image.empty()) {
                if (++failures >= 30) throw std::runtime_error("Repeated camera capture failures");
                continue;
            }
            failures = 0;
            frame.decoded = Clock::now();
            {
                std::lock_guard lock(mutex);
                if (!pending.image.empty()) frame.skipped = pending.skipped + 1;
                pending = std::move(frame);
            }
            ready.notify_one();
        }
    } catch (...) {
        std::lock_guard lock(mutex);
        error = std::current_exception();
        ready.notify_one();
    }
}

Packet LatestCamera::next() {
    std::unique_lock lock(mutex);
    ready.wait(lock, [&] { return error || !pending.image.empty(); });
    if (error) std::rethrow_exception(error);
    return std::move(pending);
}

void Tracker::seed(cv::Rect roi, const board::Corners& corners, int frames, cv::Size size) {
    resolution = size;
    region = roi;
    last = cv::boundingRect(corners);
    remaining = frames;
}

std::optional<board::Corners> Tracker::update(const cv::Mat& image) {
    if (remaining <= 0 || image.size() != resolution) {
        reset();
        return {};
    }
    const auto corners = board::locate(image, region);
    if (corners) {
        const cv::Rect now = cv::boundingRect(*corners);
        const auto displacement = (now.tl() + now.br() - last.tl() - last.br()) / 2;
        const double ratio = double(now.area()) / last.area();
        if (ratio > 0.7 && ratio < 1.4 && std::abs(displacement.x) < last.width * 0.35
                && std::abs(displacement.y) < last.height * 0.35) {
            const auto moved = region + displacement;
            if ((moved & cv::Rect({}, resolution)) == moved) {
                region = moved;
                last = now;
                --remaining;
                return corners;
            }
        }
    }
    reset();
    return {};
}

void Profile::add(Time start, Time end, Sample sample) {
    if (samples.empty()) first = start;
    last = end;
    samples.push_back(sample);
    if (samples.size() == 120) report();
}

void Profile::report() {
    if (samples.empty()) return;
    const double n = samples.size();
    Sample sum{};
    std::vector<double> latency;
    int hits = 0;
    for (const auto& s : samples) {
        sum.wait += s.wait;
        sum.decode += s.decode;
        sum.queue += s.queue;
        sum.inference += s.inference;
        sum.vision += s.vision;
        sum.output += s.output;
        sum.skipped += s.skipped;
        sum.calls += s.calls;
        hits += s.found;
        latency.push_back(s.latency);
    }
    std::sort(latency.begin(), latency.end());
    std::cout << cv::format("frames=%d fps=%.2f hits=%d skipped=%d calls=%d | ms: wait=%.2f decode=%.2f "
                            "queue=%.2f ncnn=%.2f otherVision=%.2f output=%.2f grabToOutput p50=%.2f p95=%.2f",
                            int(n), n * 1000 / ms(first, last), hits, sum.skipped, sum.calls,
                            sum.wait/n, sum.decode/n, sum.queue/n, sum.inference/n, sum.vision/n,
                            sum.output/n, latency[size_t(std::ceil(.5*n))-1], latency[size_t(std::ceil(.95*n))-1])
              << std::endl;
    samples.clear();
}
}
