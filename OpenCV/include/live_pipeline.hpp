#pragma once

#include "board_detector.hpp"
#include <opencv2/videoio.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace pipeline {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
inline double ms(Time a, Time b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Packet {
    cv::Mat image;
    Time grabbed, decoded;
    int skipped = 0;
};

// 只有采集线程操作 VideoCapture。槽位满时替换旧帧，不让推理阻塞相机。
class LatestCamera {
public:
    explicit LatestCamera(cv::VideoCapture& camera, bool pinCapture = false);
    ~LatestCamera();
    Packet next();
private:
    void capture(cv::VideoCapture& camera);
    std::atomic<bool> stopping{false};
    std::mutex mutex;
    std::condition_variable ready;
    Packet pending;
    std::exception_ptr error;
    std::thread worker;
};

bool pinInference(int threads);

// 只缓存搜索区域，角点和位姿必须来自当前帧。
class Tracker {
public:
    void reset() { remaining = 0; }
    void seed(cv::Rect roi, const board::Corners& corners, int frames, cv::Size size);
    std::optional<board::Corners> update(const cv::Mat& image);
    cv::Rect box() const { return region; }
private:
    cv::Size resolution;
    cv::Rect region, last;
    int remaining = 0;
};

struct Sample {
    double wait, decode, queue, inference, vision, output, latency;
    int skipped, calls;
    bool found;
};

class Profile {
public:
    void add(Time start, Time end, Sample sample);
    void report();
private:
    Time first, last;
    std::vector<Sample> samples;
};
}
