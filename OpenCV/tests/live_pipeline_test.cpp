#include "live_pipeline.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <stdexcept>

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) try {
    check(argc == 2, "Missing fixture");
    const auto frame = cv::imread(argv[1]);
    check(!frame.empty(), "Missing image1");
    const cv::Rect roi(1120, 552, 320, 240);
    const auto corners = board::locate(frame, roi);
    check(corners.has_value(), "Initial location");
    pipeline::Tracker tracker;
    tracker.seed(roi, *corners, 2, frame.size());
    cv::Mat shifted(frame.size(), frame.type(), cv::Scalar::all(0));
    const cv::Point offset(14, 9);
    const cv::Rect source(0, 0, frame.cols - offset.x, frame.rows - offset.y);
    frame(source).copyTo(shifted(source + offset));
    const auto moved = tracker.update(shifted);
    check(moved.has_value(), "Moving target lost");
    for (int i = 0; i < 4; ++i)
        check(cv::norm((*moved)[i] - (*corners)[i] - cv::Point2f(offset)) < 3, "Old corner reused");
    check(tracker.update(shifted).has_value(), "Tracking failed");
    check(!tracker.update(shifted), "Periodic YOLO check skipped");
    tracker.seed(roi, *corners, 4, frame.size());
    check(!tracker.update(cv::Mat::zeros(frame.size(), frame.type())), "Missing board not rejected");
    check(!tracker.update(frame), "Stale region after loss");
    tracker.seed(roi, *corners, 4, frame.size());
    check(!tracker.update(frame(source)), "Resolution change not rejected");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
