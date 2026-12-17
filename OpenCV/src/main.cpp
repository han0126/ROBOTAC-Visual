#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <memory>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <net.h>
#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>
#include "board_detector.hpp"
#include "camera_calibration.hpp"
#include "pose_estimator.hpp"
#include "measurement_filter.hpp"
#include "live_monitor.hpp"
#include "live_pipeline.hpp"
#include "filter_panel.hpp"

namespace fs = std::filesystem;

namespace {

constexpr int kInputWidth = 512;
constexpr int kInputHeight = 512;
constexpr float kConfThreshold = 0.7f;
constexpr float kNmsThreshold = 0.45f;
constexpr int kDefaultCameraIndex = 0;
constexpr int kMaxConsecutiveFailures = 30;

const std::vector<std::string> kClassNames = {
    "hoop",
    "frame"
};

const std::vector<cv::Scalar> kClassColors = {
    cv::Scalar(0, 220, 0),     // hoop: green
    cv::Scalar(255, 160, 0)    // frame: blue-orange
};

struct Detection {
    int classId = -1;
    float confidence = 0.0f;
    cv::Rect box;
};

struct LetterboxInfo {
    cv::Mat image;
    float scale = 1.0f;
    float padLeft = 0.0f;
    float padTop = 0.0f;
};

std::string pathToUtf8(const fs::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

std::string getClassName(int classId) {
    if (classId >= 0 && static_cast<size_t>(classId) < kClassNames.size()) {
        return kClassNames[static_cast<size_t>(classId)];
    }
    return "class_" + std::to_string(classId);
}

// 通过二进制流读取文件，避免 Windows 下非 ASCII 路径导致的加载失败
bool readFileBytes(const fs::path& filePath, std::vector<uchar>& buffer) {
    std::ifstream ifs(filePath, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
        return false;
    }
    buffer.resize(static_cast<size_t>(size));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(buffer.data()), size));
}

fs::path findModelDir() {
    for (const auto& root : {fs::current_path(), fs::current_path().parent_path()}) {
        const auto dir = root / "model";
        if (fs::is_regular_file(dir / "model.ncnn.param") &&
            fs::is_regular_file(dir / "model.ncnn.bin")) return dir;
    }
    throw std::runtime_error("Expected model.ncnn.param and model.ncnn.bin together in ./model or ../model");
}

// FILE 接口支持 Windows 宽字符路径，并让 NCNN 在读取时检查权重长度。
void loadModel(ncnn::Net& net, const fs::path& dir) {
    auto openFile = [](const fs::path& path) {
#ifdef _WIN32
        auto* file = _wfopen(path.c_str(), L"rb");
#else
        auto* file = std::fopen(path.c_str(), "rb");
#endif
        if (!file) throw std::runtime_error("Cannot open " + pathToUtf8(path));
        auto closeFile = [](std::FILE* handle) noexcept { std::fclose(handle); };
        return std::unique_ptr<std::FILE, decltype(closeFile)>(file, closeFile);
    };
    const auto param = dir / "model.ncnn.param";
    const auto bin = dir / "model.ncnn.bin";
    if (net.load_param(openFile(param).get()) != 0)
        throw std::runtime_error("NCNN failed to load " + pathToUtf8(param));
    if (net.load_model(openFile(bin).get()) != 0)
        throw std::runtime_error("NCNN failed to load " + pathToUtf8(bin));
}

LetterboxInfo letterbox(const cv::Mat& src, int targetW, int targetH) {
    const float scale = std::min(static_cast<float>(targetW) / static_cast<float>(src.cols),
                                 static_cast<float>(targetH) / static_cast<float>(src.rows));
    const int newW = static_cast<int>(std::round(src.cols * scale));
    const int newH = static_cast<int>(std::round(src.rows * scale));

    const float dw = static_cast<float>(targetW - newW) * 0.5f;
    const float dh = static_cast<float>(targetH - newH) * 0.5f;

    const int top = static_cast<int>(std::round(dh - 0.1f));
    const int bottom = static_cast<int>(std::round(dh + 0.1f));
    const int left = static_cast<int>(std::round(dw - 0.1f));
    const int right = static_cast<int>(std::round(dw + 0.1f));

    cv::Mat resized;
    if (src.cols != newW || src.rows != newH) {
        cv::resize(src, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = src;
    }

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    return {padded, scale, static_cast<float>(left), static_cast<float>(top)};
}

std::vector<Detection> postprocessYolo(const ncnn::Mat& output,
                                       const LetterboxInfo& lb,
                                       const cv::Size& originalSize,
                                       float confThreshold,
                                       float nmsThreshold) {
    // YOLO26n 非端到端导出，out0 为 [6, 5376]，类别分数已经过 Sigmoid。
    if (output.empty() || output.dims != 2 || output.h != 6 ||
        output.elempack != 1 || output.elemsize != sizeof(float)) {
        throw std::runtime_error("Unexpected NCNN out0 shape, expected float [6, N] for hoop/frame");
    }
    const float* centerX = output.row(0);
    const float* centerY = output.row(1);
    const float* widths = output.row(2);
    const float* heights = output.row(3);
    const float* hoop = output.row(4);
    const float* frame = output.row(5);
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;

    for (int i = 0; i < output.w; ++i) {
        const int bestClassId = frame[i] > hoop[i] ? 1 : 0;
        const float bestScore = bestClassId == 0 ? hoop[i] : frame[i];
        if (!(bestScore >= confThreshold)) continue;

        const float cx = centerX[i];
        const float cy = centerY[i];
        const float w = widths[i];
        const float h = heights[i];

        const float x1 = std::clamp((cx - w * 0.5f - lb.padLeft) / lb.scale,
                                    0.0f, static_cast<float>(originalSize.width));
        const float y1 = std::clamp((cy - h * 0.5f - lb.padTop) / lb.scale,
                                    0.0f, static_cast<float>(originalSize.height));
        const float x2 = std::clamp((cx + w * 0.5f - lb.padLeft) / lb.scale,
                                    0.0f, static_cast<float>(originalSize.width));
        const float y2 = std::clamp((cy + h * 0.5f - lb.padTop) / lb.scale,
                                    0.0f, static_cast<float>(originalSize.height));

        const float boxW = x2 - x1;
        const float boxH = y2 - y1;
        if (boxW <= 1.0f || boxH <= 1.0f) {
            continue;
        }

        boxes.emplace_back(x1, y1, boxW, boxH);
        scores.push_back(bestScore);
        classIds.push_back(bestClassId);
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxesBatched(boxes, scores, classIds, confThreshold, nmsThreshold, indices);

    std::vector<Detection> detections;
    detections.reserve(indices.size());
    for (int idx : indices) {
        Detection det;
        det.classId = classIds[idx];
        det.confidence = scores[idx];
        det.box = cv::Rect(static_cast<int>(std::round(boxes[idx].x)),
                           static_cast<int>(std::round(boxes[idx].y)),
                           static_cast<int>(std::round(boxes[idx].width)),
                           static_cast<int>(std::round(boxes[idx].height)));
        detections.push_back(det);
    }
    return detections;
}

std::vector<Detection> detectFrame(const ncnn::Net& net, const cv::Mat& frame, double& inferenceMs,
                                   const board::Trace* trace) {
    const LetterboxInfo lb = letterbox(frame, kInputWidth, kInputHeight);
    auto input = ncnn::Mat::from_pixels(lb.image.data, ncnn::Mat::PIXEL_BGR2RGB,
                                        lb.image.cols, lb.image.rows, static_cast<int>(lb.image.step));
    constexpr float norm[] = {1.f / 255, 1.f / 255, 1.f / 255};
    input.substract_mean_normalize(nullptr, norm);

    const auto start = std::chrono::steady_clock::now();
    auto extractor = net.create_extractor();
    ncnn::Mat output;
    if (extractor.input("in0", input) != 0 || extractor.extract("out0", output) != 0)
        throw std::runtime_error("NCNN inference failed (in0 -> out0)");
    const auto end = std::chrono::steady_clock::now();
    inferenceMs += std::chrono::duration<double, std::milli>(end - start).count();
    auto detections = postprocessYolo(output, lb, frame.size(), kConfThreshold, kNmsThreshold);
    if (trace) {
        trace->save("01_input", lb.image);
        auto preview = frame.clone();
        for (const auto& d : detections) {
            cv::rectangle(preview, d.box, kClassColors[d.classId], 2);
            cv::putText(preview, getClassName(d.classId) + cv::format(" %.3f", d.confidence),
                        d.box.tl(), cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 255}, 2);
        }
        const float* scores = output.row(4);
        trace->save(cv::format("02_yolo_max_%.3f", *std::max_element(scores, scores + output.w)), preview);
    }
    return detections;
}

struct FrameResult {
    std::vector<Detection> detections;
    std::vector<board::Corners> boards;
    cv::Rect nextWindow;
    double inferenceMs = 0;
    int calls = 0;
};

// 每次都在未标注的原图上裁剪。局部 YOLO 框已经撤销 letterbox，只需加窗口偏移。
FrameResult processFrame(const ncnn::Net& net, const cv::Mat& image, cv::Rect previous = {},
                         const board::Trace* trace = nullptr, size_t* retryIndex = nullptr) {
    FrameResult result;
    int attempt = 0;
    const cv::Rect full({}, image.size());
    auto tryWindow = [&](cv::Rect window) {
        ++result.calls;
        std::optional<board::Trace> pass;
        if (trace) pass = board::Trace{trace->dir / cv::format("pass%d_x%d_y%d", attempt++, window.x, window.y)};
        auto detections = detectFrame(net, image(window), result.inferenceMs, pass ? &*pass : nullptr);
        int target = 0;
        for (auto& det : detections) {
            det.box = (det.box + window.tl()) & window;
            if (det.classId != 0 || det.box.empty()) continue;
            std::optional<board::Trace> roi;
            if (pass) roi = board::Trace{pass->dir / ("hoop" + std::to_string(target++))};
            if (auto corners = board::locate(image, det.box, roi ? &*roi : nullptr)) {
                result.boards.push_back(*corners);
                if (window != full && result.nextWindow.empty()) {
                    const auto center = (det.box.tl() + det.box.br()) / 2;
                    result.nextWindow = {
                        std::clamp(center.x - window.width / 2, 0, image.cols - window.width),
                        std::clamp(center.y - window.height / 2, 0, image.rows - window.height),
                        window.width, window.height
                    };
                }
            }
        }
        if (window == full || !result.boards.empty()) result.detections = std::move(detections);
        return !result.boards.empty();
    };

    if (!previous.empty() && (previous & full) == previous) {
        if (tryWindow(previous) || retryIndex) return result;
    }
    if (tryWindow(full)) return result;
    const auto windows = board::searchWindows(image, trace);
    if (retryIndex) {
        // 每帧至多一次前向推理。轮换候选区域，下一帧用新画面尝试，失败后回到全图。
        if (!windows.empty()) result.nextWindow = windows[(*retryIndex)++ % windows.size()];
        return result;
    }
    for (const auto& window : windows) {
        if (window != full && window != previous && tryWindow(window)) break;
    }
    return result;
}

bool onPi5() {
    std::ifstream device("/proc/device-tree/model");
    std::string name;
    return std::getline(device, name) && name.find("Raspberry Pi 5") != std::string::npos;
}

struct DetectionOptions {
    bool test = false;
    bool debugStages = false;
    bool usePnP = true;
    bool useFilter = true;
    bool plot = true;
    bool recordCsv = false;
    bool fast = onPi5();
    bool pin = onPi5();
    bool headless = false;
    bool profile = false;
    bool verbose = false;
    int frames = 0, threads = 0, interval = 5;
    fs::path replay;
    int cameraIndex = kDefaultCameraIndex;
    fs::path calibration;
    fs::path poseConfig;
    fs::path filterConfig;
    fs::path csvDir;
};

DetectionOptions detectionOptions(int argc, char** argv) {
    DetectionOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("Missing value for " + arg);
            return argv[i];
        };
        auto number = [&](int maximum) {
            const auto text = value();
            if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("Invalid value for " + arg);
            const int n = std::stoi(text);
            if (n < 1 || n > maximum) throw std::invalid_argument("Out of range: " + arg);
            return n;
        };
        if (arg == "--test") opt.test = true;
        else if (arg == "--pi-fast") opt.fast = true;
        else if (arg == "--standard") opt.fast = false;
        else if (arg == "--no-affinity") opt.pin = false;
        else if (arg == "--profile") opt.profile = true;
        else if (arg == "--verbose") opt.verbose = true;
        else if (arg == "--headless") opt.headless = true;
        else if (arg == "--frames") opt.frames = number(100000000);
        else if (arg == "--threads") opt.threads = number(64);
        else if (arg == "--detect-every") opt.interval = number(30);
        else if (arg == "--replay") opt.replay = value();
        else if (arg == "--debug-stages") opt.debugStages = true;
        else if (arg == "--no-pnp") opt.usePnP = false;
        else if (arg == "--no-filter") opt.useFilter = false;
        else if (arg == "--no-plot") opt.plot = false;
        else if (arg == "--csv") opt.recordCsv = true;
        else if (arg == "--csv-dir") opt.csvDir = fs::absolute(value());
        else if (arg == "--calibration") opt.calibration = fs::absolute(value());
        else if (arg == "--pose-config") opt.poseConfig = fs::absolute(value());
        else if (arg == "--filter-config") opt.filterConfig = fs::absolute(value());
        else {
            const auto index = arg == "--camera" ? value() : arg;
            if (index.empty() || index.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("Invalid camera index or flag: " + index + ". Run --help for usage.");
            opt.cameraIndex = std::stoi(index);
        }
    }
    if (opt.debugStages && !opt.test) throw std::invalid_argument("--debug-stages requires --test");
    if (!opt.replay.empty() && opt.test) throw std::invalid_argument("--test and --replay are exclusive");
    if (!opt.replay.empty() && !opt.frames) opt.frames = 120;
    if (opt.headless) opt.plot = false;
    if (!opt.fast) opt.interval = 1;
    if (!opt.fast && !opt.profile) opt.verbose = true;
    return opt;
}

std::optional<pose::Estimator> loadEstimator(const DetectionOptions& opt, const fs::path& root) {
    if (!opt.usePnP) return {};
    const auto config = root / "config";
    const auto file = opt.calibration.empty() ? config / "camera.yaml" : opt.calibration;
    const auto settingsFile = opt.poseConfig.empty() ? config / "pose.yaml" : opt.poseConfig;
    try {
        const auto camera = calibration::load(file);
        pose::Settings settings;
        if (!opt.poseConfig.empty() || fs::exists(settingsFile)) settings = pose::loadSettings(settingsFile);
        else std::cerr << "Warning: no pose.yaml, using 400x250 mm board and level camera.\n";
        std::cout << "PnP: " << pathToUtf8(file) << " " << camera.imageSize
                  << ", board " << settings.widthMm << "x" << settings.heightMm << " mm"
                  << ", pitch/roll/yaw " << settings.pitchDeg << "/" << settings.rollDeg
                  << "/" << settings.yawDeg << " deg. D = horizontal, dH = height above camera.\n";
        return pose::Estimator(camera, settings);
    } catch (const std::exception& e) {
        std::cerr << "Warning: PnP skipped. " << e.what() << ". Detection remains enabled.\n";
        return {};
    }
}

fs::path filterPath(const DetectionOptions& opt, const fs::path& root) {
    return opt.filterConfig.empty() ? root / "config" / "filter.yaml" : opt.filterConfig;
}

std::optional<measurement::LiveFilter> loadFilter(const DetectionOptions& opt, const fs::path& root) {
    if (opt.test || !opt.useFilter) return {};
    const auto path = filterPath(opt, root);
    try {
        measurement::Settings settings;
        if (!opt.filterConfig.empty() || fs::exists(path)) settings = measurement::loadSettings(path);
        else std::cerr << "Warning: no filter.yaml, using built-in filter defaults.\n";
        std::cout << "Live board D/dH filter " << (settings.enabled ? "ON" : "OFF") << ": "
                  << settings.minCutoffHz << " Hz, beta " << settings.beta << ". HOLD = outlier rejected.\n"
                  << "Filter panel: W saves to " << pathToUtf8(path) << ", R reverts changes.\n";
        return measurement::LiveFilter(settings);
    } catch (const std::exception& e) {
        std::cerr << "Warning: filter disabled, using raw PnP. " << e.what() << '\n';
        return {};
    }
}

// 滤波仅用于实时篮板 D、dH。原图十字和重投影误差始终对应本帧实际位姿。
void drawPosition(cv::Mat& image, const cv::Rect& bounds, const pose::Position& p, bool hoop, bool log,
                  const std::optional<measurement::Output>& filtered = {}) {
    const bool held = filtered && filtered->held;
    const double distance = filtered ? filtered->value.distanceMm : p.horizontalMm();
    const double height = filtered ? filtered->value.heightMm : p.relativeHeightMm();
    const char* name = hoop ? "Hoop" : (held ? "Board HOLD" : "Board");
    const std::string label = cv::format("%s  D %.2f m  dH %+.2f m", name, distance / 1000., height / 1000.);
    if (log && filtered) std::cout << cv::format("%s  D %.3f m  dH %+.3f m  ", name, distance / 1000., height / 1000.);
    else if (log) std::cout << label << "  ";
    if (log && !held) {
        if (filtered) std::cout << "raw ";
        std::cout << cv::format("range %.3f m  Z %.3f m  ", p.rangeMm() / 1000., p.cameraMm[2] / 1000.);
    }
    const cv::Scalar color = hoop || held ? cv::Scalar(0, 170, 255) : cv::Scalar(255, 245, 30);
    const cv::Point center = p.pixel;
    if (cv::Rect({}, image.size()).contains(center)) {
        cv::drawMarker(image, center, {0, 0, 0}, cv::MARKER_CROSS, 19, 4, cv::LINE_AA);
        cv::drawMarker(image, center, color, cv::MARKER_CROSS, 17, 2, cv::LINE_AA);
    }
    const double scale = std::clamp(image.cols / 2300., 0.45, 1.);
    int baseline = 0;
    const auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, scale, 2, &baseline);
    const int w = size.width + 18, h = size.height + baseline + 14;
    int x = bounds.br().x + 38, y = bounds.y + (bounds.height - h) / 2;
    if (x + w > image.cols) x = bounds.x - w - 38;
    if (x < 0) {
        x = (image.cols - w) / 2;
        y = bounds.br().y + 35;
    }
    x = std::clamp(x, 0, std::max(0, image.cols - w));
    y = std::clamp(y + (hoop ? h + 3 : 0), 0, std::max(0, image.rows - h));
    cv::rectangle(image, {x, y, w, h}, {25, 25, 25}, cv::FILLED);
    cv::putText(image, label, {x + 9, y + size.height + 7}, cv::FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv::LINE_AA);
}

struct BoardDisplay {
    std::optional<pose::Estimator> estimator;
    std::set<std::pair<int, int>> warnedSizes;
    std::optional<measurement::LiveFilter> filter;
    bool verbose = true;
    bool render = true;

    live::Frame draw(cv::Mat& image, const std::vector<board::Corners>& boards, bool test,
                     live::Clock::time_point capturedAt = live::Clock::now()) {
        live::Frame measurements;
        const bool filtering = !test && filter && filter->settings().enabled;
        if (filtering) filter->beginFrame(capturedAt);
        const bool mismatch = estimator && image.size() != estimator->imageSize();
        if (mismatch) measurements.gap = live::Gap::SizeMismatch;
        else if (!boards.empty()) measurements.gap = live::Gap::Rejected;
        if (mismatch && warnedSizes.emplace(image.cols, image.rows).second)
            std::cerr << "Warning: PnP skipped for " << image.size() << ", calibration is "
                      << estimator->imageSize() << ". Use a matching camera mode.\n";
        for (const auto& corners : boards) {
            if (render) board::draw(image, corners);
            if (test) {
                for (size_t i = 0; i < corners.size(); ++i)
                    std::cout << char('A' + i) << std::fixed << std::setprecision(1) << corners[i] << ' ';
            }
            if (!estimator || mismatch) continue;
            try {
                const auto result = estimator->estimate(corners, image.size());
                if (!result) {
                    if (verbose) std::cout << "PnP rejected (geometry or reprojection error) ";
                } else {
                    const auto bounds = cv::boundingRect(corners);
                    const measurement::Reading raw{result->board.horizontalMm(), result->board.relativeHeightMm()};
                    std::optional<measurement::Output> filtered;
                    if (filtering) {
                        filtered = filter->update(bounds, raw);
                        if (!filtered) continue;
                        if (verbose && filter->logRaw())
                            std::cout << cv::format("raw D %.3f m  dH %+.3f m  ", raw.distanceMm / 1000., raw.heightMm / 1000.);
                    }
                    if (!test) measurements.boards.push_back({raw, filtered, bounds, result->rmsPx});
                    if (render || verbose) {
                        drawPosition(image, bounds, result->board, false, verbose, filtered);
                        if (result->hoop) drawPosition(image, bounds, *result->hoop, true, verbose);
                    }
                    if (verbose) std::cout << cv::format("RMS %.2f px  ", result->rmsPx);
                }
                if (!test && verbose) std::cout << '\n';
            } catch (const cv::Exception& e) {
                std::cerr << "Warning: skipping this pose: " << e.what() << '\n';
            }
        }
        return measurements;
    }
};

int runTests(const ncnn::Net& net, const fs::path& root, BoardDisplay& display, bool debugStages) {
    const auto input = root / "test";
    const auto output = root / "results";
    std::vector<fs::path> paths;
    if (fs::is_directory(input)) {
        for (const auto& entry : fs::directory_iterator(input)) {
            auto ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (entry.is_regular_file() && (ext == ".jpg" || ext == ".jpeg" || ext == ".png"))
                paths.push_back(entry.path());
        }
    }
    if (paths.empty()) {
        std::cerr << "No test images in " << pathToUtf8(input) << '\n';
        return 1;
    }
    std::sort(paths.begin(), paths.end());
    fs::create_directories(output);
    fs::path stages;
    if (debugStages) {
        stages = output / "stages";
        // 单独保存每次调试，避免上次成功的图片混入本次失败的记录。
        for (int n = 2; !fs::create_directory(stages); ++n)
            stages = output / ("stages_" + std::to_string(n));
        std::cout << "Debug stages: " << pathToUtf8(stages) << '\n';
    }
    size_t passed = 0;
    for (const auto& path : paths) {
        std::cout << pathToUtf8(path.filename()) << ": ";
        std::vector<uchar> bytes;
        cv::Mat image;
        if (readFileBytes(path, bytes)) image = cv::imdecode(bytes, cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Cannot decode image\n";
            continue;
        }
        std::optional<board::Trace> trace;
        if (debugStages) trace = board::Trace{stages / path.stem()};
        const auto result = processFrame(net, image, {}, trace ? &*trace : nullptr);
        if (result.boards.empty()) {
            std::cout << "No valid backboard\n";
            continue;
        }
        display.draw(image, result.boards, true);
        if (trace) trace->save("10_result", image);
        auto dest = output / path.stem();
        dest += "_board.png";
        if (!cv::imencode(".png", image, bytes)) {
            std::cerr << "Cannot encode result\n";
            continue;
        }
        std::ofstream file(dest, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        file.close();
        if (!file) {
            std::cerr << "Cannot save " << pathToUtf8(dest) << '\n';
            continue;
        }
        std::cout << "-> " << pathToUtf8(dest) << '\n';
        ++passed;
    }
    std::cout << "Backboards found and saved: " << passed << "/" << paths.size() << '\n';
    return passed == paths.size() ? 0 : 1;
}

void drawDetections(cv::Mat& image,
                    const std::vector<Detection>& detections,
                    double inferenceMs,
                    double fps) {
    const int thickness = std::max(2, static_cast<int>(std::round(std::min(image.cols, image.rows) / 300.0)));
    const double fontScale = std::max(0.55, std::min(image.cols, image.rows) / 900.0);

    for (const auto& det : detections) {
        const cv::Scalar color = kClassColors[static_cast<size_t>(det.classId) % kClassColors.size()];
        cv::rectangle(image, det.box, color, thickness);

        const std::string className = getClassName(det.classId);

        std::ostringstream labelStream;
        labelStream << className;
        if (det.confidence < 0) labelStream << " TRACK";
        else labelStream << " " << std::fixed << std::setprecision(2) << det.confidence;
        const std::string label = labelStream.str();

        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fontScale, 2, &baseline);
        const int labelTop = std::max(0, det.box.y - textSize.height - baseline - 6);
        const int labelLeft = std::max(0, det.box.x);
        const int labelRight = std::min(image.cols, labelLeft + textSize.width + 8);
        const int labelBottom = std::min(image.rows, labelTop + textSize.height + baseline + 6);

        cv::rectangle(image, cv::Point(labelLeft, labelTop), cv::Point(labelRight, labelBottom), color, cv::FILLED);
        cv::putText(image, label, cv::Point(labelLeft + 4, labelBottom - baseline - 3),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    }

    std::ostringstream infoStream;
    infoStream << "Detections: " << detections.size()
               << " | Inference: " << std::fixed << std::setprecision(1) << inferenceMs << " ms"
               << " | FPS: " << std::fixed << std::setprecision(1) << fps;
    cv::putText(image, infoStream.str(), cv::Point(12, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
}

// 标定和实时检测共用采集配置，标定时以实际收到的帧尺寸为准。
void openCamera(cv::VideoCapture& cap, int index, bool fast = false) {
#ifdef __linux__
    cap.open(index, cv::CAP_V4L2);
#else
    cap.open(index);
#endif
    if (!cap.isOpened()) throw std::runtime_error("Cannot open camera " + std::to_string(index));
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    cap.set(cv::CAP_PROP_FPS, 30);
    cap.set(cv::CAP_PROP_BUFFERSIZE, fast ? 2 : 1);
}

fs::path calibrationFile() {
    for (const auto& root : {fs::current_path(), fs::current_path().parent_path()}) {
        if (fs::exists(root / "CMakeLists.txt") || fs::is_directory(root / "model"))
            return root / "config" / "camera.yaml";
    }
    return fs::absolute("config/camera.yaml");
}

int runCalibration(int argc, char** argv) {
    calibration::Options opt;
    opt.output = calibrationFile();
    for (int i = 2; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--images") opt.images = fs::absolute(value);
        else if (key == "--output") opt.output = fs::absolute(value);
        else {
            size_t used = 0;
            if (key == "--camera") opt.cameraIndex = std::stoi(value, &used);
            else if (key == "--cols") opt.pattern.width = std::stoi(value, &used);
            else if (key == "--rows") opt.pattern.height = std::stoi(value, &used);
            else if (key == "--square-mm") opt.squareMm = std::stod(value, &used);
            else throw std::invalid_argument("Unknown calibration option " + key);
            if (used != value.size()) throw std::invalid_argument("Invalid value for " + key);
        }
    }
    if (opt.cameraIndex < 0 || opt.pattern.width < 3 || opt.pattern.height < 3 ||
        opt.pattern.width > 100 || opt.pattern.height > 100 ||
        !std::isfinite(opt.squareMm) || opt.squareMm <= 0)
        throw std::invalid_argument("Check camera index, inner corner counts and square size (mm)");
    if (opt.output.extension() != ".yaml" && opt.output.extension() != ".yml")
        throw std::invalid_argument("Calibration output must be a .yaml or .yml file");
    std::cout << "Inner corners " << opt.pattern << ", square " << opt.squareMm
              << " mm, output " << pathToUtf8(opt.output) << std::endl;
    if (!opt.images.empty()) return calibration::runOffline(opt);
    cv::VideoCapture cap;
    openCamera(cap, opt.cameraIndex);
    return calibration::runLive(cap, opt);
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--help" || mode == "-h") {
        std::cout << "OpenCV [camera-index | --camera N | --test [--debug-stages]] [--calibration file.yaml | --no-pnp]\n"
                     "       [--pose-config config/pose.yaml] (default calibration: config/camera.yaml)\n"
                     "       [--filter-config config/filter.yaml | --no-filter] (live board D/dH only)\n"
                     "       [--no-plot] [--csv] [--csv-dir results/csv] (camera only)\n"
                     "Live: --pi-fast (automatic on Pi 5) [--detect-every 1..30] | --standard\n"
                     "      --threads N --no-affinity --profile --headless --frames N --verbose --replay image.jpg\n"
                     "Live: G toggles graph, S starts/stops a new CSV recording.\n"
                     "Graph: drag sliders or scroll; W saves filter YAML, R reverts unsaved changes.\n"
                     "OpenCV --show-calibration [file.yaml]\n"
                     "OpenCV --calibrate [--camera 0 | --images folder] [--cols 9] [--rows 6]\n"
                     "                   [--square-mm 25] [--output config/camera.yaml]\n"
                     "Space: capture, C: calibrate and save (10+ views, automatic at 30), "
                     "U: undistort, R: reset samples, Esc: quit\n";
        return 0;
    }
    if (mode == "--calibrate") return runCalibration(argc, argv);
    if (mode == "--show-calibration") {
        const auto file = argc > 2 ? fs::absolute(argv[2]) : calibrationFile();
        std::cout << "Reading " << pathToUtf8(file) << std::endl;
        calibration::print(calibration::load(file));
        return 0;
    }
    const auto options = detectionOptions(argc, argv);
    const auto modelDir = findModelDir();
    ncnn::Net net;
    if (options.fast && !options.test) {
        cv::setNumThreads(1);
        // 采集及 MJPEG 解码占用一个核心。静态回放可用全部四核。
        net.opt.num_threads = options.replay.empty() ? 3 : 4;
        net.opt.openmp_blocktime = 0;
    }
    if (options.threads) net.opt.num_threads = options.threads;
    const bool pinned = options.fast && options.pin && !options.test && options.replay.empty()
                     && pipeline::pinInference(net.opt.num_threads);
    loadModel(net, modelDir);
    std::cout << "Loaded NCNN model: " << pathToUtf8(modelDir) << std::endl;

    const auto root = modelDir.parent_path();
    BoardDisplay display{loadEstimator(options, root), {}, {}};
    if (options.test) return runTests(net, root, display, options.debugStages);
    display.verbose = options.verbose;
    display.render = !options.headless;
    if (display.estimator) display.filter = loadFilter(options, root);

    const int cameraIndex = options.cameraIndex;
    cv::VideoCapture cap;
    std::optional<pipeline::LatestCamera> latest;
    cv::Mat replay;
    if (options.replay.empty()) {
        openCamera(cap, cameraIndex, options.fast);
        std::cout << "Camera " << cameraIndex << " opened ("
                  << cap.get(cv::CAP_PROP_FRAME_WIDTH) << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT)
                  << ", buffers=" << cap.get(cv::CAP_PROP_BUFFERSIZE) << ")\n";
        if (options.fast) latest.emplace(cap, pinned);
    } else {
        std::vector<uchar> bytes;
        if (!readFileBytes(options.replay, bytes) || (replay = cv::imdecode(bytes, cv::IMREAD_COLOR)).empty())
            throw std::runtime_error("Cannot read replay image");
        std::cout << "Repeated still image, no camera: " << replay.size() << '\n';
    }
    std::cout << (options.fast ? "Pi fast" : "Standard") << ", NCNN threads=" << net.opt.num_threads
              << (pinned ? " (pinned)" : "")
              << ", detect every " << options.interval << " frame(s)\n";

    const std::string windowName = "YOLO Camera Detection";
    if (!options.headless) cv::namedWindow(windowName, cv::WINDOW_NORMAL);
    const std::string plotName = "Board measurements";
    live::Monitor monitor(options.csvDir.empty() ? root / "results" / "csv" : options.csvDir);
    std::optional<live::FilterPanel> panel;
    if (display.filter) panel.emplace(display.filter->settings(), filterPath(options, root));
    const int panelWidth = panel ? live::FilterPanel::width : 0;
    bool showPlot = options.plot && display.estimator.has_value();
    bool plotOpen = false;
    auto nextPlot = live::Clock::time_point::min();
    if (display.estimator) {
        std::cout << "G: toggle graph, S: start/stop CSV recording.\n";
        if (options.recordCsv) monitor.start();
    } else if (options.recordCsv) {
        std::cerr << "Warning: CSV requires calibrated PnP. No recording started.\n";
    }

    bool windowSized = false;
    int consecutiveFailures = 0;
    cv::Rect previousWindow;
    int frameNumber = 0;
    auto prevTime = std::chrono::steady_clock::now();

    pipeline::Tracker tracker;
    pipeline::Profile profile;
    size_t retryIndex = 0;
    while (!options.frames || frameNumber < options.frames) {
        const auto start = live::Clock::now();
        pipeline::Packet packet;
        auto& frame = packet.image;
        if (latest) packet = latest->next();
        else if (!replay.empty()) {
            if (display.render || display.verbose) replay.copyTo(frame);
            else frame = replay;
            packet.grabbed = packet.decoded = live::Clock::now();
        } else if (cap.grab()) {
            packet.grabbed = live::Clock::now();
            if (!cap.retrieve(frame)) frame.release();
            packet.decoded = live::Clock::now();
        }
        if (frame.empty()) {
            if (++consecutiveFailures >= kMaxConsecutiveFailures) {
                std::cerr << "Error: Camera stream ended or failed repeatedly." << std::endl;
                break;
            }
            continue;
        }
        consecutiveFailures = 0;
        const auto capturedAt = packet.decoded;
        const auto processing = live::Clock::now();

        // 局部跟踪失败立即重新搜索，定期全图重检防止长期锁定错误目标。
        if (frameNumber++ % 20 == 0) {
            previousWindow = {};
            tracker.reset();
        }
        FrameResult result;
        if (const auto tracked = tracker.update(frame)) {
            result.boards.push_back(*tracked);
            result.detections.push_back({0, -1.f, tracker.box()});
        } else {
            result = processFrame(net, frame, previousWindow, nullptr, options.fast ? &retryIndex : nullptr);
            previousWindow = result.nextWindow;
            if (options.interval > 1 && result.detections.size() == 1 && result.boards.size() == 1)
                tracker.seed(result.detections.front().box, result.boards.front(), options.interval - 1, frame.size());
        }
        const auto& detections = result.detections;
        const double inferenceMs = result.inferenceMs;

        const auto now = std::chrono::steady_clock::now();
        const double frameMs = std::chrono::duration<double, std::milli>(now - prevTime).count();
        prevTime = now;
        const double fps = frameMs > 0.0 ? (1000.0 / frameMs) : 0.0;

        if (options.verbose && !detections.empty() && result.calls) {
            std::cout << "Detected " << detections.size() << " object(s) in "
                      << std::fixed << std::setprecision(1) << inferenceMs << " ms:" << std::endl;
            for (const auto& det : detections) {
                std::cout << "  - " << getClassName(det.classId)
                          << " conf=" << std::fixed << std::setprecision(3) << det.confidence
                          << " box=[" << det.box.x << ", " << det.box.y << ", "
                          << det.box.width << ", " << det.box.height << "]" << std::endl;
            }
        }

        if (!options.headless) drawDetections(frame, detections, inferenceMs, fps);
        const auto readings = display.draw(frame, result.boards, false, capturedAt);
        if (display.estimator) {
            monitor.push(readings, frameNumber, capturedAt);
            if (!options.headless && (monitor.recording() || monitor.writeFailed())) {
                cv::putText(frame, monitor.recording() ? "CSV REC" : "CSV ERROR", {12, 62},
                            cv::FONT_HERSHEY_SIMPLEX, .75, {40, 70, 255}, 2, cv::LINE_AA);
            }
            if (showPlot && !plotOpen) {
                cv::namedWindow(plotName, cv::WINDOW_NORMAL);
                cv::resizeWindow(plotName, live::Monitor::width + panelWidth, live::Monitor::height);
                if (panel) cv::setMouseCallback(plotName, live::FilterPanel::mouse, &*panel);
                plotOpen = true;
                nextPlot = capturedAt;
            }
            if (showPlot && capturedAt >= nextPlot) {
                auto graph = monitor.render(panelWidth);
                if (panel) panel->draw(graph);
                cv::imshow(plotName, graph);
                nextPlot = capturedAt + std::chrono::milliseconds(50);
            }
        }

        if (!options.headless && !windowSized) {
            cv::resizeWindow(windowName, std::min(frame.cols, 1280), std::min(frame.rows, 960));
            windowSized = true;
        }
        if (!options.headless) cv::imshow(windowName, frame);
        const int key = options.headless ? -1 : cv::waitKey(1);
        if (options.profile) {
            const auto end = live::Clock::now();
            using pipeline::ms;
            profile.add(start, end, {ms(start, processing), ms(packet.grabbed, capturedAt),
                ms(capturedAt, processing), inferenceMs, ms(processing, now) - inferenceMs,
                ms(now, end), ms(packet.grabbed, end), packet.skipped, result.calls, !result.boards.empty()});
        }
        if (options.headless) continue;
        if (key == 27 || key == 'q' || key == 'Q') {
            break;
        }
        if (cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) < 1) {
            break;
        }
        if (plotOpen && cv::getWindowProperty(plotName, cv::WND_PROP_VISIBLE) < 1) {
            showPlot = plotOpen = false;
            if (panel) panel->cancelDrag();
        }
        if (plotOpen && panel && panel->apply(key, *display.filter))
            nextPlot = live::Clock::time_point::min();
        if (key == 'g' || key == 'G' || key == 's' || key == 'S') {
            if (!display.estimator) {
                std::cerr << "Graph and CSV require calibrated PnP.\n";
            } else if (key == 'g' || key == 'G') {
                showPlot = !showPlot;
                if (!showPlot && plotOpen) {
                    if (panel) panel->cancelDrag();
                    cv::destroyWindow(plotName);
                    plotOpen = false;
                }
            } else if (monitor.recording()) monitor.stop();
            else monitor.start();
        }
    }

    if (options.profile) profile.report();
    monitor.stop();
    latest.reset();
    cap.release();
    if (!options.headless) cv::destroyAllWindows();

    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
}
