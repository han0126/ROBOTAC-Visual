#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <arm_yolo26n.h>
#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

namespace {

constexpr float kConfThreshold = 0.25f;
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

struct ResizePadInfo {
    cv::Mat resized;
    float scale = 1.0f;
    float padLeft = 0.0f;
    float padTop = 0.0f;
};

class ArmRuntimeGuard {
public:
    explicit ArmRuntimeGuard(y26_native_runtime* runtime = nullptr) : runtime_(runtime) {}
    ~ArmRuntimeGuard() {
        if (runtime_ != nullptr) {
            y26_native_destroy(runtime_);
        }
    }

    ArmRuntimeGuard(const ArmRuntimeGuard&) = delete;
    ArmRuntimeGuard& operator=(const ArmRuntimeGuard&) = delete;

    y26_native_runtime* get() const { return runtime_; }

private:
    y26_native_runtime* runtime_ = nullptr;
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

bool readFileBytes(const fs::path& filePath, std::vector<uint8_t>& buffer) {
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

fs::path findArmModelPath() {
    const std::vector<fs::path> candidateDirs = {
        fs::path("..") / "model",
        fs::path("model")
    };

    for (const auto& dir : candidateDirs) {
        if (!fs::exists(dir) || !fs::is_directory(dir)) {
            continue;
        }
        const fs::path preferred = dir / "yolo26n-640" / "model.bin";
        if (fs::is_regular_file(preferred)) {
            return preferred;
        }
        const fs::path direct = dir / "model.bin";
        if (fs::is_regular_file(direct)) {
            return direct;
        }
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_directory()) {
                continue;
            }
            const fs::path subModel = entry.path() / "model.bin";
            if (fs::is_regular_file(subModel)) {
                return subModel;
            }
        }
    }
    return {};
}

// Arm 原生预处理函数要求输入有一条边等于 resolution 且另一条边不超过 resolution，
// 因此先按比例缩放到最长边等于 resolution，再交由 y26_native_preprocess_image_no_resize 居中补 114 灰边。
ResizePadInfo resizeForArmPreprocess(const cv::Mat& src, uint32_t resolution) {
    const float target = static_cast<float>(resolution);
    const float scale = std::min(target / static_cast<float>(src.cols),
                                 target / static_cast<float>(src.rows));

    int newW = std::clamp(static_cast<int>(std::round(static_cast<float>(src.cols) * scale)),
                          1, static_cast<int>(resolution));
    int newH = std::clamp(static_cast<int>(std::round(static_cast<float>(src.rows) * scale)),
                          1, static_cast<int>(resolution));
    if (src.cols >= src.rows) {
        newW = static_cast<int>(resolution);
    } else {
        newH = static_cast<int>(resolution);
    }

    cv::Mat resized;
    if (src.cols != newW || src.rows != newH) {
        cv::resize(src, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = src;
    }
    if (!resized.isContinuous()) {
        resized = resized.clone();
    }

    const float padLeft = static_cast<float>((static_cast<int>(resolution) - newW) / 2);
    const float padTop = static_cast<float>((static_cast<int>(resolution) - newH) / 2);
    return {resized, scale, padLeft, padTop};
}

std::vector<Detection> postprocessArmOutput(const std::vector<float>& output,
                                            uint32_t numClasses,
                                            const ResizePadInfo& prep,
                                            const cv::Size& originalSize,
                                            float confThreshold,
                                            float nmsThreshold) {
    const size_t numAttrs = 4 + static_cast<size_t>(numClasses);
    if (numClasses == 0 || output.size() < numAttrs || (output.size() % numAttrs) != 0) {
        return {};
    }

    // 输出张量布局为 [1, 4 + classes, positions]
    const size_t numPositions = output.size() / numAttrs;
    const float* cxPtr = output.data();
    const float* cyPtr = cxPtr + numPositions;
    const float* wPtr = cyPtr + numPositions;
    const float* hPtr = wPtr + numPositions;

    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;

    for (size_t i = 0; i < numPositions; ++i) {
        int bestClassId = 0;
        float bestScore = output[4 * numPositions + i];
        for (uint32_t c = 1; c < numClasses; ++c) {
            const float score = output[(4 + c) * numPositions + i];
            if (score > bestScore) {
                bestScore = score;
                bestClassId = static_cast<int>(c);
            }
        }

        if (bestScore < confThreshold) {
            continue;
        }

        const float cx = cxPtr[i];
        const float cy = cyPtr[i];
        const float w = wPtr[i];
        const float h = hPtr[i];

        const float x1 = std::clamp((cx - w * 0.5f - prep.padLeft) / prep.scale,
                                    0.0f, static_cast<float>(originalSize.width));
        const float y1 = std::clamp((cy - h * 0.5f - prep.padTop) / prep.scale,
                                    0.0f, static_cast<float>(originalSize.height));
        const float x2 = std::clamp((cx + w * 0.5f - prep.padLeft) / prep.scale,
                                    0.0f, static_cast<float>(originalSize.width));
        const float y2 = std::clamp((cy + h * 0.5f - prep.padTop) / prep.scale,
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

std::vector<Detection> detectFrame(y26_native_runtime* runtime,
                                   uint32_t resolution,
                                   uint32_t numClasses,
                                   std::vector<float>& inputBuffer,
                                   std::vector<float>& outputBuffer,
                                   const cv::Mat& frame,
                                   double& inferenceMs) {
    const ResizePadInfo prep = resizeForArmPreprocess(frame, resolution);

    const auto start = std::chrono::steady_clock::now();
    const size_t imageBytes = static_cast<size_t>(prep.resized.rows) * prep.resized.step[0];
    const y26_native_status prepStatus = y26_native_preprocess_image_no_resize(
        prep.resized.data,
        imageBytes,
        static_cast<size_t>(prep.resized.rows),
        static_cast<size_t>(prep.resized.cols),
        prep.resized.step[0],
        Y26_NATIVE_BGR,
        inputBuffer.data(),
        inputBuffer.size() * sizeof(float)
    );
    if (prepStatus != Y26_NATIVE_OK) {
        std::cerr << "Warning: y26_native_preprocess_image_no_resize failed with status "
                  << prepStatus << std::endl;
        inferenceMs = 0.0;
        return {};
    }

    const y26_native_status execStatus = y26_native_execute(
        runtime,
        inputBuffer.data(),
        inputBuffer.size() * sizeof(float),
        outputBuffer.data(),
        outputBuffer.size() * sizeof(float)
    );
    const auto end = std::chrono::steady_clock::now();
    inferenceMs = std::chrono::duration<double, std::milli>(end - start).count();

    if (execStatus != Y26_NATIVE_OK) {
        std::cerr << "Warning: y26_native_execute failed with status " << execStatus << std::endl;
        return {};
    }

    return postprocessArmOutput(outputBuffer, numClasses, prep, frame.size(), kConfThreshold, kNmsThreshold);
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
        labelStream << className << " " << std::fixed << std::setprecision(2) << det.confidence;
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

struct AppOptions {
    int cameraIndex = kDefaultCameraIndex;
    bool showWindow = true;
};

std::atomic<bool> gStopRequested{false};

void handleSignal(int) {
    gStopRequested.store(true);
}

AppOptions parseArgs(int argc, char** argv) {
    AppOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-gui") {
            opts.showWindow = false;
            continue;
        }
        try {
            const int idx = std::stoi(arg);
            if (idx >= 0) {
                opts.cameraIndex = idx;
            }
        } catch (const std::exception&) {
            std::cerr << "Warning: Ignoring unknown argument: " << arg << std::endl;
        }
    }
    return opts;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);
    const AppOptions opts = parseArgs(argc, argv);
    const fs::path modelPath = findArmModelPath();
    if (modelPath.empty()) {
        std::cerr << "Error: Could not find model.bin in ../model or ./model" << std::endl;
        return 1;
    }

    std::vector<uint8_t> modelBytes;
    if (!readFileBytes(modelPath, modelBytes)) {
        std::cerr << "Error: Failed to read model file: " << pathToUtf8(modelPath) << std::endl;
        return 1;
    }

    ArmRuntimeGuard runtimeGuard(y26_native_create(modelBytes.data(), modelBytes.size()));
    y26_native_runtime* runtime = runtimeGuard.get();
    if (runtime == nullptr) {
        std::cerr << "Error: y26_native_create failed for: " << pathToUtf8(modelPath) << std::endl;
        return 1;
    }

    const uint32_t resolution = y26_native_resolution(runtime);
    const uint32_t numClasses = y26_native_class_count(runtime);
    const size_t inputBytes = y26_native_input_bytes(runtime);
    const size_t outputBytes = y26_native_output_bytes(runtime);
    if (resolution == 0 || numClasses == 0 || inputBytes == 0 || outputBytes == 0 ||
        (inputBytes % sizeof(float)) != 0 || (outputBytes % sizeof(float)) != 0) {
        std::cerr << "Error: Invalid runtime metadata queried from model." << std::endl;
        return 1;
    }

    std::vector<float> inputBuffer(inputBytes / sizeof(float));
    std::vector<float> outputBuffer(outputBytes / sizeof(float));

    std::cout << "Loaded Arm YOLO26n model: " << pathToUtf8(fs::absolute(modelPath))
              << " (res=" << resolution << "x" << resolution
              << ", classes=" << numClasses
              << ", graphs=" << y26_native_graphs(runtime)
              << ", arena=" << y26_native_arena_bytes(runtime) << " B)" << std::endl;

    const int cameraIndex = opts.cameraIndex;
#ifdef __linux__
    cv::VideoCapture cap(cameraIndex, cv::CAP_V4L2);
#else
    cv::VideoCapture cap(cameraIndex);
#endif
    if (!cap.isOpened()) {
        std::cerr << "Error: Failed to open camera index " << cameraIndex << std::endl;
        return 1;
    }

    // 像素格式
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    // 分辨率（640x480 刚好匹配 640 模型输入，无需额外缩放且降低传输开销）
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    // 帧率
    cap.set(cv::CAP_PROP_FPS, 30);
    // 缓冲区大小（设为 1 可降低画面延迟，部分后端支持）
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

    std::cout << "Camera " << cameraIndex << " opened ("
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)) << "x"
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT))
              << " @ " << cap.get(cv::CAP_PROP_FPS)
              << " FPS). "
              << (opts.showWindow ? "Press ESC or 'q' to exit." : "Headless mode (--no-gui), press Ctrl+C to exit.")
              << std::endl;

    const std::string windowName = "Arm YOLO26n Camera Detection";
    if (opts.showWindow) {
        cv::namedWindow(windowName, cv::WINDOW_NORMAL);
    }

    std::mutex frameMutex;
    cv::Mat latestFrame;
    uint64_t latestSeq = 0;

    std::thread captureThread([&]() {
        int consecutiveFailures = 0;
        while (!gStopRequested.load()) {
            cv::Mat tmp;
            if (!cap.read(tmp) || tmp.empty()) {
                if (++consecutiveFailures >= kMaxConsecutiveFailures) {
                    std::cerr << "Error: Camera stream ended or failed repeatedly." << std::endl;
                    gStopRequested.store(true);
                    break;
                }
                continue;
            }
            consecutiveFailures = 0;
            {
                std::lock_guard<std::mutex> lock(frameMutex);
                latestFrame = std::move(tmp);
                ++latestSeq;
            }
        }
    });

    bool windowSized = false;
    uint64_t lastSeq = 0;
    auto prevTime = std::chrono::steady_clock::now();
    auto lastStatusLog = prevTime;

    while (!gStopRequested.load()) {
        cv::Mat frame;
        {
            std::lock_guard<std::mutex> lock(frameMutex);
            if (latestSeq != lastSeq && !latestFrame.empty()) {
                frame = latestFrame;
                lastSeq = latestSeq;
            }
        }
        if (frame.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        double inferenceMs = 0.0;
        const std::vector<Detection> detections =
            detectFrame(runtime, resolution, numClasses, inputBuffer, outputBuffer, frame, inferenceMs);

        const auto now = std::chrono::steady_clock::now();
        const double frameMs = std::chrono::duration<double, std::milli>(now - prevTime).count();
        prevTime = now;
        const double fps = frameMs > 0.0 ? (1000.0 / frameMs) : 0.0;

        if (!detections.empty()) {
            std::cout << "Detected " << detections.size() << " object(s) in "
                      << std::fixed << std::setprecision(1) << inferenceMs << " ms"
                      << " (FPS: " << fps << "):" << std::endl;
            for (const auto& det : detections) {
                std::cout << "  - " << getClassName(det.classId)
                          << " conf=" << std::fixed << std::setprecision(3) << det.confidence
                          << " box=[" << det.box.x << ", " << det.box.y << ", "
                          << det.box.width << ", " << det.box.height << "]" << std::endl;
            }
        } else if (!opts.showWindow &&
                   std::chrono::duration<double>(now - lastStatusLog).count() >= 1.0) {
            std::cout << "Inference: " << std::fixed << std::setprecision(1) << inferenceMs
                      << " ms | FPS: " << fps << " | Detections: 0" << std::endl;
            lastStatusLog = now;
        }

        if (opts.showWindow) {
            cv::Mat displayImg = frame.clone();
            drawDetections(displayImg, detections, inferenceMs, fps);

            if (!windowSized) {
                cv::resizeWindow(windowName, std::min(displayImg.cols, 1280), std::min(displayImg.rows, 960));
                windowSized = true;
            }
            cv::imshow(windowName, displayImg);

            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q' ||
                cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) < 1) {
                gStopRequested.store(true);
                break;
            }
        }
    }

    gStopRequested.store(true);
    if (captureThread.joinable()) {
        captureThread.join();
    }
    cap.release();
    if (opts.showWindow) {
        cv::destroyAllWindows();
    }

    return 0;
}
