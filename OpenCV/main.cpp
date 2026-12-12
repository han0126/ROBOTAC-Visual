#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

namespace {

constexpr int kInputWidth = 512;
constexpr int kInputHeight = 512;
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

fs::path findModelPath() {
    const std::vector<fs::path> candidateDirs = {
        fs::path("..") / "model",
        fs::path("model")
    };

    for (const auto& dir : candidateDirs) {
        if (!fs::exists(dir) || !fs::is_directory(dir)) {
            continue;
        }
        const fs::path preferred = dir / "best.onnx";
        if (fs::exists(preferred) && fs::is_regular_file(preferred)) {
            return preferred;
        }
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (ext == ".onnx") {
                return entry.path();
            }
        }
    }
    return {};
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

std::vector<Detection> postprocessYolov8(const cv::Mat& rawOutput,
                                         const LetterboxInfo& lb,
                                         const cv::Size& originalSize,
                                         float confThreshold,
                                         float nmsThreshold) {
    if (rawOutput.empty() || rawOutput.dims < 2 || rawOutput.dims > 3) {
        return {};
    }

    // Ultralytics YOLOv8 检测输出通常为 [1, 4 + num_classes, num_anchors]
    cv::Mat output2d;
    if (rawOutput.dims == 3) {
        if (rawOutput.size[0] != 1) {
            return {};
        }
        const cv::Mat rawCont = rawOutput.isContinuous() ? rawOutput : rawOutput.clone();
        output2d = rawCont.reshape(1, rawCont.size[1]);
    } else {
        output2d = rawOutput;
    }

    if (output2d.type() != CV_32F) {
        output2d.convertTo(output2d, CV_32F);
    }
    if (output2d.rows < output2d.cols) {
        cv::Mat transposed;
        cv::transpose(output2d, transposed);
        output2d = transposed;
    }
    if (!output2d.isContinuous()) {
        output2d = output2d.clone();
    }

    if (output2d.cols <= 4) {
        return {};
    }

    const int numClasses = output2d.cols - 4;
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;

    for (int i = 0; i < output2d.rows; ++i) {
        const float* row = output2d.ptr<float>(i);
        const float* classScores = row + 4;

        int bestClassId = 0;
        float bestScore = classScores[0];
        for (int c = 1; c < numClasses; ++c) {
            if (classScores[c] > bestScore) {
                bestScore = classScores[c];
                bestClassId = c;
            }
        }

        if (bestScore < confThreshold) {
            continue;
        }

        const float cx = row[0];
        const float cy = row[1];
        const float w = row[2];
        const float h = row[3];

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

std::vector<Detection> detectFrame(cv::dnn::Net& net, const cv::Mat& frame, double& inferenceMs) {
    const LetterboxInfo lb = letterbox(frame, kInputWidth, kInputHeight);
    cv::Mat blob = cv::dnn::blobFromImage(lb.image, 1.0 / 255.0,
                                          cv::Size(kInputWidth, kInputHeight),
                                          cv::Scalar(), true, false, CV_32F);

    const auto start = std::chrono::steady_clock::now();
    net.setInput(blob);
    std::vector<cv::Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());
    const auto end = std::chrono::steady_clock::now();
    inferenceMs = std::chrono::duration<double, std::milli>(end - start).count();

    if (outputs.empty()) {
        return {};
    }
    return postprocessYolov8(outputs[0], lb, frame.size(), kConfThreshold, kNmsThreshold);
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

int parseCameraIndex(int argc, char** argv) {
    if (argc <= 1) {
        return kDefaultCameraIndex;
    }
    try {
        const int idx = std::stoi(argv[1]);
        return idx >= 0 ? idx : kDefaultCameraIndex;
    } catch (const std::exception&) {
        return kDefaultCameraIndex;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path modelPath = findModelPath();
    if (modelPath.empty()) {
        std::cerr << "Error: Could not find .onnx model in ../model or ./model" << std::endl;
        return 1;
    }

    std::vector<uchar> modelBuffer;
    if (!readFileBytes(modelPath, modelBuffer)) {
        std::cerr << "Error: Failed to read model file: " << pathToUtf8(modelPath) << std::endl;
        return 1;
    }

    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelBuffer);
    if (net.empty()) {
        std::cerr << "Error: Failed to load ONNX network from: " << pathToUtf8(modelPath) << std::endl;
        return 1;
    }
#if CV_VERSION_MAJOR < 5
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
#endif

    std::cout << "Loaded model: " << pathToUtf8(fs::absolute(modelPath)) << std::endl;

    const int cameraIndex = parseCameraIndex(argc, argv);
#ifdef __linux__
    cv::VideoCapture cap(cameraIndex, cv::CAP_V4L2);
#else
    cv::VideoCapture cap(cameraIndex);
#endif
    if (!cap.isOpened()) {
        std::cerr << "Error: Failed to open camera index " << cameraIndex << std::endl;
        return 1;
    }

    std::cout << "Camera " << cameraIndex << " opened ("
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)) << "x"
              << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT))
              << "). Press ESC or 'q' to exit." << std::endl;

    const std::string windowName = "YOLO Camera Detection";
    cv::namedWindow(windowName, cv::WINDOW_NORMAL);

    bool windowSized = false;
    int consecutiveFailures = 0;
    auto prevTime = std::chrono::steady_clock::now();

    // 像素格式
    // USB 摄像头在高分辨率/高帧率下通常需要 MJPG，否则默认 YUYV 带宽不足会掉帧
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    // cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('Y', 'U', 'Y', 'V')); // 无损格式

    // 分辨率
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1920);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 1080);
    // 3840x2160 2592x1944 2048x1536 1920x1080

    // 帧率
    cap.set(cv::CAP_PROP_FPS, 30);

    // 缓冲区大小（设为 1 可降低画面延迟，部分后端支持）
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

    while (true) {
        cv::Mat frame;
        if (!cap.read(frame) || frame.empty()) {
            if (++consecutiveFailures >= kMaxConsecutiveFailures) {
                std::cerr << "Error: Camera stream ended or failed repeatedly." << std::endl;
                break;
            }
            continue;
        }
        consecutiveFailures = 0;

        double inferenceMs = 0.0;
        const std::vector<Detection> detections = detectFrame(net, frame, inferenceMs);

        const auto now = std::chrono::steady_clock::now();
        const double frameMs = std::chrono::duration<double, std::milli>(now - prevTime).count();
        prevTime = now;
        const double fps = frameMs > 0.0 ? (1000.0 / frameMs) : 0.0;

        if (!detections.empty()) {
            std::cout << "Detected " << detections.size() << " object(s) in "
                      << std::fixed << std::setprecision(1) << inferenceMs << " ms:" << std::endl;
            for (const auto& det : detections) {
                std::cout << "  - " << getClassName(det.classId)
                          << " conf=" << std::fixed << std::setprecision(3) << det.confidence
                          << " box=[" << det.box.x << ", " << det.box.y << ", "
                          << det.box.width << ", " << det.box.height << "]" << std::endl;
            }
        }

        drawDetections(frame, detections, inferenceMs, fps);

        if (!windowSized) {
            cv::resizeWindow(windowName, std::min(frame.cols, 1280), std::min(frame.rows, 960));
            windowSized = true;
        }
        cv::imshow(windowName, frame);

        const int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') {
            break;
        }
        if (cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) < 1) {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}
