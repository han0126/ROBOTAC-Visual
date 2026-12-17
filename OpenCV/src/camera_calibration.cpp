#include "camera_calibration.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

namespace calibration {
namespace {
constexpr int kMinViews = 10;
constexpr int kAutoViews = 30;
using View = std::vector<cv::Point2f>;

std::string timestamp() {
    using namespace std::chrono;
    return std::to_string(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

void validate(const Parameters& p) {
    const auto& k = p.cameraMatrix;
    const auto& d = p.distCoeffs;
    if (p.imageSize.empty() || k.size() != cv::Size(3, 3) || k.type() != CV_64F ||
        d.type() != CV_64F || d.total() != 5 || (d.rows != 1 && d.cols != 1) ||
        !cv::checkRange(k) || !cv::checkRange(d) || !std::isfinite(p.rms) || p.rms < 0 ||
        p.views < 1)
        throw std::runtime_error("Incomplete or invalid pinhole calibration");
    const double fx = k.at<double>(0, 0), fy = k.at<double>(1, 1);
    const double cx = k.at<double>(0, 2), cy = k.at<double>(1, 2);
    if (fx <= 0 || fy <= 0 || cx < 0 || cy < 0 || cx >= p.imageSize.width || cy >= p.imageSize.height ||
        std::abs(k.at<double>(2, 2) - 1) > 1e-8 || std::abs(k.at<double>(2, 0)) > 1e-8 ||
        std::abs(k.at<double>(2, 1)) > 1e-8 || std::abs(k.at<double>(0, 1)) > 1e-8 ||
        std::abs(k.at<double>(1, 0)) > 1e-8)
        throw std::runtime_error("Invalid camera matrix. Check board geometry and vary the angles.");
}

void writeBytes(const fs::path& path, const char* data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(data, static_cast<std::streamsize>(size));
    out.close();
    if (!out) throw std::runtime_error("Cannot write " + path.string());
}

void save(const Parameters& p, const Options& options, const cv::Mat& errors) {
    // 内存模式保留 Windows 非 ASCII 路径支持，临时文件通过回读检查后再替换目标。
    cv::FileStorage yaml("", cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_YAML);
    yaml << "model" << "pinhole" << "image_width" << p.imageSize.width << "image_height" << p.imageSize.height
         << "board_cols" << options.pattern.width << "board_rows" << options.pattern.height
         << "square_size_mm" << options.squareMm << "views" << p.views
         << "camera_matrix" << p.cameraMatrix << "distortion_coefficients" << p.distCoeffs
         << "rms_px" << p.rms << "per_view_rms_px" << errors;
    const auto data = yaml.releaseAndGetString();
    fs::create_directories(options.output.parent_path());
    auto staging = options.output;
    staging += "." + timestamp() + ".tmp";
    writeBytes(staging, data.data(), data.size());
    const auto check = load(staging, p.imageSize);
    if (cv::norm(p.cameraMatrix, check.cameraMatrix, cv::NORM_INF) > 1e-7 ||
        cv::norm(p.distCoeffs, check.distCoeffs, cv::NORM_INF) > 1e-7)
        throw std::runtime_error("Calibration did not round-trip");
    if (fs::exists(options.output)) {
        auto previous = options.output;
        previous.replace_extension(".previous.yaml");
        fs::copy_file(options.output, previous, fs::copy_options::overwrite_existing);
    }
    fs::rename(staging, options.output);
}

struct Samples {
    cv::Size size;
    std::vector<View> views;

    // 预览图仅作提示。所有用于求解的角点都在原始、未绘制的帧上重新检测。
    View detect(const cv::Mat& image, cv::Size pattern) const {
        if (!views.empty() && size != image.size()) throw std::runtime_error("Mixed image sizes");
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        View points;
        // 大面积白底下直方图均衡可能抹掉棋盘对比度，优先使用原始灰度。
        bool found = cv::findChessboardCornersSB(gray, pattern, points);
        if (!found) found = cv::findChessboardCornersSB(gray, pattern, points, cv::CALIB_CB_NORMALIZE_IMAGE);
        if (!found || points.size() != static_cast<size_t>(pattern.area()))
            throw std::runtime_error("Full chessboard not found");
        // 同一棋盘可能以相反顺序返回角点，两个方向都需排重。
        for (const auto& old : views) {
            double forward = 0, backward = 0;
            for (size_t i = 0; i < points.size(); ++i) {
                forward += cv::norm(points[i] - old[i]);
                backward += cv::norm(points[i] - old[old.size() - 1 - i]);
            }
            if (std::min(forward, backward) / points.size() < size.width * 0.01)
                throw std::runtime_error("Similar view. Move or tilt the board");
        }
        return points;
    }

    Parameters solve(const Options& options) const {
        if (views.size() < kMinViews) throw std::runtime_error("Need at least 10 distinct views");
        std::vector<cv::Point3f> grid;
        for (int y = 0; y < options.pattern.height; ++y)
            for (int x = 0; x < options.pattern.width; ++x)
                grid.emplace_back(x * options.squareMm, y * options.squareMm, 0);
        const std::vector<std::vector<cv::Point3f>> world(views.size(), grid);
        Parameters p;
        p.imageSize = size;
        p.views = static_cast<int>(views.size());
        cv::Mat errors;
        std::vector<cv::Mat> rotations, translations;
        p.rms = cv::calibrateCamera(world, views, size, p.cameraMatrix, p.distCoeffs,
                                    rotations, translations, cv::noArray(), cv::noArray(), errors,
                                    0, {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 60, 1e-9});
        validate(p);
        // 只平移棋盘无法可靠地约束焦距，即使重投影误差很小也可能退化。
        std::vector<cv::Vec3d> normals;
        double minCosine = 1;
        for (const auto& rvec : rotations) {
            cv::Matx33d rotation;
            cv::Rodrigues(rvec, rotation);
            const cv::Vec3d normal = rotation * cv::Vec3d(0, 0, 1);
            for (const auto& other : normals)
                minCosine = std::min(minCosine, std::abs(normal.dot(other)));
            normals.push_back(normal);
        }
        if (minCosine > std::cos(5.0 * CV_PI / 180.0))
            throw std::runtime_error("Too little tilt variation. Tilt the board at different angles");
        print(p);
        double worst = 0;
        cv::Point index;
        cv::minMaxLoc(errors, nullptr, &worst, nullptr, &index);
        std::cout << "Worst view #" << index.y + 1 << " RMS " << worst << " px\n";
        if (p.rms > 1.0)
            std::cerr << "Warning: high RMS. Check sharpness and vary the viewing angles.\n";
        save(p, options, errors);
        std::cout << "Saved and verified " << options.output << std::endl;
        return p;
    }
};
} // namespace

Parameters load(const fs::path& file, cv::Size expectedSize) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open calibration file " + file.string());
    std::ostringstream buffer;
    buffer << in.rdbuf();
    cv::FileStorage yaml(buffer.str(), cv::FileStorage::READ | cv::FileStorage::MEMORY);
    if (!yaml.isOpened() || yaml["model"].string() != "pinhole" || yaml["rms_px"].empty())
        throw std::runtime_error("Expected a pinhole calibration YAML");
    Parameters p;
    yaml["image_width"] >> p.imageSize.width;
    yaml["image_height"] >> p.imageSize.height;
    yaml["camera_matrix"] >> p.cameraMatrix;
    yaml["distortion_coefficients"] >> p.distCoeffs;
    yaml["rms_px"] >> p.rms;
    yaml["views"] >> p.views;
    validate(p);
    if (!expectedSize.empty() && expectedSize != p.imageSize)
        throw std::runtime_error("Calibration resolution differs from camera frame");
    return p;
}

void print(const Parameters& p) {
    std::cout << "Resolution " << p.imageSize << ", " << p.views << " views, RMS " << p.rms
              << " px\nK = " << p.cameraMatrix << "\nD (k1,k2,p1,p2,k3) = " << p.distCoeffs << std::endl;
}

int runOffline(const Options& options) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(options.images)) {
        auto ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return std::tolower(c); });
        if (entry.is_regular_file() && (ext == ".jpg" || ext == ".jpeg" || ext == ".png"))
            paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end());
    Samples samples;
    for (const auto& path : paths) {
        std::ifstream file(path, std::ios::binary);
        std::vector<uchar> data((std::istreambuf_iterator<char>(file)), {});
        try {
            if (data.empty()) throw std::runtime_error("Empty or unreadable image");
            const auto image = cv::imdecode(data, cv::IMREAD_COLOR);
            if (image.empty()) throw std::runtime_error("Invalid image");
            auto points = samples.detect(image, options.pattern);
            samples.size = image.size();
            samples.views.push_back(std::move(points));
            std::cout << "Accepted #" << samples.views.size() << " " << path.filename() << '\n';
        } catch (const std::exception& e) {
            std::cerr << "Skipping " << path.filename() << " - " << e.what() << '\n';
        }
    }
    samples.solve(options);
    return 0;
}

int runLive(cv::VideoCapture& camera, const Options& options) {
    const std::string window = "Chessboard calibration";
    cv::namedWindow(window, cv::WINDOW_AUTOSIZE);
    std::optional<Parameters> params;
    Samples samples;
    fs::path session;
    std::string status = "Move the board to different positions and angles";
    bool undistorted = false;
    int failures = 0;
    for (;;) {
        cv::Mat frame;
        if (!camera.read(frame) || frame.empty()) {
            if (++failures >= 30) throw std::runtime_error("Camera stream unavailable");
            continue;
        }
        failures = 0;
        if (frame.channels() == 1) cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);
        if (samples.size.empty()) {
            samples.size = frame.size();
            std::cout << "Camera resolution " << samples.size << std::endl;
            if (fs::exists(options.output)) {
                try {
                    params = load(options.output, samples.size);
                    print(*params);
                    status = "Loaded calibration. U toggles undistortion";
                } catch (const std::exception& e) {
                    std::cerr << "Ignoring existing calibration: " << e.what() << '\n';
                    status = "Previous calibration incompatible. Capture new samples";
                }
            }
        }
        if (samples.size != frame.size()) throw std::runtime_error("Camera resolution changed");
        cv::Mat preview, raw;
        if (undistorted) cv::undistort(frame, raw, params->cameraMatrix, params->distCoeffs);
        else raw = frame;
        const double scale = std::min(1.0, 1100.0 / frame.cols);
        cv::resize(raw, preview, {}, scale, scale, cv::INTER_AREA);
        if (!undistorted) {
            cv::Mat gray;
            cv::cvtColor(preview, gray, cv::COLOR_BGR2GRAY);
            View points;
            if (cv::findChessboardCorners(gray, options.pattern, points,
                  cv::CALIB_CB_FAST_CHECK | cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE))
                cv::drawChessboardCorners(preview, options.pattern, points, true);
        }
        std::ostringstream info;
        info << (undistorted ? "UNDISTORTED" : "RAW") << " | " << options.pattern.width << "x"
             << options.pattern.height << " inner corners | " << options.squareMm << " mm | "
             << samples.views.size() << " views";
        if (params) info << " | RMS " << cv::format("%.3f", params->rms) << " px";
        auto overlay = [&](int y, const std::string& text) {
            cv::putText(preview, text, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.57, {}, 4, cv::LINE_AA);
            cv::putText(preview, text, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.57, {50, 245, 255}, 1, cv::LINE_AA);
        };
        overlay(24, info.str());
        overlay(50, status);
        overlay(preview.rows - 16, "Space: capture   C: solve (10+, auto at 30)   U: undistort   R: reset   Esc: exit");
        cv::imshow(window, preview);
        const int key = cv::waitKey(10);
        if (key == 27 || key == 'q' || key == 'Q' || cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1)
            break;
        try {
            if (key == 'u' || key == 'U') {
                if (!params) throw std::runtime_error("Calibrate before previewing undistortion");
                undistorted = !undistorted;
                status = undistorted ? "U to return to raw capture" : "Raw capture enabled";
            } else if (key == 'r' || key == 'R') {
                samples.views.clear();
                session.clear();
                undistorted = false;
                status = "Samples reset. Saved images and parameters retained";
            } else if (key == ' ' || key == 'c' || key == 'C') {
                if (key == ' ') {
                    if (undistorted) throw std::runtime_error("Press U to return to raw capture");
                    auto points = samples.detect(frame, options.pattern);
                    if (session.empty()) {
                        session = options.output.parent_path() / "calibration_images" / timestamp();
                        fs::create_directories(session);
                        std::cout << "Raw images: " << session << std::endl;
                    }
                    const auto file = session / cv::format("view_%03d.png", int(samples.views.size()) + 1);
                    std::vector<uchar> bytes;
                    if (!cv::imencode(".png", frame, bytes)) throw std::runtime_error("Cannot encode frame");
                    writeBytes(file, reinterpret_cast<const char*>(bytes.data()), bytes.size());
                    samples.views.push_back(std::move(points));
                    status = "Captured. Move or tilt the board";
                    if (samples.views.size() != kAutoViews) continue;
                }
                params = samples.solve(options);
                status = params->rms > 1.0 ? "Saved with high RMS. Review samples" : "Saved. U to check undistortion";
            }
        } catch (const std::exception& e) {
            std::cerr << e.what() << std::endl;
            status = e.what();
        }
    }
    cv::destroyAllWindows();
    return 0;
}

} // namespace calibration
