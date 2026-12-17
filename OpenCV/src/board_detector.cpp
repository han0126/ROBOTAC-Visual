#include "board_detector.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif

namespace board {

void Trace::save(const std::string& name, const cv::Mat& image) const {
    std::filesystem::create_directories(dir);
    std::vector<uchar> bytes;
    if (!cv::imencode(".png", image, bytes)) throw std::runtime_error("Cannot encode " + name);
    std::ofstream file(dir / (name + ".png"), std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    file.close();
    if (!file) throw std::runtime_error("Cannot save " + name);
}

namespace {

using Point = cv::Point2f;
using Points = std::vector<Point>;
using Line = cv::Vec3f; // ax + by + c = 0，法向量已归一化

Line fit(const Points& points) {
    cv::Vec4f v;
    cv::fitLine(points, v, cv::DIST_WELSCH, 0, 0.01, 0.01);
    return {-v[1], v[0], v[1] * v[2] - v[0] * v[3]};
}

bool intersect(const Line& a, const Line& b, Point& p) {
    const Line h = a.cross(b);
    if (std::abs(h[2]) < 0.35f) return false;
    p = {h[0] / h[2], h[1] / h[2]};
    return true;
}

bool valid(const Corners& q, cv::Size size) {
    if (!cv::isContourConvex(q) || cv::contourArea(q, true) < 0.08 * size.area()) return false;
    std::array<double, 4> lengths;
    for (int i = 0; i < 4; ++i) {
        if (q[i].x < 0 || q[i].x >= size.width || q[i].y < 0 || q[i].y >= size.height)
            return false;
        lengths[i] = cv::norm(q[i] - q[(i + 1) % 4]);
    }
    const auto similar = [](double a, double b) { return std::min(a, b) > 0.55 * std::max(a, b); };
    const double aspect = (lengths[0] + lengths[2]) / (lengths[1] + lengths[3]);
    return aspect > 0.75 && aspect < 2.6 && similar(lengths[0], lengths[2])
           && similar(lengths[1], lengths[3]);
}

// 篮圈可能与下边框连通。从两端收集所有暗到亮的跳变，寻找两侧共同支持的深度。
// 深度以拟合的上边为参考，仅用于选点，最终拟合不强制上下边平行。
Points bottomEdge(const cv::Mat1b& mask, const cv::Rect& box, Point tl, Point tr,
                  const Line& leftSide, const Line& rightSide) {
    const float width = tr.x - tl.x;
    if (std::abs(leftSide[0]) < 0.5f || std::abs(rightSide[0]) < 0.5f) return {};
    struct Sample { Point p; float depth; };
    std::vector<Sample> samples;
    for (int y = box.y + box.height * 3 / 5; y < box.br().y && y + 1 < mask.rows; ++y) {
        // 用左右边线在当前行的交点确定采样带，避免相机横滚时采到篮圈。
        const float x0 = -(leftSide[1] * y + leftSide[2]) / leftSide[0];
        const float x1 = -(rightSide[1] * y + rightSide[2]) / rightSide[0];
        if (x1 - x0 < 0.5f * width) continue;
        for (int x = box.x; x < box.br().x; ++x) {
            if (!mask(y, x) || mask(y + 1, x)) continue;
            const float f = (x - x0) / (x1 - x0);
            if (!((f > 0.08f && f < 0.25f) || (f > 0.72f && f < 0.90f))) continue;
            const float topY = tl.y + (x - tl.x) * (tr.y - tl.y) / width;
            samples.push_back({Point(x, y), y - topY});
        }
    }
    std::sort(samples.begin(), samples.end(), [](auto a, auto b) { return a.depth < b.depth; });
    int left = 0, right = 0, best = 0;
    float depth = 0;
    const float mid = (tl.x + tr.x) * 0.5f;
    for (size_t i = 0, j = 0; i < samples.size(); ++i) {
        while (j < samples.size() && samples[j].depth - samples[i].depth < width * 0.045f) {
            ++(samples[j].p.x < mid ? left : right);
            ++j;
        }
        const int support = std::min(left, right);
        if (support > best) {
            best = support;
            depth = (samples[i].depth + samples[j - 1].depth) * 0.5f;
        }
        --(samples[i].p.x < mid ? left : right);
    }
    Points points;
    if (best < width * 0.04f) {
        // 侧视时上下边不平行，左右端深度差可能超过滑窗宽度。
        // 只取两侧采样带各列最下方的跳变，且要求同一条直线在两端均有支持。
        std::vector<int> lowest(mask.cols, -1);
        for (const auto& s : samples) {
            int& y = lowest[cvRound(s.p.x)];
            y = std::max(y, cvRound(s.p.y));
        }
        Points outer;
        for (int x = box.x; x < box.br().x; ++x)
            if (lowest[x] >= 0) outer.emplace_back(x, lowest[x]);
        if (outer.size() < 6) return {};
        const Line line = fit(outer);
        if (std::abs(line[1]) < 0.7f ||
            std::abs(line[0] + line[1] * (tr.y - tl.y) / width) > 0.2f) return {};
        left = right = 0;
        for (auto p : outer) {
            if (std::abs(line[0] * p.x + line[1] * p.y + line[2]) > 2.5f) continue;
            ++(p.x < mid ? left : right);
            points.push_back(p);
        }
        if (std::min(left, right) < width * 0.08f) return {};
        return points;
    }
    for (const auto& s : samples)
        if (std::abs(s.depth - depth) < width * 0.028f) points.push_back(s.p);
    return points;
}

std::optional<Corners> fitBoard(const cv::Mat1b& mask, const cv::Rect& box) {
    Points left, right, top;
    // 避开圆角、挂钩和底部支架，取连通域每行/列的最外侧像素。
    for (int y = box.y + box.height / 4; y < box.y + box.height * 2 / 3; ++y) {
        int l = box.x, r = box.br().x - 1;
        while (l < r && !mask(y, l)) ++l;
        while (r > l && !mask(y, r)) --r;
        if (r - l < box.width * 0.5) continue;
        left.emplace_back(l, y);
        right.emplace_back(r, y);
    }
    for (int x = box.x + box.width / 6; x < box.x + box.width * 7 / 10; ++x) {
        int y = box.y;
        while (y < box.br().y && !mask(y, x)) ++y;
        if (y < box.y + box.height / 3) top.emplace_back(x, y);
    }
    if (left.size() < box.height * 0.2 || top.size() < box.width * 0.25) return {};
    const Line t = fit(top), l = fit(left), r = fit(right);
    Corners q;
    if (!intersect(t, l, q[0]) || !intersect(t, r, q[1]) || q[1].x - q[0].x < 0.5f * box.width)
        return {};
    const auto lower = bottomEdge(mask, box, q[0], q[1], l, r);
    if (lower.size() < 6) return {};
    const Line b = fit(lower);
    if (!intersect(b, r, q[2]) || !intersect(b, l, q[3]) || !valid(q, mask.size())) return {};
    return q;
}

// 在原始分辨率上沿外法线寻找由暗变亮的边界，排除低对比度和遮挡点。
bool refine(const cv::Mat1b& gray, Corners& q, const Trace* trace) {
    std::array<Line, 4> lines;
    cv::Mat support;
    if (trace) cv::cvtColor(gray, support, cv::COLOR_GRAY2BGR);
    for (int i = 0; i < 4; ++i) {
        const Point delta = q[(i + 1) % 4] - q[i];
        const float length = static_cast<float>(cv::norm(delta));
        if (length < 16) return false;
        const Point normal(delta.y / length, -delta.x / length);
        const size_t required = i == 2 ? 15 : 35;
        auto sample = [&](float radius, int minContrast) {
            Points edge;
            for (int j = 1; j < 80; ++j) {
                const float f = j / 80.f;
                if (f < 0.06f || f > 0.94f || (i == 2 && f > 0.32f && f < 0.68f)) continue;
                const Point p = q[i] + f * delta;
                int best = minContrast;
                Point peak;
                for (int k = -2; k <= 2; ++k) {
                    const Point center = p + k * normal;
                    const cv::Point a = center - radius * normal, b = center + radius * normal;
                    const cv::Rect bounds({}, gray.size());
                    if (!bounds.contains(a) || !bounds.contains(b)) continue;
                    const int contrast = gray(b) - gray(a);
                    if (contrast > best) {
                        best = contrast;
                        peak = center;
                    }
                }
                if (best > minContrast) edge.push_back(peak);
            }
            if (trace) {
                auto preview = support.clone();
                for (auto p : edge) cv::circle(preview, p, 1, {0, 255, 0});
                trace->save(cv::format("08_edge%d_r%.0f_n%d", i, radius, int(edge.size())), preview);
            }
            return edge;
        };
        auto edge = sample(1.f, 20);
        if (edge.size() < required) {
            // 模糊边缘的亮度跃迁分散到多个像素。扩大差分跨度，仍只在原边线 ±2 px 内找峰。
            edge = sample(2.f, 10);
            if (edge.size() < required) return false;
            const auto line = fit(edge);
            size_t inliers = 0;
            int first = 0, last = 0;
            for (const auto& p : edge) {
                if (std::abs(line[0] * p.x + line[1] * p.y + line[2]) > 1.5f) continue;
                const float f = (p - q[i]).dot(delta) / (length * length);
                ++inliers;
                if (f < 0.35f) ++first;
                if (f > 0.65f) ++last;
            }
            // 两端都必须存在共线点，避免只靠局部反光或支架拟合整条边。
            if (inliers < required || first < 5 || last < 5) return false;
            lines[i] = line;
        } else {
            lines[i] = fit(edge);
        }
        if (trace) for (auto p : edge) cv::circle(support, p, 1, {0, 255, 0});
    }
    for (int i = 0; i < 4; ++i) {
        if (!intersect(lines[(i + 3) % 4], lines[i], q[i])) return false;
    }
    return valid(q, gray.size());
}

} // namespace

std::vector<cv::Rect> searchWindows(const cv::Mat& image, const Trace* trace) {
    const double scale = std::min(1.0, 960.0 / std::max(image.cols, image.rows));
    cv::Mat small, gray, mask;
    cv::resize(image, small, {}, scale, scale, cv::INTER_AREA);
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray, mask, cv::MORPH_BLACKHAT, cv::getStructuringElement(cv::MORPH_RECT, {17, 17}));
    cv::threshold(mask, mask, 45, 255, cv::THRESH_BINARY);
    if (trace) trace->save("search_blackhat", mask);
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(mask, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> candidates;
    for (size_t i = 0; i < contours.size(); ++i) {
        if (hierarchy[i][3] >= 0 || hierarchy[i][2] < 0) continue;
        const auto box = cv::boundingRect(contours[i]);
        const double ratio = double(box.width) / box.height;
        if (box.width < 24 || box.width > 240 || box.height < 18 || ratio < 0.8 || ratio > 2.8
            || cv::contourArea(contours[i]) < box.area() * 0.4) continue;
        candidates.push_back(box);
    }
    std::sort(candidates.begin(), candidates.end(), [](auto a, auto b) { return a.area() > b.area(); });
    std::vector<cv::Rect> windows;
    for (const auto& box : candidates) {
        const int side = std::min({640, image.cols, image.rows});
        const int x = cvRound((box.x + box.width * 0.5) / scale) - side / 2;
        const int y = cvRound((box.y + box.height * 0.5) / scale) - side / 2;
        cv::Rect window(std::clamp(x, 0, image.cols - side), std::clamp(y, 0, image.rows - side), side, side);
        if (std::none_of(windows.begin(), windows.end(), [&](auto w) {
            return (w & window).area() > 0.8 * window.area();
        })) windows.push_back(window);
        if (windows.size() == 3) break; // 限制每帧额外推理次数
    }
    return windows;
}

std::optional<Corners> locate(const cv::Mat& image, const cv::Rect& detection, const Trace* trace) {
    const cv::Point pad(cvRound(detection.width * 0.2), cvRound(detection.height * 0.2));
    const cv::Rect roi = cv::Rect(detection.tl() - pad, detection.br() + pad) & cv::Rect({}, image.size());
    if (roi.width < 24 || roi.height < 24) return {};
    cv::Mat1b gray, work, binary;
    cv::cvtColor(image(roi), gray, cv::COLOR_BGR2GRAY);
    const double scale = 512.0 / std::max(roi.width, roi.height);
    cv::resize(gray, work, {}, scale, scale, scale > 1 ? cv::INTER_CUBIC : cv::INTER_AREA);
    const auto threshold = cv::threshold(work, binary, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    if (trace) {
        trace->save("03_roi", image(roi));
        trace->save("04_resized", work);
        trace->save(cv::format("05_otsu_%.0f", threshold), binary);
    }
    auto tryMask = [&](const cv::Mat1b& mask, const Trace* stage) -> std::optional<Corners> {
        cv::Mat labels, stats, centroids;
        const int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids);
        int best = 0;
        for (int k = 1; k < count; ++k) {
            const int* s = stats.ptr<int>(k);
            if (s[cv::CC_STAT_WIDTH] < work.cols * 0.35 || s[cv::CC_STAT_HEIGHT] < work.rows * 0.25
                || s[cv::CC_STAT_AREA] > work.total() * 0.55) continue;
            if (!best || s[cv::CC_STAT_AREA] > stats.at<int>(best, cv::CC_STAT_AREA)) best = k;
        }
        if (!best) return {};
        if (stage) stage->save("06_component", labels == best);
        const int* s = stats.ptr<int>(best);
        auto q = fitBoard(labels == best, {s[0], s[1], s[2], s[3]});
        if (!q) return {};
        // resize 按像素中心采样。先逆缩放至原始 ROI，精修后平移回整图。
        for (auto& p : *q) {
            p.x = (p.x + 0.5f) / scale - 0.5f;
            p.y = (p.y + 0.5f) / scale - 0.5f;
        }
        if (stage) {
            auto preview = image(roi).clone();
            draw(preview, *q);
            stage->save("07_fit", preview);
        }
        if (!refine(gray, *q, stage)) return {};
        if (stage) {
            auto preview = image(roi).clone();
            draw(preview, *q);
            stage->save("09_refined", preview);
        }
        for (auto& p : *q) p += Point(roi.tl());
        return q;
    };
    if (auto q = tryMask(binary, trace)) return q;

    // Otsu 容易只保留最暗的支架及部分外框。以 ROI 中位灰度为上限补回弱边。
    cv::Mat1b pixels = work.clone();
    auto mid = pixels.data + pixels.total() / 2;
    std::nth_element(pixels.data, mid, pixels.data + pixels.total());
    if (*mid <= threshold + 4) return {};
    const double relaxed = (threshold + *mid) * 0.5;
    cv::threshold(work, binary, relaxed, 255, cv::THRESH_BINARY_INV);
    cv::morphologyEx(binary, binary, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, {15, 15}));
    std::optional<Trace> retry;
    if (trace) {
        retry = Trace{trace->dir / "retry"};
        retry->save(cv::format("05_closed_%.0f", relaxed), binary);
    }
    return tryMask(binary, retry ? &*retry : nullptr);
}

void draw(cv::Mat& image, const Corners& q) {
    const int thickness = std::clamp(cvRound(std::min(image.cols, image.rows) / 540.), 2, 5);
    for (int i = 0; i < 4; ++i)
        cv::line(image, q[i], q[(i + 1) % 4], {60, 245, 50}, thickness, cv::LINE_AA);
    for (int i = 0; i < 4; ++i) {
        const cv::Point p = q[i];
        const cv::Point label = p + cv::Point(i == 0 || i == 3 ? -25 : 9, i < 2 ? -9 : 23);
        cv::circle(image, p, thickness + 4, {255, 255, 255}, cv::FILLED, cv::LINE_AA);
        cv::circle(image, p, thickness + 2, {30, 35, 255}, cv::FILLED, cv::LINE_AA);
        const std::string id(1, 'A' + i);
        cv::putText(image, id, label, cv::FONT_HERSHEY_SIMPLEX, 0.65, {20, 20, 20}, 4, cv::LINE_AA);
        cv::putText(image, id, label, cv::FONT_HERSHEY_SIMPLEX, 0.65, {255, 255, 255}, 2, cv::LINE_AA);
    }
}

} // namespace board
