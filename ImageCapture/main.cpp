#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <string>
#include <vector>
#include <cstdlib>
#include <algorithm>

namespace fs = std::filesystem;


// ==================== 参数设置 ====================

// 摄像头编号
const int CAMERA_ID = 0;

// 图像采集分辨率
const int CAPTURE_WIDTH = 1920;
const int CAPTURE_HEIGHT = 1080;

// 图片保存路径（请根据实际情况修改）
const std::string SAVE_PATH =
    "/home/pi/workspace/Images";

// 图片文件名前缀
const std::string FILE_PREFIX = "image";

// JPG 图片质量
const int JPEG_QUALITY = 95;

// 界面预览分辨率
const int PREVIEW_WIDTH = 800;
const int PREVIEW_HEIGHT = 450;

// 底部操作区域高度
const int PANEL_HEIGHT = 150;

// 窗口名称
const std::string WINDOW_NAME =
    "OpenCV Camera Capture";

// =================================================


// 全局变量
bool captureRequested = false;
bool exitRequested = false;

int captureCount = 0;
int imageIndex = 1;

std::string statusText = "Camera Ready";

// 采集按钮区域
const cv::Rect captureButton(
    50, PREVIEW_HEIGHT + 45, 320, 50
);

// 退出按钮区域
const cv::Rect exitButton(
    430, PREVIEW_HEIGHT + 45, 320, 50
);


// ================= 鼠标回调函数 =================

void mouseCallback(
    int event,
    int x,
    int y,
    int flags,
    void* userdata)
{
    // 只处理鼠标左键按下事件
    if (event != cv::EVENT_LBUTTONDOWN)
    {
        return;
    }

    cv::Point point(x, y);

    // 判断是否点击采集按钮
    if (captureButton.contains(point))
    {
        captureRequested = true;
    }

    // 判断是否点击退出按钮
    if (exitButton.contains(point))
    {
        exitRequested = true;
    }
}


// ================= 生成时间戳 =================

std::string getTimestamp()
{
    auto now = std::chrono::system_clock::now();

    auto milliseconds =
        std::chrono::duration_cast<
            std::chrono::milliseconds>(
                now.time_since_epoch()
            ).count() % 1000;

    std::time_t timeNow =
        std::chrono::system_clock::to_time_t(now);

    std::tm timeInfo{};

    localtime_r(&timeNow, &timeInfo);

    std::ostringstream oss;

    oss << std::put_time(
        &timeInfo, "%Y%m%d_%H%M%S"
    );

    oss << "_"
        << std::setw(3)
        << std::setfill('0')
        << milliseconds;

    return oss.str();
}


// ================= 保存图片 =================


void saveImage(const cv::Mat& frame)
{
    if (frame.empty())
    {
        statusText = "Capture Failed: Empty Frame";
        return;
    }

    try
    {
        // 自动创建保存目录
        fs::create_directories(SAVE_PATH);

        // 生成图片文件路径
        fs::path filepath =
            fs::path(SAVE_PATH) /
            (FILE_PREFIX +
             std::to_string(imageIndex) + ".jpg");

        // 如果文件已经存在，则递增序号
        // 防止重新运行程序时覆盖之前的图片
        while (fs::exists(filepath))
        {
            imageIndex++;

            filepath =
                fs::path(SAVE_PATH) /
                (FILE_PREFIX +
                 std::to_string(imageIndex) + ".jpg");
        }

        // 设置 JPG 图片质量
        std::vector<int> params = {
            cv::IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY
        };

        // 保存原始分辨率图像
        bool success = cv::imwrite(
            filepath.string(),
            frame,
            params
        );

        if (success)
        {
            // 保存成功后，更新序号和采集数量
            imageIndex++;
            captureCount++;

            statusText =
                "Saved: " +
                filepath.filename().string();

            std::cout
                << "==========================\n"
                << "图片采集成功\n"
                << "图片名称: "
                << filepath.filename().string() << "\n"
                << "图像分辨率: "
                << frame.cols << " x "
                << frame.rows << "\n"
                << "保存路径: "
                << filepath.string() << "\n"
                << "采集数量: "
                << captureCount << std::endl;
        }
        else
        {
            statusText = "Image Save Failed";
            std::cerr << "图片保存失败" << std::endl;
        }
    }
    catch (const std::exception& e)
    {
        statusText = "Save Error";

        std::cerr
            << "保存失败: "
            << e.what()
            << std::endl;
    }
}


// ================= 绘制按钮 =================

void drawButton(
    cv::Mat& canvas,
    const cv::Rect& rect,
    const std::string& text,
    const cv::Scalar& color)
{
    // 绘制按钮背景
    cv::rectangle(
        canvas,
        rect,
        color,
        cv::FILLED
    );

    // 绘制按钮边框
    cv::rectangle(
        canvas,
        rect,
        cv::Scalar(220, 220, 220),
        1
    );

    int baseline = 0;

    double fontScale = 0.8;

    int thickness = 2;

    // 计算文字尺寸
    cv::Size textSize = cv::getTextSize(
        text,
        cv::FONT_HERSHEY_SIMPLEX,
        fontScale,
        thickness,
        &baseline
    );

    // 计算文字居中位置
    cv::Point textPoint(
        rect.x + (rect.width - textSize.width) / 2,
        rect.y + (rect.height + textSize.height) / 2
    );

    // 绘制按钮文字
    cv::putText(
        canvas,
        text,
        textPoint,
        cv::FONT_HERSHEY_SIMPLEX,
        fontScale,
        cv::Scalar(255, 255, 255),
        thickness,
        cv::LINE_AA
    );
}


// ================= 绘制操作界面 =================

cv::Mat createInterface(const cv::Mat& frame)
{
    // 创建完整界面画布
    cv::Mat canvas(
        PREVIEW_HEIGHT + PANEL_HEIGHT,
        PREVIEW_WIDTH,
        CV_8UC3,
        cv::Scalar(35, 35, 35)
    );

    // 计算等比例缩放系数
    double scale = std::min(
        static_cast<double>(PREVIEW_WIDTH) /
            frame.cols,

        static_cast<double>(PREVIEW_HEIGHT) /
            frame.rows
    );

    int width = std::max(
        1, static_cast<int>(frame.cols * scale)
    );

    int height = std::max(
        1, static_cast<int>(frame.rows * scale)
    );

    // 缩放图像，仅用于预览
    cv::Mat preview;

    cv::resize(
        frame,
        preview,
        cv::Size(width, height)
    );

    // 计算预览图像居中位置
    int offsetX =
        (PREVIEW_WIDTH - width) / 2;

    int offsetY =
        (PREVIEW_HEIGHT - height) / 2;

    // 将预览图像复制到界面画布
    preview.copyTo(
        canvas(
            cv::Rect(
                offsetX,
                offsetY,
                width,
                height
            )
        )
    );

    // 显示实际采集分辨率
    std::string resolutionText =
        "Resolution: " +
        std::to_string(frame.cols) +
        " x " +
        std::to_string(frame.rows);

    cv::putText(
        canvas,
        resolutionText,
        cv::Point(20, PREVIEW_HEIGHT + 28),
        cv::FONT_HERSHEY_SIMPLEX,
        0.65,
        cv::Scalar(255, 255, 255),
        1,
        cv::LINE_AA
    );

    // 显示采集数量
    cv::putText(
        canvas,
        "Count: " + std::to_string(captureCount),
        cv::Point(620, PREVIEW_HEIGHT + 28),
        cv::FONT_HERSHEY_SIMPLEX,
        0.65,
        cv::Scalar(255, 255, 255),
        1,
        cv::LINE_AA
    );

    // 绘制绿色采集按钮
    drawButton(
        canvas,
        captureButton,
        "Capture",
        cv::Scalar(40, 150, 40)
    );

    // 绘制红色退出按钮
    drawButton(
        canvas,
        exitButton,
        "Exit",
        cv::Scalar(40, 40, 200)
    );

    // 显示状态信息
    cv::putText(
        canvas,
        statusText,
        cv::Point(20, PREVIEW_HEIGHT + 130),
        cv::FONT_HERSHEY_SIMPLEX,
        0.6,
        cv::Scalar(100, 255, 100),
        1,
        cv::LINE_AA
    );

    return canvas;
}


// ================= 主函数 =================

int main()
{
    // 初始化 USB 摄像头
    cv::VideoCapture cap(
        CAMERA_ID,
        cv::CAP_V4L2
    );

    // 判断摄像头是否打开成功
    if (!cap.isOpened())
    {
        std::cerr
            << "错误：无法打开摄像头！"
            << std::endl;

        return -1;
    }

    // 设置 MJPG 格式，提高高清采集性能
    cap.set(
        cv::CAP_PROP_FOURCC,
        cv::VideoWriter::fourcc(
            'M', 'J', 'P', 'G'
        )
    );

    // 设置采集分辨率
    cap.set(
        cv::CAP_PROP_FRAME_WIDTH,
        CAPTURE_WIDTH
    );

    cap.set(
        cv::CAP_PROP_FRAME_HEIGHT,
        CAPTURE_HEIGHT
    );

    // 尝试减小摄像头缓冲区
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

    // 获取摄像头实际分辨率
    int actualWidth = static_cast<int>(
        cap.get(cv::CAP_PROP_FRAME_WIDTH)
    );

    int actualHeight = static_cast<int>(
        cap.get(cv::CAP_PROP_FRAME_HEIGHT)
    );

    std::cout
        << "摄像头打开成功\n"
        << "设定分辨率: "
        << CAPTURE_WIDTH << " x "
        << CAPTURE_HEIGHT << "\n"
        << "实际分辨率: "
        << actualWidth << " x "
        << actualHeight << "\n"
        << "图片保存路径: "
        << SAVE_PATH
        << std::endl;

    // 创建 OpenCV 窗口
    cv::namedWindow(
        WINDOW_NAME,
        cv::WINDOW_AUTOSIZE
    );

    // 注册鼠标回调函数
    cv::setMouseCallback(
        WINDOW_NAME,
        mouseCallback,
        nullptr
    );

    cv::Mat frame;

    // 主循环
    while (!exitRequested)
    {
        // 读取摄像头图像
        if (!cap.read(frame) || frame.empty())
        {
            std::cerr
                << "摄像头图像读取失败"
                << std::endl;

            break;
        }

        // 创建带按钮的显示界面
        cv::Mat interfaceImage =
            createInterface(frame);

        // 显示界面
        cv::imshow(
            WINDOW_NAME,
            interfaceImage
        );

        // 处理键盘和鼠标事件
        int key = cv::waitKey(1);

        // 空格键或 S 键采集
        if (key == 32 ||
            key == 's' ||
            key == 'S')
        {
            captureRequested = true;
        }

        // ESC 或 Q 键退出
        if (key == 27 ||
            key == 'q' ||
            key == 'Q')
        {
            exitRequested = true;
        }

        // 判断窗口是否被关闭
        if (cv::getWindowProperty(
                WINDOW_NAME,
                cv::WND_PROP_VISIBLE) < 1)
        {
            break;
        }

        if (exitRequested)
        {
            break;
        }

        // 判断是否收到采集请求
        if (captureRequested)
        {
            // 保存当前原始图像
            saveImage(frame);

            captureRequested = false;
        }
    }

    // 释放摄像头
    cap.release();

    // 销毁所有 OpenCV 窗口
    cv::destroyAllWindows();

    std::cout
        << "程序已退出，共采集 "
        << captureCount
        << " 张图片"
        << std::endl;

    return 0;
}
