import csi
import image
import time
import math

# ==============================
# 参数配置
# ==============================

# -1表示识别任意ID
TARGET_ID = -1

# 是否绘制调试信息
DEBUG = True

# 坐标滤波系数
ALPHA = 0.4

# 角度滤波系数
ANGLE_ALPHA = 0.4

# 坐标死区（像素）
XY_DEADZONE = 2

# 角度死区（度）
ANGLE_DEADZONE = 1.0

# 最大允许连续丢帧次数
MAX_LOST = 3

# 串口发送间隔（ms）
SEND_INTERVAL = 30

# ==============================
# 摄像头初始化
# ==============================

cam = csi.CSI()
cam.reset()

cam.pixformat(csi.GRAYSCALE)
cam.framesize(csi.QQVGA)

cam.snapshot(time=2000)

cam.auto_gain(False)
cam.auto_whitebal(False)

clock = time.clock()

# ==============================
# 变量初始化
# ==============================

filter_x = 0.0
filter_y = 0.0
filter_angle = 0.0

last_id = -1
lost_count = MAX_LOST

tracking = False

last_send = time.ticks_ms()

# ==============================
# 工具函数
# ==============================

def normalize_angle(angle):
    return (angle + 180) % 360 - 180


def deadzone(value, threshold):
    if abs(value) <= threshold:
        return 0
    return value


def send_data(tag_id, x, y, angle):
    print("$%d,%d,%d,%.2f#" % (
        tag_id,
        round(x),
        round(y),
        angle
    ))


# ==============================
# 主循环
# ==============================

while True:

    clock.tick()

    # 获取图像
    img = cam.snapshot()

    # 自动获取画面中心
    center_x = img.width() // 2
    center_y = img.height() // 2

    # 识别AprilTag
    tags = img.find_apriltags(
        families=image.TAG36H11
    )

    # ==========================
    # 选择目标
    # ==========================

    target = None
    max_area = 0

    for tag in tags:

        # 指定ID筛选
        if TARGET_ID != -1 and tag.id != TARGET_ID:
            continue

        area = tag.w * tag.h

        # 选择面积最大的标签
        if area > max_area:
            max_area = area
            target = tag

    # ==========================
    # 识别成功
    # ==========================

    if target is not None:

        tag_id = target.id

        cx = target.cx
        cy = target.cy

        # 保持原代码坐标方向
        error_x = cx - center_x
        error_y = cy - center_y

        # 角度转换
        angle = target.rotation * 180 / math.pi
        angle = normalize_angle(angle)

        # 首次识别、重新捕获或切换ID
        # 直接初始化滤波值
        if (not tracking or
            lost_count > 0 or
            tag_id != last_id):

            filter_x = error_x
            filter_y = error_y
            filter_angle = angle

        else:

            # XY低通滤波
            filter_x += ALPHA * (error_x - filter_x)
            filter_y += ALPHA * (error_y - filter_y)

            # 角度环绕滤波
            delta_angle = normalize_angle(
                angle - filter_angle
            )

            filter_angle = normalize_angle(
                filter_angle + ANGLE_ALPHA * delta_angle
            )

        last_id = tag_id
        lost_count = 0
        tracking = True

        # ======================
        # 调试绘图
        # ======================

        if DEBUG:

            img.draw_rectangle(
                target.rect,
                color=255,
                thickness=2
            )

            img.draw_cross(
                (cx, cy),
                color=255
            )

            img.draw_string(
                (0, 0),
                "ID:%d A:%.1f" % (
                    tag_id,
                    filter_angle
                ),
                color=255
            )

            img.draw_string(
                (0, 12),
                "X:%d Y:%d" % (
                    round(filter_x),
                    round(filter_y)
                ),
                color=255
            )

    # ==========================
    # 识别失败
    # ==========================

    else:

        lost_count = min(
            lost_count + 1,
            MAX_LOST
        )

        if lost_count >= MAX_LOST:

            tracking = False

            last_id = -1

            filter_x = 0
            filter_y = 0
            filter_angle = 0

    # ==========================
    # 绘制画面中心及帧率
    # ==========================

    if DEBUG:

        img.draw_cross(
            (center_x, center_y),
            color=128
        )

        img.draw_string(
            (0, img.height() - 12),
            "FPS:%.1f" % clock.fps(),
            color=255
        )

    # ==========================
    # 定时发送数据
    # ==========================

    now = time.ticks_ms()

    if time.ticks_diff(now, last_send) >= SEND_INTERVAL:

        last_send = now

        if tracking and target is not None:

            # 死区处理不影响滤波器内部状态
            out_x = deadzone(
                filter_x, XY_DEADZONE
            )

            out_y = deadzone(
                filter_y, XY_DEADZONE
            )

            out_angle = deadzone(
                filter_angle, ANGLE_DEADZONE
            )

            send_data(
                last_id,
                out_x,
                out_y,
                out_angle
            )

        elif not tracking:

            send_data(-1, 0, 0, 0)

        # 短暂丢帧时不发送旧坐标
