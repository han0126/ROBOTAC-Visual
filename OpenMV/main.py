
import csi
import image
import time
import math
from machine import UART

# ==============================
# 参数配置
# ==============================

TARGET_ID = -1

DEBUG = True

ALPHA = 0.4
ANGLE_ALPHA = 0.4

XY_DEADZONE = 2
ANGLE_DEADZONE = 1.0

MAX_LOST = 3

SEND_INTERVAL = 30

BAUDRATE = 115200

# ==============================
# UART3初始化
# P4 = TX
# P5 = RX
# ==============================

uart = UART(
    3,
    baudrate=BAUDRATE,
    bits=8,
    parity=None,
    stop=1,
    timeout=0,
    timeout_char=0
)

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
# 运行状态
# ==============================

# False：待机
# True：开始识别
running = False

# 串口接收缓冲区
rx_buffer = bytearray()

# 防止异常长指令占用内存
MAX_CMD_LEN = 32
rx_overflow = False

# ==============================
# 识别变量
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


# ==============================
# 重置识别状态
# ==============================

def reset_tracking():

    global filter_x
    global filter_y
    global filter_angle
    global last_id
    global lost_count
    global tracking
    global last_send

    filter_x = 0.0
    filter_y = 0.0
    filter_angle = 0.0

    last_id = -1
    lost_count = MAX_LOST

    tracking = False

    last_send = time.ticks_ms()


# ==============================
# 串口发送函数
# ==============================

def uart_send(data):

    uart.write(data + "\r\n")

    if DEBUG:
        print(data)


def send_data(tag_id, x, y, angle):

    data = "$%d,%d,%d,%.2f#" % (
        tag_id,
        round(x),
        round(y),
        angle
    )

    uart_send(data)


# ==============================
# 指令处理函数
# ==============================

def handle_command(cmd):

    global running

    # 启动识别
    if cmd == b"START":

        # 防止重复START导致滤波器反复重置
        if not running:

            reset_tracking()

            running = True

        uart_send("$OK,START#")

    # 停止识别
    elif cmd == b"STOP":

        running = False

        reset_tracking()

        uart_send("$OK,STOP#")


# ==============================
# 串口接收函数
# ==============================

def receive_command():

    global rx_buffer
    global rx_overflow

    if not uart.any():
        return

    data = uart.read()

    if not data:
        return

    # 逐字节解析，处理粘包和半包
    for ch in data:

        # 回车或换行作为指令结束符
        if ch == 10 or ch == 13:

            if not rx_overflow and len(rx_buffer) > 0:

                cmd = bytes(rx_buffer).strip()

                handle_command(cmd)

            rx_buffer = bytearray()
            rx_overflow = False

        elif not rx_overflow:

            if len(rx_buffer) < MAX_CMD_LEN:

                rx_buffer.append(ch)

            else:

                rx_buffer = bytearray()
                rx_overflow = True


# ==============================
# 上电完成，等待STM32指令
# ==============================

if DEBUG:
    print("OpenMV Ready")
    print("Waiting for START...")


# ==============================
# 主循环
# ==============================

while True:

    # 每次循环优先接收STM32指令
    receive_command()

    # ==========================
    # 待机状态
    # ==========================

    if not running:

        # 待机时不执行AprilTag识别
        # 不发送坐标数据
        time.sleep_ms(5)

        continue

    # ==========================
    # 运行状态
    # ==========================

    clock.tick()

    img = cam.snapshot()

    center_x = img.width() // 2
    center_y = img.height() // 2

    # AprilTag识别
    tags = img.find_apriltags(
        families=image.TAG36H11
    )

    # 识别完成后再次检查串口
    receive_command()

    # 如果收到STOP，立即跳过本帧处理
    if not running:
        continue

    # ==========================
    # 选择目标
    # ==========================

    target = None
    max_area = 0

    for tag in tags:

        if TARGET_ID != -1 and tag.id != TARGET_ID:
            continue

        area = tag.w * tag.h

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

        error_x = cx - center_x
        error_y = cy - center_y

        angle = target.rotation * 180 / math.pi

        angle = normalize_angle(angle)

        # 首次识别、重新捕获或切换ID
        if (not tracking or
            lost_count > 0 or
            tag_id != last_id):

            filter_x = error_x
            filter_y = error_y
            filter_angle = angle

        else:

            # XY低通滤波
            filter_x += ALPHA * (
                error_x - filter_x
            )

            filter_y += ALPHA * (
                error_y - filter_y
            )

            # 角度环绕滤波
            delta_angle = normalize_angle(
                angle - filter_angle
            )

            filter_angle = normalize_angle(
                filter_angle +
                ANGLE_ALPHA * delta_angle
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
    # 绘制调试信息
    # ==========================

    if DEBUG:

        img.draw_cross(
            (center_x, center_y),
            color=128
        )

        img.draw_string(
            (0, img.height() - 24),
            "RUNNING",
            color=255
        )

        img.draw_string(
            (0, img.height() - 12),
            "FPS:%.1f" % clock.fps(),
            color=255
        )

    # ==========================
    # 定时发送识别数据
    # ==========================

    now = time.ticks_ms()

    if time.ticks_diff(
        now, last_send
    ) >= SEND_INTERVAL:

        last_send = now

        if tracking and target is not None:

            out_x = deadzone(
                filter_x,
                XY_DEADZONE
            )

            out_y = deadzone(
                filter_y,
                XY_DEADZONE
            )

            out_angle = deadzone(
                filter_angle,
                ANGLE_DEADZONE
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
