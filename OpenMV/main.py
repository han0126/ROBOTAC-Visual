import csi
import image
import time
import math
from machine import UART

# ==============================
# 参数配置
# ==============================

TARGET_ID = -1

DEBUG = False  # 在 OpenMV IDE 中调试时改为 True，开启绘图和打印

ALPHA = 0.4
ANGLE_ALPHA = 0.4

XY_DEADZONE = 2
ANGLE_DEADZONE = 1.0

MAX_LOST = 3

SEND_INTERVAL = 30

BAUDRATE = 115200
MAX_CMD_LEN = 32
CMD_TIMEOUT_MS = 300  # 丢弃长时间未收到结束符的半条指令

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

if DEBUG:
    clock = time.clock()

# ==============================
# 运行状态
# ==============================

# False：待机
# True：开始识别
running = False

# 按行接收，超长行丢弃到下一个结束符
rx_buffer = bytearray()
rx_overflow = False
last_rx = time.ticks_ms()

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

    global filter_x, filter_y, filter_angle
    global last_id, lost_count, tracking, last_send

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
    """返回本条指令是否要求丢弃正在处理的图像。"""
    global running

    if cmd == b"START":
        # 允许主控重试，重复 START 只回执，不重置跟踪。
        if not running:
            reset_tracking()
            running = True
        uart_send("$OK,START#")

    elif cmd == b"STOP":
        running = False
        reset_tracking()
        uart_send("$OK,STOP#")
        return True

    elif cmd == b"STATUS":
        uart_send("$STATUS,RUNNING#" if running else "$STATUS,IDLE#")

    elif cmd:
        uart_send("$ERR,CMD#")

    return False


# ==============================
# 串口接收函数
# ==============================

def receive_commands():
    """处理本批串口数据。只要收到过 STOP，就作废当前帧。"""
    global rx_buffer, rx_overflow, last_rx

    available = uart.any()
    if not available:
        return False

    data = uart.read(min(available, 64))
    if not data:
        return False

    now = time.ticks_ms()
    if (rx_buffer or rx_overflow) and time.ticks_diff(now, last_rx) >= CMD_TIMEOUT_MS:
        rx_buffer = bytearray()
        rx_overflow = False
    last_rx = now

    discard_frame = False
    for ch in data:
        if ch == 10 or ch == 13:  # LF、CR 或 CRLF
            if rx_overflow:
                uart_send("$ERR,LENGTH#")
            elif rx_buffer:
                if handle_command(bytes(rx_buffer).strip()):
                    discard_frame = True
            rx_buffer = bytearray()
            rx_overflow = False
        elif not rx_overflow:
            if len(rx_buffer) < MAX_CMD_LEN:
                rx_buffer.append(ch)
            else:
                rx_overflow = True

    return discard_frame


# ==============================
# 上电完成，等待STM32指令
# ==============================

reset_tracking()
uart_send("$READY#")


# ==============================
# 主循环
# ==============================

while True:

    # 每次循环优先接收STM32指令
    receive_commands()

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

    if DEBUG:
        clock.tick()

    img = cam.snapshot()

    # 采集期间若已收到 STOP，省去本帧识别。
    if receive_commands():
        continue

    center_x = img.width() // 2
    center_y = img.height() // 2

    # AprilTag识别
    tags = img.find_apriltags(
        families=image.TAG36H11
    )

    # 即使 STOP 和 START 在同一批数据里，也不能沿用旧帧。
    if receive_commands():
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

    # 处理图像或绘图期间收到的 STOP 优先于坐标发送。
    if receive_commands():
        continue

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
