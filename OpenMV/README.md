# Tac-OpenMV技术手册

## 官方README

```markdown
Thank you for supporting the OpenMV project!

To download the IDE, please visit:
https://openmv.io/pages/download

For tutorials and documentation, please visit:
http://docs.openmv.io/

For technical support and projects, please visit the forums:
http://forums.openmv.io/

Please use github to report bugs and issues:
https://github.com/openmv/openmv

```

## 所需材料

### 硬件

- MV4 H7Plus
- Type-C数据线
- USB-TTL接口（串口测试用）

### 软件

- [OpenMV IDE](https://openmv.io/pages/download?utm_source=chatgpt.com)

## 开发

- 固件升级：第一次使用时，需升级固件至5.0.1版本才能正常使用，第一次升级建议：
  1. 擦除内部 FAT 文件系统
  2. 重置 romfs 文件系统

### AprilTag码

目前使用`TAG36H11`这类常用tag，tag生成代码：

```python
import cv2

# 设置编码家族
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_APRILTAG_36h11
)

# 设置编号和图像像素尺寸
tag_id = 0 # tag值，目前已生成0~5
size = 800

tag = cv2.aruco.generateImageMarker(
    dictionary, tag_id, size
)

# 添加白色边框
tag = cv2.copyMakeBorder(
    tag, 100, 100, 100, 100,
    cv2.BORDER_CONSTANT, value=255
)

cv2.imwrite(f"AprilTag_{tag_id}.png", tag)
```

## 上电运行与串口控制

1. 在 OpenMV IDE 中将本项目的 `main.py` 保存到摄像头启动盘根目录。H7 Plus 默认优先使用已插入的 SD 卡，无卡时使用内部 Flash。安全弹出磁盘，断开 IDE 后重新上电。
2. 将 OpenMV 的 P4（TX）接主控或 USB-TTL 的 RX，P5（RX）接 TX，GND 接 GND。使用 UART3，115200 波特率，8 位数据，无校验，1 位停止位，无流控。
3. 等待摄像头初始化完成（含约 2 秒预热）。OpenMV 通过 UART3 发送一次 `$READY#`，进入待机。待机期间不执行 AprilTag 识别，也不发送坐标。
4. 发送 `START` 开始识别，发送 `STOP` 停止。若主控启动较晚、错过了 `$READY#`，可用 `STATUS` 查询。未收到回执时可间隔 500 ms 重发，重复 `START` 不会重置跟踪。

### 指令与回执

使用 ASCII 大写指令，以 CR、LF 或 CRLF 结束。串口助手可输入 `START` 并勾选追加换行。STM32 可发送字符串 `"START\r\n"` 的 7 个字节，不含末尾的空字符。所有回执和数据帧均以 CRLF 结束。

| 主控发送 | OpenMV 回复 | 说明 |
| --- | --- | --- |
| `STATUS` | `$STATUS,IDLE#` 或 `$STATUS,RUNNING#` | 查询当前状态，不改变识别开关 |
| `START` | `$OK,START#` | 开始识别或保持运行 |
| `STOP` | `$OK,STOP#` | 丢弃当前帧，清空跟踪状态，保持摄像头供电 |
| 未知指令 | `$ERR,CMD#` | 检查拼写及大小写 |
| 超过 32 字节的指令 | `$ERR,LENGTH#` | 丢弃整行，长度不含结束符 |

空行会被忽略。若分段发送同一条指令，接收间隔应小于 300 ms，超时后程序会丢弃未完成的部分。采集和识别期间收到的 `STOP` 在当前操作结束后处理。收到停止回执后，直到下一次启动都不会再有坐标帧。

### AprilTag 识别数据

数据格式为 `$ID,X偏差,Y偏差,角度#`。主控应将数字开头（含负号）的数据与上述文字回执分开解析。

- `$3,12,-7,15.60#` 表示 ID 为 3，中心位于画面中心右侧 12 像素、上方 7 像素，角度为 15.60°。
- `$-1,0,0,0.00#` 表示没有目标。已跟踪的目标丢失时，前两帧不发送旧坐标，连续丢失 3 帧后报告无目标。
- 坐标发送间隔至少为 30 ms，实际频率受识别耗时影响。默认选择面积最大的 TAG36H11，可修改 `TARGET_ID` 指定 ID。

独立运行默认关闭绘图和打印。需要在 IDE 中查看标记框和帧率时，将 `main.py` 中的 `DEBUG` 改为 `True`，运行后仍需通过 UART3 发送 `START`。
