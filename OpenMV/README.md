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

### AprilTag目标识别

```python
import csi
import image
import time
import math

# 初始化摄像头
cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QQVGA)
cam.snapshot(time=2000)

cam.auto_gain(False)
cam.auto_whitebal(False)

# 画面中心
center_x = 80
center_y = 60

while True:

    # 获取图像
    img = cam.snapshot()

    # 识别AprilTag
    tags = img.find_apriltags(
        families=image.TAG36H11
    )

    # 绘制画面中心（蓝色十字）
    img.draw_cross(
        (center_x, center_y),
        color=(0, 0, 255)
    )

    if tags:
        for tag in tags:

            # 获取码值
            tag_id = tag.id

            # 获取标签中心坐标
            cx = tag.cx
            cy = tag.cy

            # 计算XY偏差
            error_x = cx - center_x
            error_y = cy - center_y

            # 计算旋转角度
            angle = tag.rotation * 180 / math.pi

            # 将角度转换到0~360度
            angle = angle % 360

            # 绘制红色识别框
            img.draw_rectangle(
                tag.rect,
                color=(255, 0, 0),
                thickness=2
            )

            # 绘制绿色中心十字
            img.draw_cross(
                (cx, cy),
                color=(0, 255, 0)
            )

            # 显示ID
            img.draw_string(
                (cx, cy),
                "ID:%d" % tag_id,
                color=(255, 255, 0)
            )

            # 显示旋转角度
            img.draw_string(
                (cx, cy + 12),
                "A:%.1f" % angle,
                color=(255, 255, 0)
            )

            # USB串口发送数据
            print("$%d,%d,%d,%.2f#" % (
                tag_id,
                error_x,
                error_y,
                angle
            ))

    else:
        # 未识别到标签
        print("$-1,0,0,0.00#")

    time.sleep_ms(50)
```

获取信息：

```bash
$+tag值+x偏差+y偏差+选择角度+#
```

### 转TTL接线方式

```bash
P4/TX-->RXD
P5/RX-->TXD
GND-->GND
```

