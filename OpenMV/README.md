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

获取信息：

```bash
$+tag值+x偏差+y偏差+旋转角度整数部分+小数部分#
```

### 转TTL接线方式

```bash
P4/TX-->RXD
P5/RX-->TXD
GND-->GND 
```

### 代码说明

1. 现已经实现通过串口实现控制摄像头开/关自动识别
2. `START \r\n`开始
3. `STOP \r\n`开始
