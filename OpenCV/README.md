# 篮板识别与单目测距

项目使用 C++20 和 NCNN 运行 [YOLO26n 模型](model/metadata.yaml)，用 OpenCV 在原图中定位篮板外框。完成相机标定后，程序可以计算篮板中心的水平距离和相对高度，实时对比滤波前后的曲线，并将测量数据保存为 CSV。

**首次使用**建议先运行 `--test` 检查四角，再用 `--calibrate` 完成标定，最后启动实时模式。没有标定文件时仍可使用目标检测和边框识别。

## 工程目录

| 目录 | 用途 |
|---|---|
| [src/](src/) | 程序实现，入口为 [main.cpp](src/main.cpp) |
| [include/](include/) | 各模块头文件 |
| [config/](config/) | 标定、位姿及滤波配置 |
| [model/](model/) | NCNN 模型与元数据 |
| [test/](test/) | `--test` 读取的原始图片 |
| [tests/](tests/) | CTest 自动化测试源码 |
| [output/pdf/](output/pdf/) | 可打印的棋盘格标定板 |
| `results/` | 识别结果、中间图和 CSV 数据 |

## 编译与运行

需要 CMake 3.16 或更高版本、支持 C++20 的编译器，以及包含 DNN、视频采集、HighGUI、相机标定和 PnP 功能的 OpenCV。本项目在 Windows 上使用 OpenCV 5.1.0 和 MinGW 构建。

CMake 优先查找已安装的 NCNN。可用 `-Dncnn_DIR=...` 指向包含 `ncnnConfig.cmake` 的目录，确保与项目使用相同的编译器和目标架构。未找到时，首次配置会下载并编译 NCNN 20250916。离线构建可提前将[源码压缩包](https://codeload.github.com/Tencent/ncnn/tar.gz/refs/tags/20250916)以 `ncnn-20250916.tar.gz` 为名放入构建目录。OpenCV DNN 仍用于分类型非极大值抑制（NMS）。

### 树莓派 5 / Linux

使用独立的 `build` 目录，避免与 CLion 的构建目录冲突。Release 模式启用 `-O3`。

```bash
cd /home/pi/workspace/OpenCV
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
cd build
./OpenCV --test
./OpenCV
```

Linux 使用 V4L2 采集。摄像头和曲线窗口需要可用的图形桌面。下文 Windows 示例中的 `.\cmake-build-release\OpenCV.exe` 在 Linux 的 `build` 目录下替换为 `./OpenCV`，相对文件路径也要按工作目录调整。

### Windows / CLion

检查 [CMakeLists.txt](CMakeLists.txt) 中的 `OpenCV_DIR`，默认指向 `D:/opencv-5.1.0/Install/x64/mingw/lib`。确保对应的 `bin` 目录在 `PATH` 中。可在 CLion 选择 Release 配置运行，将命令行参数填入 **Program arguments**。

以下 PowerShell 示例从项目根目录执行，使用已配置的 CLion 构建目录。

```powershell
cmake --build cmake-build-release --parallel 4
.\cmake-build-release\OpenCV.exe --help
.\cmake-build-release\OpenCV.exe --test
```

请从项目根目录或其下一级构建目录启动，程序会在 `model/` 或 `../model/` 中查找配套的 `model.ncnn.param` 和 `model.ncnn.bin`。更换模型时同时替换这两个文件。当前代码按 512×512 RGB 输入（`in0`，归一化到 0～1）和 `end2end: false` 的输出（`out0`，6×5376）解析，六行依次为中心 x、中心 y、宽、高、hoop 分数、frame 分数。程序不会根据 `metadata.yaml` 自动切换格式。

## 静态图片测试

`--test` 批量读取 `test/` 下的 JPG、JPEG 和 PNG 图片，成功时将原分辨率标注图保存为 `results/<原文件名>_board.png`。重复运行会更新同名结果，原图保持不变。若部分图片未检出有效篮板，程序会继续处理其他图片，最后返回非零退出码。

绿色线条表示篮板外框，红色角点按 A 左上、B 右上、C 右下、D 左下排列。检查下边缘是否贴合篮板，尤其注意篮圈遮挡区域。静态图片独立解算，不使用跨帧滤波、实时曲线或 CSV 记录。

## 相机标定

当前使用 IMX415 和 6 mm 镜头。程序请求 MJPG、1920×1080、30 FPS，标定文件记录实际采集分辨率。标定和测距时应保持镜头、焦距、裁剪和成像模式一致。

1. 按 **100% 实际大小** 打印 [A4 棋盘格标定板](output/pdf/chessboard_A4_10x7_25mm.pdf)，贴在平整硬板上。连续 8 格应为 200 mm。
2. 棋盘有 10×7 个方格，对应 **9×6 个内角点**。将实际测得的单格边长以毫米传入。
3. 移动和倾斜棋盘，覆盖画面中心、四角和边缘。每次静止且完整入镜后按空格采集。

```powershell
.\cmake-build-release\OpenCV.exe --calibrate --camera 0 --cols 9 --rows 6 --square-mm 25
.\cmake-build-release\OpenCV.exe --show-calibration
```

| 标定按键 | 操作 |
|---|---|
| 空格 | 采集有效样本，保存未标注的原始图像 |
| C | 至少 10 张有效样本后计算并保存，满 30 张自动计算 |
| U | 切换畸变矫正预览，采集前切回原图 |
| R | 清空本轮样本，保留磁盘文件 |
| Esc / Q | 退出 |

默认配置为 `config/camera.yaml`，包含内参、五个畸变系数、实际分辨率和重投影 RMS 误差。再次保存时，上一份配置备份为 `config/camera.previous.yaml`。原图位于 `config/calibration_images/<采集批次>/`。

也可以使用已有棋盘格图片离线标定。将示例目录替换为实际图片目录。

```powershell
.\cmake-build-release\OpenCV.exe --calibrate --images .\chessboard_images --square-mm 25 --output config/camera.yaml
```

## 实时识别与测距

```powershell
.\cmake-build-release\OpenCV.exe
.\cmake-build-release\OpenCV.exe --camera 1 --csv
.\cmake-build-release\OpenCV.exe --no-plot --csv --csv-dir .\logs
```

| 参数 | 用途 |
|---|---|
| `--camera N` 或位置参数 `N` | 选择摄像头，默认编号 0 |
| `--calibration 文件` | 指定相机标定文件，默认 `config/camera.yaml` |
| `--pose-config 文件` | 指定篮板尺寸和安装参数，默认 [config/pose.yaml](config/pose.yaml) |
| `--filter-config 文件` | 指定滤波配置，默认 [config/filter.yaml](config/filter.yaml) |
| `--no-pnp` | 仅检测和绘制边框 |
| `--no-filter` | 输出原始测量值，不加载调参面板 |
| `--no-plot` | 启动时隐藏曲线，仍可记录 CSV |
| `--csv` | 启动时开始记录 |
| `--csv-dir 目录` | 指定保存目录，默认 `results/csv/` |

程序通过四个原图角点和已知外框尺寸进行 IPPE 平面 PnP 解算，再精修候选位姿。默认外框 **400×250 mm**，请测量黑色外框最外沿。俯仰、横滚和偏航默认均为 0°，角度正方向见 [pose.yaml](config/pose.yaml)。重投影 RMS 超过默认的 3 px 时保留边框并跳过该次测量。篮圈偏移计算默认关闭。

| 输出 | 定义 |
|---|---|
| D | 摄像头光心与篮板中心在水平面上的距离，单位 m |
| dH | 篮板中心相对光心的竖直高度，单位 m，高于光心为正 |
| range | 光心到篮板中心的空间直线距离，单位 m |
| Z | 沿相机光轴的深度，单位 m |
| RMS | 四角重投影均方根误差，单位 px |

实时滤波仅作用于篮板的 D 和 dH。十字标记、range、Z 和 RMS 对应当前帧的原始位姿。

## 树莓派 5 实时性能

检测到 Raspberry Pi 5 时，实时模式默认启用 `--pi-fast`。摄像头分辨率和标定坐标保持不变。采集线程只保留最新一帧。处理跟不上时跳过旧帧，CSV 仍逐个记录实际处理的帧。相机默认用 3 个 NCNN 线程，图片回放用 4 个，可用 `--threads N` 覆盖。

单个目标稳定时，默认每 5 帧重新运行 YOLO。标有 `TRACK` 的帧使用上一帧的搜索区域，在当前原图上重新拟合四角和测距。跟踪失败即重新推理，多检测框时逐帧推理。全图未找到篮板时，局部搜索安排在后续新帧上，每帧最多一次推理。小目标重捕获可能需要多帧。快速运动时可试 `--detect-every 2`，设为 1 可逐帧推理。使用 `--standard` 恢复串行采集及同帧多窗口重搜。静态测试和标定流程保留原行为。

树莓派 5 上，四核全部可用且启用 OpenMP 时，程序尝试将采集线程固定在核心 0，推理线程从核心 1 开始依次分配。启动日志的 `(pinned)` 表示推理绑核成功。使用 `--no-affinity` 可交给系统调度。这些设置仅在当前进程生效。

在项目根目录运行以下命令。删除 `--headless` 可显示窗口，`--verbose` 打开详细日志。

```bash
./build/OpenCV --pi-fast --profile --headless --frames 120
./build/OpenCV --standard --profile --headless --frames 120
./build/OpenCV --pi-fast --profile --headless --replay test/image36.jpg --frames 120
```

`--profile` 每 120 帧和正常结束时汇总一次。`hits` 是找到四角的帧数，`skipped` 是采集线程覆盖的旧帧数，`calls` 是 NCNN 推理次数。`wait` 表示主线程取帧耗时，可能与解码重叠。`decode`、`queue`、`ncnn`、`otherVision`、`output` 分别统计解码、解码后排队、推理、其余视觉处理和测量及显示耗时，单位为毫秒，按处理帧平均。`grabToOutput` 的 P50 和 P95 从相机 grab 返回计至本帧处理结束，不包含曝光、相机内部缓冲及屏幕物理刷新。`--replay` 反复处理已解码的同一张图片，适合比较稳定目标的算法耗时，不能代表相机帧率。

## 曲线与实时调参

曲线窗口展示最近 10 秒的水平距离和相对高度。橙线为原始值，青绿色线为滤波值，红圈标出被拒绝的原始观测。目标丢失时曲线断开。

拖动右侧滑块或用滚轮微调，下一帧生效。点击 **ON / OFF** 对比滤波效果，点击 **Log raw** 控制原始值日志。橙色参数值表示尚未保存的改动。

| 实时按键 | 操作 |
|---|---|
| W / Save YAML | 曲线窗口打开时保存当前配置。使用 `--filter-config` 时写回指定文件 |
| R / Revert | 恢复上次保存的配置，首次保存前恢复启动时的值 |
| S | 开始或停止 CSV 记录 |
| G | 显示或隐藏曲线，不中断记录 |
| Esc / Q | 结束记录并退出，未保存的调参改动不会写入 YAML |

### 滤波参数

滤波器按实际采集间隔调整平滑强度。建议先在静止场景调节 `Min cutoff`，再移动摄像头调节 `Beta`，最后检查异常值剔除是否过于频繁。

| 面板参数 | YAML 键 | 默认值 | 调节效果 |
|---|---|---:|---|
| Min cutoff | `min_cutoff_hz` | 1.2 Hz | 降低可减小静止抖动 |
| Beta | `beta` | 8.0 | 提高可加快运动跟随 |
| Speed cutoff | `derivative_cutoff_hz` | 1.3 Hz | 降低可平滑速度估计 |
| Distance margin | `distance_tolerance_mm` | 90 mm | 距离基础容差 |
| Height margin | `height_tolerance_mm` | 45 mm | 高度基础容差 |
| Distance speed | `distance_speed_mm_s` | 3000 mm/s | 允许的距离变化速度 |
| Height speed | `height_speed_mm_s` | 1200 mm/s | 允许的高度变化速度 |
| Confirm frames | `confirm_frames` | 2 帧 | 连续一致的新位置达到该帧数后切换 |
| Reset after | `reset_after_ms` | 350 ms | 超时未收到可信值时重新初始化 |
| Match widths | `match_widths` | 1.0 | 以篮板宽度为单位的目标匹配范围 |

距离或高度的变化超过「基础容差 + 速度上限 × 相邻观测时间间隔」时，程序显示 **HOLD** 并暂时保留上一组稳定值。正常运动频繁触发 HOLD 时，先检查四角定位，再适当提高对应轴的速度上限。

## CSV 数据

每次开始记录都会新建一个带时间戳的 CSV 文件。曲线最高刷新 20 次/秒，CSV 按采集帧写入。多篮板时记录所有有效目标，可筛选 `plotted=1` 对照曲线。

| 字段 | 含义 |
|---|---|
| `elapsed_s`、`frame` | 本次记录经过秒数、摄像头帧号 |
| `board_index`、`track_id`、`plotted` | 帧内序号、滤波轨迹号、是否为当前曲线目标 |
| `raw_distance_m`、`filtered_distance_m` | 滤波前后水平距离 |
| `raw_height_m`、`filtered_height_m` | 滤波前后相对高度 |
| `reprojection_rms_px` | 重投影误差 |
| `status` | `ok`、`hold`、`raw_only`、`missing`、`pnp_rejected` 或 `size_mismatch` |

关闭滤波时滤波值留空。整帧没有有效测量时记录状态并留空测量字段，分析时不要将空值当成零。

## 常见问题

- **有检测框但没有曲线**：检查 `config/camera.yaml` 和启动日志。缺少有效标定或使用了 `--no-pnp` 时，程序跳过测距、曲线和 CSV。已加载标定时可按 G 打开曲线。
- **出现 Resolution mismatch**：当前图像与标定分辨率不同。切换到相同的采集模式或使用对应的标定文件。
- **没有滑块**：检查是否使用了 `--no-filter`，以及滤波配置是否读取失败。希望保留面板但暂时关闭滤波时，将 `enabled` 设为 0。
- **测量值整体偏大或偏小**：核对外框尺寸、镜头焦距和采集模式，再用已知水平距离验证。

## 自动化测试

在项目根目录执行。测试覆盖位姿解算、实时滤波、曲线与 CSV、调参面板、YAML 保存及篮板移动、丢失和重检。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel 4
cd build
ctest --output-on-failure
```



