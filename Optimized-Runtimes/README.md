# Arm Optimized Runtimes

## GitHub项目

[arm/Optimized-Runtimes: Arm-optimized inference runtimes for supported models and platforms](https://github.com/arm/Optimized-Runtimes)

针对树莓派5，单独进行优化，目前`yolo26n`使用$640\times640$最高推理帧能到25，平均在17帧左右

## 使用

1. 定位到项目目录

```bash
cd ~/workspace/Optimized-Runtimes/yolo26-raspberry-pi-5
```

2. 验证模型（`best.pt`为模型，`640`表示训练时分辨率参数）

```bash
make model-check CHECKPOINT="$PWD/best.pt" RESOLUTION=640
# 应全部通过，输出“accept”
```

3. 转换模型

```bash
make model CHECKPOINT="$PWD/best.pt" \
    RESOLUTION=640 \
    MODEL="$PWD/dist/models/basketball-640"
```

4. 编译源码

```bash
make runtime
```

5. 检查链接库

```bash
ls -R dist/runtime/
# 应存在 dist/runtime/lib/libarm-yolo26n.so.0 动态库
```
