# README

1. 定位到工程目录

```bash
cd /home/pi/workspace/ImageCapture
```

2. 创建build文件夹，避免与clion干扰

```bash
mkdir -p build
```

3. 进入build产物文件夹下

```bash
cd build
```

4. 编译文件，开启-O3优化

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j4
```

5. 运行文件

```bash
./ImageCapture
```



