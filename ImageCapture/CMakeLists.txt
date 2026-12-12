cmake_minimum_required(VERSION 3.16)

project(ImageCapture)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Windows 平台指定 OpenCV 路径
if(WIN32)
    set(OpenCV_DIR "D:/opencv-5.1.0/Install/x64/mingw/lib")
endif()

# 查找 OpenCV
find_package(OpenCV REQUIRED)

# 输出 OpenCV 信息
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

# 创建可执行程序
add_executable(ImageCapture main.cpp)

# Release 模式开启 O3 优化
target_compile_options(ImageCapture PRIVATE
        $<$<CONFIG:Release>:-O3>
)

# 引入头文件
target_include_directories(ImageCapture PRIVATE
        ${OpenCV_INCLUDE_DIRS}
)

# 链接 OpenCV 库
target_link_libraries(ImageCapture PRIVATE
        ${OpenCV_LIBS}
)