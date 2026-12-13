cmake_minimum_required(VERSION 3.16)

project(OpenCV)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Windows 平台指定 OpenCV 路径
if(WIN32)
    set(OpenCV_DIR "D:/opencv-5.1.0/Install/x64/mingw/lib")
endif()

# 查找 OpenCV
find_package(OpenCV REQUIRED)

# Arm Optimized-Runtimes (yolo26-raspberry-pi-5) 路径
set(ARM_YOLO26N_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../Optimized-Runtimes/yolo26-raspberry-pi-5"
    CACHE PATH "Path to Optimized-Runtimes/yolo26-raspberry-pi-5")

find_path(ARM_YOLO26N_INCLUDE_DIR
        NAMES arm_yolo26n.h
        HINTS
            "${ARM_YOLO26N_ROOT}/dist/runtime/include"
            "${ARM_YOLO26N_ROOT}/src/runtime"
)

find_library(ARM_YOLO26N_LIBRARY
        NAMES arm-yolo26n libarm-yolo26n.so.0
        HINTS
            "${ARM_YOLO26N_ROOT}/dist/runtime/lib"
            "${ARM_YOLO26N_ROOT}/build/runtime"
)

if(NOT ARM_YOLO26N_INCLUDE_DIR OR NOT ARM_YOLO26N_LIBRARY)
    message(FATAL_ERROR
        "Could not find Arm yolo26n runtime.\n"
        "  ARM_YOLO26N_INCLUDE_DIR = ${ARM_YOLO26N_INCLUDE_DIR}\n"
        "  ARM_YOLO26N_LIBRARY     = ${ARM_YOLO26N_LIBRARY}\n"
        "Please build it on Raspberry Pi 5 first:\n"
        "  cd ${ARM_YOLO26N_ROOT} && make runtime"
    )
endif()

get_filename_component(ARM_YOLO26N_LIB_DIR "${ARM_YOLO26N_LIBRARY}" DIRECTORY)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "Arm YOLO26n include: ${ARM_YOLO26N_INCLUDE_DIR}")
message(STATUS "Arm YOLO26n library: ${ARM_YOLO26N_LIBRARY}")

# 创建可执行程序
add_executable(OpenCV main.cpp)

# Release 模式开启 O3 优化
target_compile_options(OpenCV PRIVATE
        $<$<CONFIG:Release>:-O3>
)

# 引入头文件
target_include_directories(OpenCV PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${ARM_YOLO26N_INCLUDE_DIR}
)

# 链接 OpenCV 与 Arm YOLO26n 运行时库
target_link_libraries(OpenCV PRIVATE
        ${OpenCV_LIBS}
        "${ARM_YOLO26N_LIBRARY}"
)

# 运行时自动定位 libarm-yolo26n.so.0
set_target_properties(OpenCV PROPERTIES
        BUILD_RPATH "${ARM_YOLO26N_LIB_DIR}"
        INSTALL_RPATH "${ARM_YOLO26N_LIB_DIR}"
)
