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
find_package(Threads REQUIRED)

# 优先使用已安装的 NCNN，也可在构建目录放置源码压缩包供离线构建。
find_package(ncnn CONFIG QUIET)
if(NOT ncnn_FOUND)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    set(NCNN_BUILD_TOOLS OFF CACHE BOOL "Build NCNN tools")
    set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "Build NCNN examples")
    set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "Build NCNN benchmark")
    set(NCNN_AVX512 OFF CACHE BOOL "Build NCNN AVX512 kernels")
    set(ncnn_archive "${CMAKE_BINARY_DIR}/ncnn-20250916.tar.gz")
    if(NOT EXISTS "${ncnn_archive}")
        set(ncnn_archive "https://codeload.github.com/Tencent/ncnn/tar.gz/refs/tags/20250916")
    endif()
    FetchContent_Declare(ncnn
        URL "${ncnn_archive}"
        URL_HASH SHA256=7d463f1e5061facd02b8af5e792e059088695cdcfcc152c8f4892f6ffe5eab1a)
    FetchContent_MakeAvailable(ncnn)
endif()

# 输出 OpenCV 信息
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

# 创建可执行程序
add_executable(OpenCV src/main.cpp src/board_detector.cpp src/camera_calibration.cpp src/pose_estimator.cpp
        src/measurement_filter.cpp src/live_monitor.cpp src/filter_panel.cpp src/live_pipeline.cpp)

# Release 模式开启 O3 优化
target_compile_options(OpenCV PRIVATE
        $<$<CONFIG:Release>:-O3>
)

# 引入头文件
target_include_directories(OpenCV PRIVATE include
        ${OpenCV_INCLUDE_DIRS}
)

# 链接 OpenCV 库
target_link_libraries(OpenCV PRIVATE
        ncnn
        Threads::Threads
        ${OpenCV_LIBS}
)

# MinGW 的 OpenMP 导入目标可能只传递编译选项，静态 NCNN 还需要链接运行库。
if(MINGW AND NCNN_OPENMP AND NOT NCNN_SIMPLEOMP)
    target_link_options(OpenCV PRIVATE -fopenmp)
endif()

option(BUILD_TESTING "Build pose, filter and live monitor tests" OFF)
if(BUILD_TESTING)
    enable_testing()
    add_executable(pose_tests tests/pose_estimator_test.cpp src/pose_estimator.cpp)
    target_include_directories(pose_tests PRIVATE include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(pose_tests PRIVATE ${OpenCV_LIBS})
    add_test(NAME board_pose COMMAND pose_tests)
    add_executable(filter_tests tests/measurement_filter_test.cpp src/measurement_filter.cpp)
    target_include_directories(filter_tests PRIVATE include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(filter_tests PRIVATE ${OpenCV_LIBS})
    add_test(NAME live_measurements COMMAND filter_tests)
    add_executable(monitor_tests tests/live_monitor_test.cpp src/live_monitor.cpp)
    target_include_directories(monitor_tests PRIVATE include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(monitor_tests PRIVATE ${OpenCV_LIBS})
    add_test(NAME live_monitor COMMAND monitor_tests)
    add_executable(panel_tests tests/filter_panel_test.cpp src/filter_panel.cpp src/measurement_filter.cpp)
    target_include_directories(panel_tests PRIVATE include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(panel_tests PRIVATE ${OpenCV_LIBS})
    add_test(NAME filter_panel COMMAND panel_tests)
    add_executable(pipeline_tests tests/live_pipeline_test.cpp src/live_pipeline.cpp src/board_detector.cpp)
    target_include_directories(pipeline_tests PRIVATE include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(pipeline_tests PRIVATE Threads::Threads ${OpenCV_LIBS})
    add_test(NAME live_tracking COMMAND pipeline_tests "${CMAKE_CURRENT_SOURCE_DIR}/test/image1.jpg")
endif()
