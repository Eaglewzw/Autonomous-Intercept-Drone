cmake_minimum_required(VERSION 3.18)
project(uav_vision_tracker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ---- ROS 2 依赖 ----
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(uav_common_msg REQUIRED)

# 使用与系统 cv_bridge 匹配的 OpenCV
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc highgui
    HINTS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/cmake/opencv4")
find_package(cv_bridge REQUIRED)

# ---- CUDA & ONNX Runtime GPU SDK (API >= 26) ----
find_package(CUDAToolkit REQUIRED)
set(ONNXRUNTIME_ROOT "/usr/local" CACHE PATH "Directory containing ONNX Runtime include/ and lib/")
find_path(ORT_INCLUDE onnxruntime_cxx_api.h
    HINTS "${ONNXRUNTIME_ROOT}"
    PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
    REQUIRED)
find_library(ORT_LIBRARY onnxruntime
    HINTS "${ONNXRUNTIME_ROOT}"
    PATH_SUFFIXES lib lib64
    REQUIRED)
get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)
find_library(ORT_CUDA_PROVIDER onnxruntime_providers_cuda
    HINTS "${ORT_LIB_DIR}"
    NO_DEFAULT_PATH
    REQUIRED)
find_library(ORT_SHARED_PROVIDER onnxruntime_providers_shared
    HINTS "${ORT_LIB_DIR}"
    NO_DEFAULT_PATH)

message(STATUS "uav_vision_tracker ONNX Runtime: ${ORT_LIBRARY}")

# ---- MAVTrack 推理核心静态库 ----
add_library(mavtrack_core STATIC
    src/gpu.cpp
    src/tracker.cpp
)
target_compile_features(mavtrack_core PUBLIC cxx_std_17)
target_include_directories(mavtrack_core
    PUBLIC include
    SYSTEM PRIVATE "${ORT_INCLUDE}" ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(mavtrack_core
    PUBLIC ${OpenCV_LIBS}
    PRIVATE "${ORT_LIBRARY}" "${ORT_CUDA_PROVIDER}" CUDA::cudart CUDA::nppial CUDA::nppidei
)
if(ORT_SHARED_PROVIDER)
    target_link_libraries(mavtrack_core PRIVATE "${ORT_SHARED_PROVIDER}")
endif()

# ---- ROS 2 端到端视觉检测跟踪节点 ----
add_executable(uav_vision_tracker
    src/main.cpp
    src/vision_tracker_node.cpp
)
target_include_directories(uav_vision_tracker PRIVATE
    include
    include/uav_vision_tracker
    ${OpenCV_INCLUDE_DIRS}
)
ament_target_dependencies(uav_vision_tracker
    rclcpp
    std_msgs
    sensor_msgs
    cv_bridge
    uav_common_msg
)
target_link_libraries(uav_vision_tracker
    mavtrack_core
    ${OpenCV_LIBS}
)
set_target_properties(uav_vision_tracker PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS uav_vision_tracker
    DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY config launch models
    DESTINATION share/${PROJECT_NAME}
)

ament_package()
