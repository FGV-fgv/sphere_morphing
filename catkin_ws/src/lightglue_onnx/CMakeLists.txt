cmake_minimum_required(VERSION 3.0.2)
project(lightglue_onnx LANGUAGES CXX CUDA)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  nir_shared_lib
)

find_package(CUDA REQUIRED)
find_package(OpenCV REQUIRED)
set(ONNXRUNTIME_ROOT "/opt/onnxruntime-linux-x64-gpu-1.21.1")
set(ONNXRUNTIME_INCLUDE_DIRS "${ONNXRUNTIME_ROOT}/include")
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib")
if(NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "ONNX Runtime library not found!")
endif()
set(ONNXRUNTIME_LIBRARIES ${ONNXRUNTIME_LIBRARY})

message(STATUS "Found ONNXRuntime Library: ${ONNXRUNTIME_LIBRARIES}") # Debug message
message(STATUS "Using ONNXRuntime Include Dirs: ${ONNXRUNTIME_INCLUDE_DIRS}") # Debug message

catkin_package(
  INCLUDE_DIRS include ${ONNXRUNTIME_INCLUDE_DIRS}
  LIBRARIES lightglue_onnx ${ONNXRUNTIME_LIBRARIES}
  CATKIN_DEPENDS roscpp
  DEPENDS OpenCV
#  DEPENDS system_lib
)

include_directories(include)
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  # ${onnxruntime_INCLUDE_DIRS}
  ${ONNXRUNTIME_INCLUDE_DIRS}
  ${CUDA_INCLUDE_DIRS}
)

# add_executable(demo src/demo.cpp)

# target_link_libraries(demo
#   ${catkin_LIBRARIES}
#   ${OpenCV_LIBS}
#   # ${onnxruntime_LIBRARIES}
#   ${ONNXRUNTIME_INCLUDE_DIRS}
# )

# install(TARGETS demo
#   RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
# )

set(sample1
  demo
  onnx_test
  tensorRT_test
)
foreach(file ${sample1})
    add_executable(${file}  src/sample/${file}.cpp) 
    add_dependencies(${file} ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(${file} ${catkin_LIBRARIES} ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARIES})
endforeach(file)

set(sample2
  shared_tool_test
)
foreach(file ${sample2})
    add_executable(${file}  src/sample/${file}.cpp
                            src/shared/lightglue_cpu_tool.cpp) 
    add_dependencies(${file} ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(${file} ${catkin_LIBRARIES} ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARIES})
endforeach(file)

set(sample3
  superpoint_test
)
foreach(file ${sample3})
    add_executable(${file}  src/sample/${file}.cpp
                            src/shared/lightglue_kernel_module.cu) 
    add_dependencies(${file} ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(${file} ${catkin_LIBRARIES} ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARIES} ${CUDA_LIBRARIES})
endforeach(file)


# 共有ライブラリ用
# file(GLOB SRCS src/shared/*.cpp src/shared/*.cu src/shared/*.hpp* ${INTERNAL_INCLUDE_DIR}/lightglue_onnx/*.hpp*)
# add_library(${PROJECT_NAME} SHARED ${SRCS})
# target_include_directories(${PROJECT_NAME} PRIVATE 
#     ${INTERNAL_INCLUDE_DIR} 
#     ${OpenCV_INCLUDE_DIRS} 
#     ${ONNXRUNTIME_INCLUDE_DIRS}
# )
# target_link_libraries(${PROJECT_NAME}
#   PUBLIC
#     ${OpenCV_LIBS}
#     ${catkin_LIBRARIES}
#     ${ONNXRUNTIME_LIBRARIES}
# )

# 各CUDAファイルを別々の動的ライブラリとして作成
add_library(lightglue_kernels_lib SHARED src/shared/lightglue_kernel_module.cu)
add_library(split4_superpoint_kernels_lib SHARED src/shared/split4_superpoint_kernel_module.cu)
add_library(split2_superpoint_kernels_lib SHARED src/shared/split2_superpoint.cu)
add_library(simple_superpoint_kernels_lib SHARED src/shared/simple_superpoint.cu)

# 各ライブラリの設定
set_target_properties(lightglue_kernels_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

set_target_properties(split4_superpoint_kernels_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

set_target_properties(split2_superpoint_kernels_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

set_target_properties(simple_superpoint_kernels_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# CUDAライブラリにも必要なヘッダーとライブラリをリンク
target_include_directories(lightglue_kernels_lib PRIVATE
    ${INTERNAL_INCLUDE_DIR} 
    ${OpenCV_INCLUDE_DIRS} 
    ${CUDA_INCLUDE_DIRS}
)

target_include_directories(split4_superpoint_kernels_lib PRIVATE
    ${INTERNAL_INCLUDE_DIR} 
    ${OpenCV_INCLUDE_DIRS} 
    ${CUDA_INCLUDE_DIRS}
)

target_include_directories(split2_superpoint_kernels_lib PRIVATE
    ${INTERNAL_INCLUDE_DIR} 
    ${OpenCV_INCLUDE_DIRS} 
    ${CUDA_INCLUDE_DIRS}
)

target_include_directories(simple_superpoint_kernels_lib PRIVATE
    ${INTERNAL_INCLUDE_DIR} 
    ${OpenCV_INCLUDE_DIRS} 
    ${CUDA_INCLUDE_DIRS}
)

target_link_libraries(lightglue_kernels_lib
    PRIVATE
        ${OpenCV_LIBS}
        ${CUDA_LIBRARIES}
        cudart
)

target_link_libraries(split4_superpoint_kernels_lib
    PRIVATE
        ${OpenCV_LIBS}
        ${CUDA_LIBRARIES}
        cudart
)

target_link_libraries(split2_superpoint_kernels_lib
    PRIVATE
        ${OpenCV_LIBS}
        ${CUDA_LIBRARIES}
        cudart
)

target_link_libraries(simple_superpoint_kernels_lib
    PRIVATE
        ${OpenCV_LIBS}
        ${CUDA_LIBRARIES}
        cudart
)




# 共有ライブラリ用の準備
set(INTERNAL_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

# 共有ライブラリ用
file(GLOB CPP_SRCS src/shared/*.cpp)
# file(GLOB CUDA_SRCS src/shared/*.cu)
file(GLOB HPP_SRCS 
    src/shared/*.hpp* 
    ${INTERNAL_INCLUDE_DIR}/lightglue_onnx/*.hpp*
)

add_library(${PROJECT_NAME} SHARED 
  ${CPP_SRCS} 
  ${HPP_SRCS})

# CUDAファイルのコンパイルオプション
set_target_properties(${PROJECT_NAME} PROPERTIES 
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_SEPARABLE_COMPILATION ON)
# set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)

target_include_directories(${PROJECT_NAME} PUBLIC
    ${INTERNAL_INCLUDE_DIR} 
    ${OpenCV_INCLUDE_DIRS} 
    ${ONNXRUNTIME_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
    # lightglue_kernels_lib
    # split_superpoint_kernels_lib
)

target_link_libraries(${PROJECT_NAME}
  PUBLIC
    ${OpenCV_LIBS}
    ${catkin_LIBRARIES}
    ${ONNXRUNTIME_LIBRARIES}
    ${CUDA_LIBRARIES}
    cuda
    cudart
    lightglue_kernels_lib
    split4_superpoint_kernels_lib
    split2_superpoint_kernels_lib
    simple_superpoint_kernels_lib
)