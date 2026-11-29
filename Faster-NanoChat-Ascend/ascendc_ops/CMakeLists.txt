cmake_minimum_required(VERSION 3.16)
project(nanochat_ascendc LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

set(SOC_VERSION "Ascend910_9382" CACHE STRING "")
set(RUN_MODE "npu" CACHE STRING "")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "")
set(ASCEND_PYTHON_EXECUTABLE "<shared_storage>" CACHE FILEPATH "")

if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
else()
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
endif()
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

ascendc_library(nanochat_kernels STATIC nanochat_kernels.cpp)

execute_process(
    COMMAND ${ASCEND_PYTHON_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
string(REGEX REPLACE "\n.*" "" TORCH_CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})
execute_process(
    COMMAND ${ASCEND_PYTHON_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_NPU_PATH
)
string(REGEX REPLACE "\n.*" "" TORCH_NPU_PATH "${TORCH_NPU_PATH}")

add_library(nanochat_ascendc SHARED torch_bridge.cpp)
target_include_directories(nanochat_ascendc PRIVATE
    ${TORCH_INCLUDE_DIRS}
    /usr/local/conda/include/python3.11
    ${TORCH_NPU_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
)
target_link_directories(nanochat_ascendc PRIVATE
    ${TORCH_NPU_PATH}/lib
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
)
target_link_libraries(nanochat_ascendc PRIVATE
    nanochat_kernels
    ${TORCH_LIBRARIES}
    torch_npu
    ascendcl
)
target_compile_options(nanochat_ascendc PRIVATE ${TORCH_CXX_FLAGS} -O3)
