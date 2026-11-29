cmake_minimum_required(VERSION 3.16)
project(gs3d_cann LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

set(SOC_VERSION "Ascend910_9382" CACHE STRING "")
set(RUN_MODE "npu" CACHE STRING "")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "")
set(ASCEND_PYTHON_EXECUTABLE "<shared_storage>" CACHE FILEPATH "")

if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
else()
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
endif()
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

ascendc_library(gs3d_kernels STATIC gs3d_rasterizer_kernel.cpp gs3d_preprocess_kernel.cpp gs3d_ssim_kernel.cpp gs3d_adam_kernel.cpp gs3d_binning_kernel.cpp gs3d_rasterizer_direct.cpp gs3d_preprocess_raw_kernel.cpp)

execute_process(
    COMMAND ${ASCEND_PYTHON_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})
execute_process(
    COMMAND ${ASCEND_PYTHON_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_NPU_PATH
)

add_library(gs3d_cann_ops SHARED torch_bridge.cpp)
target_include_directories(gs3d_cann_ops PRIVATE
    ${TORCH_INCLUDE_DIRS}
    /usr/local/conda/include/python3.11
    ${TORCH_NPU_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
)
target_link_directories(gs3d_cann_ops PRIVATE
    ${TORCH_NPU_PATH}/lib
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
)
target_link_libraries(gs3d_cann_ops PRIVATE
    gs3d_kernels
    ${TORCH_LIBRARIES}
    torch_npu
    ascendcl
)
target_compile_options(gs3d_cann_ops PRIVATE ${TORCH_CXX_FLAGS} -O3)
