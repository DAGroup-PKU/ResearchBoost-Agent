CC ?= gcc
PYTHON ?= $(shell command -v python3.12 2>/dev/null || command -v python3 2>/dev/null || command -v python 2>/dev/null || echo python3)
REAL_LIBCUDA ?= $(shell for p in /usr/lib/x86_64-linux-gnu/libcuda.so.1 /lib64/libcuda.so.1; do [ -e "$$p" ] && { echo "$$p"; break; }; done)
REAL_LIBNVML ?= $(shell for p in /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 /lib64/libnvidia-ml.so.1; do [ -e "$$p" ] && { echo "$$p"; break; }; done)
BUILD_DIR := build

CFLAGS := -O2 -fPIC -Wall -Wextra -Wno-unused-parameter -pthread
LDFLAGS := -shared -ldl -lpthread

CUDA_CUSTOM := cuInit,cuDriverGetVersion,cuDeviceGetCount,cuDeviceGet,cuDeviceGetName,\
cuDeviceTotalMem,cuDeviceTotalMem_v2,cuDeviceComputeCapability,cuDeviceGetAttribute,\
cuDeviceGetProperties,cuCtxGetCurrent,cuDevicePrimaryCtxGetState,cuGetErrorName,\
cuGetErrorString,cuModuleGetLoadingMode,cuGetExportTable,cuGetProcAddress,cuGetProcAddress_v2,cuDevicePrimaryCtxRetain,\
cuCtxCreate,cuCtxCreate_v2,cuCtxCreate_v3,cuCtxCreate_v4,cuMemAlloc,cuMemAlloc_v2,\
cuMemAllocManaged,cuMemAllocPitch_v2,cuMemAllocAsync,cuModuleLoad,cuModuleLoadData,\
cuModuleLoadDataEx,cuModuleLoadFatBinary,cuDeviceGetPCIBusId,cuDeviceGetUuid,\
cuDeviceGetUuid_v2,cuDeviceGetByPCIBusId

NVML_CUSTOM := nvmlInit,nvmlInit_v2,nvmlInitWithFlags,nvmlShutdown,nvmlErrorString,\
nvmlSystemGetDriverVersion,nvmlSystemGetCudaDriverVersion,nvmlSystemGetCudaDriverVersion_v2,\
nvmlSystemGetNVMLVersion,nvmlDeviceGetCount,nvmlDeviceGetCount_v2,nvmlDeviceGetHandleByIndex,\
nvmlDeviceGetHandleByIndex_v2,nvmlDeviceGetIndex,nvmlDeviceGetName,nvmlDeviceGetUUID,\
nvmlDeviceGetPciInfo,nvmlDeviceGetPciInfo_v2,nvmlDeviceGetPciInfo_v3,\
nvmlDeviceGetMemoryInfo,nvmlDeviceGetMemoryInfo_v2,nvmlDeviceGetUtilizationRates,\
nvmlDeviceGetTemperature,nvmlDeviceGetPowerUsage,nvmlDeviceGetEnforcedPowerLimit,\
nvmlDeviceGetPowerManagementLimit,nvmlDeviceGetPerformanceState,nvmlDeviceGetPersistenceMode,\
nvmlDeviceGetDisplayActive,nvmlDeviceGetDisplayMode,nvmlDeviceGetComputeMode,\
nvmlDeviceGetMigMode,nvmlDeviceGetMinorNumber,nvmlDeviceGetCudaComputeCapability,\
nvmlDeviceGetClockInfo,nvmlDeviceGetComputeRunningProcesses,nvmlDeviceGetComputeRunningProcesses_v2,\
nvmlDeviceGetComputeRunningProcesses_v3,nvmlDeviceGetGraphicsRunningProcesses,\
nvmlDeviceGetGraphicsRunningProcesses_v2,nvmlDeviceGetGraphicsRunningProcesses_v3,\
nvmlDeviceGetHandleByUUID,nvmlDeviceGetHandleByPciBusId,nvmlDeviceGetHandleByPciBusId_v2,\
nvmlInternalGetExportTable,nvmlEventSetCreate,nvmlEventSetFree,nvmlDeviceGetEccMode,\
nvmlDeviceGetTemperatureV,nvmlDeviceGetPciInfoExt,\
nvmlDeviceIsMigDeviceHandle,nvmlDeviceGetMaxMigDeviceCount,nvmlDeviceGetTotalEccErrors,\
nvmlDeviceGetVirtualizationMode,nvmlDeviceValidateInforom

.PHONY: all clean

all: $(BUILD_DIR)/libcuda.so.1 $(BUILD_DIR)/libnvidia-ml.so.1 $(BUILD_DIR)/liboversub_flock.so

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cuda_trampolines.S: gen_trampolines.py cuda13_syms.txt | $(BUILD_DIR)
	$(PYTHON) gen_trampolines.py --lib $(REAL_LIBCUDA) --extra-syms-file cuda13_syms.txt --resolver oversub_cuda_resolve_slot --fallback-err 500 --exclude "$(CUDA_CUSTOM)" --out $@

$(BUILD_DIR)/nvml_trampolines.S: gen_trampolines.py | $(BUILD_DIR)
	$(PYTHON) gen_trampolines.py --lib $(REAL_LIBNVML) --resolver oversub_nvml_resolve_slot --fallback-err 3 --exclude "$(NVML_CUSTOM)" --out $@

$(BUILD_DIR)/oversub_client.o: oversub_client.c oversub_client.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/libcuda.so.1: libcuda_wrapper.c $(BUILD_DIR)/oversub_client.o $(BUILD_DIR)/cuda_trampolines.S
	$(CC) $(CFLAGS) $(LDFLAGS) -Wl,-soname,libcuda.so.1 \
		libcuda_wrapper.c $(BUILD_DIR)/oversub_client.o $(BUILD_DIR)/cuda_trampolines.S -o $@
	ln -sf libcuda.so.1 $(BUILD_DIR)/libcuda.so

$(BUILD_DIR)/libnvidia-ml.so.1: libnvml_wrapper.c $(BUILD_DIR)/oversub_client.o $(BUILD_DIR)/nvml_trampolines.S
	$(CC) $(CFLAGS) $(LDFLAGS) -Wl,-soname,libnvidia-ml.so.1 \
		libnvml_wrapper.c $(BUILD_DIR)/oversub_client.o $(BUILD_DIR)/nvml_trampolines.S -o $@
	ln -sf libnvidia-ml.so.1 $(BUILD_DIR)/libnvidia-ml.so

$(BUILD_DIR)/liboversub_flock.so: liboversub_flock.c $(BUILD_DIR)/oversub_client.o
	$(CC) $(CFLAGS) $(LDFLAGS) -Wl,-soname,liboversub_flock.so \
		liboversub_flock.c $(BUILD_DIR)/oversub_client.o -o $@ -lm

clean:
	rm -rf $(BUILD_DIR)
