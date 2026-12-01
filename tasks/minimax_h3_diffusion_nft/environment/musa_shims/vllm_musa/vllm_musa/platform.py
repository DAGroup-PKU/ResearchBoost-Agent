"""Pure-Python MUSA Platform implementation for vLLM 0.33 + vLLM-Omni Diffusion."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torchada  # noqa: F401
import torch
import torch_musa  # noqa: F401

from vllm.logger import init_logger
from vllm.platforms.interface import DeviceCapability, Platform, PlatformEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class MUSAPlatformBase(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "musa"
    device_type: str = "musa"
    dispatch_key: str = "MUSA"
    ray_device_key: str = "GPU"
    dist_backend: str = "mccl"
    device_control_env_var: str = "MUSA_VISIBLE_DEVICES"
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES",
    ]
    simple_compile_backend: str = "eager"

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    def is_cuda_alike(self) -> bool:
        return True

    def is_musa(self) -> bool:
        return True

    def is_sleep_mode_available(self) -> bool:
        return True

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return True

    @classmethod
    def import_kernels(cls) -> None:
        # Pure-Python MUSA mode: do not load NVIDIA CUDA _C shared libraries.
        return

    @classmethod
    def import_ir_kernels(cls) -> None:
        try:
            super().import_ir_kernels()
        except Exception as exc:
            logger.debug("import_ir_kernels fallback: %s", exc)

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: Any):
        from vllm.config.kernel import IrOpPriorityConfig

        return IrOpPriorityConfig.with_default(["native"])

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        if isinstance(device, int):
            torch.musa.set_device(device)
        else:
            torch.musa.set_device(device.index if device.index is not None else 0)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.musa.manual_seed_all(seed)

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        try:
            if not torch.musa.is_available():
                return None
            major, minor = torch.musa.get_device_capability(device_id)
            return DeviceCapability(major=major, minor=minor)
        except Exception:
            return None

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.musa.get_device_name(device_id)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        props = torch.musa.get_device_properties(device_id)
        return int(props.total_memory)

    @classmethod
    def is_fully_connected(cls, device_ids: list[int]) -> bool:
        return False

    @classmethod
    def log_warnings(cls) -> None:
        pass

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        torch.musa.reset_peak_memory_stats(device)
        return float(torch.musa.max_memory_allocated(device))

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return False

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        if vllm_config is None:
            return
        comp = getattr(vllm_config, "compilation_config", None)
        if comp is not None:
            try:
                from vllm.config.compilation import CompilationMode, CUDAGraphMode

                comp.mode = CompilationMode.NONE
                comp.cudagraph_mode = CUDAGraphMode.NONE
            except Exception:
                pass
        model_cfg = getattr(vllm_config, "model_config", None)
        if model_cfg is not None:
            model_cfg.enforce_eager = True
        cache_cfg = getattr(vllm_config, "cache_config", None)
        if cache_cfg is not None and cache_cfg.block_size is None:
            cache_cfg.block_size = 16


class MUSAPlatform(MUSAPlatformBase):
    pass
