"""Lightweight pure-Python vLLM MUSA platform plugin for vLLM-Omni Diffusion on MTT S5000."""
from __future__ import annotations

try:
    import torchada  # noqa: F401
    import torch  # noqa: F401
    import torch_musa  # noqa: F401
except Exception:
    pass

__version__ = "0.1.33"


def musa_platform_plugin() -> str | None:
    try:
        import torchada

        if torchada.is_musa_platform():
            return "vllm_musa.platform.MUSAPlatform"
    except Exception:
        pass
    try:
        import torch_musa  # noqa: F401

        return "vllm_musa.platform.MUSAPlatform"
    except Exception:
        pass
    return None
