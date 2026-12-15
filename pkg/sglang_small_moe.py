import os


class ArchivedSmallMoE:
    """Bind the archived SGLang forward method; replace its fused launch with assignment replay."""
    def __init__(self, source, placements):
        from sglang.srt.models import qwen2_moe
        from sglang_expert_worker import _load
        namespace = dict(vars(qwen2_moe), os=os)
        namespace["fused_gate_sigmoid_mul_add"] = lambda *a, **kw: qwen2_moe.fused_gate_sigmoid_mul_add(*a, **kw)
        _load(source, ["forward"], namespace, owner="Qwen2MoeSparseMoeBlock")
        self.forward = namespace["forward"]
        self.placements = placements

    def install(self, stack, block, kernel_name, fused):
        import sys
        from types import MethodType, ModuleType
        from unittest.mock import patch
        name = "sglang.kernels.ops.moe.hopper_bf16_moe_smallm"
        kernels = ModuleType(name)
        setattr(kernels, kernel_name, fused)
        original = MethodType(self.forward, block)
        def forward(*args, **kwargs):
            with patch.dict(sys.modules, {name: kernels}):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(block, "forward", forward))
