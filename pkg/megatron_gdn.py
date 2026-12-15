"""CPU execution of the archived Qwen training GDN with numerical device primitives."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from training_gdn import causal_conv, cp_recurrence, recurrence


class ShortConv(torch.nn.Conv1d):
    def __init__(self, hidden_size, kernel_size, bias):
        super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=bias)
        self.activation = "silu"

    def forward(self, x, cu_seqlens=None):
        ends = [0,x.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
        return causal_conv(x,self.weight[:,0],self.activation,ends), None


class GatedNorm(torch.nn.Module):
    def __init__(self, width, eps, activation, device, dtype):
        super().__init__()
        if activation not in ("silu", "swish"):
            raise ValueError("Unsupported output gate")
        self.weight = torch.nn.Parameter(torch.ones(width, dtype=dtype, device=device))
        self.eps = eps

    def forward(self, x, z):
        r = F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps)
        return (r * F.silu(z.float())).to(x.dtype)


@contextmanager
def cpu_gdn(archive):
    def kernel(q,k,v,g,beta,*,cp_context=None,A_log=None,dt_bias=None,cu_seqlens=None,**flags):
        if flags.get("initial_state") is not None or flags["output_final_state"] or not flags["use_qk_l2norm_in_kernel"]:
            raise ValueError("Unsupported training recurrence options")
        if cp_context is not None:
            if not flags.get("use_gate_in_kernel") or not flags.get("use_beta_sigmoid_in_kernel"):
                raise ValueError("Expected raw GDN gates in sequence parallel mode")
            return cp_recurrence(q,k,v,g,beta,A_log,dt_bias,cp_context), None
        use_gate = bool(flags.get("use_gate_in_kernel"))
        use_beta = bool(flags.get("use_beta_sigmoid_in_kernel"))
        if use_gate != use_beta:
            raise ValueError("Unsupported partial fused GDN gate/beta options")
        ends = [0,q.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
        if use_gate:
            if A_log is None or dt_bias is None:
                raise ValueError("Fused GDN gate requires A_log and dt_bias")
            return recurrence(q,k,v,g,beta,A_log,dt_bias,ends), None
        # Serial archived forward already transforms decay and beta. Preserve these values directly.
        return recurrence(q,k,v,g,beta,None,None,ends), None

    def context(packed, group, conv_kernel_size, batch_size, seq_global):
        return group, list(map(int,packed.cu_seqlens_q_cpu))
    def fast_conv(qkv, weight, activation, ctx):
        group, ends = ctx
        return causal_conv(qkv, weight, activation, ends, group)
    def slow_conv(*,x,weight,bias,activation,initial_state,output_final_state,cp_context):
        if bias is not None or initial_state is not None or output_final_state:
            raise ValueError("Unsupported training convolution options")
        return fast_conv(x, weight, activation, cp_context), None

    with ExitStack() as stack:
        for name, obj in (("ShortConvolution",ShortConv),("FusedRMSNormGated",GatedNorm),
                          ("get_chunk_gated_delta_rule",lambda backend: kernel),
                          ("get_cached_fla_cp_context",context),("fast_causal_conv1d_cp",fast_conv),
                          ("causal_conv1d",slow_conv)):
            stack.enter_context(patch.object(archive,name,obj,create=True))
        stack.enter_context(patch.object(archive.accelerator,"current_device",return_value="cpu"))
        yield


@contextmanager
def profiled_cp_gdn(archive, sample, calls, *, on_variant=None):
    """Execute full-size sequence-parallel model code with profiled CUDA autograd boundaries."""
    from kernel_storage import matches_profile, replay
    from megatron_cp import trace_cp_transfers

    profiles = sample["profiles"]
    variants = [("fused", profiles), *((name, prof) for name, prof in (sample.get("profile_variants") or {}).items())]

    def run_op(op_name, inputs, *, buffer_views=()):
        for variant_name, variant_profiles in variants:
            prof = variant_profiles.get(op_name)
            if prof is not None and matches_profile(prof, inputs, buffer_views=buffer_views):
                if on_variant is not None:
                    on_variant(op_name, variant_name)
                return replay(prof, inputs, buffer_views=buffer_views)
        return replay(profiles[op_name], inputs, buffer_views=buffer_views)

    def ctx(packed, group, conv_kernel_size, batch_size, seq_global):
        ends = list(map(int,packed.cu_seqlens_q_cpu))
        if (ends != sample["ends"] or group.rank()!=sample["rank"] or group.size()!=sample["world"]
                or batch_size != 1 or seq_global != sample["rows"]*group.size()):
            raise ValueError("CP workload not covered by this GPU profile")
        return group,ends

    def chunk(q,k,v,g,beta,A_log,dt_bias,**kwargs):
        return run_op("recurrence", (q,k,v,g,beta,A_log,dt_bias), buffer_views=(5, 6)), None

    def conv(x,weight,act,context):
        return run_op("conv", (x,weight), buffer_views=(1,))

    class Norm(GatedNorm):
        def forward(self,x,z):
            return run_op("norm", (x,z,self.weight), buffer_views=(2,))

    with ExitStack() as stack:
        stack.enter_context(cpu_gdn(archive))
        stack.enter_context(trace_cp_transfers(archive,calls))
        for name, obj in (("get_chunk_gated_delta_rule",lambda backend: chunk),("fast_causal_conv1d_cp",conv),
                          ("FusedRMSNormGated",Norm),("get_cached_fla_cp_context",ctx)):
            stack.enter_context(patch.object(archive,name,obj))
        stack.enter_context(patch.object(archive.accelerator,"current_device",return_value="meta"))
        yield
