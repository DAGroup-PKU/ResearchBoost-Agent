"""Recompute a routed block inside the archived schedule on a PP2 x EP8 logical CPU mesh."""
try:
    from collections import Counter
    from contextlib import ExitStack, contextmanager, nullcontext
    from hashlib import sha256
    import json
    import os
    from pathlib import Path
    import sys
    import tempfile
    from unittest.mock import patch
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'pkg'))
    from sft_execution import observe_edits, record

    edit_hits = None
    if __name__ == '__main__' and '--observe-edits' in sys.argv:
        edit_hits = observe_edits(json.loads(Path('/edits.json').read_bytes()))
    if __name__ == "__main__":
        from sft_submission import apply_slime_environment
        apply_slime_environment()

    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from torch.utils._python_dispatch import TorchDispatchMode


    class DeviceWork(TorchDispatchMode):
        """Detect tensor work outside the priced primitives, including in helpers.

        Compare multiplicities, not Python call order. Skip host control tensors
        (Gloo metadata and scalar token counters). Device geometry, dtypes and
        scalar constants matter even when the output shape would not change.
        """
        def __init__(self, *, on_offload_clone=None):
            super().__init__()
            self.calls = Counter()
            self._paused = 0
            self._on_offload_clone = on_offload_clone

        @contextmanager
        def pause(self):
            self._paused += 1
            try:
                yield
            finally:
                self._paused -= 1

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = func(*args, **kwargs)
            if self._paused or func is torch.ops.aten.detach.default:
                return result
            if (func is torch.ops.aten.clone.default and args
                    and isinstance(args[0], torch.Tensor) and args[0].is_meta
                    and self._on_offload_clone is not None
                    and self._on_offload_clone(args[0])):
                return result
            if any(isinstance(t, torch.Tensor) and t.is_meta for t in (*args, result)):
                def signature(value):
                    if isinstance(value, torch.Tensor):
                        return (tuple(value.shape), str(value.dtype))
                    if isinstance(value, (list, tuple)):
                        return tuple(map(signature, value))
                    if isinstance(value, (int, float, bool, str)) or value is None:
                        return value
                    return type(value).__name__
                operands = signature(args), signature(sorted(kwargs.items())), signature(result)
                self.calls[(str(func), operands)] += 1
            return result

        def digest(self):
            return sha256(repr(sorted(self.calls.items(), key=repr)).encode()).hexdigest()


    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer

    from megatron_dispatch import routed_forward, training_dispatch
    from megatron_experts import build_routed_mlp, checkpoint_device
    from megatron_shared import shared_expert
    from megatron_grouped_mm import load_grouped_linear, measured_grouped_gemms
    from megatron_pipeline import profile_stage, run_stage
    from megatron_optimizer_layout import local_shards
    from megatron_optimizer_worker import step_local_shards, step_device_shards
    from virtual_cuda_stream import virtual_cuda_stream


    def worker(rank, address, base, local_layers, microbatches, gdn_config=None, attention_profile=None, ddp_accumulation=False, sft_response=None, numerical_routes=False, overlap_ddp=False, router_seed=122, device_budgets=None):
        torch.set_num_threads(1)
        dist.init_process_group("gloo", init_method="file://" + address, world_size=16, rank=rank)
        try:
            stage, ep_rank = divmod(rank, 8)
            from sft_submission import virtual_pipeline_size
            vpp_size = virtual_pipeline_size() if sft_response is not None else None
            if attention_profile:
                parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                         expert_model_parallel_size=8,
                                                         virtual_pipeline_model_parallel_size=vpp_size,
                                                         create_gloo_process_groups=False)
                ep = parallel_state.get_expert_model_parallel_group()
                pp = parallel_state.get_pipeline_model_parallel_group()
                tp = parallel_state.get_tensor_model_parallel_group()
                cp = parallel_state.get_context_parallel_group()
            else:
                for i in range(2):
                    group = dist.new_group(list(range(8*i, 8*i+8)))
                    if stage == i:
                        ep = group
                for i in range(8):
                    group = dist.new_group([i, i+8])
                    if i == ep_rank:
                        pp = group
                for i in range(16):
                    group = dist.new_group([i])
                    if i == rank:
                        tp = group
                cp = ep
            rows, width, topk = 16384, 3072, 8
            ids = (torch.arange(rows)[:, None] + torch.arange(topk)[None, :] * 32 + ep_rank) % 256
            from training_timeline import ddp_bucket_lookup, PhaseCosts, covered_pipeline_us, pp_pair_lookup, replay_pp_pair, replay_training_mesh
            trace_dir = os.environ.get("TRANSFER_LAW_TRAINING_TRACE_DIR")
            program = None
            if "--reconstruct" in sys.argv:
                path = Path(sys.argv[sys.argv.index("--reconstruct") + 1])
                program = json.loads(path.read_text())[stage]
                if not (trace_dir and sft_response and ddp_accumulation and numerical_routes and local_layers is None):
                    raise ValueError("Reconstruction requires a complete routed training step")

            class SFTPhases(PhaseCosts):
                # The observer lives outside the native schedule. Index actual operator
                # calls instead of trusting a schedule's description of its work.
                @contextmanager
                def phase(self, direction, microbatch):
                    with super().phase(direction, microbatch):
                        start = len(self.activity)
                        yield
                        self.current["span"] = [start, len(self.activity)]

            phase_costs = SFTPhases() if trace_dir else PhaseCosts()
            def operands(*geometry):
                return (dict(operands=geometry),) * 2
            gemm_us = {} if trace_dir else measured_grouped_gemms()
            if not trace_dir and (grouped_profile := os.environ.get("TRANSFER_LAW_GROUPED_PROFILE")):
                gemm_us.update(measured_grouped_gemms(grouped_profile))
            def grouped_event(*event):
                events.append(event)
                if trace_dir:
                    phase_costs.activity.append(dict(grouped_gemm=event))
                else:
                    phase_costs.add("gemm_" + event[0], gemm_us.get(event))
            events = []
            grouped = load_grouped_linear(base / "extensions/torch_grouped_mm.py", grouped_event)
            device_work_ref = [None]
            def pause_device_work():
                dw = device_work_ref[0]
                return dw.pause() if dw is not None else nullcontext()
            with training_dispatch(ep, [0]*8, pause_device_work=pause_device_work) as backend, checkpoint_device(), ExitStack() as context:
                transfers = []
                gdn_active_ops = []
                def on_gdn_variant(op_name, variant_name):
                    if gdn_active_ops:
                        gdn_active_ops[-1].append((op_name, variant_name))
                if gdn_config:
                    from slime_plugins.models import qwen3_5 as archive
                    from megatron_gdn import profiled_cp_gdn
                    gdn_profile = os.environ.get("TRANSFER_LAW_GDN_PROFILE", root / "gpu_unit/data/train_gdn_cp8_sm90.json")
                    profiles = json.loads(Path(gdn_profile).read_text())
                    sample = profiles["entries"][ep_rank]
                    context.enter_context(profiled_cp_gdn(archive, sample, transfers, on_variant=on_gdn_variant))
                    context.enter_context(patch.object(archive, "_TERMSNorm", None))
                    context.enter_context(patch.object(parallel_state, "get_context_parallel_group", return_value=cp))
                    context.enter_context(patch.object(parallel_state, "get_context_parallel_world_size", return_value=8))
                    context.enter_context(patch.object(parallel_state, "get_pipeline_model_parallel_rank", return_value=stage))
                    packed = SimpleNamespace(cu_seqlens_q_cpu=sample["ends"],
                                             cu_seqlens_q=torch.tensor(sample["ends"], dtype=torch.int32))
                    rotary = None
                    if attention_profile:
                        from megatron.core.packed_seq_params import PackedSeqParams
                        from megatron_full_attention import profiled_attention
                        from sft_submission import cp_communication
                        submitted = os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES")
                        cp_modes = cp_communication(48) if submitted else None
                        if attention_profile == "submission":
                            modes = {cp_modes} if isinstance(cp_modes, str) else set(cp_modes)
                            profiles = [root / f"gpu_unit/data/train_attn_{mode}_cp8_sm90.json" for mode in modes]
                        else:
                            profiles = [Path(attention_profile)]
                        attn_samples = {}
                        for path in profiles:
                            entry = json.loads(path.read_text())["entries"][ep_rank]
                            if (entry["ends"], entry["world"], entry["rank"]) != (sample["ends"], cp.size(), ep_rank):
                                raise ValueError("Attention calibration does not match sequence layout and rank")
                            attn_samples[entry["comm"]] = entry
                        offsets = packed.cu_seqlens_q
                        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                                                 cu_seqlens_q_padded=offsets, cu_seqlens_kv_padded=offsets,
                                                 max_seqlen_q=sample["ends"][-1], max_seqlen_kv=sample["ends"][-1])
                        packed.cu_seqlens_q_cpu = sample["ends"]
                        rotary = torch.empty(sample["ends"][-1], 1, 1, 64, device="meta")
                    args = SimpleNamespace(hf_checkpoint=gdn_config, sequence_parallel=False)

                from sft_submission import recomputation
                granularity, modules = recomputation(["moe_act", "layernorm"])
                whole_stage = local_layers is None
                if sft_response is not None:
                    from megatron_training_model import build_stage, build_stage_chunks
                    from routing_workload import deepep_num_sms
                    num_sms = deepep_num_sms()
                    if vpp_size is not None:
                        boundaries = build_stage_chunks(gdn_config, recompute_modules=["moe_act", "layernorm"], num_sms=num_sms)
                        boundary = boundaries[0]
                        layers = [layer for b in boundaries for layer in b.decoder.layers]
                    else:
                        boundary = build_stage(gdn_config, recompute_modules=["moe_act", "layernorm"], num_sms=num_sms)
                        boundaries = [boundary]
                        layers = boundary.decoder.layers if whole_stage else boundary.decoder.layers[-local_layers:]
                    layer_numbers = [layer.layer_number for layer in layers]
                    gdn_layers = {layer.layer_number for layer in layers if hasattr(layer.self_attention, "linear_attn")}
                else:
                    local_layers = 24 if whole_stage else local_layers
                    end = (stage + 1) * 24
                    layer_numbers = range(end - local_layers + 1, end + 1)
                    gdn_layers = {number for number in layer_numbers if number % 4}
                local_layers = len(layer_numbers)

                class Stage(torch.nn.Module):
                    def __init__(self, number):
                        super().__init__()
                        self.experts = build_routed_mlp(width, 1024, 32, grouped, "meta", True)
                        self.shared = shared_expert(width, 1024, "meta", torch.bfloat16, tp_group=tp)
                        self.config = SimpleNamespace(recompute_granularity=granularity, recompute_modules=modules if modules is not None else ["core_attn"], cuda_graph_impl=None,
                                                      num_layers=48)
                        self.attention = None
                        if gdn_config and number in gdn_layers:
                            self.config.params_dtype = torch.bfloat16
                            with torch.device("meta"):
                                self.attention = archive.Attention(args, self.config, number).bfloat16()
                        elif attention_profile:
                            layer_number = number
                            mode = cp_modes[layer_number-1] if isinstance(cp_modes, list) else cp_modes
                            if mode is None:
                                mode, = attn_samples
                            if mode not in attn_samples:
                                raise ValueError(f"Missing attention calibration for submitted CP mode {mode}")
                            self.attn_sample = attn_samples[mode]
                            self.attention = context.enter_context(profiled_attention(
                                gdn_config, self.attn_sample, layer_number,
                                recompute_granularity="selective" if granularity == "selective" else None,
                                recompute_modules=self.config.recompute_modules if granularity == "selective" else None,
                            ))
                        self.router = SimpleNamespace(set_layer_number=lambda n: None)
                        self.moe_layer_recompute = granularity == "selective" and "moe" in self.config.recompute_modules
                        # Only the diagnostic path has no native MoELayer. For SFT,
                        # build_stage already ran both native policy sites on the real
                        # layer; never evaluate them a second time on this stand-in.
                        if sft_response is None:
                            with patch.object(parallel_state, "model_parallel_is_initialized", return_value=True), \
                                    patch.object(parallel_state, "get_pipeline_model_parallel_rank", return_value=stage):
                                BaseMoELayer.set_layer_number(self, number)

                    def forward(self, x):
                        if self.attention is not None:
                            x = x + self.attention(x, None, packed_seq_params=packed, rotary_pos_emb=rotary)[0]
                        def expert_region(x):
                            shared_output = self.shared(x)
                            probs = x.flatten(0, 1)[:, :topk].float().softmax(-1)
                            y = routed_forward(backend, self.experts, x.view(rows, width), ids, probs, ep, 256)
                            return y.reshape_as(x) + shared_output
                        if self.moe_layer_recompute:
                            return tensor_parallel.checkpoint(expert_region, False, x)
                        return expert_region(x)

                model = torch.nn.Sequential(*(Stage(i) for i in layer_numbers))
                execution_model = model
                def source(i):
                    return torch.empty((rows, 1, width), device="meta", dtype=torch.bfloat16, requires_grad=True)

                if sft_response is not None:
                    from megatron_dispatch import cpu_flex_dispatch
                    from megatron_router import cpu_router
                    from megatron_sft import SFTPipelineStage, emulate_rmsnorm

                    context.enter_context(cpu_router())
                    def verify_routes(layer):
                        from megatron_router import synthetic_route_lookup
                        from routing_workload import bind_dispatch_routes
                        manager = layer.mlp.token_dispatcher._comm_manager
                        if '--frozen-routes' in sys.argv:
                            from sft_inputs import frozen_routes
                            native_ids = frozen_routes('/routes', ep_rank)
                        else:
                            native_ids = synthetic_route_lookup(layer.mlp.router, manager, ep_rank, rows, seed=router_seed)
                        expected = None

                        def lookup(number, microbatch):
                            nonlocal expected
                            assignments = native_ids(number, microbatch)
                            counts = torch.bincount(assignments.flatten(), minlength=manager.num_experts)
                            dist.all_reduce(counts, group=ep)
                            expected = counts.chunk(ep.size())[ep_rank]
                            return assignments

                        def check_counts(_, args):
                            assert expected is not None and torch.equal(args[1].cpu(), expected)
                            assert args[0].shape[0] == expected.sum().item()

                        context.enter_context(layer.mlp.experts.register_forward_pre_hook(check_counts))
                        context.enter_context(bind_dispatch_routes(manager, layer.layer_number, lookup))

                    if trace_dir:
                        shared_times = operands(rows, width)
                    else:
                        shared_profile = json.loads((root / "gpu_unit/data/train_shared_expert_sm90.json").read_text())
                        assert shared_profile["rows"] == rows and shared_profile["hidden"] == width
                        shared_times = [1000*t for t in shared_profile["median_ms"]]
                    from megatron.core.transformer.moe import experts as native_experts
                    ep_entry = None
                    activation_times = {}
                    ep_profile = os.environ.get("TRANSFER_LAW_DEEPEP_PROFILE", root / "gpu_unit/data/train_moe_ep8_sm90.json")
                    if ep_profile and not trace_dir:
                        records = json.loads(Path(ep_profile).read_text())["entries"]
                        ep_entry = next(r for r in records if r["rank"] == ep_rank)
                        activation_times = {(a["rows"], a["width"]): [1000*t for t in a["median_ms"]]
                                            for r in records for a in r.get("activations", [])}
                    swiglu = native_experts.weighted_bias_swiglu_impl
                    def weighted_activation(x, bias, probs, save_fp8):
                        output = swiglu(x, bias, probs, save_fp8)
                        calibrated = (not save_fp8 and bias is None and x.dtype == torch.bfloat16
                                      and probs.dtype == torch.float32 and probs.shape == (x.shape[0], 1))
                        times = (operands(*x.shape) if trace_dir else activation_times.get(tuple(x.shape))) if calibrated else None
                        return phase_costs.measured_output("weighted_swiglu", output, times or (None, None))
                    context.enter_context(patch.object(native_experts, "weighted_bias_swiglu_impl", weighted_activation))
                    router_us = operands(rows, width, 256) if trace_dir else (None, None)
                    if ep_entry:
                        r = ep_entry["router"]
                        if (r["rows"], r["hidden"], r["experts"]) != (rows, width, 256):
                            raise ValueError("Router calibration geometry mismatch")
                        router_us = [1000*t for t in r["median_ms"]]
                    def route_observation(module, inputs, output):
                        # Synthetic value fixtures separately call the router on 512 concrete vectors.
                        if inputs[0].is_meta:
                            phase_costs.measured_output("router", output, router_us)
                    def instrument_reorder(manager, method, name):
                        original = getattr(manager, method)
                        def invoke(x):
                            out = original(x)
                            sample = getattr(manager.handle, "matches_calibration", None)
                            times = operands(num_sms, sample) if trace_dir else sample.get(name) if isinstance(sample, dict) else None
                            return phase_costs.measured_output(name, out, times or (None, None))
                        context.enter_context(patch.object(manager, method, invoke))

                    core_attention_stats = []
                    gdn_call_depth = [0]
                    class _EnterGDN(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx, t):
                            return t.view_as(t)
                        @staticmethod
                        def backward(ctx, grad):
                            dw = device_work_ref[0]
                            if dw is not None:
                                dw._paused -= 1
                            return grad

                    class _ExitGDN(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx, t):
                            return t.view_as(t)
                        @staticmethod
                        def backward(ctx, grad):
                            dw = device_work_ref[0]
                            if dw is not None:
                                dw._paused += 1
                            return grad
                    if hasattr(archive, "_apply_zz_contig_schedule"):
                        orig_apply_zz = archive._apply_zz_contig_schedule
                        def tracked_apply_zz(*args, **kwargs):
                            dw = device_work_ref[0]
                            with dw.pause() if dw is not None else nullcontext():
                                return orig_apply_zz(*args, **kwargs)
                        context.enter_context(patch.object(archive, "_apply_zz_contig_schedule", tracked_apply_zz))
                    if hasattr(archive, "_ZigzagToContig") and hasattr(archive, "_ContigToZigzag"):
                        expected_zz_schedule = archive.get_cached_thd_zz_contig_schedule(
                            packed, cp.size(), rows * cp.size()
                        )
                        cp_redist_times = operands(rows, sample["ends"]) if trace_dir else (None, None)
                        def _wrap_cp_autograd(orig_cls, op_name):
                            class _TrackedCPRedist:
                                @staticmethod
                                def apply(x, group, schedule):
                                    out = orig_cls.apply(x, group, schedule)
                                    if gdn_call_depth[0] == 0 and isinstance(x, torch.Tensor) and x.is_meta:
                                        if (group is not cp
                                                or schedule != expected_zz_schedule
                                                or tuple(x.shape) != (rows, 1, width)
                                                or x.dtype != torch.bfloat16):
                                            raise ValueError(f"Unsupported {op_name} tensor, group, or schedule")
                                        return phase_costs.measured_output(op_name, out, cp_redist_times)
                                    return out
                            return _TrackedCPRedist
                        context.enter_context(patch.object(
                            archive, "_ZigzagToContig", _wrap_cp_autograd(archive._ZigzagToContig, "cp_zz_contig")))
                        context.enter_context(patch.object(
                            archive, "_ContigToZigzag", _wrap_cp_autograd(archive._ContigToZigzag, "cp_contig_zz")))
                    for layer, block in zip(layers, model):
                        context.enter_context(layer.mlp.router.register_forward_hook(route_observation))
                        layer.self_attention = block.attention
                        block.attention = None
                        attention = layer.self_attention
                        if hasattr(attention, "linear_attn"):
                            native = attention.linear_attn
                            orig_gdn_fwd = native.forward_cp_seqcp
                            gdn_times = operands(rows, sample["ends"]) if trace_dir else sample["median_us"]
                            gdn_contig_times = operands(rows, sample["ends"]) if trace_dir else (None, None)
                            out_proj_calls = [0]
                            context.enter_context(native.out_proj.register_forward_hook(
                                lambda _m, _inp, _out, _c=out_proj_calls: _c.__setitem__(0, _c[0] + 1)
                            ))
                            def tracked_gdn_fwd(*args, _orig=orig_gdn_fwd, _gdn=gdn_times, _cg=gdn_contig_times,
                                                _native=native, _out_proj=out_proj_calls, **kwargs):
                                already_contig = bool(kwargs.get("already_contig", args[3] if len(args) > 3 else False))
                                hs = args[0] if args else kwargs.get("hidden_states")
                                dw = device_work_ref[0]
                                bracket = (dw is not None and torch.is_grad_enabled()
                                           and torch.is_tensor(hs) and hs.requires_grad)
                                enter_node = None
                                call_args = args
                                call_kwargs = kwargs
                                call_ops = []
                                before_out_proj = _out_proj[0]
                                gdn_call_depth[0] += 1
                                gdn_active_ops.append(call_ops)
                                for _sub in _native.modules():
                                    for _hook in tuple(_sub._forward_pre_hooks.values()):
                                        _hook(_sub, ())
                                if dw is not None:
                                    dw._paused += 1
                                try:
                                    if bracket:
                                        hs_in = _EnterGDN.apply(hs)
                                        enter_node = hs_in.grad_fn
                                        if args:
                                            call_args = (hs_in, *args[1:])
                                        else:
                                            call_kwargs = dict(kwargs, hidden_states=hs_in)
                                    output = _orig(*call_args, **call_kwargs)
                                    if bracket:
                                        if not (torch.is_tensor(output) and output.requires_grad and output.grad_fn is not None):
                                            raise ValueError("GDN output lost autograd dependency")
                                        reached_enter = False
                                        reached_out_proj = False
                                        stack = [output.grad_fn]
                                        seen = set()
                                        while stack:
                                            node = stack.pop()
                                            if node is None or node in seen:
                                                continue
                                            seen.add(node)
                                            if node is enter_node:
                                                reached_enter = True
                                                continue
                                            if node.name() == "torch::autograd::AccumulateGrad":
                                                if getattr(node, "variable", None) is _native.out_proj.weight:
                                                    reached_out_proj = True
                                                continue
                                            for nxt, _ in node.next_functions:
                                                if nxt is not None and nxt not in seen:
                                                    stack.append(nxt)
                                        if not reached_enter or not reached_out_proj:
                                            raise ValueError("GDN output missing required autograd dependencies")
                                        output = _ExitGDN.apply(output)
                                finally:
                                    if dw is not None:
                                        dw._paused -= 1
                                    gdn_active_ops.pop()
                                    gdn_call_depth[0] -= 1
                                if torch.is_tensor(hs) and (not torch.is_tensor(output) or output.shape != hs.shape or output.dtype != hs.dtype):
                                    raise ValueError("GDN output shape or dtype mismatch")
                                if _out_proj[0] - before_out_proj != 1:
                                    raise ValueError("Inconsistent GDN out_proj execution")
                                op_variants = {}
                                op_counts = Counter()
                                for op_name, variant_name in call_ops:
                                    op_counts[op_name] += 1
                                    op_variants[op_name] = variant_name
                                if (op_counts["conv"] != 1 or op_counts["recurrence"] != 1 or op_counts["norm"] != 1
                                        or op_variants["conv"] != op_variants["recurrence"]
                                        or op_variants["conv"] not in ("fused", "sep_inproj")):
                                    raise ValueError("Inconsistent GDN sub-op execution")
                                variant = op_variants["conv"]
                                if variant == "sep_inproj":
                                    if already_contig:
                                        return phase_costs.measured_output("gdn_contig_sep", output, _cg)
                                    return phase_costs.measured_output("gdn_sep", output, _cg)
                                if already_contig:
                                    return phase_costs.measured_output("gdn_contig", output, _cg)
                                return phase_costs.measured_output("gdn", output, _gdn)
                            context.enter_context(patch.object(native, "forward_cp_seqcp", tracked_gdn_fwd))
                        else:
                            measured = (operands(block.attn_sample["comm"], rows, sample["ends"]) if trace_dir else
                                        [1000*t for t in block.attn_sample["peak_and_time"][2:]])
                            stats = [0, 0]
                            core_attention_stats.append(stats)
                            in_attn_fwd = [0]
                            orig_core_fwd = attention.core_attention.forward
                            def tracked_core_fwd(*args, _orig=orig_core_fwd, _stats=stats, _in_attn=in_attn_fwd,
                                                 _measured=measured, **kwargs):
                                _stats[0] += 1
                                dw = device_work_ref[0]
                                with dw.pause() if dw is not None else nullcontext():
                                    out = _orig(*args, **kwargs)
                                if _in_attn[0] == 0:
                                    # Selective core_attn recomputation re-invokes core_attention.forward
                                    # directly from CheckpointFunction.backward outside SelfAttention.forward.
                                    phase_costs.add("core_attn_fwd", _measured[0] if trace_dir else None)
                                if torch.is_grad_enabled() and isinstance(out, torch.Tensor) and out.requires_grad:
                                    out.register_hook(lambda grad, _s=_stats: _s.__setitem__(1, _s[1] + 1))
                                return out
                            context.enter_context(patch.object(attention.core_attention, "forward", tracked_core_fwd))

                            orig_attn_fwd = attention.forward
                            def tracked_attn_fwd(*args, _orig=orig_attn_fwd, _stats=stats, _measured=measured,
                                                 _in_attn=in_attn_fwd, **kwargs):
                                before = _stats[0]
                                _in_attn[0] += 1
                                try:
                                    output = _orig(*args, **kwargs)
                                finally:
                                    _in_attn[0] -= 1
                                ran = _stats[0] - before
                                if ran == 1:
                                    return phase_costs.measured_output("attention", output, _measured)
                                if ran > 1:
                                    raise ValueError("Multiple core_attention executions in one SelfAttention.forward")
                                phase_costs.add("attn_proj_only_fwd", _measured[0] if trace_dir else None)
                                tensor = output[0] if isinstance(output, tuple) else output
                                if torch.is_grad_enabled() and tensor.requires_grad:
                                    tensor.register_hook(lambda grad: phase_costs.add("attention_bwd", _measured[1]))
                                return output
                            context.enter_context(patch.object(attention, "forward", tracked_attn_fwd))
                        block.experts.activation_recompute = layer.mlp.experts.activation_recompute
                        layer.mlp.experts = block.experts
                        layer.mlp.shared_experts = block.shared
                        context.enter_context(patch.object(block.shared, "forward", phase_costs.measured_call(
                            "shared", block.shared.forward, shared_times)))
                        # Read the actual instantiated MoELayer policy, not the
                        # lightweight Stage constructor's approximation. The trusted
                        # pass executes the same decisions with clean native kernels.
                        if program is not None:
                            layer.mlp.moe_layer_recompute = layer.layer_number in program["checkpoint"]
                        block.moe_layer_recompute = layer.mlp.moe_layer_recompute
                        manager = layer.mlp.token_dispatcher._comm_manager
                        manager.permute_fusion = True
                        instrument_reorder(manager, "get_permuted_hidden_states_by_experts", "permute")
                        instrument_reorder(manager, "get_restored_hidden_states_by_experts", "unpermute")
                        if numerical_routes:
                            verify_routes(layer)
                    manager = layers[0].mlp.token_dispatcher._comm_manager
                    ep_measurements = {}
                    calibrated_route = None
                    if ep_entry and ep_entry.get("num_sms", 20) == num_sms:
                        calibrated_route, = {row["route_sha256"] for row in ep_entry["deepep"].values()}
                        ep_measurements = {(name, row["input_rows"], row["output_rows"]): row["median_us"]
                                           for name, row in ep_entry["deepep"].items()}
                    measured_routes = None
                    route_path = os.environ.get("TRANSFER_LAW_EP_ROUTES_PROFILE")
                    if route_path is None and num_sms == 40:
                        route_path = root / "gpu_unit/data/train_deepep_ep8_sm90.json"
                    if route_path and not trace_dir:
                        from routing_workload import rank_route_costs
                        measured_routes = rank_route_costs(json.loads(Path(route_path).read_text()), ep_rank, num_sms)
                    expert_group = dist.get_process_group_ranks(manager.group)
                    def price_exchange(name, input_rows, output_rows, matched):
                        prices = matched if isinstance(matched, dict) else ep_measurements if matched else {}
                        phase_costs.add("deepep_" + name, dict(operands=(num_sms, matched, input_rows, output_rows))
                                        if trace_dir else prices.get((name, input_rows, output_rows)),
                                        expert_group=expert_group)
                    context.enter_context(cpu_flex_dispatch(manager.group, [0]*8, topk_indices=None if numerical_routes else ids,
                                                            record_exchange=price_exchange, calibrated_route=calibrated_route,
                                                            route_costs=measured_routes, capture_routes=bool(trace_dir),
                                                            pause_device_work=pause_device_work))
                    if vpp_size is None:
                        boundary.decoder.layers = layers
                        boundary.decoder.num_layers_per_pipeline_rank = len(layers)

                    norms = [layer.pre_mlp_layernorm for layer in layers]
                    final_norm = getattr(boundaries[-1].decoder, "final_layernorm", None)
                    if stage and final_norm is not None:
                        norms.append(final_norm)
                    boundary_profile = os.environ.get("TRANSFER_LAW_SFT_PROFILE")
                    from sft_submission import dispatch_settings
                    settings = dispatch_settings()
                    loss_geometry = (sft_response, settings.log_probs_chunk_size, settings.calculate_per_token_loss,
                                     settings.recompute_loss_function)
                    samples = {}
                    if boundary_profile:
                        sft_profile = json.loads(Path(boundary_profile).read_text())
                        entries = sft_profile["entries"]
                        samples = {entry["active_rows"]: entry for entry in entries if entry["response"] == sft_response
                                   and entry.get("log_probs_chunk_size", -1) == settings.log_probs_chunk_size
                                   and entry.get("calculate_per_token_loss", False) == settings.calculate_per_token_loss
                                   and entry.get("recompute_loss_function", False) == settings.recompute_loss_function}
                        if not samples:
                            raise ValueError("Missing SFT calibration for submitted loss settings and response length")
                    if not stage:
                        times_us = (None, None)
                        if trace_dir:
                            times_us = operands(rows, width, boundary.vocab_size)
                        elif boundary_profile:
                            embedding = sft_profile["embedding"]
                            if (embedding["rows"], embedding["hidden"], embedding["vocab"]) != (rows, width, boundary.vocab_size):
                                raise ValueError("Embedding calibration geometry mismatch")
                            measured = next(e for e in embedding["entries"] if e["cp_rank"] == ep_rank)
                            times_us = [1000*t for t in measured["median_ms"]]
                        context.enter_context(patch.object(boundary.embedding, "forward", phase_costs.measured_call(
                            "token_embedding", boundary.embedding.forward, times_us)))
                    reference = samples.get(0)
                    if samples and reference is None:
                        raise ValueError("Missing empty-response CP control")
                    for norm in norms:
                        context.enter_context(emulate_rmsnorm(norm, reference["norm"] if reference else None))
                        if norm is not final_norm:
                            norm_us = (operands(*loss_geometry) if trace_dir else
                                       [1000*t for t in reference["norm_median_ms"]] if reference else (None, None))
                            context.enter_context(patch.object(norm, "forward", phase_costs.measured_call(
                                "pre_mlp_norm", norm.forward, norm_us)))
                    for b in boundaries:
                        b.config.gradient_accumulation_fusion = False
                    total = rows * cp.size()
                    if not 0 < sft_response < total:
                        raise ValueError("Response length must leave room for a prompt")
                    def shard(tokens):
                        halves = tokens.chunk(2 * cp.size())
                        return torch.cat((halves[ep_rank], halves[-ep_rank-1])).to('meta')[None, :]
                    batches = None
                    if '--frozen-inputs' in sys.argv:
                        from sft_inputs import load_step, TOTAL, RESPONSE, BATCH
                        if (total, sft_response, microbatches) != (TOTAL, RESPONSE, BATCH):
                            raise ValueError('Wrong CPU input geometry')
                        batches = [(row, shard(row['unconcat_tokens'][0])) for row in load_step(Path('/rows.bin'))]
                        batch, local_tokens = batches[0]
                    else:
                        tokens = torch.arange(total) % boundary.vocab_size
                        local_tokens = shard(tokens)
                        batch = dict(unconcat_tokens=[tokens], total_lengths=[total], response_lengths=[sft_response],
                                     loss_masks=[torch.ones(sft_response)], rollout_mask_sums=None)
                    sft_args = SimpleNamespace(loss_type="sft_loss", enable_mtp_training=False, allgather_cp=False,
                                               log_probs_chunk_size=settings.log_probs_chunk_size, rollout_temperature=1.,
                                               calculate_per_token_loss=settings.calculate_per_token_loss,
                                               recompute_loss_function=settings.recompute_loss_function)
                    def observe_loss(loss, active_rows):
                        if samples and active_rows not in samples:
                            raise ValueError("Unmeasured sparse SFT active-row count")
                        times = (operands(*loss_geometry, active_rows) if trace_dir else
                                 [1000*t for t in samples[active_rows]["peak_and_time"][2:]] if samples else (None, None))
                        phase_costs.measured_output("final_norm_head_loss", loss, times)

                    sft_stages = [
                        SFTPipelineStage(b, packed, sft_args, batch, microbatches, local_tokens,
                                         observe_loss=observe_loss if b.post_process else None, batches=batches)
                        for b in boundaries
                    ]
                    sft_stage = sft_stages[-1]
                    execution_model = sft_stages if vpp_size is not None else sft_stages[0]
                    if trace_dir:
                        for st in sft_stages:
                            if st.first:
                                continue
                            orig_sft_fwd = st.forward
                            def tracked_sft_fwd(x, _orig=orig_sft_fwd):
                                if (device_work_ref[0] is not None
                                        and isinstance(x, torch.Tensor)
                                        and x.is_leaf and x.requires_grad):
                                    # C++ AccumulateGrad clones the incoming grad on a PP
                                    # boundary leaf tensor only when use_count > 1 (e.g. directly
                                    # from CheckpointFunction.backward vs an outer autograd op).
                                    # Pause DeviceWork across that single atomic leaf accumulation.
                                    def _pre_acc(grad):
                                        dw = device_work_ref[0]
                                        if dw is not None:
                                            dw._paused += 1
                                        return grad
                                    def _post_acc(_tensor):
                                        dw = device_work_ref[0]
                                        if dw is not None:
                                            dw._paused -= 1
                                    x.register_hook(_pre_acc)
                                    x.register_post_accumulate_grad_hook(_post_acc)
                                return _orig(x)
                            context.enter_context(patch.object(st, "forward", tracked_sft_fwd))

                    def source(i):
                        return local_tokens if batches is None else batches[i][1]

                if ddp_accumulation:
                    from megatron_ddp import wrap_stage, resident_buffers
                    from megatron.core.transformer.transformer_config import TransformerConfig
                    model.config = TransformerConfig(num_layers=48, hidden_size=width, num_attention_heads=32,
                                                     params_dtype=torch.bfloat16, bf16=True, pipeline_model_parallel_size=2, num_moe_experts=256,
                                                     moe_router_dtype="fp32", moe_ffn_hidden_size=1024,
                                                     pipeline_dtype=torch.bfloat16, expert_model_parallel_size=8, context_parallel_size=8)
                    from sft_submission import ddp_settings
                    overlap_ddp, overlap_gather, fp32_grad = ddp_settings(overlap_ddp)
                    if sft_response is not None:
                        for st in sft_stages:
                            st.config.calculate_per_token_loss = settings.calculate_per_token_loss
                    if isinstance(execution_model, list):
                        execution_model = [
                            wrap_stage(st, grad_reduce_in_fp32=fp32_grad,
                                       overlap_grad_reduce=overlap_ddp, overlap_param_gather=overlap_gather)
                            for st in execution_model
                        ]
                    else:
                        execution_model = wrap_stage(execution_model, grad_reduce_in_fp32=fp32_grad,
                                                     overlap_grad_reduce=overlap_ddp, overlap_param_gather=overlap_gather)
                    if overlap_ddp:
                        from megatron_ddp import meta_bucket_collectives
                        launches, waits = context.enter_context(meta_bucket_collectives(phase_costs.activity, execution_model if trace_dir else None))
                    for m in (execution_model if isinstance(execution_model, list) else [execution_model]):
                        m.zero_grad_buffer()
                shape = (rows, 1, width)
                runner = profile_stage if gdn_config else run_stage
                vctx = context.enter_context(virtual_cuda_stream(meta_mode=True, pause_device_work=pause_device_work))
                def iteration():
                    if sft_response is not None:
                        for st in sft_stages:
                            st.step_tokens.zero_()
                    reconstruct_steps = (
                        program["steps"]
                        if program is not None and (vpp_size is None or program.get("custom_schedule"))
                        else None
                    )
                    return runner(base / "pipeline_parallel/schedules.py", execution_model, microbatches, shape,
                                  torch.bfloat16, source, lambda y, i: y.sum(), cp_size=8, device="meta", pp_group=pp,
                                  phase_costs=phase_costs, program=reconstruct_steps)

                if overlap_ddp:
                    iteration()
                    for m in (execution_model if isinstance(execution_model, list) else [execution_model]):
                        m.finish_grad_sync()
                    assert sorted(waits) == list(range(len(launches)))
                    for m in (execution_model if isinstance(execution_model, list) else [execution_model]):
                        m.zero_grad_buffer()
                    launches.clear()
                    waits.clear()
                    events.clear()
                    phase_costs.phases.clear()
                    phase_costs.execution.clear()
                    phase_costs.activity.clear()
                    transfers.clear()
                    if sft_response is not None:
                        for stats in core_attention_stats:
                            stats[0] = 0
                            stats[1] = 0
                    vctx.reset_stats()
                if trace_dir:
                    def on_offload_clone(tensor):
                        if phase_costs.current is None or not vctx.consume_offloaded_clone(tensor):
                            return False
                        phase_costs.add(
                            "tensor_clone_fwd",
                            dict(operands=[list(tensor.shape), str(tensor.dtype).removeprefix("torch.")]),
                        )
                        return True
                    device_work = context.enter_context(DeviceWork(on_offload_clone=on_offload_clone))
                    if sft_response is not None:
                        device_work_ref[0] = device_work
                result = iteration()
                if overlap_ddp:
                    early_reductions = sum(op == "reduce_scatter" for op, *_ in launches)
                    assert early_reductions > 0, "Steady DDP launched no gradient communication during backward"
                    for m in (execution_model if isinstance(execution_model, list) else [execution_model]):
                        m.finish_grad_sync()
                    assert sorted(waits) == list(range(len(launches)))
                if ddp_accumulation and sft_response is not None:
                    if not overlap_ddp:
                        from megatron_ddp import finish_meta_grad_sync
                        reductions = finish_meta_grad_sync(execution_model, phase_costs.activity)
                    if settings.calculate_per_token_loss:
                        from megatron_sft import finalize_token_grads
                        from training_timeline import gradient_scale_us, token_collective_lookup
                        pp_path = None if trace_dir else os.getenv("TRANSFER_LAW_PP_PROFILE")
                        token_us = token_collective_lookup(json.loads(Path(pp_path).read_text()) if pp_path else {})
                        def observe(op, group, src, value):
                            event = dict(token_collective=True, op=op, source=src, nbytes=value.nbytes,
                                         members=dist.get_process_group_ranks(group),
                                         dtype=str(value.dtype).removeprefix("torch."))
                            if not trace_dir:
                                event["elapsed_us"] = token_us(event)
                                if event["elapsed_us"] is None:
                                    event["unpriced"] = "token_" + op
                            phase_costs.activity.append(event)
                        finalize_token_grads(execution_model, sft_stage.step_tokens, pp,
                                             parallel_state.get_data_parallel_group(with_context_parallel=True), observe)
                        assert sft_stage.step_tokens.item() == sft_response * microbatches * cp.size()
                        controls_path = os.getenv("TRANSFER_LAW_DDP_RESIDENT_PROFILE")
                        token_dtype = str(sft_stage.step_tokens.dtype).removeprefix("torch.")
                        if trace_dir:
                            from training_timeline import gradient_layout
                            phase_costs.activity.append(dict(gradient_scale=gradient_layout(execution_model), token_dtype=token_dtype))
                        else:
                            scale = gradient_scale_us(execution_model, token_dtype,
                                                      json.loads(Path(controls_path).read_text()) if controls_path else [])
                            phase_costs.activity.append(dict(unpriced="gradient_scale") if scale is None else dict(compute_us=scale))
                if gdn_config:
                    result, delta = result
                trace, peak, sent = result
            if gdn_config:
                assert transfers
                if ddp_accumulation:
                    grad_dtype = torch.float32 if fp32_grad else torch.bfloat16
                    ddp_chunks = execution_model if isinstance(execution_model, list) else [execution_model]
                    assert all(p.grad is None and p.main_grad.dtype == grad_dtype for m in ddp_chunks for p in m.parameters())
                else:
                    assert all(p.grad is not None for p in model.parameters())
                assert delta >= peak
                if ep_rank == 0 or ddp_accumulation:
                    print(json.dumps(dict(stage=stage, ep_rank=ep_rank, checkpointed_moe=sum(m.moe_layer_recompute for m in model), peak_delta_bytes=delta, saved_peak_bytes=peak,
                                          max_live_microbatches=max(e[2] for e in trace))), flush=True)
            if sft_response is not None and not trace_dir:
                assert [(p["direction"], p["microbatch"]) for p in phase_costs.phases] == [e[:2] for e in trace]
                lane = [None]*pp.size()
                dist.all_gather_object(lane, phase_costs.execution, group=pp)
                if not stage:
                    phases = [[item for item in stream if "direction" in item] for stream in lane]
                    exchanges = [item for item in lane[0] if "peer" in item]
                    profile_path = os.environ.get("TRANSFER_LAW_PP_PROFILE")
                    measured_pp_us = None
                    if profile_path:
                        exchange_us = pp_pair_lookup(json.loads(Path(profile_path).read_text()), per_pair=True)
                        measured_pp_us = replay_pp_pair(lane, exchange_us, per_pair=True)
                    print(json.dumps(dict(ep_rank=ep_rank, covered_pipeline_us=covered_pipeline_us(phases),
                                          covered_with_blocking_pp_us=measured_pp_us,
                                          blocking_pp_zero_wire_us=replay_pp_pair(lane, lambda tx, rx: 0.),
                                          exchanges=exchanges, phase_costs=phases)), flush=True)
            if trace_dir:
                with (Path(trace_dir) / f"activity-{rank}.json").open("x") as stream:
                    json.dump(phase_costs.activity, stream, allow_nan=False)
            elif ddp_accumulation and sft_response is not None:
                streams = [None] * dist.get_world_size() if rank == 0 else None
                dist.gather_object(phase_costs.activity, streams, dst=0)
                if rank == 0:
                    missing = Counter(e["unpriced"] for stream in streams for e in stream if "unpriced" in e)
                    zero_communication = replay_training_mesh(streams, lambda *_: 0., lambda *_: 0., allow_partial=True)
                    summary = dict(covered_mesh_zero_wire_us=zero_communication,
                                   unpriced_compute_calls=missing,
                                   ddp_launches_by_rank=[sum("launch" in e for e in stream) for stream in streams])
                    ddp_path = os.environ.get("TRANSFER_LAW_DDP_PROFILE", root / "gpu_unit/data/train_ddp_bucket_collectives_sm90.json")
                    if profile_path and ddp_path and not missing:
                        price = json.loads(Path(ddp_path).read_text())
                        summary["covered_mesh_us"] = replay_training_mesh(streams, exchange_us, None,
                                                                           native_bucket_us=ddp_bucket_lookup(price), per_pair=True)
                    print(json.dumps(summary), flush=True)
            us = gemm_us
            replayed_layers = sum(m.moe_layer_recompute for m in model)
            if sft_response is not None and granularity == "full":
                replayed_layers = (local_layers if settings.recompute_method == "uniform"
                                   else min(local_layers, settings.recompute_num_layers))
            assert sum(e[0] == "forward" for e in events) == 2 * microbatches * (local_layers + replayed_layers)
            assert sum(e[0] == "wgrad" for e in events) == 2 * microbatches * local_layers
            if sft_response is not None and core_attention_stats:
                if any(fwd < microbatches or bwd != microbatches for fwd, bwd in core_attention_stats):
                    from megatron_pipeline import incomplete_work
                    incomplete_work()
            if trace_dir and sft_response is not None:
                # Native schedules may buffer more than the seed's 2/1 activations.
                # Charge the resulting peak, but require a complete, drained step.
                expected_mbs = sorted(list(range(microbatches)) * (vpp_size or 1))
                for direction in ("forward", "backward"):
                    assert sorted(e[1] for e in trace if e[0] == direction) == expected_mbs
                assert trace[-1][2] == 0
                assert [(p["direction"], p["microbatch"]) for p in phase_costs.phases] == [e[:2] for e in trace]
            else:
                assert max(e[2] for e in trace) == 2 - stage
            expected_hops = 2 * (vpp_size or 1) - 1
            assert sent == microbatches * rows * width * 2 * expected_hops
            if ddp_accumulation:
                from megatron_ddp import device_optimizer_step, finish_meta_grad_sync, optimizer_shards
                if numerical_routes:
                    distribution = [ev[3] for ev in events if ev[0] == "forward"]
                    assert len(set(distribution)) >= microbatches
                    if directory := os.getenv("TL_GROUPED_GEOMETRY_DIR"):
                        path = Path(directory)
                        path.mkdir(parents=True, exist_ok=True)
                        (path / f"rank-{rank}.json").write_text(json.dumps(sorted(set(distribution))))
                    if ep_rank == 0 and not trace_dir:
                        print(json.dumps(dict(stage=stage, distinct_local_workloads=len(set(distribution)),
                                              uncalibrated_gemm_calls=sum(ev not in us for ev in events))), flush=True)
                if overlap_ddp:
                    reductions = [(size, n) for op, size, n, _ in launches if op == "reduce_scatter"]
                    gathers = [n for op, _, n, _ in launches if op == "gather"]
                    assert all(is_async for _, _, _, is_async in launches)
                    expected_gathers = resident_buffers(execution_model)["parameters"] if overlap_gather else 0
                    assert sum(gathers) == expected_gathers, (
                        f"rank {rank}: sum(gathers)={sum(gathers)} != expected={expected_gathers} "
                        f"(len_gathers={len(gathers)}, len_reductions={len(reductions)}, "
                        f"sum_reductions={sum(n for _, n in reductions)}, "
                        f"grads={resident_buffers(execution_model)['gradients']})"
                    )
                elif sft_response is None:
                    reductions = finish_meta_grad_sync(execution_model)
                assert sum(n for _, n in reductions) == resident_buffers(execution_model)["gradients"]
                shards = optimizer_shards(execution_model)
                assert shards
                submitted = sft_response is not None and settings.optimizer_cpu_offload
                if submitted:
                    from megatron_ddp import submitted_hybrid_step
                    checkpoint_layers = [layer.layer_number for layer in layers if layer.mlp.moe_layer_recompute]
                    rank_budget = device_budgets[rank] if device_budgets is not None else None
                    update = submitted_hybrid_step(
                        execution_model,
                        base / "optimizer/cpu_offloading/hybrid_optimizer.py",
                        settings,
                        None if trace_dir else root / "gpu_unit/data",
                        workers=8,
                        rank_budget_bytes=rank_budget,
                        observe_setup=(program is None and bool(trace_dir)),
                    )
                    buffers = resident_buffers(execution_model)
                    if trace_dir:
                        assert device_work._paused == 0, "Unbalanced DeviceWork pause"
                        record(edit_hits, trace_dir, 'coverage', rank)
                        with (Path(trace_dir) / f"optimizer-{rank}.json").open("x") as stream:
                            json.dump(dict(rank=rank, ddp_buffers=buffers, schedule_peak_delta_bytes=delta,
                                           device_work_sha256=device_work.digest(),
                                           pipeline_trace=trace, phase_spans=[p["span"] for p in phase_costs.phases],
                                           saved_peak_bytes=peak, replayed_layers=replayed_layers,
                                           checkpoint=checkpoint_layers,
                                           layers=layer_numbers, microbatches=microbatches, **update), stream, allow_nan=False)
                        update.pop("optimizer_trace")
                    resident = sum(buffers.values()) + sum(update["optimizer_live_bytes"]["cuda"].values())
                    # Steady-state optimizer allocations stay resident during the following iteration.
                    update_peak = update["optimizer_step_peak"].get("cuda", {}).get("extra_peak_bytes", 0)
                    print(json.dumps(dict(rank=rank, steady_device_resident_bytes=resident,
                                          modeled_live_device_peak_bytes=resident + max(delta, update_peak),
                                          phase_transient_bytes=dict(schedule=delta, optimizer=update_peak),
                                          whole_stage=whole_stage, microbatches=microbatches,
                                          switches_sha256=sha256(Path(os.environ["TRANSFER_LAW_SUBMISSION_SWITCHES"]).read_bytes()).hexdigest(),
                                          **update)), flush=True)
                if ep_rank == 0 and not submitted:
                    calibration = json.loads((root / "gpu_unit/data/train_adam_sm90.json").read_text())
                    state, elapsed = device_optimizer_step(execution_model, torch.bfloat16, True, calibration)
                    assert sum(state.values()) == 6 * sum(end-start for _, start, end in shards) and elapsed > 0
                if ep_rank == 0:
                    owned = sum(end-start for _, start, end in shards)
                    buffers = resident_buffers(execution_model)
                    if sft_response is not None and whole_stage and not trace_dir:
                        controls = json.loads((root / "gpu_unit/data/train_ddp_resident_sm90.json").read_text())
                        if path := os.getenv("TRANSFER_LAW_DDP_RESIDENT_PROFILE"):
                            controls = [*controls, *json.loads(Path(path).read_text())]
                        measured = next((r for r in reversed(controls) if r["rank"] == rank and r["overlap"] == overlap_ddp
                                         and r.get("layer_numbers", list(range(stage * 24 + 1, stage * 24 + 25))) == layer_numbers
                                         and r.get("overlap_param_gather", r["overlap"]) == overlap_gather
                                         and r.get("grad_reduce_in_fp32", not r["overlap"]) == fp32_grad), None)
                        # A native whole-stage sample validates this layout when available.
                        # New placements still use the buffers allocated by Megatron itself.
                        print(json.dumps(dict(rank=rank, native_resident_control=measured is not None,
                                              layer_numbers=layer_numbers)), flush=True)
                        if measured is not None:
                            assert buffers == measured["buffers"]
                            if overlap_ddp:
                                assert len(reductions) == measured["buckets"]
                                assert len(gathers) == (measured["buckets"] if overlap_gather else 0)
                                assert owned == measured["optimizer_elements"]
                                if not submitted:
                                    assert sum(state.values()) == measured["optimizer_state_bytes"]
                    if overlap_ddp:
                        print(json.dumps(dict(stage=stage, gather_buckets=len(gathers), reduction_buckets=len(reductions),
                                              reductions_before_finish=early_reductions)), flush=True)
                    print(json.dumps(dict(stage=stage, resident_buffers=buffers,
                                          reduce_scatter=reductions, optimizer_elements=owned,
                                          **({} if submitted else dict(optimizer_state_bytes=sum(state.values()),
                                                                        optimizer_us=elapsed)))), flush=True)
                return
            shards = local_shards(model.parameters(), ep_rank, 8, 0, 1)
            local_count = sum(end-start for _, start, end in shards)
            routed_count = local_layers * 32 * 3 * 1024 * 3072
            shared_count = sum(p.numel() for layer in model for p in layer.shared.parameters())
            attention_count = sum(p.numel() for layer in model if layer.attention for p in layer.attention.parameters())
            shared_shard = torch.tensor(local_count - routed_count)
            dist.all_reduce(shared_shard, group=ep)
            assert shared_shard.item() == shared_count + attention_count
            assert shared_count == local_layers * (3 * 1024 + 1) * width
            if ep_rank == 0:
                for fraction in (0, 1):
                    copies, updates = step_local_shards(base / "optimizer/cpu_offloading/hybrid_optimizer.py",
                                                         shards, fraction)
                    assert sum(n for device, n in updates if device == "cpu") == fraction * local_count
                    assert sum(a for src, dst, a, b in copies if src == "cuda") == 2 * fraction * local_count
                    assert sum(b for src, dst, a, b in copies if dst == "cuda") == 2 * fraction * local_count
                launched, state_bytes = step_device_shards(shards, torch.bfloat16, torch.bfloat16)
                assert sum(map(sum, launched)) == local_count
                assert state_bytes == {"exp_avg": 2*local_count, "exp_avg_sq": 2*local_count, "master_param": 4*local_count}
                print(f"stage {stage}, saved peak {peak}, PP bytes {sent}, grouped GEMMs "
                      f"{sum(us[e] for e in events)/1000:.2f} ms", flush=True)
        finally:
            if attention_profile:
                parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    if __name__ == "__main__":
        with tempfile.TemporaryDirectory() as tmp:
            full = "--all-layers" in sys.argv[2:]
            gdn_config = sys.argv[sys.argv.index("--gdn-config") + 1] if "--gdn-config" in sys.argv else None
            attention_profile = sys.argv[sys.argv.index("--attention-profile")+1] if "--attention-profile" in sys.argv else None
            if attention_profile is None and gdn_config and os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES"):
                attention_profile = "submission"
            if attention_profile == "submission" and not os.environ.get("TRANSFER_LAW_SUBMISSION_SWITCHES"):
                raise ValueError("Submitted attention profile requires submission switches")
            ddp_accumulation = "--ddp-accumulation" in sys.argv
            sft_response = int(sys.argv[sys.argv.index("--sft-response")+1]) if "--sft-response" in sys.argv else None
            overlap_ddp = "--overlap-ddp" in sys.argv
            if overlap_ddp and not ddp_accumulation:
                raise ValueError("--overlap-ddp requires --ddp-accumulation")
            router_seed = int(sys.argv[sys.argv.index("--router-seed")+1]) if "--router-seed" in sys.argv else 122
            device_budgets = (json.loads(Path(sys.argv[sys.argv.index("--device-budgets")+1]).read_text())
                              if "--device-budgets" in sys.argv else None)
            numerical_routes = "--numerical-routes" in sys.argv
            if numerical_routes and not sft_response:
                raise ValueError("--numerical-routes requires --sft-response")
            if sft_response is not None and not ddp_accumulation:
                raise ValueError("--sft-response requires --ddp-accumulation")
            if ddp_accumulation and not attention_profile:
                raise ValueError("--ddp-accumulation requires --attention-profile")
            if attention_profile and not gdn_config:
                raise ValueError("--attention-profile requires --gdn-config")
            if gdn_config:
                from slime_plugins.models import qwen3_5  # Preload before forking the logical mesh.
            if sft_response is not None and "--reconstruct" not in sys.argv and os.environ.get("TRANSFER_LAW_TRAINING_TRACE_DIR"):
                from slime.backends.megatron_utils import model as _slime_model  # Preload before fork.
                import megatron.core.optimizer as _megatron_opt
            mp.start_processes(worker, args=(os.path.join(tmp, "store"), Path(sys.argv[1]),
                                           None if full else (2 if gdn_config else 1), 8 if full else 3, gdn_config, attention_profile, ddp_accumulation, sft_response, numerical_routes, overlap_ddp, router_seed, device_budgets), nprocs=16,
                               start_method="fork")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
