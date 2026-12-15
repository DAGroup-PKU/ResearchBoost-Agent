"""Shape-only decode with the archived model, supplied router logits and actual layer boundaries."""
from contextlib import ExitStack, nullcontext
from importlib.util import find_spec
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers import dp_attention as dp
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.models import qwen2_moe
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
from sglang.srt.runtime_context import SpawnRanks, get_parallel, override_platform, publish
from sglang.srt.server_args import ServerArgs

from sglang_model_memory import build_qwen_moe, qwen_groups


def fused_ep_softmax(hidden_states, gating_output, topk, renormalize, correction_bias, scoring_func,
                     num_fused_shared_experts, routed_scaling_factor, apply_routed_scaling_factor_on_output,
                     ep_local_range=None, num_token_non_padded=None):
    if (scoring_func != "softmax" or correction_bias is not None or num_fused_shared_experts
            or apply_routed_scaling_factor_on_output or gating_output.shape[0] != hidden_states.shape[0]):
        raise ValueError("Unsupported fused EP gate configuration")
    logits = gating_output.float()
    ids = logits.argsort(dim=-1, descending=True, stable=True)[..., :topk]
    weights = logits.gather(-1, ids).softmax(-1) if renormalize else logits.softmax(-1).gather(-1, ids)
    if ep_local_range is not None:
        start, stop = ep_local_range
        ids = (ids - start).masked_fill((ids < start) | (ids >= stop), -1)
    if num_token_non_padded is not None:
        ids[int(num_token_non_padded.item()):] = -1
    return weights, ids.int()


def decode_events(directory, ranks, global_batch_size, router_logits, dp_size=1, rank=0,
                  physical_to_logical=None, include_logits=False, dp_lm_head=False,
                  temperature=1.0, top_k=1, top_p=1.0, sequence_lengths=None, capture_graph=False, archived_ep8=None, archived_moe=None,
                  page_size=64, page_decode_steps=None, observe_collective=None, typed_collectives=False,
                  scheduler_recv_interval=None, observe_scheduler=None, mamba_slots=None, mamba_pool_size=None, observe_topk=None, sampled_logprobs=False, sampler_multicast=False, prepared_nvls=False, chunked_prefill_size=None, observe_dispatch=None, sampler_request_capacity=None, sampler_graph_observer=None,
                  grouped_loader=None, observe_route_weights=None):
    if archived_moe is None:
        archived_moe = archived_ep8
    elif archived_ep8 is not None:
        raise ValueError("Specify only one historical MoE implementation")
    if dp_size < 1 or global_batch_size < 1 or global_batch_size % dp_size:
        raise ValueError("Fixed-size DP requires equal nonempty batches")
    batch_size = global_batch_size // dp_size
    if mamba_slots is None:
        mamba_slots = tuple(range(1, batch_size + 1))
    else:
        mamba_slots = tuple(mamba_slots)
    if mamba_pool_size is None:
        mamba_pool_size = batch_size + 1
    if (type(mamba_pool_size) is not int or mamba_pool_size < 1 or len(mamba_slots) != batch_size
            or any(type(slot) is not int or not 0 < slot < mamba_pool_size for slot in mamba_slots)
            or len(set(mamba_slots)) != batch_size):
        raise ValueError("Expected a distinct live Mamba state slot for each local decode request")
    calls = []
    class Group(SimpleNamespace):
        all_gather = GroupCoordinator.all_gather
        hpu_communicator = None

        def is_allocation_symmetric(self):
            return False

        def use_symmetric_memory(self, group, *, disabled):
            return nullcontext()

        def record(self, op, tensor):
            members = tuple(self.ranks)
            dtype = str(tensor.dtype).removeprefix("torch.")
            calls.append((op, members, (tensor.nbytes, dtype) if typed_collectives else tensor.nbytes))
            if observe_collective is not None:
                observe_collective(op, members, tensor.nbytes, dtype)

        def all_reduce(self, tensor, *args, **kwargs):
            self.record("all_reduce", tensor)
            return tensor

        def reduce_scatter_tensor(self, output, source):
            assert output.numel() * self.world_size == source.numel()
            assert output.dtype == source.dtype
            self.record("reduce_scatter", source)

        def all_gather_into_tensor(self, output, source):
            assert output.numel() == source.numel() * self.world_size
            assert output.dtype == source.dtype
            self.record("all_gather", output)

    groups = qwen_groups(ranks, rank, dp_size, group_factory=Group)
    local_lengths = torch.arange(1, batch_size + 1, dtype=torch.int32, device="cpu")
    if sequence_lengths is not None:
        lengths = torch.as_tensor(sequence_lengths, device="cpu")
        if (lengths.shape != (global_batch_size,) or lengths.dtype not in (torch.int32, torch.int64)
                or lengths.min().item() < 1 or lengths.max().item() > torch.iinfo(torch.int32).max):
            raise ValueError("Expected one positive int32-compatible context length per request")
        dp_rank = rank // groups["attn_tp_group"].world_size
        local_lengths = lengths.narrow(0, dp_rank * batch_size, batch_size).int()
    table = None
    page_descriptor = None
    if page_decode_steps is not None:
        from decode_page_table import allocated_pages, page_geometry
        lengths = local_lengths.tolist()
        table = allocated_pages(lengths, page_size, page_decode_steps)
        page_descriptor = page_geometry(table, lengths, page_size)
    elif page_size != 64:
        raise ValueError("Supply a page allocation history for this page size")
    extra_args = {}
    if chunked_prefill_size is not None:
        extra_args["chunked_prefill_size"] = chunked_prefill_size
    if scheduler_recv_interval is not None:
        extra_args["scheduler_recv_interval"] = scheduler_recv_interval
    if physical_to_logical is not None:
        from sglang.srt.configs.qwen3_5 import Qwen3_5MoeConfig
        text = Qwen3_5MoeConfig.from_pretrained(directory).text_config
        layers, slots = physical_to_logical.shape
        if layers != text.num_hidden_layers or slots < text.num_experts or slots % ranks:
            raise ValueError("Invalid physical expert map dimensions")
        if physical_to_logical.device.type != "cpu" or physical_to_logical.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected an integer CPU physical expert map")
        expected = torch.arange(text.num_experts, device="cpu")
        if any(not torch.equal(row.unique(), expected) for row in physical_to_logical):
            raise ValueError("Each layer must cover every logical expert")
        extra_args.update(ep_num_redundant_experts=slots - text.num_experts,
                          ep_dispatch_algorithm="dynamic")
    with override_platform(is_cuda=True):
        args = ServerArgs(model_path=directory, device="cpu", tp_size=ranks, ep_size=ranks,
                          dp_size=dp_size, enable_dp_attention=dp_size > 1, enable_dp_lm_head=dp_lm_head,
                          page_size=page_size, mamba_ssm_dtype="bfloat16", kv_cache_dtype="fp8_e4m3", **extra_args)
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=rank, gpu_id=rank))
        cfg = ModelConfig.from_server_args(args)
        from sglang.srt.eplb.expert_location import ExpertLocationMetadata, set_global_expert_location_metadata
        placement = None
        if physical_to_logical is not None:
            with get_parallel().override(**groups):
                placement = ExpertLocationMetadata.init_by_mapping(cfg, physical_to_logical, moe_ep_rank=rank)
                if placement is None:
                    raise ValueError("Model did not initialize expert location metadata")
        set_global_expert_location_metadata(placement, allow_overwrite=True)
        dp.initialize_dp_attention(args)
        dp.init_dp_gathered_buffer(cfg)
        dp.get_flags().dp.buffer_device = torch.device("meta")
        with ExitStack() as constructor:
            if prepared_nvls:
                from sglang.srt.models import qwen3_5
                constructor.enter_context(patch.object(qwen3_5, "_is_cuda", True))
            if find_spec("sglang.kernels.ops.sampling.sharded_topk_sampler") is not None:
                from sglang.kernels.ops.sampling import sharded_topk_sampler as sampler
                from sharded_sampler import ShardedSamplerReference
                constructor.enter_context(patch.object(sampler, "_get_ext", return_value=ShardedSamplerReference))
            generation = build_qwen_moe(cfg.hf_config, ranks, rank, groups=groups)
        model = generation.model
        with get_parallel().override(**groups), torch.device("meta"), ExitStack() as stack:
            if prepared_nvls:
                from sglang_graph_prepare import prepare
                from sglang_nvls import bind_planes, multicast_state
                if ranks != 8 or cfg.hidden_size != 4096:
                    raise ValueError("Expected TP8 H4096 for the multicast preparation")
                stack.enter_context(patch.object(qwen3_5, "_is_cuda", True))
                prepare(model, stack, nvls=True, world_size=ranks, register_plane=True)
                state = multicast_state(torch.empty((8, cfg.hidden_size), dtype=torch.bfloat16), rank)
                if archived_moe is not None:
                    stack.enter_context(patch.dict(archived_moe.nvls_states, {rank:state}))
                def record_plane(event):
                    name, plane, worker, rows, *flags = event
                    calls.append(("nvls", name, (plane, worker, rows, *flags)))
                bind_planes(stack, state, record_plane)
            if observe_scheduler is not None:
                observe_scheduler()
            ids = torch.arange(batch_size)
            write_locs = ids
            if table is not None:
                offsets = local_lengths.long() - 1
                write_locs = table[torch.arange(batch_size, device="cpu"), offsets // page_size].long() * page_size + offsets % page_size
            batch = ForwardBatch(forward_mode=ForwardMode.DECODE, capture_hidden_mode=CaptureHiddenMode.NULL,
                                 batch_size=batch_size, input_ids=ids,
                                 req_pool_indices=ids, seq_lens=local_lengths.to("meta"), out_cache_loc=write_locs,
                                 seq_lens_sum=int(local_lengths.sum()))
            batch.dp_padding_mode = dp.DpPaddingMode.MAX_LEN
            batch.global_num_tokens_cpu = [batch_size] * dp_size
            batch.global_num_tokens_gpu = torch.tensor(batch.global_num_tokens_cpu, device="cpu")
            stack.enter_context(patch.object(dp, "memcpy_func", dp.memcpy_cpu))
            batch.global_dp_buffer_len = global_batch_size
            dp.set_dp_buffer_len_from_batch(batch)
            def gate(block, layer_id):
                def apply(x):
                    logits = router_logits(layer_id, len(x), block.gate.weight.shape[0])
                    if logits.shape != (len(x), block.gate.weight.shape[0]) or logits.device.type != "cpu":
                        raise ValueError("Expected CPU router logits matching the current MoE input")
                    return logits, None
                return apply

            def expert_core(layer_id, interleaved):
                def apply(dispatch_output):
                    ids = dispatch_output.topk_output.topk_ids
                    if observe_dispatch is not None:
                        observe_dispatch(layer_id, ids.tolist())
                    if observe_route_weights is not None:
                        observe_route_weights(layer_id, dispatch_output.topk_output.topk_weights.tolist())
                    local = ids[ids >= 0].long()
                    counts = torch.bincount(local, minlength=(cfg.hf_text_config.num_experts + extra_args.get("ep_num_redundant_experts", 0)) // ranks)
                    histogram = counts.tolist()
                    calls.append(("moe", layer_id, histogram))
                    geometry = (ids.shape[0], cfg.hidden_size, cfg.hf_text_config.moe_intermediate_size,
                                len(histogram), ids.shape[1])
                    calls.append(("expert_geometry", layer_id, (geometry, histogram, interleaved)))
                    return StandardCombineInput(dispatch_output.hidden_states)
                return apply

            stack.enter_context(patch("sglang.srt.layers.moe.token_dispatcher.standard.get_device", return_value="cpu"))
            def shared_gate_add(x, weight, shared, routed):
                gate = torch.sigmoid(x @ weight).unsqueeze(-1)
                return routed.add_(gate * shared)

            stack.enter_context(patch.object(qwen2_moe, "fused_gate_sigmoid_mul_add", shared_gate_add))
            from sglang_projection import instrument_layer
            stack.enter_context(patch("sglang.srt.models.qwen3_5.fused_sigmoid_mul",
                                     lambda value, gate, inplace: value * gate.sigmoid()))
            fused_router = os.environ.get("SGLANG_OPT_FUSED_EP_ROUTER") == "1"
            cuda_topk = fused_router or (ranks == 16 and global_batch_size == 128)
            if cuda_topk:
                from sglang.srt.layers.moe import topk as routing
                stack.enter_context(patch.object(routing, "_is_cuda", True))
                stack.enter_context(patch.object(routing, "fused_topk", fused_ep_softmax, create=True))
            for i, layer in enumerate(model.layers):
                instrument_layer(stack, layer, i, calls, tuple(local_lengths.tolist()), page_descriptor, table,
                                 mamba_slots, mamba_pool_size)
                block = layer.mlp
                if archived_moe is not None:
                    archived_moe.bind(stack, block, i, rank, router_logits, calls)
                stack.enter_context(patch.object(block.gate, "forward", gate(block, i)))
                stack.enter_context(patch.object(block.topk, "forward", block.topk.forward_cuda if cuda_topk else block.topk.forward_native))
                if observe_topk is not None:
                    stack.enter_context(block.topk.register_forward_hook(
                        lambda module, inputs, output, layer_id=i: observe_topk(layer_id, output)))
                method = block.experts.quant_method
                if archived_moe is None:
                    from sglang.srt.layers.quantization import unquant
                    with patch.object(unquant, "_is_cuda", True):
                        method._maybe_interleave_w13_for_fused_swiglu(block.experts)
                if grouped_loader is not None:
                    if (tuple(block.experts.w13_weight.shape) != (64, 2048, 4096)
                            or tuple(block.experts.w2_weight.shape) != (64, 4096, 1024)
                            or tuple(block.gate.weight.shape) != (512, 4096)
                            or not method.w13_swiglu_interleaved):
                        raise ValueError('Model does not match loaded BS8 weights')
                    grouped_loader.bind(stack, block, i, rank, router_logits, calls,
                                        observe_dispatch, observe_route_weights)
                stack.enter_context(patch.object(block.experts, "run_moe_core",
                                                 expert_core(i, method.w13_swiglu_interleaved)))
            with ExitStack() as capture:
                if capture_graph:
                    from sglang_streams import capture_streams
                    capture_streams(capture, model, calls)
                model_ids = ids
                if prepared_nvls:
                    from torch._subclasses.fake_tensor import FakeTensorMode
                    mode = FakeTensorMode(allow_non_fake_inputs=True)
                    model_ids = mode.fake_tensor_converter.from_meta_and_device(mode, ids, torch.device("cuda", 0))
                result = model(model_ids, (local_lengths - 1).to(device="meta", dtype=torch.int64), batch)
            assert result.shape == (batch_size, cfg.hidden_size)
            if include_logits:
                from torch._subclasses.fake_tensor import FakeTensorMode
                with FakeTensorMode(allow_non_fake_inputs=True), torch.device("cuda"):
                    hidden = torch.empty(result.shape, dtype=result.dtype)
                    weight = torch.empty(generation.lm_head.weight.shape, dtype=generation.lm_head.weight.dtype)
                    head = SimpleNamespace(weight=weight)
                    from torch.utils._python_dispatch import TorchDispatchMode

                    class ObserveLMHead(TorchDispatchMode):
                        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                            if func == torch.ops.aten.mm.default:
                                x, wt = args
                                calls.append(("lm_head_mm", str(x.dtype), (x.shape[0], x.shape[1], wt.shape[1])))
                            if func in (torch.ops.aten.clone.default, torch.ops.aten._to_copy.default):
                                src = args[0]
                                if src.numel() >= batch_size * cfg.hf_text_config.vocab_size:
                                    dtype = (kwargs or {}).get("dtype", src.dtype)
                                    key = (*src.shape, *src.stride(), str(src.dtype), str(dtype))
                                    calls.append(("logits_copy", str(func), key))
                            return func(*args, **(kwargs or {}))

                    with ExitStack() as head_context, ObserveLMHead():
                        if os.getenv("SGLANG_OPT_SM90_LM_HEAD") == "1":
                            from sglang.kernels.ops.gemm import hopper_bf16_smallm_gemm as smallm
                            def head_launch(variant, *operands):
                                layout = tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in operands)
                                calls.append(("hopper_lm_head", 0, (variant, layout)))
                            extension = SimpleNamespace(
                                run_lm_head_k2048=lambda *a: head_launch("run_lm_head_k2048", *a),
                                run_lm_head_k2048_stats=lambda *a: head_launch("run_lm_head_k2048_stats", *a))
                            head_context.enter_context(patch.object(smallm, "_jit_hopper_bf16_smallm_gemm_module",
                                                                  return_value=extension))
                            head_context.enter_context(patch.object(smallm, "_LM_HEAD_STATS_BUFS", {}, create=True))
                            head_context.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
                        output = generation.logits_processor(ids, hidden, head, batch)
                    from sglang_sampling import sample
                    if sampled_logprobs and sampler_request_capacity is not None:
                        from sglang_sampler_stash import bind_stash
                        bind_stash(batch, sampler_request_capacity)
                    sample(output, batch, cfg.hf_text_config.vocab_size, temperature, top_k, top_p, calls,
                           sampled_logprobs=sampled_logprobs, multicast=sampler_multicast,
                           graph_observer=sampler_graph_observer, server=args)
    return calls
