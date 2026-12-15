"""Allocate the archived DDP buffers on meta and inspect their backing storage."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer


def wrap_stage(model, *, grad_reduce_in_fp32, overlap_grad_reduce, overlap_param_gather):
    config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        grad_reduce_in_fp32=grad_reduce_in_fp32,
        overlap_grad_reduce=overlap_grad_reduce,
        overlap_param_gather=overlap_param_gather,
    )
    with torch.device("meta"), patch.object(torch.cuda, "current_device", return_value="meta"):
        return DistributedDataParallel(model.config, config, model)


def _ddp_chunks(ddp):
    return list(ddp) if isinstance(ddp, (list, tuple)) else [ddp]


def resident_buffers(ddp):
    """Return unique bytes by backing store, including bucket padding and extra main grads."""
    chunks = _ddp_chunks(ddp)
    buffers = [b for chunk in chunks for b in (*chunk.buffers, *chunk.expert_parallel_buffers)]
    seen = set()
    total = {}
    def account(label, tensor):
        if tensor is not None:
            storage = tensor.untyped_storage()
            if storage._cdata not in seen:
                seen.add(storage._cdata)
                total[label] = total.get(label, 0) + storage.nbytes()
    for buffer in buffers:
        account("parameters", buffer.param_data)
        account("gradients", buffer.grad_data)
        for tensor in buffer.extra_main_grads:
            account("extra_gradients", tensor)
    for chunk in chunks:
        for p in chunk.module.parameters():
            account("separate_parameters", p)
            account("separate_gradients", p.main_grad)
    return total


def optimizer_shards(ddp):
    """Use this rank's instantiated DDP buckets, including overlap-dependent bucketing."""
    chunks = _ddp_chunks(ddp)
    owned = {}
    for chunk in chunks:
        for buffer in [*chunk.buffers, *chunk.expert_parallel_buffers]:
            for i in range(len(buffer.buckets)):
                mapping = DistributedOptimizer._build_model_gbuf_range(buffer, i)
                for param, ranges in mapping["param_map"].items():
                    span = ranges["param"]
                    owned[param] = (span.start, span.end)
    return [(p, *owned[p]) for chunk in chunks for p in chunk.module.parameters() if p in owned]


def device_optimizer_step(ddp, moment_dtype, store_param_remainders, calibration):
    """Replay native TE launches on this rank and price them using synthetic timing controls."""
    from megatron_optimizer_worker import step_device_shards
    from optimizer_cost import device_adam_us

    shards = optimizer_shards(ddp)
    grad_types = {p.main_grad.dtype for p, _, _ in shards}
    if len(grad_types) != 1:
        raise ValueError(f"Expected a single gradient dtype for calibrated TE Adam, got {grad_types}")
    grad_dtype = grad_types.pop()
    launches, state = step_device_shards(
        shards, grad_dtype, moment_dtype, store_param_remainders=store_param_remainders, gradient_attr="main_grad"
    )
    elapsed = sum(device_adam_us(calibration, counts, grad_dtype, moment_dtype, store_param_remainders)
                  for counts in launches)
    return state, elapsed


def hybrid_optimizer_step(ddp, source, fraction, overlap, calibration, *, streaming_workers=None, host_breakdown=None, storage_breakdown=None, step_peak=None):
    from megatron_optimizer_worker import timed_hybrid_shards
    from optimizer_cost import HybridAdamCost

    shards = optimizer_shards(ddp)
    grad_types = {p.main_grad.dtype for p, _, _ in shards}
    if len(grad_types) != 1:
        raise ValueError(f"Expected a single gradient dtype for calibrated hybrid Adam, got {grad_types}")
    grad_dtype = grad_types.pop()
    if streaming_workers is not None and (grad_dtype != torch.float32 or not overlap or fraction != 1):
        raise ValueError("Concurrent calibration covers FP32 gradients with overlapped full CPU offload")
    cost = HybridAdamCost(calibration, streaming_workers=streaming_workers)
    return timed_hybrid_shards(source, shards, fraction, overlap, cost, grad_dtype, gradient_attr="main_grad",
                               host_breakdown=host_breakdown, storage_breakdown=storage_breakdown, step_peak=step_peak)


DEFAULT_TOTAL_HBM_BYTES = int(139.81 * (1 << 30))
DEFAULT_RANK_BUDGET_BYTES = 146_600_296_448


def observe_optimizer_setup(ddp, settings, *, rank_budget_bytes=None, total_hbm_bytes=None):
    """Execute the candidate's optimizer config and HDO setup under simulated H200 HBM state."""
    from types import SimpleNamespace
    from torch._subclasses.fake_tensor import FakeTensorMode
    import megatron.core.optimizer as megatron_opt
    from megatron.core import parallel_state
    from slime.backends.megatron_utils import model as slime_model
    from slime.backends.megatron_utils import transformer_engine as slime_te
    from megatron_optimizer_worker import CopyObserver, Streams

    buffers = resident_buffers(ddp)
    resident_bytes = sum(buffers.values())
    budget = DEFAULT_RANK_BUDGET_BYTES if rank_budget_bytes is None else int(rank_budget_bytes)
    total = DEFAULT_TOTAL_HBM_BYTES if total_hbm_bytes is None else int(total_hbm_bytes)
    total = max(total, budget)
    free_bytes = max(0, budget - resident_bytes)

    args = SimpleNamespace(
        moe_use_upcycling=False,
        load=None,
        pretrained_checkpoint="/model",
        num_rollout=1,
        use_stateless_adam=False,
        enable_gloo_process_groups=False,
        optimizer=settings.optimizer,
        use_distributed_optimizer=True,
        bf16=True,
        fp16=False,
        lr=1e-5,
        min_lr=0.0,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_eps=1e-8,
        decoupled_weight_decay=True,
        optimizer_cpu_offload=settings.optimizer_cpu_offload,
        optimizer_offload_fraction=settings.optimizer_offload_fraction,
        overlap_cpu_optimizer_d2h_h2d=settings.overlap_cpu_optimizer_d2h_h2d,
        pin_cpu_grads=settings.pin_cpu_grads,
        pin_cpu_params=settings.pin_cpu_params,
        use_precision_aware_optimizer=bool(getattr(settings, "use_precision_aware_optimizer", False)),
        use_torch_optimizer_for_cpu_offload=False,
        clip_grad=1.0,
        overlap_param_gather_with_optimizer_step=False,
        fp8_recipe=None,
        no_save_optim=False,
    )

    captured = {}
    real_hdo = megatron_opt.HybridDeviceOptimizer
    hdo_module = __import__(real_hdo.__module__, fromlist=["HybridDeviceOptimizer"])

    class _StubDistributedOptimizer:
        def __init__(self, optimizer, config, *a, **kw):
            self.optimizer = optimizer
            self.config = config

    def intercept_get_megatron_optimizer(config, model_chunks, **kwargs):
        captured["config"] = config
        streams = Streams()

        class _WorkerTorch:
            cuda = streams

            def __getattr__(self, name):
                return getattr(torch, name)

        dp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        probe_cpu_adam = type("_ProbeCPUAdam", (torch.optim.AdamW,), {})
        orig_adamw_step = torch.optim.AdamW.step
        try:
            with (
                FakeTensorMode(),
                CopyObserver(lambda *_: None),
                patch.object(hdo_module, "torch", _WorkerTorch()),
                patch.object(megatron_opt, "CPUAdam", probe_cpu_adam),
                patch.object(megatron_opt, "DistributedOptimizer", _StubDistributedOptimizer),
                patch.object(megatron_opt, "Float16OptimizerWithFloat16Params", _StubDistributedOptimizer),
                patch.object(megatron_opt, "FP32Optimizer", _StubDistributedOptimizer),
            ):
                sample = torch.empty(16, dtype=torch.bfloat16, device="cuda", requires_grad=True)
                return megatron_opt._get_megatron_optimizer_based_on_param_groups(
                    config=config,
                    model_chunks=model_chunks,
                    param_groups=[{"params": [sample], "wd_mult": 1.0, "lr_mult": 1.0, "is_decoupled_lr": False}],
                    per_model_buffers=None,
                    data_parallel_group=dp_group,
                    data_parallel_group_gloo=None,
                    data_parallel_group_idx=0,
                    distributed_optimizer_instance_id=0,
                )
        finally:
            torch.optim.AdamW.step = orig_adamw_step

    class _SetupTorchProxy:
        def __init__(self):
            self._orig = torch

        @staticmethod
        def _cpu_kwargs(t_kwargs):
            dev = t_kwargs.get("device")
            if ((isinstance(dev, str) and dev.startswith("cuda"))
                    or type(dev) is int
                    or (isinstance(dev, torch.device) and dev.type == "cuda")):
                return dict(t_kwargs, device="cpu")
            return t_kwargs

        def tensor(self, *t_args, **t_kwargs):
            return self._orig.tensor(*t_args, **self._cpu_kwargs(t_kwargs))

        def zeros(self, *t_args, **t_kwargs):
            return self._orig.zeros(*t_args, **self._cpu_kwargs(t_kwargs))

        def ones(self, *t_args, **t_kwargs):
            return self._orig.ones(*t_args, **self._cpu_kwargs(t_kwargs))

        def empty(self, *t_args, **t_kwargs):
            return self._orig.empty(*t_args, **self._cpu_kwargs(t_kwargs))

        def __getattr__(self, name):
            return getattr(self._orig, name)

    chunks = _ddp_chunks(ddp)
    with (
        patch.object(slime_model, "torch", _SetupTorchProxy()),
        patch.object(slime_model, "get_model", return_value=chunks),
        patch.object(slime_model, "get_model_provider_func", return_value=lambda *a, **k: chunks[0]),
        patch.object(slime_model, "get_megatron_optimizer", intercept_get_megatron_optimizer),
        patch.object(slime_model, "get_optimizer_param_scheduler", return_value=None),
        patch.object(slime_te, "patch_precision_aware_optimizer_checkpointing", lambda opt: None),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "mem_get_info", lambda *a, **k: (free_bytes, total)),
        patch.object(torch.cuda, "memory_allocated", lambda *a, **k: resident_bytes),
        patch.object(torch.cuda, "memory_reserved", lambda *a, **k: resident_bytes),
    ):
        slime_model.setup_model_and_optimizer(args)

    if "config" not in captured:
        raise ValueError("Candidate setup_model_and_optimizer did not construct OptimizerConfig")
    _observe_train_loop_witness(slime_model)
    return captured["config"]


def _observe_train_loop_witness(slime_model):
    """Execute a 3-step semantic witness of slime_model.train / train_one_step."""
    from types import SimpleNamespace

    train_fn = getattr(slime_model, "train", None)
    if not callable(train_fn):
        return
    state = {"train_calls": 0, "fb_calls": 0, "opt_steps": 0, "sched_steps": 0, "grads_zeroed": False}

    class _StubModelChunk:
        role = "actor"

        def train(self):
            state["train_calls"] += 1

        def zero_grad_buffer(self):
            state["grads_zeroed"] = True

    class _StubOptimizer:
        param_groups = [{"lr": 1e-5}]
        chained_optimizers = []

        def scale_loss(self, loss):
            return loss

        def zero_grad(self):
            pass

        def prepare_grads(self):
            return False

        def get_grad_norm(self):
            return torch.tensor(1.0)

        def step(self):
            state["opt_steps"] += 1
            return True, torch.tensor(1.0), 0

    class _StubScheduler:
        def step(self, increment=1):
            state["sched_steps"] += 1

        def get_lr(self, pg):
            return 1e-5

    class _StubIterator:
        def reset(self):
            pass

    def _stub_fb(**kw):
        if not state["grads_zeroed"]:
            raise ValueError("train_one_step entered forward_backward without zeroed gradients")
        state["grads_zeroed"] = False
        state["fb_calls"] += 1
        return []

    stub_args = SimpleNamespace(
        use_distributed_optimizer=False,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
        align_grad_reduce=False,
        align_param_gather=False,
        reset_optimizer_states=False,
        manual_gc=False,
        manual_gc_interval=0,
        enable_mtp_training=False,
        ci_test=False,
        ci_save_grad_norm=None,
        ci_load_grad_norm=None,
        ci_disable_kl_checker=True,
        custom_megatron_before_train_step_hook_path=None,
        check_for_nan_in_loss_and_grad=False,
        seq_length=16,
        micro_batch_size=1,
        decoder_seq_length=16,
        calculate_per_token_loss=True,
        rollout_top_p=1.0,
    )
    stub_cfg = SimpleNamespace(
        grad_scale_func=None,
        timers=None,
        no_sync_func=None,
        grad_sync_func=None,
        param_sync_func=None,
        finalize_model_grads_func=None,
    )
    stub_mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda ignore_virtual=True: True,
        get_context_parallel_world_size=lambda: 1,
        get_data_parallel_group=lambda with_context_parallel=True: None,
        get_data_parallel_rank=lambda with_context_parallel=True: 0,
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_world_size=lambda: 1,
    )
    stub_chunk = _StubModelChunk()
    with (
        patch.object(slime_model, "get_args", return_value=stub_args),
        patch.object(slime_model, "get_model_config", return_value=stub_cfg),
        patch.object(slime_model, "get_forward_backward_func", return_value=_stub_fb),
        patch.object(slime_model, "_disable_tqdm_for_non_main_rank", return_value=True),
        patch.object(slime_model, "mpu", stub_mpu),
        patch.object(slime_model.train_metric_utils, "reduce_train_step_metrics", return_value={"loss": 1.0}),
        patch.object(slime_model.logging_utils, "log", lambda *a, **k: None),
    ):
        train_fn(
            rollout_id=0,
            model=[stub_chunk],
            optimizer=_StubOptimizer(),
            opt_param_scheduler=_StubScheduler(),
            data_iterator=[_StubIterator()],
            num_microbatches=[1, 1, 1],
            global_batch_sizes=[1, 1, 1],
        )
    if (
        state["train_calls"] != 1
        or state["fb_calls"] != 3
        or state["opt_steps"] != 3
        or state["sched_steps"] != 3
        or not state["grads_zeroed"]
    ):
        raise ValueError(f"train_one_step witness invariant violated: {state}")


def submitted_hybrid_step(ddp, source, settings, data, workers, *,
                          rank_budget_bytes=None, total_hbm_bytes=None, observe_setup=False):
    """Run the submitted hybrid placement, pricing only measured concurrent copy/update modes."""
    import json
    from megatron_optimizer_worker import timed_hybrid_shards
    from sft_submission import omp_num_threads

    if settings.optimizer != "adam" or not settings.optimizer_cpu_offload:
        raise ValueError("Expected the native SFT Adam CPU-offload launcher")
    opt_config = None
    if observe_setup:
        opt_config = observe_optimizer_setup(
            ddp, settings, rank_budget_bytes=rank_budget_bytes, total_hbm_bytes=total_hbm_bytes
        )
        if not opt_config.optimizer_cpu_offload:
            from megatron_optimizer_worker import step_device_shards
            shards = optimizer_shards(ddp)
            grad_dtype, = {p.main_grad.dtype for p, _, _ in shards}
            omp_threads = omp_num_threads()
            use_pao = bool(getattr(opt_config, "use_precision_aware_optimizer", False))
            store_rem = bool(getattr(opt_config, "store_param_remainders", False)) if use_pao else False
            exp_avg_dt = getattr(opt_config, "exp_avg_dtype", None) if use_pao else torch.float32
            exp_avg_sq_dt = getattr(opt_config, "exp_avg_sq_dtype", None) if use_pao else torch.float32
            exp_avg_dt = exp_avg_dt or torch.float32
            exp_avg_sq_dt = exp_avg_sq_dt or torch.float32
            moment_dt = torch.bfloat16 if (exp_avg_dt == torch.bfloat16 and exp_avg_sq_dt == torch.bfloat16) else torch.float32
            _, state_bytes = step_device_shards(
                shards, grad_dtype, moment_dt, store_param_remainders=store_rem, gradient_attr="main_grad"
            )
            total_elems = sum(end - start for _, start, end in shards)
            if use_pao and exp_avg_dt != exp_avg_sq_dt:
                # Adjust for mixed moment precision (e.g. BF16 exp_avg + FP32 exp_avg_sq).
                b1 = 2 if exp_avg_dt == torch.bfloat16 else 4
                b2 = 2 if exp_avg_sq_dt == torch.bfloat16 else 4
                bm = 2 if store_rem else 4
                state_bytes = dict(master=bm * total_elems, exp_avg=b1 * total_elems, exp_avg_sq=b2 * total_elems)
            if data is not None:
                from optimizer_cost import device_adam_us
                cal = json.loads((data / "train_adam_sm90.json").read_text())
                elapsed = device_adam_us(cal, [total_elems], grad_dtype, moment_dt, store_rem)
                return dict(
                    optimizer_us=elapsed,
                    optimizer_live_bytes=dict(cuda=state_bytes, cpu={}),
                    optimizer_step_peak=dict(cuda=dict(extra_peak_bytes=0), cpu=dict(extra_peak_bytes=0)),
                    optimizer_elements=total_elems,
                )
            trace = [
                ("stream", 0),
                ("host_elements", 0),
                ("launch", 0, "cuda", [total_elems]),
                ("launch", 0, "cast", [total_elems]),
            ]
            return dict(
                optimizer_trace=trace,
                optimizer_placement=dict(
                    fraction=0.0,
                    actual_fraction=0.0,
                    gradient_dtype=str(grad_dtype),
                    overlap=True,
                    pin_grad=True,
                    pin_param=True,
                    pin_fp32_master=False,
                    pin_host_state=False,
                    omp_threads=omp_threads,
                    observed_cpu_threads=1,
                    batched_16m=False,
                    grad_slots=0,
                    update_mode="cpu_adam",
                    streamed_depth=0,
                    h2d_fp32_elements=0,
                    d2h_fp32_elements=0,
                    max_scratch_bytes=0,
                    use_precision_aware_optimizer=use_pao,
                    store_param_remainders=store_rem,
                    exp_avg_dtype=str(exp_avg_dt),
                    exp_avg_sq_dtype=str(exp_avg_sq_dt),
                ),
                optimizer_live_bytes=dict(cuda=state_bytes, cpu={}),
                optimizer_step_peak=dict(cuda=dict(extra_peak_bytes=0), cpu=dict(extra_peak_bytes=0)),
                optimizer_elements=total_elems,
            )
        fraction = float(opt_config.optimizer_offload_fraction)
        overlap = bool(opt_config.overlap_cpu_optimizer_d2h_h2d)
        pin_cpu_grads = bool(opt_config.pin_cpu_grads)
        pin_cpu_params = bool(opt_config.pin_cpu_params)
        use_pao = bool(opt_config.use_precision_aware_optimizer)
    else:
        fraction = float(settings.optimizer_offload_fraction)
        overlap = bool(settings.overlap_cpu_optimizer_d2h_h2d)
        pin_cpu_grads = bool(settings.pin_cpu_grads)
        pin_cpu_params = bool(settings.pin_cpu_params)
        use_pao = bool(getattr(settings, "use_precision_aware_optimizer", False))
    if not 0 <= fraction <= 1:
        raise ValueError("Expected optimizer offload fraction in [0, 1]")
    shards = optimizer_shards(ddp)
    grad_dtype, = {p.main_grad.dtype for p, _, _ in shards}
    omp_threads = omp_num_threads()
    cost = None
    calibrated = (fraction == 1 and grad_dtype == torch.float32 and overlap
                  and pin_cpu_grads and pin_cpu_params and omp_threads == 1)
    trace = [] if data is None else None
    if calibrated and data is not None:
        from optimizer_cost import HybridAdamCost
        calibration = json.loads((data / "hybrid_adam_sm90.json").read_text())
        calibration["streaming"] = json.loads((data / "train_host_contention_16gib_sm90.json").read_text())
        cost = HybridAdamCost(calibration, streaming_workers=workers)
    storage, peak, placement_info = {}, {}, {}
    elapsed = timed_hybrid_shards(source, shards, fraction, overlap, cost, grad_dtype,
                                  gradient_attr="main_grad", storage_breakdown=storage, step_peak=peak,
                                  pin_cpu_grads=pin_cpu_grads, pin_cpu_params=pin_cpu_params,
                                  native_gpu_optimizer=True, trace=trace, placement_info=placement_info)
    if trace is None:
        timing = dict(optimizer_us=elapsed if cost is not None else None)
    else:
        effective_omp_threads = max(omp_threads, int(placement_info.get("observed_cpu_threads") or 1))
        timing = dict(optimizer_trace=trace, optimizer_placement=dict(
            fraction=fraction,
            actual_fraction=placement_info["actual_fraction"],
            gradient_dtype=str(grad_dtype),
            overlap=overlap,
            pin_grad=pin_cpu_grads,
            pin_param=pin_cpu_params,
            pin_fp32_master=placement_info["pin_fp32_master"],
            pin_host_state=placement_info["pin_host_state"],
            omp_threads=effective_omp_threads,
            observed_cpu_threads=int(placement_info.get("observed_cpu_threads") or 1),
            batched_16m=placement_info["batched_16m"],
            grad_slots=placement_info["grad_slots"],
            update_mode=placement_info["update_mode"],
            streamed_depth=placement_info["streamed_depth"],
            h2d_fp32_elements=placement_info["h2d_fp32_elements"],
            d2h_fp32_elements=placement_info["d2h_fp32_elements"],
            max_scratch_bytes=placement_info["max_scratch_bytes"],
            use_precision_aware_optimizer=use_pao,
        ))
    return dict(**timing, optimizer_live_bytes=storage,
                optimizer_step_peak=peak, optimizer_elements=sum(end-start for _, start, end in shards))


@contextmanager
def meta_bucket_collectives(activity=None, ddp=None):
    """Drive the original DDP launch/wait order with rank-checked Gloo metadata."""
    from megatron.core.distributed import param_and_grad_buffer
    import torch.distributed as dist

    launches = []
    waits = []
    current = []
    pending = set()

    class GroupWork:
        def __init__(self):
            self.requests = []

        def wait(self):
            for request, signature, gathered, index in self.requests:
                if request is not None:
                    request.wait()
                if any(not torch.equal(row, signature) for row in gathered):
                    raise ValueError("DDP bucket operands disagree across ranks")
                waits.append(index)
                if activity is not None:
                    activity.append(dict(wait=index))
            self.requests.clear()
            pending.discard(self)

    @contextmanager
    def coalescing(group, async_ops):
        batch = GroupWork()
        current.append((group, async_ops, batch))
        try:
            yield batch
            if async_ops:
                pending.add(batch)
            else:
                batch.wait()
        finally:
            current.pop()

    def submit(operation, buffer, shard, group, async_op, op=None):
        active_group, asynchronous, work = current[-1]
        if (group is not active_group or async_op != asynchronous or buffer.device.type != "meta"
                or buffer.dtype != shard.dtype or buffer.untyped_storage()._cdata != shard.untyped_storage()._cdata
                or shard.numel()*group.size() != buffer.numel()
                or shard.storage_offset() != buffer.storage_offset() + group.rank()*shard.numel()):
            raise ValueError("Invalid DDP rank-local bucket view")
        if op is not None and op not in (dist.ReduceOp.SUM, dist.ReduceOp.AVG):
            raise ValueError("Unknown DDP gradient reduction")
        signature = torch.tensor([int(operation == "gather"), buffer.numel(), buffer.element_size(),
                                  buffer.storage_offset(), int(op == dist.ReduceOp.AVG)])
        gathered = [torch.empty_like(signature) for _ in range(group.size())]
        request = dist.all_gather(gathered, signature, group=group, async_op=async_op)
        work.requests.append((request, signature, gathered, len(launches)))
        if activity is not None:
            identity = {}
            if ddp is not None:
                buffers = [b for chunk in _ddp_chunks(ddp) for b in (*chunk.buffers, *chunk.expert_parallel_buffers)]
                field = 'param_data' if operation == 'gather' else 'grad_data'
                index, = [i for i, b in enumerate(buffers)
                          if getattr(b, field).untyped_storage()._cdata == buffer.untyped_storage()._cdata]
                identity = dict(bucket=[index, buffer.storage_offset()])
            activity.append(dict(launch=len(launches), async_op=async_op, members=dist.get_process_group_ranks(group),
                                 op=operation, nbytes=buffer.nbytes, dtype=str(buffer.dtype).removeprefix("torch."),
                                 reduction=None if op is None else ("avg" if op == dist.ReduceOp.AVG else "sum"), **identity))
        launches.append((operation, group.size(), buffer.nbytes, async_op))
        return work

    def reduce_scatter(output, tensor, *, op, group, async_op):
        return submit("reduce_scatter", tensor, output, group, async_op, op)

    def gather(output, tensor, *, group, async_op):
        return submit("gather", output, tensor, group, async_op)

    with (
        patch.object(param_and_grad_buffer, "dist_reduce_scatter_func", reduce_scatter),
        patch.object(param_and_grad_buffer, "dist_all_gather_func", gather),
        patch.object(param_and_grad_buffer, "_coalescing_manager", coalescing),
        patch.object(torch.cuda, "current_stream", return_value=object()),
    ):
        yield launches, waits
        if pending:
            raise RuntimeError("DDP left outstanding communication at the iteration boundary")


def finish_meta_grad_sync(ddp, activity=None):
    chunks = _ddp_chunks(ddp)
    if any(chunk.ddp_config.overlap_grad_reduce for chunk in chunks):
        raise ValueError("Overlapped reductions require the collective context throughout the iteration")
    with meta_bucket_collectives(activity, chunks) as (launches, waits):
        for chunk in chunks:
            chunk.finish_grad_sync()
    return [(size, nbytes) for op, size, nbytes, _ in launches if op == "reduce_scatter"]
