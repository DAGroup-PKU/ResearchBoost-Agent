"""Observe actual stock and candidate source/model identities in scheduler processes."""
import os


def install():
    import functools
    import hashlib
    import importlib.machinery
    import json
    from pathlib import Path
    import sys

    python = Path('/cand/qwen35moe_bs8/sglang/python')
    candidate = bool(os.environ.get('TL_BS128_CANDIDATE'))
    if candidate:
        sys.path.insert(0, str(python))
    path = python / 'sglang/srt/managers/scheduler.py'
    name = 'sglang.srt.managers.scheduler'

    def observe(module):
        actual = Path(module.__file__).resolve()
        if (candidate and actual != path) or (not candidate and actual.is_relative_to('/cand')):
            raise RuntimeError('Wrong stock/candidate scheduler source')
        method = module.Scheduler.get_next_batch_to_run
        phase = os.environ['TL_BS128_PHASE']
        recorded = False

        @functools.wraps(method)
        def checked(self, *args, **kwargs):
            nonlocal recorded
            if not recorded:
                import torch.distributed as dist
                rank = dist.get_rank()
                if dist.get_world_size() != 16:
                    raise RuntimeError('Expected 16 actual SRT ranks')
                model = Path(self.server_args.model_path).resolve()
                implementation = Path(sys.modules['sglang.srt.models.qwen3_5'].__file__).resolve()
                config = self.model_config.hf_config
                text = config.text_config
                parser = Path(sys.modules['sglang.srt.server_args'].__file__).resolve()
                evidence = dict(rank=rank, phase=phase, scheduler=str(actual), implementation=str(implementation),
                                parser=str(parser), parser_sha256=hashlib.sha256(parser.read_bytes()).hexdigest(),
                                scheduler_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),
                                implementation_sha256=hashlib.sha256(implementation.read_bytes()).hexdigest(),
                                model_path=str(model), model_sha256=hashlib.sha256((model/'config.json').read_bytes()).hexdigest(),
                                architectures=list(config.architectures), load_format=str(self.server_args.load_format),
                                geometry=[text.num_hidden_layers, text.num_experts, text.hidden_size, text.num_experts_per_tok])
                if candidate:
                    from sglang.srt.model_executor.model_runner import ModelRunner
                    forward = ModelRunner.forward
                    parallel = get_parallel()
                    evidence.update(mesh=[parallel.attn_tp_rank, parallel.attn_tp_size,
                                          parallel.attn_dp_rank, parallel.attn_dp_size],
                                    runner_sha256=hashlib.sha256(Path(sys.modules[ModelRunner.__module__].__file__).read_bytes()).hexdigest())
                    # Never copy CUDA tensors or synchronize the forward stream.
                    # Keep actual invocation geometry and graph selection, including
                    # uneven/idle prefill and fallback to eager execution.
                    log = open(f'/tmp/bs128-forward-{rank}.jsonl', 'x', buffering=1)

                    @functools.wraps(forward)
                    def recorded_forward(runner, forward_batch, *a, **kw):
                        b = forward_batch
                        mode = b.forward_mode
                        kind = 'decode' if mode.is_decode() else 'extend' if mode.is_extend() else 'other'
                        shape = [kind, int(b.batch_size), list(b.input_ids.shape), str(b.input_ids.dtype),
                                 list(b.out_cache_loc.shape) if b.out_cache_loc is not None else None,
                                 type(runner.attn_backend).__qualname__]
                        result = forward(runner, b, *a, **kw)
                        log.write(json.dumps([*shape, bool(result.can_run_graph)])+'\n')
                        return result
                    ModelRunner.forward = recorded_forward
                with Path(f'/work/out/source-{phase}-{rank}.json').open('x') as f:
                    json.dump(evidence, f)
                recorded = True
            return method(self, *args, **kwargs)

        module.Scheduler.get_next_batch_to_run = checked
        if not candidate:
            return
        from sglang.srt.runtime_context import get_parallel
        seen = set()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        from array import array
        index = json.loads(Path('/tmp/bs128_prompt_index.json').read_text())
        cohort = {}
        leader = None

        def audit_spans(batch):
            nonlocal leader
            if leader is None:
                leader = get_parallel().attn_tp_rank == 0
            if not leader or not batch.forward_mode.is_extend():
                return
            # Only the first observation of each distinct synthetic prompt.
            # Record no tokens, generated text, or server-assigned request IDs.
            for req in batch.reqs:
                key = hashlib.sha256(array('q', req.origin_input_ids).tobytes()).hexdigest()
                if key not in index or len(index[key]) != 1:
                    continue
                rid, length = index[key][0]
                if rid not in cohort:
                    cohort[rid] = (req.rid, [])
                request, spans = cohort[rid]
                if request != req.rid or (spans and spans[-1][1] == length):
                    continue
                spans.append([req.prefix_len, req.extend_end])
                if req.extend_end == length:
                    # Private node-local tmpfs/scratch, copied only after timing.
                    with Path('/tmp/bs128-spans.jsonl').open('a') as stream:
                        stream.write(json.dumps([rid, spans]) + '\n')

        @functools.wraps(method)
        def observed(self, *args, **kwargs):
            result = checked(self, *args, **kwargs)
            batch = result.batch_to_run
            if batch is not None:
                audit_spans(batch)
            if batch is not None and len(seen) < 2:
                mode = 'extend' if batch.forward_mode.is_extend() else 'decode' if batch.forward_mode.is_decode() else None
                if mode and mode not in seen and batch.reqs:
                    seen.add(mode)
                    import torch.distributed as dist
                    rank = dist.get_rank()
                    record = dict(rank=rank, mode=mode, scheduler_sha256=digest,
                                  tree_sha256=os.environ['TL_BS128_CANDIDATE'], rows=len(batch.reqs),
                                  spans=[[r.prefix_len, r.extend_end] for r in batch.reqs] if mode == 'extend' else [])
                    with Path(f'/work/out/scheduler-{rank}-{mode}.json').open('x') as f:
                        json.dump(record, f)
            return result
        cls = module.Scheduler
        cls.get_next_batch_to_run = observed
        # Collect an actual multi-row decode FIFO sample, not just a warm-up
        # batch. Keep file I/O off the forward path until this sample closes.
        run, consume = cls.run_batch, cls.process_batch_result
        events = []
        limit = 32

        def note(self, kind, batch):
            if len(events) >= limit or not batch.forward_mode.is_decode() or len(batch.reqs) < 2:
                return
            if not events and kind != 'launch':
                return
            events.append([kind, self.forward_ct, len(batch.reqs)])
            if len(events) == limit:
                import torch.distributed as dist
                rank = dist.get_rank()
                with Path(f'/work/out/scheduler-{rank}-fifo.json').open('x') as f:
                    json.dump(dict(rank=rank, scheduler_sha256=digest, events=events), f)

        @functools.wraps(run)
        def launched(self, batch, *args, **kwargs):
            note(self, 'launch', batch)
            return run(self, batch, *args, **kwargs)

        @functools.wraps(consume)
        def consumed(self, batch, *args, **kwargs):
            note(self, 'wait', batch)
            return consume(self, batch, *args, **kwargs)

        cls.run_batch = launched
        cls.process_batch_result = consumed

    class Finder:
        def find_spec(self, fullname, search_path, target=None):
            if fullname != name:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, search_path)
            execute = spec.loader.exec_module

            def load(module):
                execute(module)
                observe(module)
            spec.loader.exec_module = load
            return spec

    sys.meta_path.insert(0, Finder())


if os.environ.get('TL_BS128_PHASE'):
    install()
