"""Profile TE RMSNorm and measure the native synthetic SFT boundary on one CUDA device."""
import json
import sys
from statistics import median
from types import SimpleNamespace

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from torch.testing._internal.distributed.fake_pg import FakeStore

from kernel_storage import profile_peak, record
from megatron_training_model import build_stage
from megatron_sft import sparse_sft_loss


def measure_embedding(config_dir):
    dist.init_process_group(backend="fake", store=FakeStore(), rank=0, world_size=16)
    try:
        parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                 expert_model_parallel_size=8, create_gloo_process_groups=False)
        model = build_stage(config_dir)
        embedding = model.embedding.to_empty(device="cuda")
        width, vocab = model.config.hidden_size, model.vocab_size
        del model
        with torch.no_grad():
            embedding.word_embeddings.weight.fill_(0.125)
        halves = (torch.arange(131072, device="cuda") % vocab).chunk(16)
        rows = 16384
        grad = torch.ones((rows, 1, width), dtype=torch.bfloat16, device="cuda")
        entries = []
        for cp_rank in range(8):
            ids = torch.cat((halves[cp_rank], halves[-1-cp_rank]))[None, :]
            samples = []
            for _ in range(5):
                embedding.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                a.record()
                y = embedding(ids, position_ids=None)
                b.record()
                y.backward(grad)
                c.record()
                c.synchronize()
                samples.append((a.elapsed_time(b), b.elapsed_time(c)))
                del y
            counts = torch.bincount(ids.flatten(), minlength=vocab)
            torch.testing.assert_close(embedding.word_embeddings.weight.grad[:, 0], counts.to(grad.dtype))
            entries.append(dict(cp_rank=cp_rank, median_ms=list(map(median, zip(*samples[1:])))))
        return dict(rows=rows, hidden=width, vocab=vocab, entries=entries)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def measure(config_dir, cp_rank):
    dist.init_process_group(backend="fake", store=FakeStore(), rank=8+cp_rank, world_size=16)
    try:
        parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                 expert_model_parallel_size=8, create_gloo_process_groups=False)
        model = build_stage(config_dir)
        norm = model.decoder.final_layernorm
        del model.decoder
        model.config.gradient_accumulation_fusion = False
        model.output_layer.to_empty(device="cuda")
        norm.to_empty(device="cuda")
        with torch.no_grad():
            model.output_layer.weight.normal_(std=.01)
            norm.weight.zero_()
        hidden = torch.randn(16384, 1, model.config.hidden_size, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        def normalize(hidden, weight):
            return norm(hidden)
        operands = (hidden, norm.weight)
        peaks = profile_peak(normalize, operands)
        y, spec = record(normalize, operands)
        del y
        grad = torch.ones_like(hidden)
        norm_samples = []
        for _ in range(5):
            a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            a.record()
            y = norm(hidden)
            b.record()
            dx, dw = torch.autograd.grad(y, operands, grad)
            c.record()
            c.synchronize()
            norm_samples.append((a.elapsed_time(b), b.elapsed_time(c)))
            del y, dx, dw
        del grad
        tokens = torch.arange(131072, device="cuda") % model.vocab_size
        response = 1536
        args = SimpleNamespace(loss_type="sft_loss", enable_mtp_training=False, allgather_cp=False,
                               log_probs_chunk_size=1024, rollout_temperature=1.,
                               calculate_per_token_loss=True, recompute_loss_function=False)
        batch = dict(unconcat_tokens=[tokens], total_lengths=[tokens.numel()], response_lengths=[response],
                     loss_masks=[torch.ones(response, device="cuda")], rollout_mask_sums=None)
        samples = []
        for _ in range(4):
            hidden.grad = None
            model.zero_grad(set_to_none=True)
            norm.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            initial = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            a.record()
            loss, count = sparse_sft_loss(model, norm(hidden), args, batch, microbatches=8)
            b.record()
            fw = torch.cuda.max_memory_allocated() - initial
            loss.backward()
            c.record()
            c.synchronize()
            samples.append([fw, torch.cuda.max_memory_allocated()-initial, a.elapsed_time(b), b.elapsed_time(c)])
            assert count.item() == response
            assert torch.isfinite(loss) and torch.isfinite(hidden.grad).all()
            del loss
        return dict(cp_rank=cp_rank, response=response, log_probs_chunk_size=args.log_probs_chunk_size,
                    calculate_per_token_loss=True, recompute_loss_function=False, active_rows=batch["_sft_sparse_num_rows"],
                    norm_median_ms=list(map(median, zip(*norm_samples[1:]))),
                    norm=dict(spec, peak_delta_bytes=peaks), peak_and_time=list(map(median,zip(*samples[1:]))))
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.manual_seed(122)
    print(json.dumps(dict(device=torch.cuda.get_device_name(), embedding=measure_embedding(sys.argv[1]),
                          entries=[measure(sys.argv[1], r) for r in (0, 1)])))
