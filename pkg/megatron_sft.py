"""Run the archived sparse SFT projection and loss over a CP-local hidden state."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.distributed as dist
from megatron.core.transformer.module import Float16Module
from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
from slime.backends.megatron_utils.loss import loss_function, sft_loss_function, sft_sparse_output_processor


def sparse_sft_loss(model, hidden, args, batch, *, microbatches=None):
    if args.allgather_cp or args.enable_mtp_training or args.loss_type != "sft_loss":
        raise ValueError("Sparse SFT requires zigzag CP, SFT loss and disabled MTP")
    logits = model._postprocess(hidden, input_ids=None, position_ids=None, labels=None,
                                rotary_pos_emb=None, rotary_pos_cos=None, rotary_pos_sin=None,
                                output_processor=sft_sparse_output_processor,
                                output_processor_context={"batch": batch, "args": args})
    if microbatches is not None:
        return loss_function(args, batch, microbatches, microbatches, logits.float())[:2]
    return reduce_sft_logits(args, batch, logits)


def reduce_sft_logits(args, batch, logits):
    reducer = get_sum_of_sample_mean(batch["total_lengths"], batch["response_lengths"], batch["loss_masks"])
    loss, _ = sft_loss_function(args, batch, logits.float(), reducer)
    return loss

def finalize_token_grads(model, num_tokens, pp_group, dp_cp_group, observe=None):
    """Mirror Megatron's post-reduction token normalization with CPU scalar collectives."""
    source = dist.get_global_rank(pp_group, pp_group.size() - 1)
    dist.broadcast(num_tokens, src=source, group=pp_group)
    if observe:
        observe("broadcast", pp_group, source, num_tokens)
    dist.all_reduce(num_tokens, group=dp_cp_group)
    if observe:
        observe("all_reduce", dp_cp_group, None, num_tokens)
    scale = 1.0 / num_tokens.clamp_min(1)
    chunks = model if isinstance(model, (list, tuple)) else [model]
    for chunk in chunks:
        chunk.scale_gradients(scale)


class SFTPipelineStage(torch.nn.Module):
    """Drive the original GPT entry point, using a fresh Slime batch for each microbatch."""

    def __init__(self, model, packed, args, batch, microbatches, local_tokens, observe_loss=None, batches=None):
        super().__init__()
        self.batches = batches
        self.config = model.config
        self.gpt = Float16Module(model.config, model)
        self.first = model.pre_process
        self.last = model.post_process
        self.vp_stage = getattr(model, "vp_stage", None)
        self.model_type = getattr(model, "model_type", None)
        self.share_embeddings_and_output_weights = getattr(model, "share_embeddings_and_output_weights", False)
        self.pre_process = model.pre_process
        self.post_process = model.post_process
        self.packed = packed
        self.args = args
        self.batch = batch
        self.step_tokens = torch.zeros((), dtype=torch.int)
        if args.calculate_per_token_loss:
            # Keep the original synthetic mask values on CPU for Gloo's scalar
            # collectives. The numerical loss uses the same masks on its device.
            self.batch_tokens = sum(mask.sum().clamp_min(1) for mask in batch["loss_masks"])
        self.microbatches = microbatches
        self.local_tokens = local_tokens
        self.observe_loss = observe_loss

    def forward(self, x):
        batch, tokens = self.batch, self.local_tokens
        if self.batches is not None:
            from routing_workload import current_microbatch
            batch, tokens = self.batches[current_microbatch()]
        batch = dict(batch)
        if not self.first:
            self.gpt.set_input_tensor(x)
        if self.last:
            batch["loss_masks"] = [mask.to(x.device) for mask in batch["loss_masks"]]
        logits = self.gpt(input_ids=x if self.first else tokens, position_ids=None,
                          attention_mask=None, packed_seq_params=self.packed,
                          output_processor=sft_sparse_output_processor,
                          output_processor_context={"args": self.args, "batch": batch})
        if not self.last:
            return logits
        loss, _, _ = loss_function(self.args, batch, self.microbatches, self.microbatches, logits)
        if self.args.calculate_per_token_loss:
            self.step_tokens.add_(self.batch_tokens.to(dtype=self.step_tokens.dtype))
        else:
            loss = loss / self.microbatches
        if self.observe_loss is not None:
            self.observe_loss(loss, batch["_sft_sparse_num_rows"])
        return loss

@contextmanager
def emulate_rmsnorm(norm, storage_profile=None):
    """Keep the archived normalization parameter and the BF16 output contract."""
    from kernel_storage import replay

    def apply(x):
        if storage_profile is not None:
            return replay(storage_profile, (x, norm.weight), buffer_views=(1,))
        weight = norm.weight.float()
        if norm.zero_centered_gamma:
            weight = 1 + weight
        return torch.nn.functional.rms_norm(x.float(), (weight.numel(),), weight, norm.eps).to(x.dtype)

    with patch.object(norm, "forward", apply):
        yield
