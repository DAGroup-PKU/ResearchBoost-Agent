"""Cross-check native EP routing and its adjoint against per-token expert IDs."""
import torch
import torch.nn.functional as F


def check_routed_values(ids, width, num_experts, group, forward):
    rows, topk = ids.shape
    rank, world = group.rank(), group.size()
    bits = (num_experts - 1).bit_length()
    if width < bits or num_experts % world:
        raise ValueError("Invalid expert or feature partition")
    lane = torch.arange(bits, device=ids.device)
    # The sign vector distinguishes all experts. Dyadic inputs keep BF16 sums exact.
    experts = torch.arange(num_experts, device=ids.device)
    code = ((experts[:, None] >> lane) & 1).float() * 2 - 1
    token = torch.arange(rows, device=ids.device)[:, None] + rank * rows
    x = ((token // (lane + 1) + lane + rank) % 7 - 3).bfloat16()
    dy = ((token // (lane + 2) + 2 * lane + rank) % 5 - 2).bfloat16()
    hidden = F.pad(x, (0, width - bits)).requires_grad_()
    choices = torch.arange(topk, device=ids.device)
    probs = (((token + choices) % 8 + 1).float() / 32).requires_grad_()

    def local_experts(packed, counts, weights):
        counts = counts.to(device=packed.device, dtype=torch.long)
        labels = torch.repeat_interleave(experts.chunk(world)[rank], counts, output_size=len(packed))
        selected = packed[:, :bits].float() * code[labels] * weights.reshape(-1, 1)
        return F.pad(selected.bfloat16(), (0, width - bits)), None

    output = forward(local_experts, hidden, probs)
    dx, dp = torch.autograd.grad(output, (hidden, probs), F.pad(dy, (0, width - bits)))
    choices_code = code[ids]
    factors = (choices_code * probs.detach()[:, :, None]).sum(1)
    expected_dp = (choices_code * (x.float() * dy.float())[:, None, :]).sum(2)
    for actual, expected in ((output, factors * x.float()), (dx, factors * dy.float())):
        torch.testing.assert_close(actual[:, :bits], expected.bfloat16(), rtol=0, atol=0)
        if torch.count_nonzero(actual[:, bits:]).item():
            raise ValueError("Routed operation modified an inactive feature")
    torch.testing.assert_close(dp, expected_dp, rtol=0, atol=0)
