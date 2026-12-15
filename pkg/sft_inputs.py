"""Wire format shared by Slime input observation, frozen CPU mesh and calibration."""
from hashlib import sha256
import json
from pathlib import Path
import struct

TOTAL, RESPONSE, STEPS, BATCH = 131072, 1536, 5, 8
SHAPE = dict(tensor_model_parallel_size=1, pipeline_model_parallel_size=2,
             context_parallel_size=8, expert_model_parallel_size=8,
             expert_tensor_parallel_size=1, global_batch_size=BATCH, num_layers=48,
             hidden_size=3072, num_experts=256, moe_router_topk=8,
             max_tokens_per_gpu=16384, optimizer_cpu_offload=True,
             overlap_cpu_optimizer_d2h_h2d=True, calculate_per_token_loss=True,
             loss_type='sft_loss', loss_mask_type='qwen3_5', seed=1234, rollout_seed=1234)
ROW_BYTES = TOTAL * 4 + RESPONSE
CAPTURE_STEP = 1  # first steady step; never a five-step CPU trajectory


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_digest(path):
    h = sha256()
    with path.open('rb') as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def encode_row(tokens, mask):
    require(len(tokens) == TOTAL and len(mask) == RESPONSE and all(v == 1 for v in mask),
            'Expected one full 128K sample with a dense response suffix')
    return struct.pack(f'<{TOTAL}I', *tokens) + bytes(mask)


def read_rows(path):
    with path.open('rb') as f:
        for _ in range(STEPS * BATCH):
            row = f.read(ROW_BYTES)
            require(len(row) == ROW_BYTES and row[-RESPONSE:] == bytes([1])*RESPONSE, 'Bad input row')
            yield row
        require(not f.read(1), 'Unexpected extra input')


def registered(payload, directory, seed_digest):
    plan = json.loads(payload)
    directory = Path(directory)
    require(plan['schema'] == 'synthetic-qwen35-v1' and plan['shape'] == SHAPE and
            plan['seed_tree'] == seed_digest and plan['split'] in ('public', 'hidden') and
            plan['steps'] == STEPS and plan['total'] == TOTAL and plan['response'] == RESPONSE,
            'Not a frozen SFT token workload')
    for name in ('chat.jsonl', 'rows.bin'):
        require(file_digest(directory / name) == plan[name], 'Frozen synthetic workload changed')
    rows = [sha256(row).hexdigest() for row in read_rows(directory / 'rows.bin')]
    require(plan['rows'] == rows and len(set(rows)) == BATCH*STEPS, 'Missing or repeated input rows')
    return plan


def load_step(path):
    import torch
    batch = []
    for i, row in enumerate(read_rows(path)):
        if i // BATCH == CAPTURE_STEP:
            tokens = torch.frombuffer(bytearray(row[:-RESPONSE]), dtype=torch.int32).long()
            mask = torch.tensor(list(row[-RESPONSE:]), dtype=torch.float32)
            batch.append(dict(unconcat_tokens=[tokens], total_lengths=[TOTAL], response_lengths=[RESPONSE],
                              loss_masks=[mask], rollout_mask_sums=None))
    return batch


def frozen_routes(directory, rank):
    """Read only one EP rank, 24 layers per stage, 8 batches, uint8 [16384,8]."""
    import torch
    def lookup(layer, mb):
        require(1 <= layer <= 48 and 0 <= mb < BATCH and 0 <= rank < 8, 'Bad route address')
        path = Path(directory) / f'{layer}-{mb}-{rank}.bin'
        ids = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).long().view(16384, 8)
        ordered = ids.sort(dim=-1).values
        require(not (ordered[:, 1:] == ordered[:, :-1]).any(), 'Repeated expert in frozen route')
        return ids
    return lookup
