"""Generate only synthetic chat with the local Qwen tokenizer and pinned Slime mask code."""
import argparse
from hashlib import sha256, shake_256
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pkg'))
from sft_inputs import BATCH, RESPONSE, SHAPE, STEPS, TOTAL, encode_row, file_digest, require
from transfer_revision import tree_digest


def example(masker, key):
    # Re-tokenize the actual rendered chat; never splice or truncate IDs.
    stream = shake_256(key).digest(TOTAL)
    words = [' ' + chr(97 + n % 26) for n in stream]
    user, reply = TOTAL - RESPONSE - 64, RESPONSE - 32
    for _ in range(6):
        require(0 < user <= TOTAL-RESPONSE and 0 < reply <= RESPONSE, 'Tokenizer incompatible with filler')
        messages = [dict(role='user', content='Sequence:' + ''.join(words[:user])),
                    dict(role='assistant', content='Result:' + ''.join(words[-reply:]))]
        (ids, mask), = masker.get_loss_masks_batch([messages], [None])
        length, = masker.get_response_lengths([mask])
        if len(ids) == TOTAL and length == RESPONSE:
            return messages, encode_row(ids, mask[-length:])
        user += TOTAL - RESPONSE - (len(ids) - length)
        reply += RESPONSE - length
    raise ValueError('Cannot synthesize calibrated response geometry')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed_tree', type=Path)
    p.add_argument('hf', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('split', choices=['public', 'hidden'])
    p.add_argument('seed', type=int)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from transformers import AutoTokenizer
    hf = args.hf.resolve(strict=True)
    source = args.seed_tree / 'moe_sft/slime/slime/utils/mask_utils.py'
    spec = importlib.util.spec_from_file_location('seed_mask', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = AutoTokenizer.from_pretrained(str(hf), local_files_only=True, trust_remote_code=True)
    masker = module.MultiTurnLossMaskGenerator(tokenizer, tokenizer_type='qwen3_5')
    plan = dict(schema='synthetic-qwen35-v1', split=args.split, seed=args.seed, shape=SHAPE,
                total=TOTAL, response=RESPONSE, steps=STEPS, seed_tree=tree_digest(args.seed_tree),
                hf_sha256=tree_digest(hf), rows=[])
    out = args.output
    out.mkdir()
    with (out / 'rows.bin').open('xb') as rows, (out / 'chat.jsonl').open('x') as chat:
        for i in range(STEPS * BATCH):
            messages, row = example(masker, f'{args.split}:{args.seed}:{i}'.encode())
            chat.write(json.dumps(dict(messages=messages)) + '\n')
            rows.write(row)
            plan['rows'].append(sha256(row).hexdigest())
    for name in ('rows.bin', 'chat.jsonl'):
        plan[name] = file_digest(out / name)
    path = out / 'payload.json'
    path.write_text(json.dumps(plan, sort_keys=True) + '\n')
    print(file_digest(path))


if __name__ == '__main__':
    main()
