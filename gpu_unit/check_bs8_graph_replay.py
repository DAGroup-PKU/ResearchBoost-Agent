"""Exercise native metadata-selection source using independently varied synthetic buffers."""
import argparse
from contextlib import ExitStack, nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as State
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from bs8_graph_replay import can_fuse_metadata


def check(directory):
    source = directory / "decode_cuda_graph_runner.py"
    glue_source = directory / "metadata_glue_graph.py"
    spec = spec_from_file_location("archived_metadata_glue", glue_source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    glue_type = module.MetadataGlueGraph
    i64 = torch.zeros(8, dtype=torch.int64)
    i32 = torch.zeros(8, dtype=torch.int32)
    pages = torch.zeros((8,4), dtype=torch.int32)
    key = (8, "decode")
    def evaluate(kind):
        glue = glue_type("cpu")
        meta = State(swa_page_table=None, scheduler_metadata=None, page_table=pages, cache_seqlens_int32=i32, cu_seqlens_k=i32)
        full = State(use_sliding_window_kv_pool=False, is_prefill_aware_swa=False, local_attn_builder=None,
                     kv_index_translator=State(reads_are_translated=kind == "translated"),
                     decode_cuda_graph_metadata={8:meta}, req_to_token=pages)
        linear = State(replayssm_write_pos_list=None, req_to_token_pool=State(mamba_v2p_table=None, req_index_to_mamba_index_mapping=i32),
                       state_indices_list=[i32]*8, query_start_loc_list=[i32]*8, mamba_track_indices_buf=None)
        backend = State(full_attn_backend=full, linear_attn_backend=linear, attn_backend_list=[full,linear])
        # Use the submitted state machine for warmup, capture, reset and replay.
        # These controls replace only graph handles and the backend prep callback.
        def prepare(view):
            for part in (backend, full, linear):
                part.forward_metadata = meta
        backend.init_forward_metadata_out_graph = prepare
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, "Stream", return_value=object()))
            stack.enter_context(patch.object(torch.cuda, "CUDAGraph", return_value=State(replay=lambda:None)))
            stack.enter_context(patch.object(torch.cuda, "graph", return_value=nullcontext(),
                                            side_effect=RuntimeError("synthetic capture failure") if kind=="glue_disabled" else None))
            cycles = glue.NUM_WARMUP if kind=="uncaptured" else glue.NUM_WARMUP + 1
            for _ in range(cycles):
                glue.run(backend, None, key)
            if kind == "reset":
                glue.reset()
        runner = State(_metadata_glue=glue, _skip_glued_replay_view=True, enable_two_batch_overlap=False, enable_pdmux=False,
                       model_runner=State(lora_manager=None), _replay_attn_backend=lambda:backend,
                       is_encoder_decoder=False, use_ngram_embedding=False, require_gathered_buffer=False,
                       require_mlp_tp_gather=False, dllm_input_preparation=None,captured_req_width=1)
        batch = State(_deferred_decode_prep=kind != "materialized", input_ids=i64, rids_int=None, bootstrap_room_ids_int=None,
                      req_pool_indices=i64, seq_lens=i32 if kind=="wrong_dtype" else i64, out_cache_loc=i64,
                      mamba_track_indices=None, mamba_track_mask=None)
        buffers = State(mamba_track_indices=None, mamba_track_mask=None, mrope_positions=None, input_ids=i64,
                        positions=i64, req_pool_indices=i64, seq_lens=i64, out_cache_loc=i64)
        if kind=="strided_pages":
            meta.page_table = pages.T
        scope = dict(self=runner, forward_batch=batch, buffers=buffers, raw_bs=8, bs=8, early_staged=False,
                     pp_proxy_tensors=None, is_ragged=kind=="ragged", glue_key=key, MetadataGlueGraph=glue_type, torch=torch, os=os)
        with patch.dict(os.environ,SGLANG_OPT_FAST_DECODE_STEP_GLUE_META="0" if kind=="off" else "1"):
            return can_fuse_metadata(source,scope)
    results = {kind:evaluate(kind) for kind in ("eligible","uncaptured","reset","glue_disabled","materialized","translated","wrong_dtype","strided_pages","ragged","off")}
    if [k for k,v in results.items() if v] != ["eligible"]:
        raise ValueError(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(check(parser.parse_args().directory)))
