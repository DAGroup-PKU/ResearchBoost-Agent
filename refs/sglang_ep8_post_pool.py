"""Archived Qwen3_5ForCausalLM post-pool block, from 8d89961 and 2077fb4."""


def finish(self):
    # Complete split-budget EP8 2-way backup by exchanging W2 AFTER KV/Mamba pool sizing
    bkp_r = int(os.environ.get("SGLANG_OPT_SM90_MOE_EP8_BACKUP_R", "0"))
    if (
        _is_cuda
        and 1 <= bkp_r <= 64
        and get_parallel().moe_ep_size == 8
        and get_parallel().tp_size == 8
        and self.hidden_size == 4096
    ):
        import torch.distributed as dist

        ep_group = get_parallel().moe_ep_group
        ep_rank = get_parallel().moe_ep_rank
        if ep_group is not None and ep_group.device_group is not None and dist.is_initialized():
            w2_bkp_layers = 0
            for layer in self.layers:
                mlp = getattr(layer, "mlp", None)
                experts = getattr(mlp, "experts", None) if mlp is not None else None
                if (
                    experts is not None
                    and getattr(experts, "_ep8_backup_r", 0) == bkp_r
                    and getattr(experts, "_w2_ep8_backup", None) is None
                    and experts.w2_weight.shape == (64, 4096, 1024)
                ):
                    dev = experts.w2_weight.device
                    if getattr(experts, "_w13_ep8_backup", None) is None:
                        w13_bkp = torch.empty(
                            (bkp_r, 2048, 4096), dtype=torch.bfloat16, device=dev
                        )
                        w13_local = experts.w13_weight.data
                        for d in range(1, 8):
                            locs = [l for l in range(bkp_r) if (l % 7) == (d - 1)]
                            if not locs:
                                continue
                            dst = (ep_rank + d) % 8
                            src = (ep_rank - d) % 8
                            idx_t = torch.tensor(locs, dtype=torch.long, device=dev)
                            send13 = w13_local.index_select(0, idx_t).contiguous()
                            recv13 = torch.empty_like(send13)
                            ops = [
                                dist.P2POp(dist.isend, send13, dst, group=ep_group.device_group),
                                dist.P2POp(dist.irecv, recv13, src, group=ep_group.device_group),
                            ]
                            for req in dist.batch_isend_irecv(ops):
                                req.wait()
                            w13_bkp.index_copy_(0, idx_t, recv13)
                            del send13, recv13, idx_t
                        experts._w13_ep8_backup = w13_bkp
                    w2_bkp = torch.empty(
                        (bkp_r, 4096, 1024), dtype=torch.bfloat16, device=dev
                    )
                    w2_local = experts.w2_weight.data
                    for d in range(1, 8):
                        locs = [l for l in range(bkp_r) if (l % 7) == (d - 1)]
                        if not locs:
                            continue
                        dst = (ep_rank + d) % 8
                        src = (ep_rank - d) % 8
                        idx_t = torch.tensor(locs, dtype=torch.long, device=dev)
                        send2 = w2_local.index_select(0, idx_t).contiguous()
                        recv2 = torch.empty_like(send2)
                        ops = [
                            dist.P2POp(dist.isend, send2, dst, group=ep_group.device_group),
                            dist.P2POp(dist.irecv, recv2, src, group=ep_group.device_group),
                        ]
                        for req in dist.batch_isend_irecv(ops):
                            req.wait()
                        w2_bkp.index_copy_(0, idx_t, recv2)
                        del send2, recv2, idx_t
                    experts._w2_ep8_backup = w2_bkp
                    w2_bkp_layers += 1
            if w2_bkp_layers > 0:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                logger.info(
                    "Enabled EP8 2-way spread backup load balancing (R=%d experts/layer/GPU) for %d MoE layers",
                    bkp_r,
                    w2_bkp_layers,
                )
