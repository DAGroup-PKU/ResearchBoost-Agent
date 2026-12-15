"""Look up SFT device times from CPU-observed operands in the trusted scorer."""
import json
from pathlib import Path

from routing_workload import rank_route_costs


class PrimitiveCosts:
    def __init__(self, data, profiles):
        def load(path):
            return json.loads(path.read_text())
        self.shared = load(data / "train_shared_expert_sm90.json")
        self.gdn = load(profiles / "seed_gdn_peak_cp8.json")["entries"]
        self.gdn_seqcp_split = {}
        gdn_split_path = data / "train_gdn_seqcp_split_cp8_sm90.json"
        if gdn_split_path.is_file():
            for row in load(gdn_split_path)["entries"]:
                self.gdn_seqcp_split[row["rank"]] = row
        self.gdn_sep_inproj = {}
        gdn_sep_path = data / "train_gdn_sep_inproj_cp8_sm90.json"
        if gdn_sep_path.is_file():
            doc = load(gdn_sep_path)
            if doc.get("schema") != "sft_gdn_sep_inproj_cp8_v1":
                raise ValueError(f"Unexpected GDN sep_inproj schema: {doc.get('schema')}")
            entries = doc.get("entries")
            if not isinstance(entries, list) or len(entries) != 8:
                raise ValueError("GDN sep_inproj calibration must contain 8 rank entries")
            for row in entries:
                if row.get("rows") != 16384 or row.get("world") != 8:
                    raise ValueError(f"Unexpected GDN sep_inproj geometry on rank {row.get('rank')}")
                self.gdn_sep_inproj[row["rank"]] = row
            if set(self.gdn_sep_inproj) != set(range(8)):
                raise ValueError("GDN sep_inproj calibration must cover ranks 0..7")
        self.attention = {}
        self.attention_core_split = {}
        for path in data.glob("train_attn_*_cp8_sm90.json"):
            doc = load(path)
            if path.name == "train_attn_core_split_cp8_sm90.json":
                for row in doc["entries"]:
                    self.attention_core_split[row["comm"], row["rank"]] = row
                continue
            for row in doc["entries"]:
                self.attention[row["comm"], row["rank"]] = row
        self.ep = {r["rank"]: r for r in load(profiles / "native_train_moe_ep8.json")["entries"]}
        self.activations = {(a["rows"], a["width"]): a["median_ms"]
                            for r in self.ep.values() for a in r.get("activations", [])}
        routes = load(profiles / "native_deepep_routes.json")
        self.sms = routes["num_sms"]
        self.routes = [rank_route_costs(routes, r, self.sms) for r in range(8)]
        self.deepep_cached_dispatch = None
        cached_path = data / "train_deepep_cached_dispatch_sm90.json"
        if cached_path.is_file():
            self.deepep_cached_dispatch = load(cached_path)
        boundary = load(profiles / "sft_boundary.json")
        self.embedding = boundary["embedding"]
        self.loss = {(r["response"], r.get("log_probs_chunk_size", -1), r.get("calculate_per_token_loss", False),
                      r.get("recompute_loss_function", False), r["active_rows"]): r for r in boundary["entries"]}

    def duration(self, rank, op, args):
        local = rank % 8
        if op.startswith("deepep_"):
            sms, digests, before, after = args
            if sms != self.sms:
                raise ValueError("Unmeasured DeepEP configuration")
            if op == "deepep_dispatch_cached":
                if self.deepep_cached_dispatch is None or self.deepep_cached_dispatch.get("num_sms") != sms:
                    raise ValueError("Missing cached DeepEP dispatch calibration")
                base_us = self.routes[local][tuple(digests)]["dispatch_forward", before, after]
                return base_us * self.deepep_cached_dispatch["summary"]["median_routed_max_rank_ratio"]
            return self.routes[local][tuple(digests)][op.removeprefix("deepep_"), before, after]
        if op == "tensor_clone_fwd":
            if self.deepep_cached_dispatch is None:
                raise ValueError("Missing tensor_clone calibration")
            shape, dtype = args
            row = self.deepep_cached_dispatch["memory_ops"][local]
            if row["rank"] != local or shape != row["clone_shape"] or dtype != row["clone_dtype"]:
                raise ValueError("Unmeasured tensor_clone operands")
            return row["clone_median_us"]
        name, direction = op.rsplit("_", 1)
        index = ("fwd", "bwd").index(direction)
        if name in ("permute", "unpermute"):
            sms, digests = args
            if sms != self.sms:
                raise ValueError("Unmeasured expert reorder configuration")
            return self.routes[local][tuple(digests)][name][index]
        if name == "weighted_swiglu":
            return 1000*self.activations[tuple(args)][index]
        if name == "router":
            row = self.ep[local]["router"]
            expected = [row[k] for k in ("rows", "hidden", "experts")]
            times = row["median_ms"]
        elif name == "shared":
            expected = [self.shared[k] for k in ("rows", "hidden")]
            times = self.shared["median_ms"]
        elif name == "token_embedding":
            expected = [self.embedding[k] for k in ("rows", "hidden", "vocab")]
            row, = [r for r in self.embedding["entries"] if r["cp_rank"] == local]
            times = row["median_ms"]
        elif name == "attention":
            row = self.attention[args[0], local]
            expected = [row[k] for k in ("comm", "rows", "ends")]
            times = row["peak_and_time"][2:]
        elif name == "attn_proj_only":
            if direction != "fwd":
                raise ValueError("attn_proj_only is only valid for forward recomputation")
            key = (args[0], local)
            if key not in self.attention_core_split:
                raise ValueError(f"Missing core-attention split calibration for {key}")
            row = self.attention_core_split[key]
            expected = [row[k] for k in ("comm", "rows", "ends")]
            if args != expected:
                raise ValueError("Unmeasured attn_proj_only operands")
            return 1000 * row["attn_projections_fwd_ms"]
        elif name == "core_attn":
            if direction != "fwd":
                raise ValueError("core_attn is only valid for forward recomputation")
            key = (args[0], local)
            if key not in self.attention_core_split:
                raise ValueError(f"Missing core-attention split calibration for {key}")
            row = self.attention_core_split[key]
            expected = [row[k] for k in ("comm", "rows", "ends")]
            if args != expected:
                raise ValueError("Unmeasured core_attn operands")
            return 1000 * row["core_attention_fwd_ms"]
        elif name == "gdn":
            row = self.gdn[local]
            if row["rank"] != local or args != [row["rows"], row["ends"]]:
                raise ValueError("GDN operand geometry disagrees with calibration")
            return row["median_us"][index]
        elif name in ("gdn_contig", "cp_zz_contig", "cp_contig_zz"):
            if local not in self.gdn_seqcp_split:
                raise ValueError(f"Missing GDN SeqCP split calibration for rank {local}")
            row = self.gdn_seqcp_split[local]
            if row["rank"] != local or args != [row["rows"], row["ends"]]:
                raise ValueError(f"{name} operand geometry disagrees with calibration")
            return row[name]["median_us"][index]
        elif name in ("gdn_sep", "gdn_contig_sep"):
            if local not in self.gdn_sep_inproj:
                raise ValueError(f"Missing GDN sep_inproj calibration for rank {local}")
            row = self.gdn_sep_inproj[local]
            if row["rank"] != local or args != [row["rows"], row["ends"]]:
                raise ValueError(f"{name} operand geometry disagrees with calibration")
            field = "gdn_sep_full" if name == "gdn_sep" else "gdn_sep_contig"
            return row[field]["median_us"][index]
        elif name == "pre_mlp_norm":
            return 1000*self.loss[(*args, 0)]["norm_median_ms"][index]
        elif name == "final_norm_head_loss":
            return 1000*self.loss[tuple(args)]["peak_and_time"][2+index]
        else:
            raise ValueError(f"Unsupported primitive {op}")
        if args != expected:
            raise ValueError(f"Unmeasured {name} operands")
        return 1000*times[index]
