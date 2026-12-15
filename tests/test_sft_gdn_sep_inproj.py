"""Unit tests for SFT separate-contiguous-in_proj GDN coverage (sep_inproj / gdn_sep / gdn_contig_sep)."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pkg"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "gpu_unit"))

from kernel_storage import matches_profile, record, replay
from megatron_gdn import cpu_gdn, profiled_cp_gdn
from prepare_sft_storage import prepare as prepare_sft_storage
from score_sft_step import validate_backward, validate_gdn_contig
from sft_primitive_costs import PrimitiveCosts
from sft_source import UnsupportedRevision
from sft_split_replay import _fallback_guarded_lines, check_execution
from sft_work_check import _reconcile_rank


def _make_record_profile(operator, inputs):
    _, spec = record(operator, inputs)
    spec["peak_delta_bytes"] = {"forward": 1024, "backward": 2048}
    return spec


class TestKernelStorageMatching(unittest.TestCase):
    def test_matches_profile_fused_vs_sep_and_rejections(self):
        # Record fused (strided view of shared proj storage) vs sep_inproj (contiguous independent storages).
        proj_cpu = torch.empty((1, 16, 48), dtype=torch.bfloat16)
        qkv_fused, z_fused, b_fused, a_fused = torch.split(proj_cpu, (24, 16, 4, 4), dim=-1)
        w_conv = torch.empty((24, 4), dtype=torch.bfloat16)
        fused_conv = _make_record_profile(lambda x, w: x.contiguous(), (qkv_fused, w_conv))

        qkv_sep_cpu = torch.empty((1, 16, 24), dtype=torch.bfloat16)
        sep_conv = _make_record_profile(lambda x, w: x.contiguous(), (qkv_sep_cpu, w_conv))

        # Meta inputs for fused vs sep_inproj
        proj_meta = torch.empty((1, 16, 48), dtype=torch.bfloat16, device="meta")
        qkv_f_m, _, _, _ = torch.split(proj_meta, (24, 16, 4, 4), dim=-1)
        qkv_s_m = torch.empty((1, 16, 24), dtype=torch.bfloat16, device="meta")
        w_m = torch.empty((24, 4), dtype=torch.bfloat16, device="meta")

        self.assertTrue(matches_profile(fused_conv, (qkv_f_m, w_m), buffer_views=(1,)))
        self.assertFalse(matches_profile(fused_conv, (qkv_s_m, w_m), buffer_views=(1,)))
        self.assertTrue(matches_profile(sep_conv, (qkv_s_m, w_m), buffer_views=(1,)))
        self.assertFalse(matches_profile(sep_conv, (qkv_f_m, w_m), buffer_views=(1,)))

        # Uncalibrated geometry, wrong dtype, wrong arg count, non-meta tensor all return False.
        wrong_shape = torch.empty((1, 8, 24), dtype=torch.bfloat16, device="meta")
        wrong_dtype = torch.empty((1, 16, 24), dtype=torch.float32, device="meta")
        self.assertFalse(matches_profile(sep_conv, (wrong_shape, w_m), buffer_views=(1,)))
        self.assertFalse(matches_profile(sep_conv, (wrong_dtype, w_m), buffer_views=(1,)))
        self.assertFalse(matches_profile(sep_conv, (qkv_s_m,), buffer_views=(1,)))
        self.assertFalse(matches_profile(sep_conv, (qkv_sep_cpu, w_m), buffer_views=(1,)))

        # Alias / overlap rejection: fused recurrence requires a and b to alias the same proj storage.
        fused_ab = _make_record_profile(lambda g, b: (g + b).contiguous(), (a_fused, b_fused))
        sep_ab = _make_record_profile(
            lambda g, b: (g + b).contiguous(),
            (torch.empty((1, 16, 4), dtype=torch.bfloat16), torch.empty((1, 16, 4), dtype=torch.bfloat16)),
        )
        _, _, b_f_m, a_f_m = torch.split(proj_meta, (24, 16, 4, 4), dim=-1)
        a_s_m = torch.empty((1, 16, 4), dtype=torch.bfloat16, device="meta")
        b_s_m = torch.empty((1, 16, 4), dtype=torch.bfloat16, device="meta")
        self.assertTrue(matches_profile(fused_ab, (a_f_m, b_f_m)))
        self.assertFalse(matches_profile(fused_ab, (a_s_m, b_s_m)))
        self.assertTrue(matches_profile(sep_ab, (a_s_m, b_s_m)))
        self.assertFalse(matches_profile(sep_ab, (a_f_m, b_f_m)))
        # Overlapping storages rejected for independent sep_ab profile
        self.assertFalse(matches_profile(sep_ab, (a_s_m, a_s_m)))

        # replay() still fails closed with exact ValueError message on mismatch.
        with self.assertRaisesRegex(ValueError, "Kernel input geometry was not calibrated"):
            replay(fused_conv, (qkv_s_m, w_m), buffer_views=(1,))
        with self.assertRaisesRegex(ValueError, "Kernel inputs unexpectedly overlap"):
            replay(sep_ab, (a_s_m, a_s_m))


class TestCpuGdnAndProfiledVariants(unittest.TestCase):
    def test_cpu_gdn_non_cp_fused_gate_matches_explicit(self):
        torch.manual_seed(7)
        archive = SimpleNamespace(
            accelerator=SimpleNamespace(current_device=lambda: "cuda"),
            ShortConvolution=None,
            FusedRMSNormGated=None,
            get_chunk_gated_delta_rule=None,
            get_cached_fla_cp_context=None,
            fast_causal_conv1d_cp=None,
            causal_conv1d=None,
        )
        B, T, HK, HV, DK, DV = 1, 6, 2, 4, 4, 4
        q0 = torch.randn(B, T, HK, DK, dtype=torch.float32, requires_grad=True)
        k0 = torch.randn(B, T, HK, DK, dtype=torch.float32, requires_grad=True)
        v0 = torch.randn(B, T, HV, DV, dtype=torch.float32, requires_grad=True)
        a0 = torch.randn(B, T, HV, dtype=torch.float32, requires_grad=True)
        b0 = torch.randn(B, T, HV, dtype=torch.float32, requires_grad=True)
        A_log0 = torch.randn(HV, dtype=torch.float32, requires_grad=True)
        dt_bias0 = torch.randn(HV, dtype=torch.float32, requires_grad=True)
        grad_out = torch.randn(B, T, HV, DV, dtype=torch.float32)

        with cpu_gdn(archive):
            fn = archive.get_chunk_gated_delta_rule("fla")

            # Explicit pre-transformed gates (legacy non-CP path)
            g_exp = -A_log0.float().exp() * F.softplus(a0.float() + dt_bias0)
            beta_exp = b0.sigmoid()
            out_exp, _ = fn(
                q0, k0, v0, g=g_exp, beta=beta_exp,
                initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
                cu_seqlens=torch.tensor([0, 3, 6]),
            )
            out_exp.backward(grad_out)
            grads_exp = [t.grad.clone() for t in (q0, k0, v0, a0, b0, A_log0, dt_bias0)]

            # Fused gate + beta sigmoid in kernel (Neon R3 non-CP path)
            tensors = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, A_log0, dt_bias0)]
            q1, k1, v1, a1, b1, A_log1, dt_bias1 = tensors
            out_fused, _ = fn(
                q1, k1, v1, g=a1, beta=b1,
                A_log=A_log1, dt_bias=dt_bias1,
                initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                cu_seqlens=torch.tensor([0, 3, 6]),
            )
            out_fused.backward(grad_out)
            grads_fused = [t.grad.clone() for t in tensors]

            self.assertTrue(torch.allclose(out_exp, out_fused, atol=1e-6, rtol=1e-5))
            for g_e, g_f in zip(grads_exp, grads_fused):
                self.assertTrue(torch.allclose(g_e, g_f, atol=1e-6, rtol=1e-5))

            # Partial flags must raise ValueError.
            with self.assertRaises(ValueError):
                fn(q1, k1, v1, g=a1, beta=b1, A_log=A_log1, dt_bias=dt_bias1,
                   initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
                   use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=False)
            with self.assertRaises(ValueError):
                fn(q1, k1, v1, g=a1, beta=b1, A_log=A_log1, dt_bias=dt_bias1,
                   initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
                   use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True)
            with self.assertRaises(ValueError):
                fn(q1, k1, v1, g=a1, beta=b1,
                   initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
                   use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True)

    def test_profiled_cp_gdn_variant_selection_and_callback(self):
        # Build synthetic fused and sep_inproj profiles for conv, recurrence, norm.
        proj = torch.empty((1, 16, 48), dtype=torch.bfloat16)
        qkv_f, z_f, b_f, a_f = torch.split(proj, (24, 16, 4, 4), dim=-1)
        qkv_s = torch.empty((1, 16, 24), dtype=torch.bfloat16)
        z_s = torch.empty((1, 16, 16), dtype=torch.bfloat16)
        b_s = torch.empty((1, 16, 4), dtype=torch.bfloat16)
        a_s = torch.empty((1, 16, 4), dtype=torch.bfloat16)
        w_c = torch.empty((24, 4), dtype=torch.bfloat16)
        A_log = torch.empty((4,), dtype=torch.float32)
        dt_bias = torch.empty((4,), dtype=torch.float32)
        w_n = torch.empty((4,), dtype=torch.bfloat16)

        def rec_inputs(qkv_in, a_in, b_in):
            q, k, v = torch.split(qkv_in.contiguous(), (4, 4, 16), dim=-1)
            return (q.reshape(1, 16, 1, 4), k.reshape(1, 16, 1, 4), v.reshape(1, 16, 4, 4),
                    a_in, b_in, A_log, dt_bias)

        fused_profiles = {
            "conv": _make_record_profile(lambda x, w: x.contiguous(), (qkv_f, w_c)),
            "recurrence": _make_record_profile(lambda q, k, v, g, b, A, dt: v.contiguous(), rec_inputs(qkv_f, a_f, b_f)),
            "norm": _make_record_profile(lambda x, z, w: x.contiguous(),
                                         (torch.empty((64, 4), dtype=torch.bfloat16),
                                          z_f.reshape(-1, 4), w_n)),
        }
        sep_profiles = {
            "conv": _make_record_profile(lambda x, w: x.contiguous(), (qkv_s, w_c)),
            "recurrence": _make_record_profile(lambda q, k, v, g, b, A, dt: v.contiguous(), rec_inputs(qkv_s, a_s, b_s)),
            "norm": _make_record_profile(lambda x, z, w: x.contiguous(),
                                         (torch.empty((64, 4), dtype=torch.bfloat16),
                                          z_s.reshape(-1, 4), w_n)),
        }
        sample = dict(
            rank=0, world=8, rows=16, ends=[0, 128],
            profiles=fused_profiles,
            profile_variants={"sep_inproj": sep_profiles},
        )
        archive = SimpleNamespace(
            accelerator=SimpleNamespace(current_device=lambda: "cuda"),
            dist=None,
            ShortConvolution=None, FusedRMSNormGated=None,
            get_chunk_gated_delta_rule=None, get_cached_fla_cp_context=None,
            fast_causal_conv1d_cp=None, causal_conv1d=None,
            zigzag_to_contig=None, contig_to_zigzag=None,
        )
        seen = []
        with profiled_cp_gdn(archive, sample, [], on_variant=lambda op, var: seen.append((op, var))):
            w_c_m = torch.empty((24, 4), dtype=torch.bfloat16, device="meta")
            A_m = torch.empty((4,), dtype=torch.float32, device="meta")
            dt_m = torch.empty((4,), dtype=torch.float32, device="meta")
            norm_mod = archive.FusedRMSNormGated(4, 1e-6, "silu", "meta", torch.bfloat16)

            # 1) Fused inputs -> selects "fused"
            proj_m = torch.empty((1, 16, 48), dtype=torch.bfloat16, device="meta")
            qkv_fm, z_fm, b_fm, a_fm = torch.split(proj_m, (24, 16, 4, 4), dim=-1)
            c_out = archive.fast_causal_conv1d_cp(qkv_fm, w_c_m, "silu", None)
            q, k, v = torch.split(c_out, (4, 4, 16), dim=-1)
            r_out, _ = archive.get_chunk_gated_delta_rule("fla")(
                q.reshape(1, 16, 1, 4), k.reshape(1, 16, 1, 4), v.reshape(1, 16, 4, 4),
                a_fm, b_fm, A_m, dt_m,
            )
            norm_mod(r_out.reshape(-1, 4), z_fm.reshape(-1, 4))
            self.assertEqual(seen, [("conv", "fused"), ("recurrence", "fused"), ("norm", "fused")])

            # 2) Separate contiguous inputs -> selects "sep_inproj" for conv & recurrence
            seen.clear()
            qkv_sm = torch.empty((1, 16, 24), dtype=torch.bfloat16, device="meta")
            z_sm = torch.empty((1, 16, 16), dtype=torch.bfloat16, device="meta")
            b_sm = torch.empty((1, 16, 4), dtype=torch.bfloat16, device="meta")
            a_sm = torch.empty((1, 16, 4), dtype=torch.bfloat16, device="meta")
            c_out = archive.fast_causal_conv1d_cp(qkv_sm, w_c_m, "silu", None)
            q, k, v = torch.split(c_out, (4, 4, 16), dim=-1)
            r_out, _ = archive.get_chunk_gated_delta_rule("fla")(
                q.reshape(1, 16, 1, 4), k.reshape(1, 16, 1, 4), v.reshape(1, 16, 4, 4),
                a_sm, b_sm, A_m, dt_m,
            )
            norm_mod(r_out.reshape(-1, 4), z_sm.reshape(-1, 4))
            self.assertEqual(seen[:2], [("conv", "sep_inproj"), ("recurrence", "sep_inproj")])
            self.assertEqual(seen[2][0], "norm")

            # 3) Uncalibrated geometry falls through and raises exact ValueError
            bad = torch.empty((1, 8, 24), dtype=torch.bfloat16, device="meta")
            with self.assertRaisesRegex(ValueError, "Kernel input geometry was not calibrated"):
                archive.fast_causal_conv1d_cp(bad, w_c_m, "silu", None)


class TestPrepareSftStorage(unittest.TestCase):
    def test_prepare_attaches_sep_inproj_variant_when_present(self):
        dummy_prof = _make_record_profile(lambda x: x.contiguous(), (torch.empty((2, 4), dtype=torch.bfloat16),))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            profiles = base / "profiles"
            data = base / "data"
            out_without = base / "out_without"
            out_with = base / "out_with"
            for d in (profiles, data, out_without, out_with):
                d.mkdir()
            seed_entries = [
                dict(rank=r, world=8, rows=16384, ends=[0, 131072],
                     profiles=dict(conv=dummy_prof, recurrence=dummy_prof, norm=dummy_prof))
                for r in range(8)
            ]
            (profiles / "seed_gdn_peak_cp8.json").write_text(json.dumps(dict(entries=seed_entries)))
            (profiles / "sft_boundary.json").write_text(json.dumps(dict(entries=[
                dict(response=4096, active_rows=0, norm=dummy_prof)
            ])))

            # Without sep_inproj file -> no profile_variants key
            prepare_sft_storage(profiles, data, out_without)
            gdn_plain = json.loads((out_without / "gdn.json").read_text())
            self.assertNotIn("profile_variants", gdn_plain["entries"][0])

            # With sep_inproj file -> attaches profile_variants["sep_inproj"] and keeps "profiles" identical
            sep_prof = _make_record_profile(lambda x: x.contiguous(), (torch.empty((2, 8), dtype=torch.bfloat16),))
            sep_entries = [
                dict(rank=r, world=8, rows=16384, ends=[0, 131072],
                     profiles=dict(conv=sep_prof, recurrence=sep_prof, norm=sep_prof))
                for r in range(8)
            ]
            (data / "train_gdn_sep_inproj_cp8_sm90.json").write_text(json.dumps(dict(
                schema="sft_gdn_sep_inproj_cp8_v1", entries=sep_entries,
            )))
            prepare_sft_storage(profiles, data, out_with)
            gdn_aug = json.loads((out_with / "gdn.json").read_text())
            self.assertEqual(gdn_aug["entries"][0]["profiles"], gdn_plain["entries"][0]["profiles"])
            self.assertIn("sep_inproj", gdn_aug["entries"][0]["profile_variants"])
            self.assertEqual(
                gdn_aug["entries"][0]["profile_variants"]["sep_inproj"]["conv"]["inputs"][0]["shape"],
                [2, 8],
            )

            # Mismatched rank/rows fails closed.
            bad_entries = list(sep_entries)
            bad_entries[3] = dict(bad_entries[3], rows=8192)
            (data / "train_gdn_sep_inproj_cp8_sm90.json").write_text(json.dumps(dict(
                schema="sft_gdn_sep_inproj_cp8_v1", entries=bad_entries,
            )))
            out_bad = base / "out_bad"
            out_bad.mkdir()
            with self.assertRaises(ValueError):
                prepare_sft_storage(profiles, data, out_bad)


class TestFallbackGuardedLines(unittest.TestCase):
    def test_cp_fallback_methods_guarded_while_dead_rejected(self):
        source = """\
class Qwen3_5GatedDeltaNet:
    def _helper(self):
        return 1

    def forward_cp_ulysses(self, x):
        z = x.contiguous()
        return self._helper() + z

    def forward_cp_seqcp(self, x):
        return x + 1

    def forward(self, x):
        return x + 2

    def _dead(self):
        return 999


class Attention:
    def __init__(self):
        self.linear_attn = Qwen3_5GatedDeltaNet()

    def forward(self, x, use_seqcp):
        if not use_seqcp:
            if x is None:
                return super().forward(x)
            def _ulysses_body(hs):
                return self.linear_attn.forward_cp_ulysses(hs)
            return _ulysses_body(x)
        return self.linear_attn.forward_cp_seqcp(x)

    def hf_forward(self, x):
        return self.linear_attn(x)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "qwen3_5.py"
            p.write_text(source)
            lines = source.splitlines()
            seqcp_line = next(i + 1 for i, l in enumerate(lines) if "return x + 1" in l)
            attn_fwd_line = next(i + 1 for i, l in enumerate(lines) if "if not use_seqcp:" in l)
            ulysses_line = next(i + 1 for i, l in enumerate(lines) if "z = x.contiguous()" in l)
            non_cp_line = next(i + 1 for i, l in enumerate(lines) if "return x + 2" in l)
            dead_line = next(i + 1 for i, l in enumerate(lines) if "return 999" in l)

            guarded = _fallback_guarded_lines(p, {seqcp_line, attn_fwd_line})
            self.assertIn(ulysses_line, guarded)
            self.assertIn(non_cp_line, guarded)
            self.assertNotIn(dead_line, guarded)

            # End-to-end check_execution: edits in forward_cp_ulysses & forward pass as guarded,
            # while an edit in _dead() still fails closed with UnsupportedRevision.
            report = {
                "/seed/qwen3_5.py": dict(
                    lines=[seqcp_line, attn_fwd_line],
                    guarded=[],
                    bodies=[seqcp_line, attn_fwd_line],
                    defines_functions=True,
                )
            }
            edits_ok = {"/seed/qwen3_5.py": dict(intervals=[[ulysses_line, ulysses_line], [non_cp_line, non_cp_line]], added=False)}
            ev = check_execution(edits_ok, [report], tree=root)
            self.assertEqual(ev["guarded"], 2)

            edits_dead = {"/seed/qwen3_5.py": dict(intervals=[[dead_line, dead_line]], added=False)}
            with self.assertRaises(UnsupportedRevision):
                check_execution(edits_dead, [report], tree=root)


class TestWorkCheckValidationAndPricing(unittest.TestCase):
    def test_reconcile_rank_gdn_sep_and_contig_sep(self):
        ops = [16384, [0, 131072]]
        gdn_f = dict(primitive="gdn_fwd", operands=ops)
        gdn_b = dict(primitive="gdn_bwd", operands=ops)
        sep_f = dict(primitive="gdn_sep_fwd", operands=ops)
        sep_b = dict(primitive="gdn_sep_bwd", operands=ops)
        csep_f = dict(primitive="gdn_contig_sep_fwd", operands=ops)
        csep_b = dict(primitive="gdn_contig_sep_bwd", operands=ops)
        z2c_f = dict(primitive="cp_zz_contig_fwd", operands=ops)
        c2z_f = dict(primitive="cp_contig_zz_fwd", operands=ops)
        c2z_b = dict(primitive="cp_contig_zz_bwd", operands=ops)
        z2c_b = dict(primitive="cp_zz_contig_bwd", operands=ops)

        expected = [gdn_f, gdn_f, gdn_b]
        base = dict(
            phase_spans=[[0, 1], [1, 3]],
            pipeline_trace=[["forward", 0, 1, 100], ["backward", 0, 0, 0]],
            saved_peak_bytes=100,
            schedule_peak_delta_bytes=200,
            device_work_sha256="ok",
        )

        # 1) Non-contig gdn_sep accepted with allow_gdn_edit=True, rejected when both flags False.
        prop_sep = [sep_f, sep_f, sep_b]
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(prop_sep, base, expected, base.copy())
        out, _ = _reconcile_rank(prop_sep, base, expected, base.copy(), allow_gdn_edit=True)
        self.assertEqual(out, prop_sep)

        # 2) Contiguous gdn_contig_sep + cp_* accepted with allow_attention_replay=True & allow_gdn_edit=True.
        prop_csep = [z2c_f, csep_f, c2z_f, c2z_b, csep_f, csep_b, z2c_b]
        prop_row = dict(base, phase_spans=[[0, 3], [3, 7]])
        out_c, _ = _reconcile_rank(
            prop_csep, prop_row, expected, base.copy(),
            allow_attention_replay=True, allow_gdn_edit=True,
        )
        self.assertEqual(out_c, prop_csep)

        # 3) gdn_contig_fwd/bwd -> gdn_contig_sep_fwd/bwd mapping also works under allow_gdn_edit=True.
        ref_cg = [dict(primitive="gdn_contig_fwd", operands=ops),
                  dict(primitive="gdn_contig_fwd", operands=ops),
                  dict(primitive="gdn_contig_bwd", operands=ops)]
        out_cg, _ = _reconcile_rank([csep_f, csep_f, csep_b], base, ref_cg, base.copy(), allow_gdn_edit=True)
        self.assertEqual(out_cg, [csep_f, csep_f, csep_b])

        # 4) Tampered operands fail closed.
        bad_ops = [dict(sep_f, operands=[8192, [0, 65536]]), sep_f, sep_b]
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(bad_ops, base, expected, base.copy(), allow_gdn_edit=True)

        # 5) gdn_sep_bwd in forward phase fails closed.
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank([sep_b, sep_f, sep_b], base, expected, base.copy(), allow_gdn_edit=True)

        # 6) allow_gdn_edit alone must NOT enable attention_replay substitutions.
        attn_ref = [dict(primitive="attention_fwd", operands=["all_gather", *ops]),
                    dict(primitive="attention_fwd", operands=["all_gather", *ops]),
                    dict(primitive="attention_bwd", operands=["all_gather", *ops])]
        attn_prop = [attn_ref[0], dict(primitive="attn_proj_only_fwd", operands=["all_gather", *ops]), attn_ref[2]]
        with self.assertRaises(UnsupportedRevision):
            _reconcile_rank(attn_prop, base, attn_ref, base.copy(), allow_gdn_edit=True, allow_attention_replay=False)

    def test_validate_backward_validate_gdn_contig_and_pricing(self):
        ops = [16384, [0, 131072]]
        sep_f = dict(primitive="gdn_sep_fwd", operands=ops)
        sep_b = dict(primitive="gdn_sep_bwd", operands=ops)
        csep_f = dict(primitive="gdn_contig_sep_fwd", operands=ops)
        csep_b = dict(primitive="gdn_contig_sep_bwd", operands=ops)
        z2c_f = dict(primitive="cp_zz_contig_fwd", operands=ops)
        c2z_f = dict(primitive="cp_contig_zz_fwd", operands=ops)
        c2z_b = dict(primitive="cp_contig_zz_bwd", operands=ops)
        z2c_b = dict(primitive="cp_zz_contig_bwd", operands=ops)
        attn_f = dict(primitive="attention_fwd", operands=["all_gather", *ops])
        attn_b = dict(primitive="attention_bwd", operands=["all_gather", *ops])

        # validate_backward maps gdn_sep_bwd and gdn_contig_sep_bwd to gdn_bwd.
        cohorts = [tuple(f"r{i}" for i in range(8)) for i in range(10)]
        for gdn_bwd_name in ("gdn_sep_bwd", "gdn_contig_sep_bwd"):
            stream = [
                dict(primitive="token_embedding_bwd"),
                dict(primitive=gdn_bwd_name),
                dict(primitive="router_bwd"),
                dict(primitive="shared_bwd"),
                dict(primitive="pre_mlp_norm_bwd"),
                dict(primitive="weighted_swiglu_bwd"),
                dict(primitive="permute_bwd"),
                dict(primitive="unpermute_bwd"),
                dict(primitive="deepep_dispatch_backward", operands=[40, list(cohorts[1]), 16384, 16384]),
                dict(primitive="deepep_combine_backward"),
                dict(grouped_gemm=["forward", 3072, 2048, [1] * 32]),
                dict(grouped_gemm=["forward", 1024, 3072, [1] * 32]),
                dict(grouped_gemm=["dgrad", 3072, 2048, [1] * 32]),
                dict(grouped_gemm=["dgrad", 1024, 3072, [1] * 32]),
                dict(grouped_gemm=["wgrad", 3072, 2048, [1] * 32]),
                dict(grouped_gemm=["wgrad", 1024, 3072, [1] * 32]),
            ]
            validate_backward(stream, [1], 1, cohorts, stage=0)

        # validate_gdn_contig accepts valid contiguous sep sequence and rejects layout violations.
        valid_stream = [
            z2c_f, csep_f, c2z_f, sep_f, attn_f,
            attn_f, attn_b, sep_f, sep_b, c2z_b, csep_f, csep_b, z2c_b,
        ]
        row = dict(
            phase_spans=[[0, 5], [5, 13]],
            pipeline_trace=[["forward", 0, 1, 0], ["backward", 0, 0, 0]],
        )
        validate_gdn_contig(valid_stream, row, [1, 2, 4], 1)

        # gdn_contig_sep_fwd in zigzag layout fails closed.
        with self.assertRaises(ValueError):
            validate_gdn_contig([csep_f], dict(phase_spans=[[0, 1]], pipeline_trace=[["forward", 0, 1, 0]]), [1], 1)
        # gdn_sep_fwd inside contiguous layout fails closed.
        with self.assertRaises(ValueError):
            validate_gdn_contig(
                [z2c_f, sep_f, c2z_f],
                dict(phase_spans=[[0, 3]], pipeline_trace=[["forward", 0, 1, 0]]),
                [1], 1,
            )
        # gdn_contig_sep_bwd in forward phase fails closed.
        with self.assertRaises(ValueError):
            validate_gdn_contig(
                [z2c_f, csep_b, c2z_f],
                dict(phase_spans=[[0, 3]], pipeline_trace=[["forward", 0, 1, 0]]),
                [1], 1,
            )

        # PrimitiveCosts: fail closed when missing, price accurately when present.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            profiles = Path(tmp) / "profiles"
            data.mkdir()
            profiles.mkdir()
            (data / "train_shared_expert_sm90.json").write_text(json.dumps(dict(rows=16384, hidden=3072, median_ms=[1.0, 2.0])))
            (profiles / "seed_gdn_peak_cp8.json").write_text(json.dumps(dict(
                entries=[dict(rank=r, rows=16384, ends=[0, 131072], median_us=[9600.0, 17500.0]) for r in range(8)]
            )))
            (profiles / "native_train_moe_ep8.json").write_text(json.dumps(dict(entries=[])))
            (profiles / "native_deepep_routes.json").write_text(json.dumps(
                dict(rows=16384, width=3072, topk=8, num_sms=40, records=[])))
            (profiles / "sft_boundary.json").write_text(json.dumps(
                dict(embedding=dict(rows=16384, hidden=3072, vocab=1, entries=[]), entries=[])))

            # Missing train_gdn_sep_inproj_cp8_sm90.json -> fail closed.
            costs_missing = PrimitiveCosts(data, profiles)
            self.assertAlmostEqual(costs_missing.duration(0, "gdn_fwd", ops), 9600.0)
            with self.assertRaises(ValueError):
                costs_missing.duration(0, "gdn_sep_fwd", ops)
            with self.assertRaises(ValueError):
                costs_missing.duration(0, "gdn_contig_sep_bwd", ops)

            # Synthetic train_gdn_sep_inproj_cp8_sm90.json -> exact pricing.
            cal_path = data / "train_gdn_sep_inproj_cp8_sm90.json"
            cal_doc = dict(
                schema="sft_gdn_sep_inproj_cp8_v1",
                entries=[dict(
                    rank=r, world=8, rows=16384, ends=[0, 131072],
                    gdn_sep_full=dict(median_us=[9100.0 + r, 16200.0 + r]),
                    gdn_sep_overlap_full=dict(median_us=[9000.0 + r, 16100.0 + r]),
                    gdn_sep_contig=dict(median_us=[7800.0 + r, 15100.0 + r]),
                    cp_zz_contig_overlap=dict(median_us=[700.0, 600.0]),
                    cp_contig_zz_overlap=dict(median_us=[690.0, 590.0]),
                ) for r in range(8)],
            )
            cal_path.write_text(json.dumps(cal_doc))
            costs = PrimitiveCosts(data, profiles)
            self.assertAlmostEqual(costs.duration(3, "gdn_sep_fwd", ops), 9103.0)
            self.assertAlmostEqual(costs.duration(11, "gdn_sep_bwd", ops), 16203.0)
            self.assertAlmostEqual(costs.duration(2, "gdn_contig_sep_fwd", ops), 7802.0)
            self.assertAlmostEqual(costs.duration(10, "gdn_contig_sep_bwd", ops), 15102.0)
            # Wrong operands fail closed.
            with self.assertRaises(ValueError):
                costs.duration(0, "gdn_sep_fwd", [8192, [0, 65536]])
            # Wrong schema fails closed at load.
            cal_path.write_text(json.dumps(dict(cal_doc, schema="wrong_schema")))
            with self.assertRaises(ValueError):
                PrimitiveCosts(data, profiles)
            # Incomplete ranks fails closed at load.
            cal_path.write_text(json.dumps(dict(cal_doc, entries=cal_doc["entries"][:7])))
            with self.assertRaises(ValueError):
                PrimitiveCosts(data, profiles)


if __name__ == "__main__":
    unittest.main()
