#include "emu_core.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

using namespace emu;

static double bench_ms(int iters, const std::function<double()>& fn) {
    volatile double sink = fn();
    (void)sink;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        sink += fn();
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ms / iters;
}

// 1. FSDP2-style 8-GPU workload (24 layers, fwd all_gather + compute + bwd reduce_scatter)
static std::vector<std::vector<SimOp>> make_fsdp2_ops(int R, int layers, bool overlap) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        for (int l = 0; l < layers; ++l) {
            if (overlap) {
                p.push_back(SimOp{OP_COLL, "all_gather", "", "{}", 32e6, 0.0, 0.0, 1, 1});
                p.push_back(SimOp{OP_KERNEL, "fwd_gemm", "", "{}", 420.0, 10.8, 0.0, 4, GRID_STATIC});
                p.push_back(SimOp{OP_WAIT_ASYNC_COLL});
            } else {
                p.push_back(SimOp{OP_COLL, "all_gather", "", "{}", 32e6, 0.0, 0.0, 1, 0});
                p.push_back(SimOp{OP_KERNEL, "fwd_gemm", "", "{}", 420.0, 10.8, 0.0, 4, GRID_STATIC});
            }
        }
        for (int l = 0; l < layers; ++l) {
            p.push_back(SimOp{OP_KERNEL, "bwd_gemm", "", "{}", 840.0, 10.8, 0.0, 8, GRID_STATIC});
            p.push_back(SimOp{OP_COLL, "reduce_scatter", "", "{}", 32e6, 0.0, 0.0, 1, overlap ? 1 : 0});
            if (overlap) p.push_back(SimOp{OP_WAIT_ASYNC_COLL});
        }
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

// 2. TBO / Net16-style 16-GPU workload (async collective + multi-part kernels + SM preemption)
static std::vector<std::vector<SimOp>> make_tbo16_ops(int R, int layers) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        for (int l = 0; l < layers; ++l) {
            p.push_back(SimOp{OP_KERNEL, "q_gemm", "", "{}", 280.0, 32.4, 0.0, 3, GRID_STATIC});
            p.push_back(SimOp{OP_COLL, "all_reduce", "", "{}", 16e6, 0.0, 0.0, 1, 1});
            p.push_back(SimOp{OP_KERNEL, "o_gemm", "", "{}", 280.0, 32.4, 0.0, 3, GRID_STATIC});
            p.push_back(SimOp{OP_WAIT_ASYNC_COLL});
        }
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

// 3. PP 1F1B 8-GPU pipeline schedule (P2P isend/irecv + compute)
static std::vector<std::vector<SimOp>> make_pp_1f1b_ops(int R, int mb) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        int warmup = R - 1 - r;
        int steady = mb - warmup;
        int h_id = 1;
        auto fwd = [&](int) {
            if (r > 0) {
                p.push_back(SimOp{OP_IRECV, "", "", "{}", 64e6, 0.0, 0.0, r - 1, h_id});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, h_id++, 0});
            }
            p.push_back(SimOp{OP_KERNEL, "pp_fwd", "", "{}", 1200.0, 15.0, 0.0, 4, GRID_STATIC});
            if (r + 1 < R) {
                p.push_back(SimOp{OP_ISEND, "", "", "{}", 64e6, 0.0, 0.0, r + 1, h_id});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, h_id++, 0});
            }
        };
        auto bwd = [&](int) {
            if (r + 1 < R) {
                p.push_back(SimOp{OP_IRECV, "", "", "{}", 64e6, 0.0, 0.0, r + 1, h_id});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, h_id++, 0});
            }
            p.push_back(SimOp{OP_KERNEL, "pp_bwd", "", "{}", 2400.0, 15.0, 0.0, 8, GRID_STATIC});
            if (r > 0) {
                p.push_back(SimOp{OP_ISEND, "", "", "{}", 64e6, 0.0, 0.0, r - 1, h_id});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, h_id++, 0});
            }
        };
        for (int i = 0; i < warmup; ++i) fwd(i);
        for (int i = 0; i < steady; ++i) {
            if (r > 0) {
                p.push_back(SimOp{OP_IRECV, "", "", "{}", 64e6, 0.0, 0.0, r - 1, h_id});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, h_id++, 0});
            }
            p.push_back(SimOp{OP_KERNEL, "pp_fwd", "", "{}", 1200.0, 15.0, 0.0, 4, GRID_STATIC});
            if (r + 1 < R) {
                int sh = h_id++, rh = h_id++;
                p.push_back(SimOp{OP_ISEND, "", "", "{}", 64e6, 0.0, 0.0, r + 1, sh});
                p.push_back(SimOp{OP_IRECV, "", "", "{}", 64e6, 0.0, 0.0, r + 1, rh});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, sh, 0});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, rh, 0});
            }
            p.push_back(SimOp{OP_KERNEL, "pp_bwd", "", "{}", 2400.0, 15.0, 0.0, 8, GRID_STATIC});
            if (r > 0) {
                p.push_back(SimOp{OP_ISEND, "", "", "{}", 64e6, 0.0, 0.0, r - 1, h_id});
                p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, h_id++, 0});
            }
        }
        for (int i = 0; i < warmup; ++i) bwd(steady + i);
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

// 4. Offload + Checkpoint streaming workload (H2D, D2H, disk_write on Worker)
static std::vector<std::vector<SimOp>> make_offload_ckpt_ops(int R, int steps) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        for (int s = 0; s < steps; ++s) {
            p.push_back(SimOp{OP_SET_STREAM, "", "io", "{}", 0.0, 0.0, 0.0, 0, 0});
            p.push_back(SimOp{OP_TRANSFER, "h2d", "h2d", "{}", 512e6, 54.3e3, 13.4});
            p.push_back(SimOp{OP_SET_STREAM, "", "compute", "{}", 0.0, 0.0, 0.0, 0, 0});
            p.push_back(SimOp{OP_STREAM_WAIT, "", "io"});
            p.push_back(SimOp{OP_KERNEL, "layer", "", "{}", 2000.0, 10.0, 0.0, 4, GRID_STATIC});
            p.push_back(SimOp{OP_RECORD_EVENT, "", "", "{}", 0.0, 0.0, 0.0, 1, 0});
            p.push_back(SimOp{OP_SET_STREAM, "", "io", "{}", 0.0, 0.0, 0.0, 0, 0});
            p.push_back(SimOp{OP_WAIT_EVENT, "", "", "{}", 0.0, 0.0, 0.0, 1, 0});
            p.push_back(SimOp{OP_TRANSFER, "d2h", "d2h", "{}", 512e6, 40.0e3, 13.4});
            p.push_back(SimOp{OP_SET_STREAM, "", "worker1", "{}", 0.0, 0.0, 0.0, 1, 0});
            p.push_back(SimOp{OP_TRANSFER, "disk_write", "disk", "{}", 256e6, 4.14e3, 0.0});
            p.push_back(SimOp{OP_SET_STREAM, "", "compute", "{}", 0.0, 0.0, 0.0, 0, 0});
        }
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

// 5. CP Ring-Attention 8-GPU (12 layers, overlapped P2P KV ring + FA3 attention compute + MoE MLP)
static std::vector<std::vector<SimOp>> make_cp_ring_ops(int R, int layers) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        int h_id = 1;
        int next_r = (r + 1) % R;
        int prev_r = (r - 1 + R) % R;
        for (int l = 0; l < layers; ++l) {
            for (int step = 0; step < R; ++step) {
                int sh = -1, rh = -1;
                if (step + 1 < R) {
                    sh = h_id++; rh = h_id++;
                    p.push_back(SimOp{OP_SET_STREAM, "", "comm", "{}", 0.0, 0.0, 0.0, 0, 0});
                    p.push_back(SimOp{OP_ISEND, "", "", "{}", 16e6, 0.0, 0.0, next_r, sh});
                    p.push_back(SimOp{OP_IRECV, "", "", "{}", 16e6, 0.0, 0.0, prev_r, rh});
                    p.push_back(SimOp{OP_SET_STREAM, "", "compute", "{}", 0.0, 0.0, 0.0, 0, 0});
                }
                // Imbalanced causal attention block time per rank (zigzag-like skew)
                double fa_us = 320.0 + 35.0 * ((r + step) % R);
                p.push_back(SimOp{OP_KERNEL, "fa3_blk", "", "{}", fa_us, 8.5, 0.0, 2, GRID_DYNAMIC});
                if (step + 1 < R) {
                    p.push_back(SimOp{OP_SET_STREAM, "", "comm", "{}", 0.0, 0.0, 0.0, 0, 0});
                    p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, sh, 0});
                    p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, rh, 0});
                    p.push_back(SimOp{OP_SET_STREAM, "", "compute", "{}", 0.0, 0.0, 0.0, 0, 0});
                    p.push_back(SimOp{OP_STREAM_WAIT, "", "comm"});
                }
            }
            p.push_back(SimOp{OP_KERNEL, "mlp_fb", "", "{}", 540.0 + 12.0 * r, 10.0, 0.0, 4, GRID_STATIC});
        }
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

// 6. EP MoE Training 8-GPU (12 layers, full Megatron fwd+bwd with OP_ALL_TO_ALL fluid solver)
static std::vector<std::vector<SimOp>> make_ep_moe_ops(int R, int layers) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        std::vector<double> sb(R), rb(R);
        for (int d = 0; d < R; ++d) {
            // Skewed hot-expert traffic matrix
            double base = (d == 0 || d == 1) ? 14e6 : 5.5e6;
            sb[d] = (d == r) ? (base * 1.6) : base;
            rb[d] = ((r == 0 || r == 1) ? 14e6 : 5.5e6) * ((d == r) ? 1.6 : 1.0);
        }
        double ex_fwd = (r == 0 || r == 1) ? 3100.0 : 1450.0;
        double ex_bwd = (r == 0 || r == 1) ? 5800.0 : 2800.0;
        for (int l = 0; l < layers; ++l) {
            p.push_back(SimOp{OP_KERNEL, "pre_fwd", "", "{}", 345.0, 579.7, 0.0, 1, GRID_DYNAMIC});
            SimOp d_fwd{OP_ALL_TO_ALL, "a2a_dispatch_fwd", "", "{}", 80.0, 152.3};
            d_fwd.send_bytes = sb;
            p.push_back(d_fwd);
            p.push_back(SimOp{OP_KERNEL, "sort_fwd", "", "{}", 610.0, 537.5, 0.0, 1, GRID_DYNAMIC});
            p.push_back(SimOp{OP_KERNEL, "experts_fwd", "", "{}", ex_fwd, 2010.0, 0.0, 1, GRID_DYNAMIC});
            p.push_back(SimOp{OP_KERNEL, "unsort_fwd", "", "{}", 610.0, 321.1, 0.0, 1, GRID_DYNAMIC});
            SimOp c_fwd{OP_ALL_TO_ALL, "a2a_combine_fwd", "", "{}", 60.0, 89.4};
            c_fwd.send_bytes = rb;
            p.push_back(c_fwd);
            p.push_back(SimOp{OP_KERNEL, "unpermute_fwd", "", "{}", 285.0, 43.3, 0.0, 1, GRID_DYNAMIC});
            // Backward
            p.push_back(SimOp{OP_KERNEL, "unpermute_bwd", "", "{}", 198.0, 76.8, 0.0, 1, GRID_DYNAMIC});
            SimOp c_bwd{OP_ALL_TO_ALL, "a2a_combine_bwd", "", "{}", 40.0, 150.1};
            c_bwd.send_bytes = sb;
            p.push_back(c_bwd);
            p.push_back(SimOp{OP_KERNEL, "unsort_bwd", "", "{}", 610.0, 390.0, 0.0, 1, GRID_DYNAMIC});
            p.push_back(SimOp{OP_KERNEL, "experts_bwd", "", "{}", ex_bwd, 4080.0, 0.0, 1, GRID_DYNAMIC});
            p.push_back(SimOp{OP_KERNEL, "sort_bwd", "", "{}", 610.0, 394.0, 0.0, 1, GRID_DYNAMIC});
            SimOp d_bwd{OP_ALL_TO_ALL, "a2a_dispatch_bwd", "", "{}", 60.0, 147.1};
            d_bwd.send_bytes = rb;
            p.push_back(d_bwd);
            p.push_back(SimOp{OP_KERNEL, "pre_bwd", "", "{}", 1670.0, 99.2, 0.0, 1, GRID_DYNAMIC});
        }
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

// 7. XNode Hierarchical AllReduce 16-GPU (2 nodes x 8 GPUs, 24 layers: intra RS -> cross swap -> intra AG)
static std::vector<std::vector<SimOp>> make_xnode_hier16_ops(int R, int node, int layers) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        std::vector<int> local_grp;
        int base = (r / node) * node;
        for (int i = 0; i < node; ++i) local_grp.push_back(base + i);
        int peer = r ^ node; // corresponding GPU on other node
        int h_id = 1;
        for (int l = 0; l < layers; ++l) {
            p.push_back(SimOp{OP_KERNEL, "layer_gemm", "", "{}", 650.0, 21.6, 0.0, 4, GRID_STATIC});
            SimOp rs{OP_COLL, "reduce_scatter", "", "{}", 32e6, 0.0, 0.0, 1, 0, local_grp};
            p.push_back(rs);
            int sh = h_id++, rh = h_id++;
            p.push_back(SimOp{OP_ISEND, "", "", "{}", 4e6, 0.0, 0.0, peer, sh});
            p.push_back(SimOp{OP_IRECV, "", "", "{}", 4e6, 0.0, 0.0, peer, rh});
            p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, sh, 0});
            p.push_back(SimOp{OP_WAIT_P2P, "", "", "{}", 0.0, 0.0, 0.0, rh, 0});
            SimOp ag{OP_COLL, "all_gather", "", "{}", 32e6, 0.0, 0.0, 1, 0, local_grp};
            p.push_back(ag);
        }
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

// 8. SGLang 397B 16-GPU Serving Step (DP2-Attn + EP16, 60 layers, CUDA graph mode)
static std::vector<std::vector<SimOp>> make_sglang16_ops(int R, int node, int layers) {
    std::vector<std::vector<SimOp>> ops(R);
    for (int r = 0; r < R; ++r) {
        auto& p = ops[r];
        std::vector<int> local_grp;
        int base = (r / node) * node;
        for (int i = 0; i < node; ++i) local_grp.push_back(base + i);
        // Realistic per-rank slight skew (matching 397B bs=128 trace order of magnitude)
        double rest_us = 135.0 + 1.5 * (r % 4);
        double moe_us  = 115.0 + 3.0 * (r % 8);
        for (int l = 0; l < layers; ++l) {
            p.push_back(SimOp{OP_KERNEL, "attn_dense", "", "{}", rest_us, 0.0, 0.0, 1, GRID_DYNAMIC});
            p.push_back(SimOp{OP_COLL, "all_reduce", "", "{}", 524288.0, 0.0, 0.0, 1, 0, local_grp});
            p.push_back(SimOp{OP_COLL, "all_gather", "", "{}", 1048576.0, 0.0, 0.0, 1, 0});
            p.push_back(SimOp{OP_KERNEL, "moe_decode", "", "{}", moe_us, 0.0, 0.0, 1, GRID_DYNAMIC});
            p.push_back(SimOp{OP_COLL, "reduce_scatter", "", "{}", 1048576.0, 0.0, 0.0, 1, 0});
        }
        p.push_back(SimOp{OP_CUDA_SYNC});
    }
    return ops;
}

int main() {
  try {
    auto comm_simple = [](const std::string& op, double nbytes, const std::vector<int>& group) -> double {
        if (op == "p2p") {
            bool cross = (group.size() == 2 && (group[0] / 8 != group[1] / 8));
            if (cross) return 32.4 + nbytes / 25e3;
            return 45.0 + 3800.0 * (nbytes / 64e6);
        }
        bool is_local = (!group.empty() && group.size() <= 8);
        if (is_local) return 26.0 + nbytes / 220e3;
        return 35.0 + nbytes / 180e3;
    };
    auto net_simple = [](const std::string& op, double, const std::vector<int>&) -> std::pair<double, double> {
        if (op == "p2p_late") return {0.0, 0.0};
        return {12.0, 16.0};
    };
    auto net_graph = [](const std::string&, double, const std::vector<int>&) -> std::pair<double, double> {
        return {0.0, 16.0};
    };
    auto a2a_intra = [](const std::vector<double>& S, int R, double lat) {
        std::vector<double> out(R, 0.0);
        a2a_us(R, S.data(), 450000.0, 350000.0, 250000.0, 1600000.0, 0.5, lat, out.data());
        return out;
    };
    auto a2a_xnode = [](const std::vector<double>& S, int R, double lat) {
        std::vector<double> out(R, 0.0);
        a2a_xnode_us(R, 4, S.data(), 450000.0, 350000.0, 250000.0, 1600000.0, 25000.0, 0.5, lat, 1, out.data());
        return out;
    };

    auto fsdp_ops = make_fsdp2_ops(8, 24, true);
    SimEngine eng_fsdp(8); eng_fsdp.comm_fn = comm_simple; eng_fsdp.net_cost_fn = net_simple;
    double fsdp_sim = eng_fsdp.run(fsdp_ops).total_us();
    double fsdp_ms = bench_ms(400, [&]() { return eng_fsdp.run(fsdp_ops).total_us(); });

    auto tbo_ops = make_tbo16_ops(16, 20);
    SimEngine eng_tbo(16); eng_tbo.comm_fn = comm_simple; eng_tbo.net_cost_fn = net_simple;
    double tbo_sim = eng_tbo.run(tbo_ops).total_us();
    double tbo_ms = bench_ms(200, [&]() { return eng_tbo.run(tbo_ops).total_us(); });

    auto pp_ops = make_pp_1f1b_ops(8, 16);
    SimEngine eng_pp(8); eng_pp.comm_fn = comm_simple; eng_pp.net_cost_fn = net_simple;
    double pp_sim = eng_pp.run(pp_ops).total_us();
    double pp_ms = bench_ms(400, [&]() { return eng_pp.run(pp_ops).total_us(); });

    auto io_ops = make_offload_ckpt_ops(4, 16);
    SimEngine eng_io(4); eng_io.comm_fn = comm_simple;
    double io_sim = eng_io.run(io_ops).total_us();
    double io_ms = bench_ms(500, [&]() { return eng_io.run(io_ops).total_us(); });

    auto cp_ops = make_cp_ring_ops(8, 12);
    SimEngine eng_cp(8); eng_cp.comm_fn = comm_simple;
    double cp_sim = eng_cp.run(cp_ops).total_us();
    double cp_ms = bench_ms(200, [&]() { return eng_cp.run(cp_ops).total_us(); });

    auto ep_ops = make_ep_moe_ops(8, 12);
    SimEngine eng_ep(8); eng_ep.comm_fn = comm_simple; eng_ep.a2a_fn = a2a_intra;
    double ep_sim = eng_ep.run(ep_ops).total_us();
    double ep_ms = bench_ms(200, [&]() { return eng_ep.run(ep_ops).total_us(); });

    SimEngine eng_epx(8); eng_epx.comm_fn = comm_simple; eng_epx.a2a_fn = a2a_xnode;
    double epx_sim = eng_epx.run(ep_ops).total_us();
    double epx_ms = bench_ms(200, [&]() { return eng_epx.run(ep_ops).total_us(); });

    auto xn_ops = make_xnode_hier16_ops(16, 8, 24);
    SimEngine eng_xn(16); eng_xn.comm_fn = comm_simple; eng_xn.net_cost_fn = net_simple;
    double xn_sim = eng_xn.run(xn_ops).total_us();
    double xn_ms = bench_ms(150, [&]() { return eng_xn.run(xn_ops).total_us(); });

    auto sg_ops = make_sglang16_ops(16, 8, 60);
    SimEngine eng_sg(16); eng_sg.comm_fn = comm_simple; eng_sg.net_cost_fn = net_graph;
    double sg_sim = eng_sg.run(sg_ops).total_us();
    double sg_ms = bench_ms(100, [&]() { return eng_sg.run(sg_ops).total_us(); });

    std::vector<double> S16(16 * 16, 4e6);
    for (int i = 0; i < 16; ++i) S16[i * 16 + i] = 16e6;
    std::vector<double> a2a_out(16, 0.0), a2ax_out(16, 0.0);
    double a2a16_ms = bench_ms(1000, [&]() {
        a2a_us(16, S16.data(), 450000.0, 350000.0, 250000.0, 1600000.0, 0.5, 60.0, a2a_out.data());
        return a2a_out[0];
    });
    double a2ax16_ms = bench_ms(1000, [&]() {
        a2a_xnode_us(16, 8, S16.data(), 450000.0, 350000.0, 250000.0, 1600000.0, 25000.0, 0.5, 60.0, 1, a2ax_out.data());
        return a2ax_out[0];
    });

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "FSDP2-8GPU (24L): sim_us=" << fsdp_sim << " wall_ms=" << fsdp_ms << "\n";
    std::cout << "TBO-16GPU (20L): sim_us=" << tbo_sim  << " wall_ms=" << tbo_ms  << "\n";
    std::cout << "PP-1F1B-8GPU (16mb): sim_us=" << pp_sim   << " wall_ms=" << pp_ms   << "\n";
    std::cout << "OffloadCkpt-4GPU (16s): sim_us=" << io_sim   << " wall_ms=" << io_ms   << "\n";
    std::cout << "CP-Ring-8GPU (12L): sim_us=" << cp_sim   << " wall_ms=" << cp_ms   << "\n";
    std::cout << "EP-MoE-8GPU (12L): sim_us=" << ep_sim   << " wall_ms=" << ep_ms   << "\n";
    std::cout << "EP-XNode-8GPU (12L): sim_us=" << epx_sim  << " wall_ms=" << epx_ms  << "\n";
    std::cout << "XNode-Hier-16GPU (24L): sim_us=" << xn_sim   << " wall_ms=" << xn_ms   << "\n";
    std::cout << "SGLang-397B-16GPU (60L): sim_us=" << sg_sim   << " wall_ms=" << sg_ms   << "\n";
    std::cout << "a2a_us Fluid (16GPU): out0=" << a2a_out[0] << " wall_ms=" << a2a16_ms << "\n";
    std::cout << "a2a_xnode_us (16GPU): out0=" << a2ax_out[0] << " wall_ms=" << a2ax16_ms << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
