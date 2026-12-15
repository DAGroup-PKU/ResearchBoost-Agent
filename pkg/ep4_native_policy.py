"""Replay the archived EP4 CUDA routing metadata construction with host warp masks."""
from functools import lru_cache
from pathlib import Path

from host_policy import run_trusted


def ring_body(header):
    marker = "const int32_t c4_arr[4]"
    at = header.index(marker)
    start = header.rindex("const uint32_t ep_rank =", 0, at)
    end = header.index("\n    } else {\n      if (tid < 64u)", at)
    return header[start:end]


def replica_body(header):
    kernel = header.index("moe_k12_cluster16_rep4_v3_kernel(")
    start = header.index("uint32_t warp_off = 0u;", kernel)
    end = header.index("\n}", start)
    return "constexpr bool kRemSplit = true; const unsigned ep_rank = rank;\n" + header[start:end]


def host_program(header, replicated):
    body = replica_body(header) if replicated else ring_body(header)
    partial = """if (i >= meta->pad[0]) { first = rank; last = rank + 1; }""" if replicated else """
      if (i >= meta->pad[0]) {
        int part = i - meta->pad[0];
        if (part > 1) return 4;
        unsigned packed=unsigned(meta->pad[2]) >> (part*8);
        first=packed & 15;
        last=first+((packed >> 4) & 15);
      }
"""
    return r"""
#include <cstdint>
#include <iostream>
static unsigned __popc(unsigned b) { return __builtin_popcount(b); }
static unsigned __ffsll(long long b) { return __builtin_ffsll(b); }
int main() {
  struct { struct { uint32_t warp_cnt[8]{}; float w_tok[64]{}; } froute; } smem;
  uint64_t masks[256]{};
  uint32_t ballots[8]{};
  uint32_t rows;
  if (!(std::cin >> rows) || rows < 1 || rows > 8) return 1;
  for (unsigned i=0; i<8*rows; ++i) {
    unsigned expert;
    if (!(std::cin >> expert) || expert >= 256) return 2;
    masks[expert] |= uint64_t(1) << i;
    ballots[expert/32] |= 1u << (expert%32);
  }
  for (unsigned w=0; w<8; ++w) smem.froute.warp_cnt[w] = __popc(ballots[w]);
  constexpr unsigned kMaxM = 8;
  for (unsigned rank=0; rank<4; ++rank) {
    struct { int n_act, pad[3], experts[64], counts[64], slots[64][8], toks[64][8];
             float weights[64][8]; } storage{};
    auto meta = &storage;
    const unsigned ep_start = rank*64;
    for (unsigned tid=0; tid<256; ++tid) {
      const unsigned warp=tid/32, lane=tid%32, b=ballots[warp];
      uint64_t hm=masks[tid];
""" + body + r"""
    }
    if (meta->n_act < 0 || meta->n_act > 64) return 3;
    for (int i=0; i<meta->n_act; ++i) {
      int first=0, last=4;
""" + partial + r"""
      std::cout <<rank<<' '<<meta->experts[i]<<' '<<first<<' '<<last<<' '<<meta->counts[i]<<'\n';
    }
  }
}
"""


class NativeEP4Routing:
    def __init__(self, header, *, replicated=False, run_isolated=None):
        self.replicated = replicated
        self.program = host_program(Path(header).read_text(), replicated)
        self.run_program = run_isolated or run_trusted

    @lru_cache(maxsize=128)
    def assign(self, rows):
        from sglang_ep4 import _count
        counts = _count(rows)
        inputs = " ".join(str(x) for row in rows for x in row)
        output = self.run_program(self.program, f"{len(rows)} {inputs}")
        work = [{} for _ in range(4)]
        masks = dict.fromkeys(counts, 0)
        for line in output.splitlines():
            rank, slot, first, last, tokens = map(int, line.split())
            if not (0 <= rank < 4 and 0 <= slot < (256 if self.replicated else 128) and 0 <= first < last <= 4):
                raise ValueError("Invalid rank, weight slot or intermediate range")
            expert = slot if self.replicated else (rank * 64 + slot) % 256
            mask = (1 << last) - (1 << first)
            if counts.get(expert) != tokens or slot in work[rank] or masks[expert] & mask:
                raise ValueError("Invalid or overlapping routed work")
            masks[expert] |= mask
            work[rank][slot] = (first, last, tokens)
        if any(mask != 15 for mask in masks.values()):
            raise ValueError("Omitted routed work")
        return work
