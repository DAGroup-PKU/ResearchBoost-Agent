"""Host execution of the scalar routing region from the archived CUDA source."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from host_policy import run_trusted


def host_program(source, reference=None):
    # Locate the lane-zero region between CUDA synchronization points. Keep the
    # complete C++ body, including any edits to how it assigns active experts.
    original = reference if reference is not None else source
    start = original.index("const uint32_t n_flx = smem.broute.n_flex;")
    start = original.index("if (lane == 0u) {", start) + len("if (lane == 0u) {")
    end = original.index("}\n      __syncwarp();", start)
    prefix, suffix = original[:start], original[end:]
    if len(source) < len(prefix) + len(suffix) or not source.startswith(prefix) or not source.endswith(suffix):
        raise ValueError("CUDA revision changes code outside the emulated scalar region")
    body = source[start:len(source)-len(suffix)]
    return """
#include <cstdint>
#include <iostream>
struct Storage {
  struct {
    uint32_t rank_load[8]{};
    uint16_t act_gid[80]{};
    uint8_t act_own[80]{}, act_bkp[80]{}, act_rank[80]{};
  } broute;
};
int main() {
  Storage smem;
  uint32_t n_flx;
  if (!(std::cin >> n_flx) || n_flx > 80) return 1;
  for (auto &load : smem.broute.rank_load) if (!(std::cin >> load)) return 2;
  for (unsigned i = 0; i < n_flx; ++i) if (!(std::cin >> smem.broute.act_gid[i])) return 3;
""" + body + """
  for (unsigned i = 0; i < n_flx; ++i) {
    const unsigned target = smem.broute.act_rank[i];
    const unsigned gid = smem.broute.act_gid[i];
    const unsigned slot = (gid & 63u) + (smem.broute.act_own[i] != target ? 64u : 0u);
    std::cout << gid << ' ' << target << ' ' << slot << ' ';
  }
}
"""


class NativeEP8Policy:
    def __init__(self, header, *, run_isolated=None, reference_header=None):
        if run_isolated is not None and reference_header is None:
            raise ValueError("Isolated evaluation requires a trusted reference header")
        reference = Path(reference_header).read_text() if reference_header is not None else None
        self.program = host_program(Path(header).read_text(), reference)
        self.run_program = run_isolated or run_trusted

    @lru_cache(maxsize=128)
    def _decide(self, fixed, flexible):
        if not flexible:
            return ()
        inputs = " ".join(map(str, (len(flexible), *fixed, *flexible)))
        output = self.run_program(self.program, inputs)
        assigned = tuple(map(int, output.split()))
        if len(assigned) != 3 * len(flexible):
            raise ValueError("Missing decisions from the archived routing kernel")
        return tuple(zip(assigned[::3], assigned[1::3], assigned[2::3], strict=True))

    def assign(self, selected, resident):
        if len(resident) != 8 or not 1 <= len(selected) <= 8 or any(
                len(row) != 10 or len(set(row)) != 10 for row in selected):
            raise ValueError("Invalid EP8 route geometry")
        counts = Counter(g for row in selected for g in row)
        if min(counts) < 0 or max(counts) >= 512:
            raise ValueError("Invalid logical expert")
        ranks = [{} for _ in resident]
        copies = {}
        fixed = [0] * 8
        for rank, labels in enumerate(resident):
            if list(labels[:64]) != list(range(rank * 64, (rank + 1) * 64)):
                raise ValueError("Primary weights differ from the archived EP8 layout")
            for slot, expert in enumerate(labels[64:], 64):
                if expert in copies or expert // 64 == rank:
                    raise ValueError("Invalid loaded backup")
                copies[expert] = (rank, slot)
        flexible = []
        for expert in sorted(counts):
            home, local = divmod(expert, 64)
            if expert in copies:
                flexible.append(expert)
            else:
                fixed[home] += 1
                ranks[home][local] = counts[expert]
        emitted = self._decide(tuple(fixed), tuple(flexible))
        if sorted(g for g, _, _ in emitted) != flexible:
            raise ValueError("CUDA policy lost or duplicated an active expert")
        for expert, target, physical_slot in emitted:
            home, local = divmod(expert, 64)
            backup, slot = copies[expert]
            if target not in (home, backup):
                raise ValueError("CUDA policy selected a rank without resident weights")
            expected_slot = local if target == home else slot
            if physical_slot != expected_slot:
                raise ValueError("CUDA policy selected different weights for an active expert")
            ranks[target][physical_slot] = counts[expert]
        return ranks
