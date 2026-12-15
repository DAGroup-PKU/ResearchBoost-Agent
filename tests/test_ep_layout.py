from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from ep_layout import dispatch_layout


def test_duplicate_destinations():
    ids = torch.tensor([[0, 1, 2], [2, 4, 6], [-1, -1, -1]])
    layout = dispatch_layout(ids, 8, [0, 0, 1, 1])
    assert layout.tokens_per_expert.tolist() == [1, 1, 2, 0, 1, 0, 1, 0]
    assert layout.tokens_per_rank.tolist() == [1, 2, 1, 1]
    assert layout.tokens_per_node.tolist() == [2, 1]
    assert not layout.token_in_rank[2].any()


if __name__ == "__main__":
    test_duplicate_destinations()
    print("Expert, destination-rank and node counts passed.")
