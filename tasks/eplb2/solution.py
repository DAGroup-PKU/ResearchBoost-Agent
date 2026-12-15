import emu
from emu import dist


class Rebalancer:
    """one instance per GPU"""

    def __init__(self, rank, R, E, layers, spare_gib, expert_gib):
        pass

    def after_step(self, step, rows, owner):
        """rows[layer][expert] = token rows THIS GPU sent to each expert in the step that just ended (other GPUs' counts differ).
        owner[layer][expert] = GPU that holds the expert now. Return None, or a new owner array (the same on all GPUs)."""
        return None
