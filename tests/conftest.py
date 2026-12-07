"""Shared test helpers. No network, no models, no microphone."""

import numpy as np

from wispr_lab.audio import BLOCK


def blocks(n: int, value: float = 0.1) -> list[np.ndarray]:
    """n float32 blocks filled with a constant, so each block is identifiable."""
    return [np.full(BLOCK, value + i, dtype=np.float32) for i in range(n)]


def int16_blocks(n: int) -> list[np.ndarray]:
    """n int16 blocks of silence."""
    return [np.zeros(BLOCK, dtype=np.int16) for _ in range(n)]


class FakeVad:
    """Returns scripted events by block index; records every block it sees."""

    def __init__(self, events: dict[int, dict]) -> None:
        self.events, self.calls = events, 0
        self.resets = 0

    def __call__(self, block):
        i = self.calls
        self.calls += 1
        return self.events.get(i)

    def reset(self) -> None:
        self.resets += 1
        self.calls = 0
