"""The interface between the PPO trainer and multi-process training. Owned by the lead."""
from typing import Protocol
import torch


class Reducer(Protocol):
    rank: int
    world: int

    def sum_(self, t: torch.Tensor) -> torch.Tensor:
        """Replace a contiguous float32 CPU tensor, in place, by its sum over all ranks. Same bits on every rank."""

    def barrier(self) -> None: ...

    def close(self) -> None: ...


class SingleProcess:
    """The do-nothing reducer: one rank."""
    rank, world = 0, 1

    def sum_(self, t):
        return t

    def barrier(self):
        pass

    def close(self):
        pass
