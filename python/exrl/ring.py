"""Reducers for multi-process training on one machine: our own ring all-reduce, and PyTorch's Gloo to compare it with.

Both implement exrl.reducer.Reducer. Usually made by the launcher (`context.ring()`, `context.gloo()`), which also picks a
free port. By hand: every rank calls RingReducer(rank, world, port) with the same port, in any order.
"""
from datetime import timedelta

import torch

from ._ring import Ring, RingError, RingPeerLost, RingTimeout

__all__ = ["RingReducer", "GlooReducer", "RingError", "RingPeerLost", "RingTimeout"]


def _check(t):
    if t.dtype != torch.float32 or t.device.type != "cpu" or not t.is_contiguous():
        raise TypeError(f"need a contiguous float32 CPU tensor, got {t.dtype} on {t.device}, "
                        f"{'' if t.is_contiguous() else 'not '}contiguous")


class RingReducer:
    """Ring all-reduce over TCP on 127.0.0.1, written in C++ (include/exrl/ring.hpp).

    timeout: seconds for the whole setup, and later the longest wait without any progress inside a sum. A rank that dies
    is noticed at once (RingPeerLost). A rank that hangs, or that computes for longer than this, is a RingTimeout.
    After an error the reducer is unusable and the tensor holds partial sums.
    listener: for rank 0, a listening socket already bound to `port`, which is taken over.
    """

    def __init__(self, rank, world, port, timeout=60.0, listener=None):
        self.rank, self.world = rank, world
        self._ring = Ring(rank, world, port, timeout, listener.detach() if listener else -1)

    def sum_(self, t):
        _check(t)
        self._ring.all_reduce(t.detach().numpy())
        return t

    def barrier(self):
        self._ring.barrier()

    def stats(self):
        """Totals so far: ops, bytes_sent, bytes_received, total_ns, and blocked_ns, the part of it spent asleep."""
        return self._ring.stats()

    def close(self):
        self._ring.close()


class GlooReducer:
    """torch.distributed's Gloo backend with the same interface, also bound to 127.0.0.1, with its default threads.

    Uses the process group object directly, so there is no global state and a process can hold both kinds of reducer.
    """

    def __init__(self, rank, world, port, timeout=60.0, listener=None):
        import torch.distributed as dist
        self.rank, self.world = rank, world
        wait = timedelta(seconds=timeout)
        extra = {"master_listen_fd": listener.detach()} if listener else {}
        store = dist.TCPStore("127.0.0.1", port, world, rank == 0, wait, **extra)
        options = dist.ProcessGroupGloo._Options()
        options._timeout = wait
        options._devices = [dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")]
        self._store, self._group = store, dist.ProcessGroupGloo(store, rank, world, options)

    def sum_(self, t):
        _check(t)
        if t.numel():
            self._group.allreduce([t.detach()]).wait()
        return t

    def barrier(self):
        self._group.barrier().wait()

    def close(self):
        self._group = self._store = None
