"""The C++ simulator behind the environment interface of SPEC.md.

    env = ToyEnv(1024, n_threads=4, seed=0)
    obs = env.reset()                      # float32 [n, obs_dim]
    obs, reward, done = env.step(action)   # action int32 [n, 2]: (bid index, ask index)

The arrays returned are always the same three, views of memory the simulator owns: the next step overwrites them. Copy
what you want to keep. torch.from_numpy(obs) shares the same memory. The GIL is released while the simulator runs.
"""
from dataclasses import asdict

from . import _sim
from .pysim import BookConfig, ToyConfig


class _Env:
    def __init__(self, sim_class, native_config, config, n, n_threads, seed, first_slot):
        self.config = config
        for name, value in asdict(config).items():
            setattr(native_config, name, value)
        self.native = sim = sim_class(n, n_threads, seed, first_slot, native_config)
        self.n, self.obs_dim, self.n_actions, self.horizon = sim.n, sim.obs_dim, sim.n_actions, sim.horizon
        self.threads = sim.threads  # threads in use: fewer than n_threads if the batch is too small to be worth them
        self._out = sim.obs, sim.reward, sim.done

    def reset(self):
        self.native.reset()
        return self._out[0]

    def step(self, action):
        try:
            self.native.step(action)
        except TypeError:
            raise TypeError(f"action must be a contiguous int32 array with shape [{self.n}, 2]") from None
        return self._out


class ToyEnv(_Env):
    """The toy problem with a known optimum. config: the fields of pysim.ToyConfig."""

    def __init__(self, n, n_threads=1, seed=0, first_slot=0, **config):
        super().__init__(_sim.ToySim, _sim.ToyConfig(), ToyConfig(**config), n, n_threads, seed, first_slot)


class BookEnv(_Env):
    """Market making against a full order book, described in include/exrl/book_env.hpp. config: the fields of
    pysim.BookConfig. book="naive" runs it on the slow reference book instead, with the same results."""

    def __init__(self, n, n_threads=1, seed=0, first_slot=0, book="fast", **config):
        sims = {"fast": _sim.BookSim, "naive": _sim.NaiveBookSim}
        if book not in sims:
            raise ValueError(f"book must be one of {sorted(sims)}")
        super().__init__(sims[book], _sim.BookConfig(), BookConfig(**config), n, n_threads, seed, first_slot)

    def state(self, slot):
        """What is inside one slot, the hidden fair value included. For tests, not for agents."""
        return self.native.state(slot)
