"""The toy environment in vectorised numpy, with the interface in SPEC.md.

Used for cross-checks against the C++ simulator and to train without a build.
Random numbers come from a counter-based generator: slot s of episode e always reads the same block of the
stream, so K environments of N/K slots (with `first_slot` set) reproduce one environment of N slots.
"""
import numpy as np

from .exact import ASK, BID, ToyParams

_TOY_STREAM = 0x746F79  # keeps these draws apart from the ones PPO makes with the same seed


def slot_uniforms(seed, stream, counter, first_slot, n_slots, per_slot):
    """Uniforms in [0, 1), float64 [n_slots, per_slot]. Row i depends only on (seed, stream, counter, first_slot + i)."""
    blocks = (per_slot + 3) // 4  # Philox makes four 64-bit numbers per counter value
    bits = np.random.Philox(key=np.array([seed, stream], dtype=np.uint64),
                            counter=np.array([first_slot * blocks, 0, *counter], dtype=np.uint64))
    return np.random.Generator(bits).random((n_slots, blocks * 4))[:, :per_slot]


class NumpyToyEnv:
    obs_dim = 2

    def __init__(self, n, seed=0, first_slot=0, params=ToyParams()):
        self.n, self.seed, self.first_slot, self.params = n, seed, first_slot, params
        self.n_actions, self.horizon = params.n_actions, params.T
        self._fill = params.fill_prob
        self._delta = params.deltas
        self._episode = -1

    def _begin(self):
        self._episode += 1
        self.t = 0
        self.q = np.zeros(self.n, dtype=np.int64)
        u = slot_uniforms(self.seed, _TOY_STREAM, (self._episode, 0), self.first_slot, self.n, 2 * self.horizon)
        self._u = u.reshape(self.n, self.horizon, 2)

    def _obs(self):
        o = np.empty((self.n, 2), dtype=np.float32)
        o[:, 0] = self.q / self.params.Q
        o[:, 1] = 1.0 - self.t / self.horizon
        return o

    def reset(self):
        self._begin()
        return self._obs()

    def step(self, action):
        p, q, u = self.params, self.q, self._u[:, self.t]
        bid, ask = action[:, BID], action[:, ASK]
        buy = (u[:, BID] < self._fill[bid]) & (q < p.Q)
        sell = (u[:, ASK] < self._fill[ask]) & (q > -p.Q)
        reward = self._delta[bid] * buy + self._delta[ask] * sell - p.phi * q**2 * p.dt
        self.q = q + buy - sell
        self.t += 1
        done = self.t == self.horizon
        if done:
            self._begin()
        return self._obs(), reward.astype(np.float32), np.full(self.n, done, dtype=np.uint8)
