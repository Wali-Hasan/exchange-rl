"""Exact answers for the toy market-making problem: backward induction and policy evaluation.

Numpy, float64, no sampling. The model is the one in SPEC.md. Index 0 of an action or of a probability
table is the bid (buys, q + 1) and index 1 is the ask (sells, q - 1).
"""
from dataclasses import dataclass

import numpy as np

BID, ASK = 0, 1


@dataclass(frozen=True)
class ToyParams:
    A: float = 1.5
    k: float = 1.5
    dt: float = 0.1
    T: int = 100
    Q: int = 5
    phi: float = 0.05
    d: float = 0.1
    n_actions: int = 21

    @property
    def deltas(self):
        """Distance from mid of each action index."""
        return np.arange(self.n_actions) * self.d

    @property
    def fill_prob(self):
        """Chance that a quote at each action index fills in one step."""
        return 1.0 - np.exp(-self.A * np.exp(-self.k * self.deltas) * self.dt)

    @property
    def inventories(self):
        return np.arange(-self.Q, self.Q + 1)


def _can_fill(p):
    q = p.inventories
    return (q < p.Q).astype(float), (q > -p.Q).astype(float)  # bid, ask


def solve(p=ToyParams()):
    """Backward induction. Returns V [T+1, 2Q+1] and the best action indices [T, 2Q+1, 2]."""
    f, delta, q = p.fill_prob, p.deltas, p.inventories
    can_bid, can_ask = _can_fill(p)
    fb = (can_bid[:, None] * f)[:, :, None]  # [q, bid, 1]
    fa = (can_ask[:, None] * f)[:, None, :]  # [q, 1, ask]
    V = np.zeros((p.T + 1, len(q)))
    best = np.zeros((p.T, len(q), 2), dtype=np.int64)
    for t in range(p.T - 1, -1, -1):
        up, down = np.append(V[t + 1][1:], 0.0), np.append(0.0, V[t + 1][:-1])  # V(q + 1), V(q - 1)
        stay = V[t + 1][:, None, None]
        value = (fb * delta[None, :, None] + fa * delta[None, None, :]
                 + fb * (1 - fa) * up[:, None, None] + fa * (1 - fb) * down[:, None, None]
                 + (fb * fa + (1 - fb) * (1 - fa)) * stay)
        flat = value.reshape(len(q), -1)
        i = flat.argmax(1)
        V[t] = flat[np.arange(len(q)), i] - p.phi * q**2 * p.dt
        best[t, :, BID], best[t, :, ASK] = np.divmod(i, p.n_actions)
    return V, best


def evaluate(probs, p=ToyParams()):
    """Exact value of a policy. probs [T, 2Q+1, 2, n_actions]: the bid and the ask are drawn independently.

    Returns V [T+1, 2Q+1]. The bid and ask fills are independent given q, so only their marginals matter.
    """
    probs = np.asarray(probs, dtype=np.float64)
    q = p.inventories
    if probs.shape != (p.T, len(q), 2, p.n_actions):
        raise ValueError(f"probs has shape {probs.shape}, expected {(p.T, len(q), 2, p.n_actions)}")
    total = probs.sum(-1, keepdims=True)
    if probs.min() < 0 or abs(total - 1).max() > 1e-4:
        raise ValueError("probs must be non-negative and sum to 1 over the last axis")
    probs = probs / total  # float32 rows are off by about 1e-7
    return backward(probs @ p.fill_prob, probs @ (p.fill_prob * p.deltas), p)


def backward(fill, gain, p):
    """Value recursion from the chance of a fill and the expected spread earned, both [T, ..., 2Q+1, 2]."""
    can, q = np.stack(_can_fill(p), axis=1), p.inventories
    V = np.zeros((p.T + 1, *fill.shape[1:-1]))
    for t in range(p.T - 1, -1, -1):
        f, after = fill[t] * can, V[t + 1]
        fb, fa = f[..., BID], f[..., ASK]
        up, down = np.zeros_like(after), np.zeros_like(after)  # after(q + 1), after(q - 1); never used at the edges
        up[..., :-1], down[..., 1:] = after[..., 1:], after[..., :-1]
        V[t] = ((gain[t] * can).sum(-1) - p.phi * q**2 * p.dt
                + fb * (1 - fa) * up + fa * (1 - fb) * down + (fb * fa + (1 - fb) * (1 - fa)) * after)
    return V


def one_hot(actions, p=ToyParams()):
    """Turn action indices [T, 2Q+1, 2] into a probability table."""
    return np.eye(p.n_actions)[np.asarray(actions)]


def start_value(V, p=ToyParams()):
    return float(V[0, p.Q])


def score(probs, p=ToyParams(), optimum=None):
    """V^pi_0(0) / V*_0(0)."""
    if optimum is None:
        optimum = start_value(solve(p)[0], p)
    return start_value(evaluate(probs, p), p) / optimum


def obs_grid(p=ToyParams()):
    """Observations for every (t, q), float32 [T * (2Q+1), 2], in the order of the probability table."""
    t, q = np.meshgrid(np.arange(p.T), p.inventories, indexing="ij")
    return np.stack([q / p.Q, 1.0 - t / p.T], axis=-1).reshape(-1, 2).astype(np.float32)
