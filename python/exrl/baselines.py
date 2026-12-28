"""Two simple quoting rules, tuned by grid search.

- Fixed symmetric spread: the same index on both sides, always.
- Fixed pair with inventory skew: bid index `bid + skew * q`, ask index `ask - skew * q`, rounded and clipped to
  the action range, where q in [-1, 1] is inventory over its cap. Long inventory backs the bid off and
  brings the ask in. In the book environment the last index means no quote, so the skew can also pull a side.

Both environments put q in the first observation.
"""
from dataclasses import dataclass
import itertools

import numpy as np

from . import exact


@dataclass(frozen=True)
class Quote:
    """A rule. skew = 0 and bid = ask is the fixed symmetric spread."""
    bid: int
    ask: int
    skew: float = 0.0

    def actions(self, q, n_actions):
        """Action indices [..., 2] at inventory q (over its cap)."""
        raw = np.stack([self.bid + self.skew * q, self.ask - self.skew * q], axis=-1)
        # The nudge makes exact halves round up on both sides whatever the float noise in q.
        return np.clip(np.floor(raw + 0.5 + 1e-6), 0, n_actions - 1).astype(np.int32)


def symmetric_grid(n_actions):
    return [Quote(a, a) for a in range(n_actions)]


def skew_grid(n_actions, step=0.5):
    """Every pair with every skew from 0 to the full action range."""
    skews = np.arange(0, n_actions - 1 + step, step)
    return [Quote(b, a, float(s)) for b, a, s in itertools.product(range(n_actions), range(n_actions), skews)]


# ---- exact, on the toy problem ----

def toy_table(rule, p=exact.ToyParams()):
    """The rule as a probability table for exact.evaluate."""
    act = rule.actions(p.inventories / p.Q, p.n_actions)
    return exact.one_hot(np.broadcast_to(act, (p.T, *act.shape)), p)


def tune_toy(rules, p=exact.ToyParams()):
    """The best rule and its exact value at the start, over the whole grid at once."""
    act = np.stack([r.actions(p.inventories / p.Q, p.n_actions) for r in rules])
    fill, gain = p.fill_prob[act], (p.fill_prob * p.deltas)[act]
    V = exact.backward(np.broadcast_to(fill, (p.T, *fill.shape)), np.broadcast_to(gain, (p.T, *gain.shape)), p)
    i = int(V[0, :, p.Q].argmax())
    return rules[i], float(V[0, i, p.Q])


# ---- by simulation, on any environment ----

def episode_rewards(env, act):
    """Total reward of one full episode in every slot, float64 [N]. act maps observations to actions [N, 2]."""
    obs, total = env.reset(), np.zeros(env.n)
    for _ in range(env.horizon):
        obs, reward, _ = env.step(np.ascontiguousarray(act(obs), dtype=np.int32))
        total += reward
    return total


def rule_actor(rule, n_actions):
    return lambda obs: rule.actions(obs[:, 0], n_actions)


def policy_actor(policy, seed=0, greedy=False):
    """Act with a trained policy. seed drives the sampling of its actions."""
    import torch
    gen = torch.Generator().manual_seed(seed)

    def act(obs):
        obs = torch.from_numpy(np.array(obs, dtype=np.float32))
        if greedy:
            return policy(obs)[0].detach().argmax(-1).numpy()
        return policy.act(obs, torch.rand(len(obs), 2, generator=gen))[0].numpy()
    return act


def tune(make_env, rules, seed, episodes=128, final_episodes=8192, keep=4):
    """Best rule by simulated mean reward. make_env(n, seed) builds an environment.

    Successive halving: all rules play `episodes` episodes, the best 1/keep play `keep` times as many on a new seed,
    and so on until one is left or the last few have played `final_episodes`. All rules of a round share a seed.
    The mean returned comes from picking a maximum, so it is a little high: score the rule again on new seeds.
    """
    rules, n = list(rules), episodes
    while True:
        means = [episode_rewards(env := make_env(n, seed), rule_actor(r, env.n_actions)).mean() for r in rules]
        order = np.argsort(means)[::-1]
        if len(rules) == 1 or n >= final_episodes:
            return rules[order[0]], float(means[order[0]])
        rules = [rules[i] for i in order[:max(1, len(rules) // keep)]]
        n, seed = min(n * keep, final_episodes), seed + 1
