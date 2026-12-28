"""PPO for any environment with the interface in SPEC.md, on one process or many.

    result = train(env, Config(iterations=100), reducer)

What makes K ranks with N/K slots compute the same update as one process with N slots:

- Slots are numbered globally. A rank's first slot is the number of slots on the ranks before it.
- Action noise and minibatch shuffles come from a counter-based generator addressed by the global slot, so a
  slot sees the same numbers wherever it runs.
- Minibatches: each run of M consecutive steps of each slot is dealt out at random, one step to each of the M
  minibatches. Every minibatch then holds steps/M samples of every slot. So the split of a slot does not depend
  on which rank holds it, and all ranks always have equal work.
- Losses are summed, not averaged. Gradients and the logged sums go through one all-reduce and are then divided
  by the global sample count.
- Advantage mean and variance, and the return scale of the critic, are computed over all ranks.

What is left is float32 rounding: sums are taken in a different order, and matrix products round differently for
different batch sizes. Such a difference can now and then flip a sampled action, so two long runs do drift apart.
"""
from contextlib import nullcontext
from dataclasses import dataclass, field
import time

import numpy as np
import torch

from .numpy_toy import slot_uniforms
from .policy import Policy, joint_logp
from .reducer import SingleProcess

_ACTION_STREAM, _SHUFFLE_STREAM = 1, 2
PHASES = ("simulate", "forward", "backward", "all-reduce", "optimizer", "prepare")


@dataclass
class Config:
    iterations: int = 100
    steps: int = 0             # steps per slot per iteration, 0 means one full episode
    epochs: int = 4
    minibatches: int = 4       # must divide steps
    lr: float = 1e-3
    lr_end: float = 0.0        # linear from lr to lr_end
    gamma: float = 1.0         # episodes are finite, so no discount is needed
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    ent_end: float = 0.0       # linear from ent_coef to ent_end
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    scale_rate: float = 0.2    # how fast the critic's return scale follows the data
    hidden: tuple = (64, 64)
    seed: int = 0


class Hooks:
    """Pass a subclass to train(). The base class does nothing and costs next to nothing.

    span(name) is entered around every phase, name in PHASES. "forward" covers both acting in the rollout and the
    loss in the update. "prepare" is GAE, shuffling and copying. Spans never nest.
    """
    _null = nullcontext()

    def span(self, name):
        return self._null

    def on_iteration(self, it, policy, stats):
        """Called on every rank after each update. stats are global and the same on every rank."""


@dataclass
class Batch:
    """Flat samples of the local slots: sample i is (step i // n, slot i % n)."""
    obs: torch.Tensor      # [B, obs_dim]
    action: torch.Tensor   # int64 [B, 2]
    logp: torch.Tensor     # [B] joint log-probability when sampled
    adv: torch.Tensor      # [B] normalised advantage
    ret: torch.Tensor      # [B] value target in reward units

    def take(self, idx):
        return Batch(self.obs[idx], self.action[idx], self.logp[idx], self.adv[idx], self.ret[idx])


@dataclass
class Result:
    policy: Policy
    history: list = field(default_factory=list)  # one dict of global stats per iteration
    seconds: float = 0.0


# ---- pieces of the loss, one number per sample ----

def gae(reward, value, done, last_value, gamma, lam):
    """Advantages [T, N]. done[t] = 1 is a true end: nothing after it counts. last_value is V after the last step."""
    adv = np.empty_like(reward)
    running = np.zeros_like(last_value)
    after = last_value
    for t in range(len(reward) - 1, -1, -1):
        alive = 1.0 - done[t]
        delta = reward[t] + gamma * alive * after - value[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
        after = value[t]
    return adv


def policy_loss(logp, old_logp, adv, clip):
    ratio = (logp - old_logp).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)


def value_loss(value, target):
    return 0.5 * (value - target) ** 2


def entropy(logp):
    """Entropy of the joint action: the sum over the two heads."""
    return -(logp.exp() * logp).sum((-1, -2))


STATS = ("policy_loss", "value_loss", "entropy", "kl", "clip_frac")


def loss_sum(policy, batch, cfg, ent_coef):
    """The loss summed over the batch, and the sums of STATS [5]."""
    logp_all, value = policy(batch.obs)
    logp = joint_logp(logp_all, batch.action)
    pl = policy_loss(logp, batch.logp, batch.adv, cfg.clip)
    vl = value_loss(value, (batch.ret - policy.ret_mean) / policy.ret_std)
    ent = entropy(logp_all)
    total = (pl + cfg.vf_coef * vl - ent_coef * ent).sum()
    with torch.no_grad():
        log_ratio = logp - batch.logp
        kl = log_ratio.exp() - 1 - log_ratio
        clipped = ((log_ratio.exp() - 1).abs() > cfg.clip).float()
        sums = torch.stack([pl.sum(), vl.sum(), ent.sum(), kl.sum(), clipped.sum()])
    return total, sums


# ---- gradients across ranks ----

def global_gradient(policy, batch, global_count, cfg, reducer, ent_coef, hooks, buf):
    """Mean gradient over all ranks, written to policy.flat_grad. Returns the mean STATS."""
    with hooks.span("forward"):
        total, sums = loss_sum(policy, batch, cfg, ent_coef)
    with hooks.span("backward"):
        policy.flat_grad.zero_()
        total.backward()
    with hooks.span("all-reduce"):
        size = policy.flat_grad.numel()
        buf[:size] = policy.flat_grad
        buf[size:] = sums
        reducer.sum_(buf)
        buf /= global_count
        policy.flat_grad.copy_(buf[:size])
    return buf[size:].clone()


def fixed_batch(n, obs_dim, n_actions, seed=0):
    """n made-up samples, the same on every machine. For comparing gradients between ranks."""
    rng = np.random.default_rng(seed)
    return Batch(torch.from_numpy(rng.standard_normal((n, obs_dim)).astype(np.float32)),
                 torch.from_numpy(rng.integers(0, n_actions, (n, 2))),
                 torch.from_numpy((-2 * np.log(n_actions) + 0.1 * rng.standard_normal(n)).astype(np.float32)),
                 torch.from_numpy(rng.standard_normal(n).astype(np.float32)),
                 torch.from_numpy(rng.standard_normal(n).astype(np.float32)))


def batch_gradient(policy, batch, cfg=Config(), reducer=None):
    """Flat gradient [P] of the mean loss over the samples of all ranks, each rank passing its own share."""
    reducer = reducer or SingleProcess()
    count = int(reducer.sum_(torch.tensor([float(len(batch.adv))]))[0])
    buf = torch.empty(policy.flat_grad.numel() + len(STATS))
    global_gradient(policy, batch, count, cfg, reducer, cfg.ent_coef, Hooks(), buf)
    return policy.flat_grad.clone()


def slot_layout(n, reducer):
    """(this rank's first global slot, slots over all ranks)."""
    counts = torch.zeros(reducer.world)
    counts[reducer.rank] = n
    counts = [int(c) for c in reducer.sum_(counts)]
    return sum(counts[:reducer.rank]), sum(counts)


def mean_std(x, count, reducer):
    """Mean and standard deviation over all ranks. Two passes, so float32 sums are accurate enough."""
    x = x.astype(np.float64)
    mean = float(reducer.sum_(torch.tensor([x.sum()], dtype=torch.float32))[0]) / count
    var = float(reducer.sum_(torch.tensor([((x - mean) ** 2).sum()], dtype=torch.float32))[0]) / count
    return mean, var ** 0.5


def minibatch_indices(seed, it, epoch, first_slot, n, steps, minibatches):
    """Flat sample indices [M, n * steps / M] of the local slots. See the top of the file."""
    u = slot_uniforms(seed, _SHUFFLE_STREAM, (it, epoch), first_slot, n, steps)
    order = u.reshape(n, steps // minibatches, minibatches).argsort(-1)  # which minibatch gets which step
    t = order + np.arange(0, steps, minibatches)[None, :, None]
    flat = t * n + np.arange(n)[:, None, None]
    return torch.from_numpy(flat.transpose(2, 1, 0).reshape(minibatches, -1))


# ---- training ----

class Trainer:
    """train() in steps: collect() a batch, then update() on it."""

    def __init__(self, env, cfg=Config(), reducer=None, hooks=None):
        self.env, self.cfg = env, cfg
        self.reducer = reducer or SingleProcess()
        self.hooks = hooks or Hooks()
        self.steps = cfg.steps or env.horizon
        if self.steps % cfg.minibatches:
            raise ValueError(f"minibatches ({cfg.minibatches}) must divide steps ({self.steps})")
        self.first_slot, self.slots = slot_layout(env.n, self.reducer)
        self.samples = self.slots * self.steps
        self.policy = Policy(env.obs_dim, env.n_actions, cfg.hidden, cfg.seed)
        if self.reducer.world > 1:  # start from rank 0's weights whatever the library versions
            if self.reducer.rank:
                self.policy.flat.zero_()
            self.reducer.sum_(self.policy.flat)
        self.param = torch.nn.Parameter(self.policy.flat)  # shares memory with the layers
        self.param.grad = self.policy.flat_grad
        self.opt = torch.optim.Adam([self.param], lr=cfg.lr, eps=1e-5)
        self._buf = torch.empty(self.policy.flat.numel() + len(STATS))
        self._obs = np.array(env.reset(), dtype=np.float32)
        self._scaled = False
        self.it = 0

    def collect(self):
        """Roll out `steps` steps in every local slot. Returns the batch and the mean reward per episode."""
        env, n, T, span, pol = self.env, self.env.n, self.steps, self.hooks.span, self.policy
        with span("prepare"):
            obs = np.empty((T, n, env.obs_dim), np.float32)
            action = np.empty((T, n, 2), np.int64)
            logp, value, reward, done = (np.empty((T, n), np.float32) for _ in range(4))
            u = slot_uniforms(self.cfg.seed, _ACTION_STREAM, (self.it, 0), self.first_slot, n, 2 * T)
            u = u.astype(np.float32).reshape(n, T, 2).transpose(1, 0, 2).copy()
        for t in range(T):
            with span("forward"):
                obs[t] = self._obs
                a, lp, v = pol.act(torch.from_numpy(obs[t]), torch.from_numpy(u[t]))
                action[t], logp[t], value[t] = a.numpy(), lp.numpy(), v.numpy()
            with span("simulate"):
                # The environment may reuse its buffers in the next step, so everything is copied here.
                self._obs, reward[t], done[t] = env.step(action[t].astype(np.int32))
        with span("forward"):
            self._obs = np.array(self._obs, dtype=np.float32)
            last = pol.value(torch.from_numpy(self._obs)).numpy()  # multiplied by 0 where done
        with span("prepare"):
            adv = gae(reward, value, done, last, self.cfg.gamma, self.cfg.lam)
            ret = adv + value
        with span("all-reduce"):
            adv_mean, adv_std = mean_std(adv, self.samples, self.reducer)
            ret_mean, ret_std = mean_std(ret, self.samples, self.reducer)
            total = self.reducer.sum_(torch.tensor([reward.sum(dtype=np.float64)], dtype=torch.float32))
        with span("prepare"):
            self._rescale(ret_mean, ret_std)
            adv = (adv - np.float32(adv_mean)) / np.float32(adv_std + 1e-8)
            flat = lambda x: torch.from_numpy(x.reshape(T * n, *x.shape[2:]))
            batch = Batch(flat(obs), flat(action), flat(logp), flat(adv), flat(ret))
        return batch, float(total[0]) / self.samples * env.horizon

    def _rescale(self, mean, std):
        pol, w = self.policy, self.cfg.scale_rate if self._scaled else 1.0
        self._scaled = True
        pol.set_return_scale((1 - w) * float(pol.ret_mean) + w * mean,
                             max((1 - w) * float(pol.ret_std) + w * std, 1e-6))

    def update(self, batch):
        cfg, span, n = self.cfg, self.hooks.span, self.env.n
        left = 1.0 - self.it / cfg.iterations
        lr = cfg.lr_end + (cfg.lr - cfg.lr_end) * left
        ent_coef = cfg.ent_end + (cfg.ent_coef - cfg.ent_end) * left
        self.opt.param_groups[0]["lr"] = lr
        total = torch.zeros(len(STATS))
        for epoch in range(cfg.epochs):
            with span("prepare"):
                parts = minibatch_indices(cfg.seed, self.it, epoch, self.first_slot, n, self.steps, cfg.minibatches)
            for idx in parts:
                with span("prepare"):
                    mb = batch.take(idx)
                total += global_gradient(self.policy, mb, self.samples // cfg.minibatches, cfg, self.reducer,
                                         ent_coef, self.hooks, self._buf)
                with span("optimizer"):
                    norm = self.policy.flat_grad.norm()
                    self.policy.flat_grad.mul_(torch.clamp(cfg.max_grad_norm / (norm + 1e-6), max=1.0))
                    self.opt.step()
        self.it += 1
        return dict(zip(STATS, (total / (cfg.epochs * cfg.minibatches)).tolist()), lr=lr)

    def step(self):
        batch, episode_reward = self.collect()
        stats = {"iteration": self.it, "samples": (self.it + 1) * self.samples, "episode_reward": episode_reward}
        stats.update(self.update(batch))
        return stats


def train(env, cfg=Config(), reducer=None, hooks=None):
    """Train for cfg.iterations. Every rank returns the same policy and history."""
    start = time.perf_counter()
    trainer = Trainer(env, cfg, reducer, hooks)
    result = Result(trainer.policy)
    for it in range(cfg.iterations):
        stats = trainer.step()
        result.history.append(stats)
        trainer.hooks.on_iteration(it, trainer.policy, stats)
    result.seconds = time.perf_counter() - start
    return result
