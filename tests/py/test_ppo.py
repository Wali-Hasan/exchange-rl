"""PPO: every piece against hand-computed values, the split across ranks, and a short run that has to learn."""
import math
import threading

import numpy as np
import pytest
import torch

from exrl import baselines, exact, ppo
from exrl.exact import ToyParams
from exrl.numpy_toy import NumpyToyEnv
from exrl.policy import Policy, joint_logp, table

SMALL = ToyParams(T=20, Q=2, n_actions=5, d=0.4, dt=0.5)
CFG = ppo.Config(iterations=3, epochs=2, minibatches=5, hidden=(16, 16), seed=3)


class ThreadReducer:
    """Ranks as threads of this process. Adds in rank order."""

    def __init__(self, rank, world, shared):
        self.rank, self.world, self.shared = rank, world, shared

    def sum_(self, t):
        self.shared["parts"][self.rank] = t.clone()
        self.shared["barrier"].wait()
        t.copy_(torch.stack(self.shared["parts"]).sum(0))
        self.shared["barrier"].wait()
        return t


def on_ranks(world, work):
    """work(reducer) on `world` threads. Returns the results in rank order."""
    shared = {"parts": [None] * world, "barrier": threading.Barrier(world, timeout=60)}
    out, errors = [None] * world, []

    def run(rank):
        try:
            out[rank] = work(ThreadReducer(rank, world, shared))
        except Exception as e:
            errors.append(e)
            shared["barrier"].abort()
    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise errors[0]
    return out


# ---- the loss ----

def test_policy_loss_by_hand():
    old = torch.zeros(4)
    logp = torch.log(torch.tensor([1.5, 1.5, 0.5, 0.5]))
    adv = torch.tensor([2.0, -2.0, 2.0, -2.0])
    # ratio 1.5, gain: capped at 1.2 * 2. Ratio 1.5, loss: not capped. 0.5, loss of gain: 0.5 * 2. 0.5, avoided loss: 0.8 * -2.
    want = [-2.4, 3.0, -1.0, 1.6]
    np.testing.assert_allclose(ppo.policy_loss(logp, old, adv, 0.2).numpy(), want, rtol=1e-6)


def test_value_loss_and_entropy_by_hand():
    assert ppo.value_loss(torch.tensor([3.0]), torch.tensor([1.0])).item() == 2.0
    logp = torch.log(torch.tensor([[[0.5, 0.5], [0.25, 0.75]]]))
    want = math.log(2) - 0.25 * math.log(0.25) - 0.75 * math.log(0.75)
    assert ppo.entropy(logp).item() == pytest.approx(want, rel=1e-6)


def test_joint_logp_adds_the_two_heads():
    logp = torch.log(torch.tensor([[[0.1, 0.9], [0.3, 0.7]]]))
    assert joint_logp(logp, torch.tensor([[1, 0]])).item() == pytest.approx(math.log(0.9 * 0.3), rel=1e-6)


def test_total_loss_puts_the_pieces_together():
    pol = Policy(2, 5, (8,), seed=1)
    pol.set_return_scale(2.0, 3.0)
    b = ppo.fixed_batch(7, 2, 5, seed=2)
    total, sums = ppo.loss_sum(pol, b, CFG, 0.03)
    with torch.no_grad():
        logp, v = pol(b.obs)
    pl = ppo.policy_loss(joint_logp(logp, b.action), b.logp, b.adv, CFG.clip).sum()
    vl = (0.5 * (v - (b.ret - 2) / 3) ** 2).sum()
    ent = ppo.entropy(logp).sum()
    assert total.item() == pytest.approx((pl + 0.5 * vl - 0.03 * ent).item(), rel=1e-5)
    np.testing.assert_allclose(sums[:3].numpy(), [pl, vl, ent], rtol=1e-5)


# ---- GAE ----

def test_gae_against_a_direct_sum():
    rng = np.random.default_rng(0)
    T, N, gamma, lam = 12, 3, 0.9, 0.7
    r, v, last = rng.normal(size=(T, N)), rng.normal(size=(T, N)), rng.normal(size=N)
    done = np.zeros((T, N))
    done[4, 0] = done[11, 1] = done[2, 2] = done[7, 2] = 1
    after = np.vstack([v[1:], last])
    delta = r + gamma * (1 - done) * after - v
    want = np.zeros((T, N))
    for t in range(T):
        for i in range(N):
            for s in range(t, T):
                want[t, i] += (gamma * lam) ** (s - t) * delta[s, i]
                if done[s, i]:
                    break
    np.testing.assert_allclose(ppo.gae(r, v, done, last, gamma, lam), want, atol=1e-12)


def test_no_bootstrap_past_the_horizon():
    r, v, done = np.array([[1.0], [2.0]]), np.array([[5.0], [7.0]]), np.array([[0.0], [1.0]])
    a = ppo.gae(r, v, done, np.array([1e6]), 1.0, 1.0)
    np.testing.assert_allclose(a, [[3.0 - 5.0], [2.0 - 7.0]])  # reward to go minus value


# ---- policy ----

def test_sampling_follows_the_probabilities():
    pol = Policy(2, 4, (8,), seed=0)
    with torch.no_grad():
        pol.actor.weight.normal_(generator=torch.Generator().manual_seed(1))
    n = 200_000
    obs = torch.tensor([[0.3, 0.8]]).expand(n, 2)
    action, logp, _ = pol.act(obs, torch.rand(n, 2, generator=torch.Generator().manual_seed(2)))
    want = pol.probs(obs[:1])[0]
    for head in (0, 1):
        got = torch.bincount(action[:, head], minlength=4) / n
        assert (got - want[head]).abs().max() < 0.006
    assert logp[0].item() == pytest.approx(math.log(want[0, action[0, 0]] * want[1, action[0, 1]]), rel=1e-4)
    assert pol.act(obs[:1], torch.tensor([[0.0, 1.0 - 2**-24]]))[0].tolist() == [[0, 3]]


def test_return_scale_changes_no_prediction():
    pol = Policy(2, 4, (8,), seed=0)
    obs = torch.randn(10, 2, generator=torch.Generator().manual_seed(0))
    before = pol.value(obs)
    pol.set_return_scale(3.0, 7.0)
    pol.set_return_scale(-1.0, 0.5)
    np.testing.assert_allclose(pol.value(obs).numpy(), before.numpy(), atol=2e-5)


def test_layers_share_the_flat_vectors():
    pol = Policy(2, 4, (8,), seed=0)
    pol(torch.ones(1, 2))[1].sum().backward()
    np.testing.assert_array_equal(torch.cat([p.grad.reshape(-1) for p in pol.parameters()]), pol.flat_grad)
    assert pol.flat_grad.abs().sum() > 0
    pol.flat.zero_()
    assert all((p == 0).all() for p in pol.parameters())


# ---- ranks ----

def test_split_batch_gradient_equals_full_batch_gradient():
    pol = Policy(3, 6, (32, 32), seed=4)
    b = ppo.fixed_batch(4096, 3, 6)
    full = ppo.batch_gradient(pol, b, CFG)

    def part(reducer):
        idx = torch.arange(reducer.rank, 4096, 4)
        return ppo.batch_gradient(Policy(3, 6, (32, 32), seed=4), b.take(idx), CFG, reducer)
    parts = on_ranks(4, part)
    assert all(torch.equal(p, parts[0]) for p in parts)
    np.testing.assert_allclose(parts[0].numpy(), full.numpy(), atol=1e-6 * full.abs().max().item() * 10)


def test_minibatches_cover_every_sample_once_and_do_not_depend_on_the_split():
    n, steps, M = 8, 20, 5
    whole = ppo.minibatch_indices(1, 2, 0, 0, n, steps, M)
    assert sorted(whole.reshape(-1).tolist()) == list(range(n * steps))
    pairs = lambda idx, m, first: {(int(i) // m, int(i) % m + first) for i in idx}
    halves = [ppo.minibatch_indices(1, 2, 0, first, 4, steps, M) for first in (0, 4)]
    for j in range(M):
        assert pairs(whole[j], n, 0) == pairs(halves[0][j], 4, 0) | pairs(halves[1][j], 4, 4)
        assert len(halves[0][j]) == len(halves[1][j]) == 4 * steps // M  # equal work on every rank
    assert not torch.equal(whole, ppo.minibatch_indices(1, 2, 1, 0, n, steps, M))


@pytest.mark.parametrize("world", [2, 4])
def test_ranks_compute_the_same_updates_as_one_process(world):
    N = 16
    one = ppo.Trainer(NumpyToyEnv(N, seed=5, params=SMALL), CFG)
    b1, r1 = one.collect()
    s1 = one.update(b1)

    def work(reducer):
        n = N // world
        tr = ppo.Trainer(NumpyToyEnv(n, seed=5, first_slot=reducer.rank * n, params=SMALL), CFG, reducer)
        batch, reward = tr.collect()
        return batch, reward, tr.update(batch), tr.policy.flat.clone()
    ranks = on_ranks(world, work)
    by_slot = lambda x, n: x.reshape(SMALL.T, n, -1)
    for name in ("obs", "action", "logp", "adv", "ret"):
        joined = np.concatenate([by_slot(getattr(r[0], name), N // world) for r in ranks], axis=1)
        np.testing.assert_allclose(joined, by_slot(getattr(b1, name), N), atol=1e-5)
    start = Policy(2, SMALL.n_actions, CFG.hidden, CFG.seed).flat
    moved = (one.policy.flat - start).abs().max().item()
    for _, reward, stats, flat in ranks:
        assert torch.equal(flat, ranks[0][3])
        assert (flat - one.policy.flat).abs().max().item() < 1e-3 * moved
        assert reward == pytest.approx(r1, rel=1e-5)
        assert stats == pytest.approx(s1, rel=1e-3, abs=1e-5)


# ---- whole runs ----

def test_same_seed_same_run():
    runs = [ppo.train(NumpyToyEnv(16, seed=s, params=SMALL), ppo.Config(iterations=3, minibatches=5, seed=s))
            for s in (1, 1, 2)]
    assert torch.equal(runs[0].policy.flat, runs[1].policy.flat) and runs[0].history == runs[1].history
    assert not torch.equal(runs[0].policy.flat, runs[2].policy.flat)


def test_hooks_see_every_phase():
    class Spy(ppo.Hooks):
        def __init__(self):
            self.names, self.iterations = set(), []

        def span(self, name):
            self.names.add(name)
            return super().span(name)

        def on_iteration(self, it, policy, stats):
            self.iterations.append((it, stats["samples"]))
    spy = Spy()
    ppo.train(NumpyToyEnv(4, params=SMALL), CFG, hooks=spy)
    assert spy.names == set(ppo.PHASES)
    assert spy.iterations == [(0, 80), (1, 160), (2, 240)]


def test_rollouts_shorter_than_an_episode_also_run():
    r = ppo.train(NumpyToyEnv(4, params=SMALL), ppo.Config(iterations=5, steps=8, minibatches=4))
    assert len(r.history) == 5
    with pytest.raises(ValueError):
        ppo.train(NumpyToyEnv(4, params=SMALL), ppo.Config(steps=8, minibatches=5))


def test_a_short_run_learns():
    params = ToyParams(T=20, Q=2, n_actions=8, d=0.25, dt=0.5)
    cfg = ppo.Config(iterations=40, minibatches=10, lr=3e-3, lam=0.5, ent_coef=0.0, hidden=(32, 32), seed=11)
    before = exact.score(table(Policy(2, 8, (32, 32), 11), params), params)
    after = exact.score(table(ppo.train(NumpyToyEnv(256, seed=11, params=params), cfg).policy, params), params)
    fixed = baselines.tune_toy(baselines.symmetric_grid(8), params)[1] / exact.start_value(exact.solve(params)[0], params)
    assert before < fixed < after <= 1
    assert after > 0.93


# ---- baselines ----

def test_toy_grid_scores_match_the_exact_evaluation():
    rules = baselines.skew_grid(SMALL.n_actions)
    rule, value = baselines.tune_toy(rules, SMALL)
    values = [exact.start_value(exact.evaluate(baselines.toy_table(r, SMALL), SMALL), SMALL) for r in rules]
    assert value == pytest.approx(max(values), abs=1e-12) and rule == rules[int(np.argmax(values))]


def test_skew_leans_against_inventory():
    rule = baselines.Quote(4, 4, 3.0)
    np.testing.assert_array_equal(rule.actions(np.array([-1.0, 0.0, 1.0]), 6), [[1, 5], [4, 4], [5, 1]])


def test_simulated_tuning_finds_a_near_best_rule():
    make = lambda n, seed: NumpyToyEnv(n, seed=seed, params=SMALL)
    rules = baselines.symmetric_grid(SMALL.n_actions)
    rule, _ = baselines.tune(make, rules, seed=0, episodes=512)
    best = baselines.tune_toy(rules, SMALL)[1]
    got = exact.start_value(exact.evaluate(baselines.toy_table(rule, SMALL), SMALL), SMALL)
    assert got > best - 0.05 * abs(best)
