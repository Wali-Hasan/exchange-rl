"""The C++ simulator against its plain Python copy, against the formulas, and at the edges of its interface."""
from dataclasses import asdict
import gc
import math
import threading

import numpy as np
import pytest
import torch

from exrl import _sim, pysim, sim

ENVS = ["ToyEnv", "BookEnv"]


def actions(rng, env):
    return rng.integers(0, env.n_actions, (env.n, 2)).astype(np.int32)


def constant(env, bid, ask):
    return np.tile(np.array([bid, ask], np.int32), (env.n, 1))


def assert_same_run(envs, steps, pick=lambda env, a: a, seed=0):
    """All envs give the first one's numbers, bit for bit. pick chooses the rows an env should hold."""
    rng = np.random.default_rng(seed)
    first = envs[0]
    out = [np.array(first.reset())]
    for env in envs[1:]:
        assert np.array_equal(env.reset(), pick(env, out[0]))
    for _ in range(steps):
        a = actions(rng, first)
        out = [x.copy() for x in first.step(a)]
        for env in envs[1:]:
            for got, want in zip(env.step(np.ascontiguousarray(pick(env, a))), out):
                assert got.dtype == want.dtype and np.array_equal(got, pick(env, want))


# ---- the same episodes as plain Python ----

@pytest.mark.parametrize("config", [
    {},
    dict(T=7, Q=1, n_actions=3, A=6.0, dt=0.3),
    dict(phi=0.7, k=0.2, d=0.37, dt=0.013, A=40.0),
])
def test_toy_matches_python(config):
    kw = dict(seed=12345678901234567890, first_slot=5, **config)
    assert_same_run([sim.ToyEnv(40, **kw), pysim.ToyEnv(40, **kw)], 250)


BOOK_CONFIGS = [
    {},
    dict(T=30, n_actions=3, size=5, cap=17, phi=0.13),
    dict(T=40, noise_rate=20.0, noise_size=50),                        # orders that sweep a whole side
    dict(T=60, news_rate=15.0, news_size=16.0, half_spread=0.0),       # the fair value runs into its limits
    dict(T=60, limit_rate=40.0, cancel_rate=0.01, depth_decay=1.0),    # sides fill up
    dict(T=60, limit_rate=0.0, cancel_rate=1.0, half_spread=3.3),      # only the top-up rule adds orders
]


@pytest.mark.parametrize("config", BOOK_CONFIGS)
def test_book_matches_python_and_naive(config):
    n = 12
    fast, naive, plain = (make(n, seed=9, **config) for make in (
        sim.BookEnv, lambda *a, **k: sim.BookEnv(*a, book="naive", **k), pysim.BookEnv))
    for steps in (1, 25, 250):
        assert_same_run([fast, naive, plain], steps, seed=steps)
        for i in range(n):
            assert fast.state(i) == naive.state(i) == plain.state(i)


def test_config_defaults_agree():
    for ours, native in ((pysim.ToyConfig(), _sim.ToyConfig()), (pysim.BookConfig(), _sim.BookConfig())):
        assert asdict(ours) == {name: getattr(native, name) for name in asdict(ours)}


# ---- threads and shards ----

@pytest.mark.parametrize("name,n", [("ToyEnv", 40_960), ("BookEnv", 330)])
def test_threads_and_shards_change_nothing(name, n):
    make = getattr(sim, name)
    cut = n // 3
    whole = make(n, seed=4)
    many = make(n, n_threads=10, seed=4)
    left, right = make(cut, seed=4), make(n - cut, n_threads=3, seed=4, first_slot=cut)
    assert (whole.threads, many.threads) == (1, 10)
    rows = {many: slice(None), left: slice(cut), right: slice(cut, None)}
    assert_same_run([whole, many, left, right], 60, pick=lambda env, a: a[rows[env]])


def test_small_batches_use_fewer_threads():
    assert sim.ToyEnv(100, n_threads=8).threads == 1
    assert sim.BookEnv(64, n_threads=8).threads == 2


@pytest.mark.parametrize("name", ENVS)
def test_slots_and_seeds_differ(name):
    env = getattr(sim, name)(200, seed=1, **({"A": 8.0} if name == "ToyEnv" else {}))
    env.reset()
    total = sum(env.step(constant(env, 1, 1))[1].astype(float) for _ in range(90))
    assert len(np.unique(total)) > (20 if name == "ToyEnv" else 190)
    other = getattr(sim, name)(200, seed=2, **({"A": 8.0} if name == "ToyEnv" else {}))
    other.reset()
    assert not np.array_equal(total, sum(other.step(constant(other, 1, 1))[1].astype(float) for _ in range(90)))


# ---- the toy environment against its formulas ----

def test_toy_fill_frequencies():
    n, steps, bid, ask = 50_000, 40, 3, 11
    env = sim.ToyEnv(n, n_threads=4, seed=21, T=steps + 1, Q=1000, phi=0.0)
    c = env.config
    q = env.reset()[:, 0] * c.Q
    count = np.zeros(4)  # neither, bid only, ask only, both
    for _ in range(steps):
        obs, reward, _ = env.step(constant(env, bid, ask))
        dq = np.rint(obs[:, 0] * c.Q - q).astype(int)
        q = np.rint(obs[:, 0] * c.Q)
        kind = np.select([dq == 1, dq == -1, reward > 0], [1, 2, 3], 0)
        paid = np.array([0, bid, ask, bid + ask])[kind] * c.d
        assert np.allclose(reward, paid, atol=1e-6)
        count += np.bincount(kind, minlength=4)
    pb, pa = (1 - math.exp(-c.A * math.exp(-c.k * a * c.d) * c.dt) for a in (bid, ask))
    p = np.array([(1 - pb) * (1 - pa), pb * (1 - pa), pa * (1 - pb), pa * pb])
    total = n * steps
    assert (abs(count / total - p) < 5 * np.sqrt(p * (1 - p) / total)).all()


def expected_return(c, bid, ask):
    """Mean episode reward of a constant action, by carrying the distribution of the inventory forward."""
    pb, pa = (1 - math.exp(-c.A * math.exp(-c.k * a * c.d) * c.dt) for a in (bid, ask))
    prob = {0: 1.0}
    total = 0.0
    for _ in range(c.T):
        after = {}
        for q, w in prob.items():
            b, a = pb * (q < c.Q), pa * (q > -c.Q)
            total += w * (b * bid * c.d + a * ask * c.d - c.phi * q * q * c.dt)
            for dq, x in ((0, b * a + (1 - b) * (1 - a)), (1, b * (1 - a)), (-1, a * (1 - b))):
                after[q + dq] = after.get(q + dq, 0.0) + w * x
        prob = after
    return total


@pytest.mark.parametrize("bid,ask,config", [(6, 6, {}), (0, 9, dict(Q=2)), (4, 4, dict(A=8.0, phi=0.3))])
def test_toy_mean_reward(bid, ask, config):
    env = sim.ToyEnv(40_000, n_threads=4, seed=33, **config)
    env.reset()
    total = sum(env.step(constant(env, bid, ask))[1].astype(float) for _ in range(env.horizon))
    assert abs(total.mean() - expected_return(env.config, bid, ask)) < 5 * total.std() / math.sqrt(env.n)


# ---- the order book environment ----

def test_book_reward_is_the_change_in_wealth():
    env = sim.BookEnv(64, seed=2)
    rng = np.random.default_rng(1)
    env.reset()
    total = np.zeros(env.n)
    for t in range(1, env.horizon):
        obs, reward, done = env.step(actions(rng, env))
        states = [env.state(i) for i in range(env.n)]
        inventory = np.array([s["inventory"] for s in states])
        total += reward + env.config.phi * inventory**2
        assert not done.any() and all(s["t"] == t for s in states)
        assert np.allclose(obs[:, 0], inventory / env.config.cap) and abs(inventory).max() <= env.config.cap
        assert np.allclose(total, [s["cash"] + s["inventory"] * s["fair"] for s in states], atol=1e-3)
    assert abs(inventory).max() > 0


@pytest.mark.parametrize("config", BOOK_CONFIGS)
def test_book_never_empties(config, monkeypatch):
    """After every single event, not just every step."""
    seen = []
    event = pysim._BookSlot.event

    def checked(slot):
        event(slot)
        assert len(slot.live[0]) >= 3 and len(slot.live[1]) >= 3
        assert slot.book.best_bid() < slot.book.best_ask()
        seen.append(1)

    monkeypatch.setattr(pysim._BookSlot, "event", checked)
    env = pysim.BookEnv(4, seed=6, **config)
    rng = np.random.default_rng(2)
    env.reset()
    for _ in range(80):
        env.step(actions(rng, env))
    assert len(seen) > 1000


def test_observation_does_not_touch_the_fair_value(monkeypatch):
    """The Python copy gives the same numbers when reading the fair value while observing is an error."""
    observe = pysim._BookSlot.observe

    def blindfolded(slot):
        fair = slot.__dict__.pop("fair")
        try:
            return observe(slot)
        finally:
            slot.fair = fair

    monkeypatch.setattr(pysim._BookSlot, "observe", blindfolded)
    assert_same_run([sim.BookEnv(8, seed=3), pysim.BookEnv(8, seed=3)], 250)


def test_observation_follows_from_public_information(monkeypatch):
    """Rebuild every feature from the visible book, the tape of trades and the agent's own fills."""
    tapes = {}
    settle = pysim._BookSlot.settle

    def recorded(slot, taker_side, fills):
        tapes.setdefault(slot, []).extend((taker_side, qty, maker) for maker, _, qty, _ in fills)
        settle(slot, taker_side, fills)

    monkeypatch.setattr(pysim._BookSlot, "settle", recorded)
    env = pysim.BookEnv(6, seed=8)
    twin = sim.BookEnv(6, seed=8)
    rng = np.random.default_rng(5)
    env.reset(), twin.reset()

    def mid(state):
        return (state["bids"][0][0] + state["asks"][0][0]) / 2

    mids = [mid(twin.state(i)) for i in range(6)]
    flow_avg, move_avg, inventory = np.zeros(6), np.zeros(6), np.zeros(6)
    for t in range(1, 200):
        tapes.clear()
        a = actions(rng, env)
        env.step(a)
        obs = twin.step(a)[0]
        for i, slot in enumerate(env.slots):
            s = twin.state(i)
            bids, asks = dict(s["bids"]), dict(s["asks"])
            bid, ask = max(bids), min(asks)
            tape = tapes.get(slot, [])
            flow = sum(q if side == pysim.BUY else -q for side, q, _ in tape)
            got = sum({pysim._AGENT_BID: q, pysim._AGENT_ASK: -q}.get(maker, 0) for _, q, maker in tape)
            move, mids[i] = mid(s) - mids[i], mid(s)
            flow_avg[i] = 0.75 * flow_avg[i] + 0.25 * flow
            move_avg[i] = 0.75 * move_avg[i] + 0.25 * move
            inventory[i] += got
            near_b, near_a = (sum(side.get(p, 0) for p in ps) for side, ps in (
                (bids, range(bid - 2, bid + 1)), (asks, range(ask, ask + 3))))
            want = [inventory[i] / 10, 1 - t / 200, (ask - bid) / 4, (bids[bid] - asks[ask]) / (bids[bid] + asks[ask]),
                    (near_b - near_a) / (near_b + near_a), bids[bid] / 10, asks[ask] / 10, flow / 10, flow_avg[i] / 10,
                    move / 2, move_avg[i], got / 2]
            assert np.allclose(obs[i], want, atol=1e-6)


def test_book_fair_value_variance():
    """News comes at news_rate a step and jumps are uniform, so the fair value's variance grows at a known rate."""
    n, steps = 4000, 150
    env = sim.BookEnv(n, n_threads=4, seed=17)
    env.reset()
    start = np.array([env.state(i)["fair"] for i in range(n)])
    for _ in range(steps):
        env.step(constant(env, 5, 5))
    moved = np.array([env.state(i)["fair"] for i in range(n)]) - start
    c = env.config
    var = c.news_rate * steps * (c.news_size**2 / 3)
    assert abs(moved.mean()) < 5 * math.sqrt(var / n)
    assert abs(moved.var() / var - 1) < 0.01 + 5 * math.sqrt(2.1 / n)  # jumps are on a grid of 1/256, hence the 0.01


def fixed_policy_return(quote, seed=11, n=2048):
    env = sim.BookEnv(n, n_threads=4, seed=seed)
    obs = env.reset()
    total = np.zeros(n)
    for _ in range(env.horizon):
        obs, reward, _ = env.step(np.stack(quote(obs[:, 0]), 1).astype(np.int32))
        total += reward
    return total.mean(), total.std() / math.sqrt(n)


def test_book_is_a_sensible_problem():
    """Leaning against inventory clearly beats always quoting the best price, which beats wider quotes and none."""
    def both(a):
        return lambda q: (np.full(len(q), a), np.full(len(q), a))

    lean, se = fixed_policy_return(lambda q: (np.rint(np.clip(2 * q, 0, 5)), np.rint(np.clip(-2 * q, 0, 5))))
    touch, one, four, none = (fixed_policy_return(both(a))[0] for a in (0, 1, 4, 5))
    assert none == 0
    assert lean > touch + 10 * se
    assert touch > 2 * one > 4 * four


# ---- episodes, buffers and bad arguments ----

@pytest.mark.parametrize("module", [sim, pysim])
@pytest.mark.parametrize("name", ENVS)
def test_episode_end(module, name):
    env = getattr(module, name)(5, seed=1, T=9)
    assert (env.n, env.horizon) == (5, 9)
    first = np.array(env.reset())
    assert first.shape == (5, env.obs_dim) and first.dtype == np.float32
    starts = [first]
    for t in range(1, 28):
        obs, reward, done = env.step(constant(env, 0, 0))
        assert reward.shape == done.shape == (5,) and reward.dtype == np.float32 and done.dtype == np.uint8
        assert (done == (t % 9 == 0)).all()
        time_left = obs[:, 1]
        assert np.allclose(time_left, 1 - (t % 9) / 9)
        if done.any():
            assert (obs[:, 0] == 0).all()
            if name == "BookEnv":
                assert (obs[:, 7:] == 0).all()  # nothing carried over from the last episode
            starts.append(np.array(obs))
    if name == "BookEnv":
        assert not np.array_equal(starts[0], starts[1])  # a new book each time
    env.step(constant(env, 0, 0))
    assert (env.reset()[:, :2] == [0, 1]).all()  # reset in mid-episode


@pytest.mark.parametrize("name", ENVS)
def test_buffers_are_shared_not_copied(name):
    env = getattr(sim, name)(33)
    obs = env.reset()
    out = env.step(constant(env, 0, 0))
    again = env.step(constant(env, 0, 0))
    assert out[0] is obs and all(a is b for a, b in zip(out, again))
    for x in out:
        assert x.flags.c_contiguous and not x.flags.owndata
        t = torch.from_numpy(x)
        assert t.data_ptr() == x.ctypes.data
    before = obs.copy()
    del env, out, again, x, t
    gc.collect()
    assert np.array_equal(obs, before)  # the view keeps the memory alive


def test_torch_actions_work():
    a, b = sim.ToyEnv(7, seed=1), sim.ToyEnv(7, seed=1)
    a.reset(), b.reset()
    act = torch.randint(0, 21, (7, 2), dtype=torch.int32)
    for x, y in zip(a.step(act.numpy()), b.step(act)):
        assert np.array_equal(x, y)


@pytest.mark.parametrize("module", [sim, pysim])
@pytest.mark.parametrize("name", ENVS)
def test_bad_arguments(module, name):
    make = getattr(module, name)
    for bad in (dict(n=0), dict(n=-3), dict(n=4, n_threads=0), dict(n=4, T=0), dict(n=4, phi=math.nan), dict(n=4, phi=-1.0)):
        with pytest.raises(ValueError):
            make(**bad)
    for bad in (dict(seed=-1), dict(first_slot=-1), dict(seed=2**64)):
        with pytest.raises((ValueError, TypeError)):
            make(4, **bad)
    with pytest.raises(TypeError):
        make(4, no_such_parameter=1)

    env, twin = make(4, seed=1), make(4, seed=1)
    with pytest.raises(RuntimeError):
        env.step(constant(env, 0, 0))
    env.reset(), twin.reset()
    good = constant(env, 0, 0)
    for bad in (good.astype(np.int64), good.astype(np.float32), good[:3], good[:, :1], good[0], None):
        with pytest.raises((TypeError, ValueError)):
            env.step(bad)
    for value in (-1, env.n_actions, 2**31 - 1, -2**31):
        bad = good.copy()
        bad[3, 1] = value
        with pytest.raises(ValueError):
            env.step(bad)
    for x, y in zip(env.step(good), twin.step(good)):
        assert np.array_equal(x, y)  # the refused calls changed nothing


@pytest.mark.parametrize("config", [dict(size=11), dict(size=0), dict(n_actions=1), dict(cancel_rate=0.0),
                                    dict(noise_rate=-1.0), dict(news_rate=math.inf), dict(half_spread=100.0),
                                    dict(depth_decay=1.5), dict(limit_size=0)])
def test_bad_book_config(config):
    for make in (sim.BookEnv, pysim.BookEnv):
        with pytest.raises(ValueError):
            make(4, **config)
    native = _sim.BookConfig()
    for name, value in config.items():
        setattr(native, name, value)
    with pytest.raises(ValueError):  # the C++ side checks for itself
        _sim.BookSim(4, 1, 0, 0, native)


def test_other_threads_run_during_a_step_and_cannot_share_the_simulator():
    env = sim.BookEnv(20_000)
    env.reset()
    act = constant(env, 0, 0)

    def work():
        for _ in range(20):
            try:
                env.native.step(act)
            except RuntimeError:  # the other thread was in reset()
                pass

    worker = threading.Thread(target=work)
    refused = 0
    worker.start()
    while worker.is_alive():
        try:
            env.native.reset()  # only gets here while the worker has let go of the GIL
        except RuntimeError:
            refused += 1
    worker.join()
    assert refused > 100
