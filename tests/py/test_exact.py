"""The exact solution against independent calculations, and the numpy environment against the exact solution."""
import itertools

import numpy as np
import pytest

from exrl import exact
from exrl.exact import ToyParams
from exrl.numpy_toy import NumpyToyEnv

P = ToyParams()
SMALL = ToyParams(T=12, Q=2, n_actions=7, d=0.3, dt=0.5, phi=0.1)


def tree_value(choice, p, t=0, q=0):
    """Value of a deterministic policy by walking every outcome. Written from the spec, shares no code with exact.py."""
    if t == p.T:
        return 0.0
    bid, ask = choice(t, q)
    db, da = bid * p.d, ask * p.d
    fb = 0.0 if q == p.Q else 1 - np.exp(-p.A * np.exp(-p.k * db) * p.dt)
    fa = 0.0 if q == -p.Q else 1 - np.exp(-p.A * np.exp(-p.k * da) * p.dt)
    total = -p.phi * q * q * p.dt
    for nb, na in itertools.product((0, 1), (0, 1)):
        prob = (fb if nb else 1 - fb) * (fa if na else 1 - fa)
        if prob > 0:
            total += prob * (db * nb + da * na + tree_value(choice, p, t + 1, q + nb - na))
    return total


def simulate(probs, p, n, seed):
    """Mean and standard error of the episode reward of a probability table, in the numpy environment."""
    env, rng = NumpyToyEnv(n, seed=seed, params=p), np.random.default_rng(seed + 1)
    env.reset()
    cdf, total = probs.cumsum(-1), np.zeros(n)
    for t in range(p.T):
        u = rng.random((n, 2, 1))
        action = np.minimum((cdf[t, env.q + p.Q] <= u).sum(-1), p.n_actions - 1)
        total += env.step(action)[1]
    return total.mean(), total.std() / np.sqrt(n)


def random_table(p, rng):
    return rng.dirichlet(np.full(p.n_actions, 0.3), (p.T, 2 * p.Q + 1, 2))


def test_optimum_beats_every_policy_of_a_tiny_case_and_equals_the_best():
    p = ToyParams(T=2, Q=1, n_actions=3, d=0.4, dt=0.8, phi=0.3)
    pairs = list(itertools.product(range(3), repeat=2))
    states = [(0, 0), (1, -1), (1, 0), (1, 1)]  # all the states reachable from q = 0
    best = max(tree_value(lambda t, q: rule[t, q], p)
               for rule in (dict(zip(states, c)) for c in itertools.product(pairs, repeat=4)))
    assert exact.solve(p)[0][0, p.Q] == pytest.approx(best, abs=1e-12)


def test_evaluation_matches_walking_every_outcome():
    p = ToyParams(T=5, Q=2, n_actions=4, d=0.3, dt=0.7)
    act = np.random.default_rng(0).integers(0, 4, (p.T, 5, 2))
    want = tree_value(lambda t, q: act[t, q + p.Q], p)
    assert exact.start_value(exact.evaluate(exact.one_hot(act, p), p), p) == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("p", [P, SMALL])
def test_evaluating_the_optimal_policy_returns_the_optimal_values(p):
    V, best = exact.solve(p)
    np.testing.assert_allclose(exact.evaluate(exact.one_hot(best, p), p), V, atol=1e-12)
    assert exact.score(exact.one_hot(best, p), p) == pytest.approx(1.0, abs=1e-12)


def test_no_policy_scores_above_one():
    rng = np.random.default_rng(1)
    V, best = exact.solve(SMALL)
    for _ in range(200):
        table = random_table(SMALL, rng)
        assert (exact.evaluate(table, SMALL) <= V + 1e-12).all()
        near = 0.9 * exact.one_hot(best, SMALL) + 0.1 * table  # close to the optimum, where a bug would show
        assert exact.score(near, SMALL) <= 1 + 1e-12


def test_simulation_agrees_with_the_optimum():
    V, best = exact.solve(P)
    mean, err = simulate(exact.one_hot(best), P, 100_000, seed=5)
    assert err < 0.01 and abs(mean - V[0, P.Q]) < 4 * err


def test_simulation_agrees_with_the_evaluation_of_a_random_policy():
    table = random_table(SMALL, np.random.default_rng(2))
    mean, err = simulate(table, SMALL, 100_000, seed=6)
    assert abs(mean - exact.start_value(exact.evaluate(table, SMALL), SMALL)) < 4 * err


def test_solution_is_symmetric_and_edges_do_not_matter():
    V, _ = exact.solve(P)
    np.testing.assert_allclose(V, V[:, ::-1], atol=1e-12)


def test_evaluate_rejects_bad_tables():
    with pytest.raises(ValueError):
        exact.evaluate(np.ones((P.T, 11, 2, 21)))
    with pytest.raises(ValueError):
        exact.evaluate(np.ones((3, 11, 2, 21)) / 21)


def test_env_interface_and_episode_ends():
    p = ToyParams(T=4, Q=2)
    env = NumpyToyEnv(6, seed=1, params=p)
    obs = env.reset()
    assert obs.dtype == np.float32 and obs.shape == (6, 2)
    for step in range(1, 9):
        obs, reward, done = env.step(np.zeros((6, 2), np.int32))
        assert reward.dtype == np.float32 and done.dtype == np.uint8
        assert (done == (step % 4 == 0)).all()
        if step % 4 == 0:  # already the first observation of the next episode
            np.testing.assert_array_equal(obs, np.tile([0, 1], (6, 1)))


def test_split_envs_reproduce_one_env():
    rng = np.random.default_rng(3)
    whole = NumpyToyEnv(8, seed=9, params=SMALL)
    parts = [NumpyToyEnv(4, seed=9, first_slot=s, params=SMALL) for s in (0, 4)]
    np.testing.assert_array_equal(whole.reset(), np.concatenate([e.reset() for e in parts]))
    for _ in range(30):
        a = rng.integers(0, SMALL.n_actions, (8, 2))
        got = [e.step(a[i:i + 4]) for i, e in zip((0, 4), parts)]
        for x, *y in zip(whole.step(a), *got):
            np.testing.assert_array_equal(x, np.concatenate(y))


def test_cpp_environment_agrees_with_the_exact_solution():
    sim = pytest.importorskip("exrl.sim")
    n, (V, best) = 100_000, exact.solve(P)
    env, total = sim.ToyEnv(n, seed=5), np.zeros(n)
    obs = env.reset()
    for t in range(P.T):
        obs, reward, _ = env.step(best[t][np.rint(obs[:, 0] * P.Q).astype(int) + P.Q].astype(np.int32))
        total += reward
    assert abs(total.mean() - V[0, P.Q]) < 4 * total.std() / np.sqrt(n)
