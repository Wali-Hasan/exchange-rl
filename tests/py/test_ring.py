"""The ring all-reduce and its Python wrapper: sums, equal bits, big buffers, failures. Real processes throughout."""
import os
import signal
import time

import numpy as np
import pytest
import torch

from exrl.launch import LaunchError, launch
from exrl.ring import RingError, RingPeerLost, RingReducer, RingTimeout


def data(rank, n, kind):
    rng = np.random.default_rng([rank, n])
    if kind == "normal":
        return rng.standard_normal(n).astype(np.float32)
    if kind == "wide":  # magnitudes from 1e-30 to 1e30: every order of adding gives other bits
        return (rng.standard_normal(n) * 10.0 ** rng.integers(-30, 31, n)).astype(np.float32)
    if kind == "cancel":  # big terms that nearly cancel
        x = np.random.default_rng(n).standard_normal(n).astype(np.float32) * 1e7
        return (x if rank % 2 else -x) + rng.standard_normal(n).astype(np.float32)
    x = rng.choice(np.array([0.0, -0.0, 1e-45, -1e-40, 3e38, np.inf, -np.inf, np.nan], np.float32), n)
    return x.astype(np.float32)  # "special"


def sum_many(ctx, cases):
    return [sum_with(reducer, cases) for reducer in (ctx.ring(30), ctx.gloo(30))]


def sum_with(reducer, cases):
    out = []
    for n, kind in cases:
        t = torch.from_numpy(data(reducer.rank, n, kind))
        assert reducer.sum_(t) is t
        out.append(t.numpy().copy())
    reducer.barrier()
    reducer.close()
    return out


@pytest.mark.parametrize("world", [1, 2, 3, 4, 5])
def test_sums(world):
    lengths = [0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 63, 1000, 65_537, 300_001] if world < 5 else [1, 4, 5, 6, 1003]
    cases = [(n, kind) for n in lengths for kind in ("normal", "wide", "cancel", "special")]
    by_rank = launch(sum_many, world, cases, reducers=2, timeout=100)
    for which in range(2):  # ours, then Gloo, held to the same standard
        for i, (n, kind) in enumerate(cases):
            got = [by_rank[r][which][i] for r in range(world)]
            assert all(g.tobytes() == got[0].tobytes() for g in got), (n, kind)
            check_sum(got[0], np.stack([data(r, n, kind) for r in range(world)]).astype(np.float64), (n, kind))


def check_sum(got, parts, case):
    with np.errstate(invalid="ignore"):
        want = parts.sum(0)
    size = np.where(np.isfinite(parts), np.abs(parts), 0).sum(0)
    certain = size < 3.4e38  # otherwise a partial sum may overflow, depending on the order: 3e38 + 3e38 - inf
    np.testing.assert_array_equal(np.isfinite(got[certain]), np.isfinite(want[certain]))
    odd = certain & ~np.isfinite(want)
    np.testing.assert_array_equal(got[odd], want[odd])  # NaN, inf and -inf in the right places
    fine = certain & np.isfinite(want)
    # Each of the world - 1 additions is off by at most half a unit in the last place of a partial sum.
    limit = (len(parts) - 1) * 2.0**-24 * size[fine] * 1.01 + 1e-44
    assert np.all(np.abs(got[fine] - want[fine]) <= limit), case


def big(ctx, n):
    reducer = ctx.ring(30)
    t = torch.full((n,), float(ctx.rank + 1))
    t[-1] = 0.5
    reducer.sum_(t)
    ok = bool((t[:-1] == sum(range(1, ctx.world + 1))).all()) and float(t[-1]) == 0.5 * ctx.world
    return ok, reducer.stats()


@pytest.mark.parametrize("world", [2, 3])
def test_64_megabytes(world):
    n = 16 << 20
    for ok, stats in launch(big, world, n, timeout=60):
        assert ok
        assert stats["ops"] == 1
        assert 0 <= stats["blocked_ns"] <= stats["total_ns"]
        assert abs(stats["bytes_sent"] - 4 * n * 2 * (world - 1) / world) < 64  # what a ring has to send


def many(ctx, rounds):
    reducer, digest = ctx.ring(30), 0.0
    rng = np.random.default_rng(0)  # the same lengths on every rank
    for i in range(rounds):
        t = torch.full((int(rng.integers(1, 300)),), float(i % 7 + ctx.rank))
        reducer.sum_(t)
        assert (t == ctx.world * (i % 7) + sum(range(ctx.world))).all()
        digest += float(t[0])
    return digest


def test_repeated_use():
    assert len(set(launch(many, 4, 3000, timeout=60))) == 1


def test_bad_tensors_are_refused():
    reducer = RingReducer(0, 1, 0)
    for t in (torch.zeros(3, dtype=torch.float64), torch.zeros(4, 4).t(), torch.zeros(8)[::2]):
        with pytest.raises(TypeError, match="contiguous float32"):
            reducer.sum_(t)
    x = torch.ones(2, 3, requires_grad=True)
    assert reducer.sum_(x) is x
    reducer.close()
    with pytest.raises(RingError, match="closed"):
        reducer.barrier()


# ---- failures: always an exception, soon, never a hang ----

def survivor(ctx, how):
    """Rank 1 goes away while the others are inside sums. They return what they caught and how long after."""
    reducer = ctx.ring(3 if how == "stop" else 60)
    t = torch.ones(4 << 20)
    reducer.sum_(t)
    if ctx.rank == 1:
        reducer.barrier()
        # Leave in the middle of a transfer: start the sum in a thread and go while it runs.
        import threading
        threading.Thread(target=lambda: [reducer.sum_(t) for _ in range(10_000)], daemon=True).start()
        time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGSTOP if how == "stop" else signal.SIGKILL)
    reducer.barrier()
    try:
        for _ in range(10_000):
            reducer.sum_(t)
    except RingError as e:
        kind, text = type(e), str(e)
        with pytest.raises(RingError, match="broken"):
            reducer.sum_(t)
        return kind.__name__, text, time.perf_counter()
    return "no error", "", 0.0


def lose_a_peer(ctx, how, results):
    out = survivor(ctx, how)
    (results / f"{ctx.rank}").write_text(f"{out[0]}\n{out[1]}")
    return out


@pytest.mark.parametrize("how", ["kill", "stop"])
def test_every_survivor_raises(tmp_path, how):
    start = time.monotonic()
    with pytest.raises(LaunchError if how == "kill" else TimeoutError) as e:
        launch(lose_a_peer, 4, how, tmp_path, timeout=12)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0", "2", "3"]
    kinds = {p.read_text().split("\n")[0] for p in tmp_path.iterdir()}
    if how == "kill":
        assert e.value.rank == 1 and "SIGKILL" in str(e.value)
        assert kinds == {"RingPeerLost"} and time.monotonic() - start < 12
    else:  # stopped, not dead: found by the 3 s timeout, then passed around the ring
        assert "RingTimeout" in kinds and kinds <= {"RingTimeout", "RingPeerLost"}


def absent(ctx):
    if ctx.rank == 2:
        time.sleep(4)
        return None
    start = time.monotonic()
    with pytest.raises((RingTimeout, RingPeerLost)) as e:
        ctx.ring(1.0)
    return str(e.value), time.monotonic() - start


def test_a_rank_that_never_starts():
    r0, r1, _ = launch(absent, 3, timeout=60)
    assert "never heard from rank 2" in r0[0]
    assert "never connected" in r1[0] or "rank 0" in r1[0]
    assert r0[1] < 2.5 and r1[1] < 3.5


def test_nobody_answers():
    start = time.monotonic()
    with pytest.raises(RingTimeout, match="nothing answers for rank 0"):
        RingReducer(1, 2, 1, timeout=0.3)  # port 1: nothing listens there
    assert time.monotonic() - start < 2


def lengths_differ(ctx):
    with pytest.raises(RingError) as e:
        ctx.ring(20).sum_(torch.ones(10 + ctx.rank))
    return str(e.value)


def test_different_lengths():
    assert any("sizes differ" in text for text in launch(lengths_differ, 3, timeout=60))
