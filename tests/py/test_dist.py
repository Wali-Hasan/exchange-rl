"""The launcher, the tracer, and training on K processes against one."""
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import train_dist  # noqa: E402
from exrl import ppo, trace  # noqa: E402
from exrl.launch import LaunchError, launch  # noqa: E402
from exrl.policy import Policy  # noqa: E402


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def gone(pids, seconds=5):
    end = time.monotonic() + seconds
    while any(map(alive, pids)) and time.monotonic() < end:
        time.sleep(0.02)
    return not any(map(alive, pids))


# ---- launcher ----

def echo(ctx, x):
    return ctx.rank, ctx.world, x, torch.get_num_threads(), os.getpid(), torch.full((3,), float(ctx.rank))


def test_results_in_rank_order():
    out = launch(echo, 3, "hi", timeout=60)
    assert [o[:4] for o in out] == [(r, 3, "hi", 1) for r in range(3)]
    assert float(out[2][5][0]) == 2.0
    assert gone([o[4] for o in out], 0.1)


def one_fails(ctx, folder):
    (folder / str(ctx.rank)).write_text(str(os.getpid()))
    reducer = ctx.ring(60)
    reducer.barrier()
    if ctx.rank == 1:
        raise ValueError("the real reason")
    while True:
        reducer.barrier()


def test_a_failure_stops_everyone_and_names_the_cause(tmp_path):
    start = time.monotonic()
    with pytest.raises(LaunchError) as e:
        launch(one_fails, 3, tmp_path, timeout=60)
    assert time.monotonic() - start < 20
    assert e.value.rank == 1
    assert "the real reason" in str(e.value) and "in one_fails" in str(e.value)
    assert gone([int(p.read_text()) for p in tmp_path.iterdir()], 0.1)


def sleeper(ctx, folder):
    (folder / f"{ctx.rank}.tmp").write_text(str(os.getpid()))
    os.rename(folder / f"{ctx.rank}.tmp", folder / str(ctx.rank))
    time.sleep(100)


def test_timeout(tmp_path):
    with pytest.raises(TimeoutError):
        launch(sleeper, 2, tmp_path, timeout=4)
    assert gone([int(p.read_text()) for p in tmp_path.iterdir()], 0.1)


@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGINT])
def test_no_orphans_when_the_launcher_dies(tmp_path, how):
    code = (f"import sys, pathlib; sys.path[:0] = [{str(ROOT / 'python')!r}, {str(ROOT / 'tests' / 'py')!r}]\n"
            "from exrl.launch import launch; import test_dist\n"
            f"if __name__ == '__main__': launch(test_dist.sleeper, 2, pathlib.Path({str(tmp_path)!r}))\n")
    script = tmp_path / "main.py"
    script.write_text(code)
    p = subprocess.Popen([sys.executable, script], stderr=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 40
        while not all((tmp_path / str(r)).exists() for r in range(2)):
            assert time.monotonic() < end and p.poll() is None
            time.sleep(0.05)
        pids = [int((tmp_path / str(r)).read_text()) for r in range(2)]
        p.send_signal(how)
        p.wait(10)
        assert gone(pids)
    finally:
        p.kill()


# ---- tracer ----

def clock(ctx):
    return time.perf_counter_ns()


def test_processes_share_one_clock():
    before = time.perf_counter_ns()
    inside = launch(clock, 2, timeout=60)
    after = time.perf_counter_ns()
    assert all(before < t < after for t in inside)


def made_up(rank, late):
    """One iteration: 100 ns of forward, then a sum that ends at 1000 on both ranks. Rank `late` starts it later."""
    begin = 400 if late else 200
    return {"rank": rank, "start": 0, "end": 1100, "sums": [(begin, 1000, 64)],
            "spans": [("forward", 50, 150), ("all-reduce", begin - 10, 1010)],
            "iterations": [(1100, {"iteration": 0, "samples": 5, "episode_reward": 1.0})]}


def test_breakdown_on_a_known_case():
    a, b = trace.breakdown([made_up(0, False), made_up(1, True)])
    ns = lambda row: {k: round(v * 1e9) for k, v in row.items() if k != "rank"}
    assert ns(a) == {"wall": 1100, "forward": 100, trace.PACK: 20, trace.WAIT: 200, trace.MOVE: 600, "other": 180}
    assert ns(b) == {"wall": 1100, "forward": 100, trace.PACK: 20, trace.WAIT: 0, trace.MOVE: 600, "other": 380}
    record, = trace.per_iteration([made_up(0, False), made_up(1, True)])
    assert record["wait_seconds"] == pytest.approx(100e-9) and record["move_seconds"] == pytest.approx(600e-9)


def slow_rank(ctx):
    reducer = ctx.ring(30)
    reducer.barrier()
    tracer = trace.Tracer(ctx.rank)
    traced = tracer.wrap(reducer)
    for _ in range(5):
        if ctx.rank == 1:
            with tracer.span("forward"):
                time.sleep(0.05)
        with tracer.span("all-reduce"):
            traced.sum_(torch.ones(1000))
    data = tracer.data()
    reducer.barrier()
    return data


def test_waiting_is_put_on_the_ranks_that_waited():
    rows = trace.breakdown(launch(slow_rank, 3, timeout=60))
    assert rows[1][trace.WAIT] < 0.02
    for r in (0, 2):
        assert rows[r][trace.WAIT] > 0.2
    for row in rows:
        assert row[trace.MOVE] < 0.1
        assert sum(v for k, v in row.items() if k not in ("rank", "wall")) == pytest.approx(row["wall"])


def test_span_overhead():
    tracer = trace.Tracer()
    best = 1.0
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(10_000):
            with tracer.span("x"):
                pass
        best = min(best, (time.perf_counter() - start) / 10_000)
    assert best < 5e-6


# ---- training ----

CFG = ppo.Config(iterations=3, steps=20, epochs=2, minibatches=4, hidden=(32, 32))


@pytest.fixture(scope="module")
def alone():
    return {env: train_dist.run(1, 24, CFG, env) for env in ("numpy", "toy", "book")}


@pytest.mark.parametrize("env,world,reducer", [("numpy", 2, "ring"), ("numpy", 3, "gloo"), ("toy", 4, "ring"),
                                               ("book", 3, "ring"), ("numpy", 5, "ring")])
def test_k_ranks_train_like_one_process(alone, env, world, reducer):
    """24 updates. run() itself checks that all ranks end with the same bits."""
    one, one_data = alone[env]
    many, many_data = train_dist.run(world, 24, CFG, env, reducer)
    e = train_dist.make_env(env, 1, 0, 0, {})
    start = Policy(e.obs_dim, e.n_actions, CFG.hidden, CFG.seed).flat.numpy()
    assert np.abs(one - start).max() > 1e-3  # training did move them
    # Stated tolerance: 2e-6 absolute, on weights up to 0.9. Seen: 5e-8 to 7e-8, one unit in the last place.
    assert np.abs(many - one).max() < 2e-6
    for (_, a), (_, b) in zip(one_data[0]["iterations"], many_data[0]["iterations"]):
        assert a["episode_reward"] == pytest.approx(b["episode_reward"], rel=1e-5)
        assert a["samples"] == b["samples"]


def test_trace_file(tmp_path):
    _, datas = train_dist.run(2, 8, CFG, "numpy")
    path = tmp_path / "trace.json"
    trace.write_chrome(path, datas)
    events = json.loads(path.read_text())["traceEvents"]
    rows = {e["tid"]: e["args"]["name"] for e in events if e["name"] == "thread_name"}
    assert rows == {0: "rank 0", 1: "rank 1"}
    spans = [e for e in events if e["ph"] == "X"]
    assert set(ppo.PHASES) | {"move bytes"} <= {e["name"] for e in spans}
    for tid in rows:  # on one row, spans must nest or be apart, or the viewer draws nonsense
        stack = []
        for e in sorted((e for e in spans if e["tid"] == tid), key=lambda e: (e["ts"], -e["dur"])):
            assert e["ts"] >= 0 and e["dur"] >= 0
            while stack and stack[-1] <= e["ts"] + 1e-3:
                stack.pop()
            assert not stack or e["ts"] + e["dur"] <= stack[-1] + 1e-3
            stack.append(e["ts"] + e["dur"])
    records = trace.per_iteration(datas)
    assert len(records) == 3 and all(r["seconds"] > 0 and np.isfinite(r["episode_reward"]) for r in records)
    for row in trace.breakdown(datas, skip=1):
        assert all(v >= 0 for v in row.values())
        assert row["other"] < 0.3 * row["wall"]
    assert "rank 1" in trace.table(trace.breakdown(datas))


def test_shares_cover_all_slots():
    for slots in (4, 10, 1024):
        for world in (1, 3, 4):
            parts = [train_dist.share(slots, r, world) for r in range(world)]
            assert parts[0][0] == 0 and sum(n for _, n in parts) == slots
            assert all(a + n == b for (a, n), (b, _) in zip(parts, parts[1:]))
