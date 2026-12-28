"""Multi-process benchmarks. Run alone on the machine: every part uses up to 4 cores.

(a) reduce:   time of one all-reduce by buffer size and number of ranks, our ring against PyTorch's Gloo.
(b) scaling:  PPO on 1, 2 and 4 processes with the same total work, and where the time went.
(c) gradient: the gradient of one fixed batch, shared by K ranks, against one process.
(d) compute:  the same small matrix product on 1, 2 and 4 processes at once, with no communication. It shows how much of
              a scaling loss in (b) comes from the shared hardware and not from the all-reduce.

    .venv/bin/python bench/bench_dist.py --out results/bench_dist.json      # the full version, minutes
    .venv/bin/python bench/bench_dist.py --smoke                            # seconds, numbers mean little
"""
import argparse
from dataclasses import asdict
import datetime
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
from exrl.launch import launch  # noqa: E402
from exrl.ppo import Config, batch_gradient, fixed_batch  # noqa: E402
from exrl.policy import Policy  # noqa: E402
from exrl.trace import breakdown, per_iteration, table  # noqa: E402
import train_dist  # noqa: E402


def spread(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "runs": len(values)}


# ---- (a) all-reduce ----

def time_reduce(ctx, sizes, runs, target):
    """{reducer: {bytes: [seconds per all-reduce, one per run]}} as seen by this rank."""
    reducers = {"ring": ctx.ring(), "gloo": ctx.gloo()}
    names = list(reducers)
    out = {name: {} for name in names}
    for size in sizes:
        x = torch.zeros(size // 4)  # zeros stay zeros however often they are summed: no overflow, the same work
        # One count for both, from a warm-up of both, agreed between the ranks. It also touches all the memory.
        slowest = 0.0
        for name in names:
            for _ in range(2):
                start = time.perf_counter()
                for _ in range(5):
                    reducers[name].sum_(x)
                spent = (time.perf_counter() - start) / 5
            slowest = max(slowest, spent)
        agreed = torch.tensor([slowest])
        reducers["ring"].sum_(agreed)
        repeat = min(max(1, int(target / (float(agreed[0]) / ctx.world))), 20_000)
        for run in range(runs):
            for name in names if run % 2 else names[::-1]:  # alternate, so drift hits both
                reducer = reducers[name]
                for _ in range(max(1, repeat // 10)):
                    reducer.sum_(x)
                reducer.barrier()
                start = time.perf_counter()
                for _ in range(repeat):
                    reducer.sum_(x)
                out[name].setdefault(size, []).append((time.perf_counter() - start) / repeat)
    for reducer in reducers.values():
        reducer.barrier()
        reducer.close()
    return out


def bench_reduce(worlds, sizes, runs, target):
    rows = []
    for world in worlds:
        ranks = launch(time_reduce, world, sizes, runs, target, reducers=2)
        for size in sizes:
            row = {"world": world, "bytes": size}
            for name in ("ring", "gloo"):
                seconds = [max(r[name][size][i] for r in ranks) for i in range(runs)]  # the slowest rank counts
                row[name] = {"seconds": spread(seconds), "megabytes_per_second": size / 1e6 / statistics.median(seconds)}
            row["gloo_time_over_ring_time"] = row["gloo"]["seconds"]["median"] / row["ring"]["seconds"]["median"]
            rows.append(row)
            print(f"{world} ranks {size:>10,} B   ring {1e6 * row['ring']['seconds']['median']:>10.1f} us "
                  f"{row['ring']['megabytes_per_second']:>7.0f} MB/s   gloo {1e6 * row['gloo']['seconds']['median']:>10.1f} us "
                  f"{row['gloo']['megabytes_per_second']:>7.0f} MB/s   gloo/ring {row['gloo_time_over_ring_time']:.2f}")
    return rows


# ---- (b) training ----

def bench_scaling(worlds, env, slots, cfg, runs, skip):
    """Same slots, steps and updates for every number of processes. Samples per second without the first iterations."""
    plans = [(w, "ring") for w in worlds] + [(w, "gloo") for w in worlds if w > 1]
    seen = {plan: [] for plan in plans}
    for run in range(runs):
        for plan in plans if run % 2 == 0 else plans[::-1]:
            _, datas = train_dist.run(plan[0], slots, cfg, env, plan[1])
            rows, records = breakdown(datas, skip), per_iteration(datas)
            samples = records[-1]["samples"] - records[skip - 1]["samples"]
            seen[plan].append((samples / max(r["wall"] for r in rows), rows, records))
    base = statistics.median(rate for rate, _, _ in seen[plans[0]])
    out = []
    for (world, reducer), results in seen.items():
        rates = [rate for rate, _, _ in results]
        middle = sorted(results, key=lambda r: r[0])[len(results) // 2]  # the breakdown of the median run
        speedup = statistics.median(rates) / base
        out.append({"env": env, "world": world, "reducer": reducer if world > 1 else "none", "samples_per_second": spread(rates),
                    "speedup": speedup, "efficiency": speedup / world, "breakdown": middle[1], "iterations": middle[2]})
        print(f"\n{env}, {world} process(es), {out[-1]['reducer']}: {statistics.median(rates):,.0f} samples/s, "
              f"speedup {speedup:.2f}\n{table(middle[1])}")
    return out


# ---- (c) gradients ----

def shared_gradient(ctx, n, hidden, kind):
    reducer = getattr(ctx, kind)()
    batch = fixed_batch(n, 16, 8)
    first, count = train_dist.share(n, ctx.rank, ctx.world)
    grad = batch_gradient(Policy(16, 8, hidden), batch.take(torch.arange(first, first + count)), reducer=reducer).numpy()
    reducer.barrier()
    reducer.close()
    return grad


def bench_gradient(worlds, n, hidden=(64, 64)):
    alone = batch_gradient(Policy(16, 8, hidden), fixed_batch(n, 16, 8)).numpy().astype(np.float64)
    rows = []
    for world in worlds:
        for kind in ("ring", "gloo"):
            grads = launch(shared_gradient, world, n, hidden, kind)
            gap = np.abs(grads[0] - alone)
            nonzero = alone != 0
            rows.append({"world": world, "reducer": kind, "samples": n, "parameters": len(alone),
                         "same_bits_on_all_ranks": all(g.tobytes() == grads[0].tobytes() for g in grads),
                         "max_absolute": float(gap.max()), "largest_gradient_entry": float(np.abs(alone).max()),
                         "max_relative_per_entry": float((gap[nonzero] / np.abs(alone[nonzero])).max()),
                         "relative_l2": float(np.linalg.norm(gap) / np.linalg.norm(alone))})
            r = rows[-1]
            print(f"gradient on {world} ranks, {kind}: max absolute {r['max_absolute']:.1e} (largest entry "
                  f"{r['largest_gradient_entry']:.1e}), max relative {r['max_relative_per_entry']:.1e}, "
                  f"L2 {r['relative_l2']:.1e}")
    return rows


# ---- (d) does plain compute scale? ----

def time_product(ctx, batch, repeat, runs):
    a, b = torch.randn(batch, 64), torch.randn(64, 64)
    out = torch.empty(batch, 64)
    reducer = ctx.ring()
    seconds = []
    for run in range(runs + 1):
        reducer.barrier()
        start = time.perf_counter()
        for _ in range(repeat):
            torch.mm(a, b, out=out)
        seconds.append((time.perf_counter() - start) / repeat)
    reducer.barrier()
    return seconds[1:]


def bench_compute(worlds, runs, repeat, batch=1024):
    rows = []
    for world in worlds:
        ranks = launch(time_product, world, batch, repeat, runs)
        rows.append({"world": world, "product": f"{batch}x64 by 64x64, float32",
                     "seconds": spread([statistics.mean(r[i] for r in ranks) for i in range(runs)])})
        rows[-1]["slowdown"] = rows[-1]["seconds"]["median"] / rows[0]["seconds"]["median"]
        print(f"matrix product on {world} process(es) at once: {1e6 * rows[-1]['seconds']['median']:.1f} us each, "
              f"{rows[-1]['slowdown']:.2f} times the time alone")
    return rows


def machine():
    def ask(name):
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    return {"cpu": ask("machdep.cpu.brand_string") or platform.processor(), "cores": os.cpu_count(),
            "fast_cores": ask("hw.perflevel0.physicalcpu"), "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "load_before": os.getloadavg()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="a quick run of everything, for checking that it works")
    p.add_argument("--out", help="JSON file (default results/bench_dist.json, with --smoke none)")
    p.add_argument("--only", choices=["reduce", "scaling", "gradient", "compute"])
    a = p.parse_args()
    out = a.out or (None if a.smoke else str(ROOT / "results" / "bench_dist.json"))
    result = {"smoke": a.smoke, "date": datetime.datetime.now().isoformat(timespec="seconds"), "machine": machine()}
    kb, mb = 1 << 10, 1 << 20
    if a.smoke:
        reduce = dict(worlds=[2, 4], sizes=[kb, 64 * kb, 4 * mb], runs=3, target=0.02)
        scaling = dict(worlds=[1, 2, 4], slots=128, cfg=Config(iterations=3, steps=40), runs=1, skip=1)
        envs, gradient = ["book"], dict(worlds=[2, 4], n=2048)
        compute = dict(worlds=[1, 4], runs=3, repeat=500)
    else:
        reduce = dict(worlds=[2, 3, 4], sizes=[kb * 4**i for i in range(9)], runs=15, target=0.2)
        scaling = dict(worlds=[1, 2, 4], slots=2048, cfg=Config(iterations=8), runs=5, skip=2)
        envs, gradient = ["book", "toy"], dict(worlds=[2, 3, 4], n=65_536)
        compute = dict(worlds=[1, 2, 3, 4], runs=9, repeat=20_000)
    result["settings"] = {"reduce": reduce, "scaling": {**scaling, "cfg": asdict(scaling["cfg"]), "envs": envs},
                          "gradient": gradient, "compute": compute, "threads_per_process": 1}
    if a.only in (None, "reduce"):
        result["reduce"] = bench_reduce(**reduce)
    if a.only in (None, "scaling"):
        result["scaling"] = [row for env in envs for row in bench_scaling(env=env, **scaling)]
    if a.only in (None, "gradient"):
        result["gradient"] = bench_gradient(**gradient)
    if a.only in (None, "compute"):
        result["compute"] = bench_compute(**compute)
    if out:
        pathlib.Path(out).write_text(json.dumps(result, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
