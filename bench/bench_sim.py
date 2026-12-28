"""Simulator speed: environment steps per second by thread count, against plain Python doing the same work.

One step is one environment slot advanced once. A sample is a whole number of episodes, so the cost of starting new
episodes is in it. Before timing, every simulator runs the same actions and must give the same numbers, bit for bit.

    .venv/bin/python bench/bench_sim.py --out results/sim.json      # alone on the machine
    .venv/bin/python bench/bench_sim.py --smoke
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from exrl import pysim, sim  # noqa: E402

THREADS = (1, 2, 4, 6, 8, 10)


def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def machine():
    return {
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "fast_cores": sysctl("hw.perflevel0.physicalcpu"),
        "slow_cores": sysctl("hw.perflevel1.physicalcpu"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "load_average_at_start": os.getloadavg(),
    }


def action_sets(env, count=16):
    rng = np.random.default_rng(0)
    return list(rng.integers(0, env.n_actions, (count, env.n, 2)).astype(np.int32))


def check_same_work(envs, steps):
    acts = action_sets(envs[0])
    outs = [np.array(e.reset()) for e in envs]
    assert all(np.array_equal(outs[0], o) for o in outs)
    for t in range(steps):
        first, *rest = [[np.array(x) for x in e.step(acts[t % len(acts)])] for e in envs]
        assert all(np.array_equal(a, b) for other in rest for a, b in zip(first, other)), "simulators disagree"


def seconds(env, acts, episodes):
    env.reset()
    start = time.perf_counter()
    for t in range(episodes * env.horizon):
        env.step(acts[t % len(acts)])
    return time.perf_counter() - start


def summary(rates):
    return {"steps_per_second": statistics.median(rates), "min": min(rates), "max": max(rates), "samples": rates}


def measure(name, n, config, repeats, sample_seconds):
    native = {t: getattr(sim, name)(n, n_threads=t, **config) for t in THREADS}
    plain = getattr(pysim, name)(n, **config)
    check_same_work([*native.values(), plain], steps=5)
    acts = action_sets(plain)

    episodes = {}
    for t, env in native.items():  # this is also the warm-up
        episodes[t] = max(1, round(sample_seconds / (seconds(env, acts, 2) / 2)))
    rates = {t: [] for t in THREADS}
    for _ in range(repeats):  # thread counts take turns, so a slow moment does not hit just one of them
        for t, env in native.items():
            rates[t].append(episodes[t] * env.horizon * n / seconds(env, acts, episodes[t]))
    python = [env_steps / seconds(plain, acts, 1) for env_steps in [plain.horizon * n] * max(2, repeats // 2)]

    result = {"slots": n, "config": vars(plain.config), "python_1_thread": summary(python), "cpp": {}}
    base = result["python_1_thread"]["steps_per_second"]
    one = statistics.median(rates[1])
    print(f"{name}, {n} slots\n  plain Python {base:14,.0f} steps/s")
    for t in THREADS:
        s = summary(rates[t])
        s.update(threads_used=native[t].threads, episodes_per_sample=episodes[t],
                 times_python=s["steps_per_second"] / base, times_one_thread=s["steps_per_second"] / one)
        result["cpp"][str(t)] = s
        print(f"  C++ {t:2d} threads {s['steps_per_second']:12,.0f} steps/s   {s['times_python']:7.1f}x Python"
              f"   {s['times_one_thread']:5.2f}x one thread   (min {s['min']:,.0f}, max {s['max']:,.0f})")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="a few seconds, to see that it runs. Not a measurement")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = {"what": "one step = one environment slot advanced once", "smoke": args.smoke,
           "date": datetime.now().isoformat(timespec="seconds"), "machine": machine()}
    # Enough slots for all ten threads. 1024 books is a typical training batch.
    if args.smoke:
        out["toy"] = measure("ToyEnv", 40_960, {"T": 4}, 2, 0.01)
        out["book"] = measure("BookEnv", 320, {"T": 10}, 2, 0.01)
    else:
        out["toy"] = measure("ToyEnv", 65_536, {}, 9, 0.5)
        out["book"] = measure("BookEnv", 1024, {}, 9, 0.5)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
