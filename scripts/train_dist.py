"""Train the PPO agent on K processes, one torch thread each, and show where the time went.

    .venv/bin/python scripts/train_dist.py --world 4 --env book --slots 1024 --iterations 20 --trace trace.json

Every rank simulates its own share of the slots. All ranks compute the same update, so K changes the speed, not the result
(up to float32 rounding). --out writes the settings, the per-rank breakdown and one record per iteration.
"""
import argparse
from dataclasses import asdict
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from exrl.launch import launch  # noqa: E402
from exrl.trace import Tracer, breakdown, per_iteration, table, write_chrome  # noqa: E402


def share(slots, rank, world):
    """(first slot, number of slots) of a rank. Even when it divides, else off by one."""
    first = slots * rank // world
    return first, slots * (rank + 1) // world - first


def make_env(name, slots, first_slot, seed, options):
    if name == "numpy":  # no build needed
        from exrl.numpy_toy import NumpyToyEnv
        return NumpyToyEnv(slots, seed, first_slot)
    from exrl.sim import BookEnv, ToyEnv
    return {"toy": ToyEnv, "book": BookEnv}[name](slots, n_threads=1, seed=seed, first_slot=first_slot, **options)


def work(ctx, env_name, slots, cfg, reducer_name, env_options, timeout):
    """One rank. Returns the final parameters and the trace data."""
    from exrl import ppo
    from exrl.reducer import SingleProcess
    reducer = SingleProcess() if reducer_name == "none" else getattr(ctx, reducer_name)(timeout)
    first, n = share(slots, ctx.rank, ctx.world)
    env = make_env(env_name, n, first, cfg.seed, env_options)
    reducer.barrier()
    tracer = Tracer(ctx.rank)
    result = ppo.train(env, cfg, tracer.wrap(reducer), tracer)
    data = tracer.data()
    reducer.barrier()
    reducer.close()
    return result.policy.flat.numpy(), data


def run(world, slots, cfg, env="book", reducer="ring", env_options=None, timeout=300.0):
    """Train on `world` processes. Returns (parameters, trace data of each rank)."""
    if slots < world:
        raise ValueError(f"{slots} slots cannot be shared by {world} ranks")
    if world == 1:
        reducer = "none"
    results = launch(work, world, env, slots, cfg, reducer, env_options or {}, timeout)
    params = results[0][0]
    for rank, (other, _) in enumerate(results):
        if other.tobytes() != params.tobytes():
            raise RuntimeError(f"rank {rank} ended with different parameters than rank 0")
    return params, [data for _, data in results]


def main():
    from exrl.ppo import Config
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--env", choices=["toy", "book", "numpy"], default="book")
    p.add_argument("--slots", type=int, default=1024, help="over all ranks")
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--steps", type=int, default=0, help="per slot and iteration, 0 is one episode")
    p.add_argument("--reducer", choices=["ring", "gloo"], default="ring")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip", type=int, default=1, help="warm-up iterations left out of the breakdown")
    p.add_argument("--trace", help="write a Chrome trace here (open it in ui.perfetto.dev)")
    p.add_argument("--save", help="write the final parameters here (.npy)")
    p.add_argument("--out", help="write settings, breakdown and per-iteration records here (JSON)")
    a = p.parse_args()
    cfg = Config(iterations=a.iterations, steps=a.steps, seed=a.seed)
    skip = min(a.skip, a.iterations - 1)
    params, datas = run(a.world, a.slots, cfg, a.env, a.reducer)
    rows, records = breakdown(datas, skip), per_iteration(datas)
    print(table(rows))
    done = records[-1]["samples"] - (records[skip - 1]["samples"] if skip else 0)
    rate = done / max(r["wall"] for r in rows)
    print(f"\n{rate:,.0f} samples/s, episode reward {records[0]['episode_reward']:.3f} -> {records[-1]['episode_reward']:.3f}")
    if a.trace:
        write_chrome(a.trace, datas)
    if a.save:
        np.save(a.save, params)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(
            {"settings": {**vars(a), "config": asdict(cfg)}, "samples_per_second": rate, "breakdown": rows,
             "iterations": records}, indent=1))


if __name__ == "__main__":
    main()
