"""Train the agent on the toy problem and score it against the exact optimum.

    .venv/bin/python scripts/train_toy.py                 # 5 seeds, results/toy.json and results/toy_curve.png
    .venv/bin/python scripts/train_toy.py --smoke         # a few seconds, writes nothing unless --out is given

A score is the exact value of the learned policy (backward recursion, no sampling) divided by the exact optimum.
"sampled" is the policy as trained, drawing its actions. "greedy" always takes its most likely action.
The hyperparameters were chosen on seeds 1001 to 1003. The reported seeds are 0 to 4.
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
from multiprocessing import get_context
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import numpy as np  # noqa: E402

CONFIG = dict(iterations=300, epochs=6, minibatches=20, lr=3e-3, lam=0.5, ent_coef=0.007)
SLOTS = 512
TUNING_SEEDS = [1001, 1002, 1003]
_T975 = [math.nan, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262]  # Student t, by degrees of freedom


# ---- shared with train_book.py ----

def machine():
    """What a result was measured on."""
    import torch
    chip = platform.processor()
    if sys.platform == "darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return {"cpu": chip, "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__}


def mean_ci(x):
    """Mean over seeds with a 95% Student t interval (2 to 10 values)."""
    x = np.asarray(x, float)
    half = _T975[len(x) - 1] * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else math.nan
    return {"mean": float(x.mean()), "low": float(x.mean() - half), "high": float(x.mean() + half)}


def in_parallel(work, jobs, procs):
    """Run work(job) for every job in fresh processes. Results come back in the order of the jobs."""
    with get_context("spawn").Pool(min(procs, len(jobs))) as pool:
        yield from pool.imap(work, jobs)


def arguments(doc, default_out):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--iterations", type=int)
    p.add_argument("--slots", type=int)
    p.add_argument("--procs", type=int, default=4, help="seeds trained at the same time, one thread each")
    p.add_argument("--smoke", action="store_true", help="a tiny run that only shows the script works")
    p.add_argument("--out", type=pathlib.Path, help=f"JSON file, default {default_out} (none with --smoke)")
    return p


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", path)


# ---- the toy problem ----

def train_one(job):
    seed, slots, config, env_name = job
    import torch
    torch.set_num_threads(1)
    from exrl import exact, ppo
    from exrl.policy import table
    p = exact.ToyParams()
    optimum = exact.start_value(exact.solve(p)[0], p)
    curve = []

    class Curve(ppo.Hooks):
        def on_iteration(self, it, policy, stats):
            if it % max(1, cfg.iterations // 60) == 0 or it == cfg.iterations - 1:
                curve.append({"samples": stats["samples"], "sampled": exact.score(table(policy, p), p, optimum),
                              "greedy": exact.score(table(policy, p, greedy=True), p, optimum)})
    cfg = ppo.Config(seed=seed, **config)
    if env_name == "cpp":
        from exrl.sim import ToyEnv
        env = ToyEnv(slots, seed=seed)
    else:
        from exrl.numpy_toy import NumpyToyEnv
        env = NumpyToyEnv(slots, seed)
    result = ppo.train(env, cfg, hooks=Curve())
    return {"seed": seed, "sampled": curve[-1]["sampled"], "greedy": curve[-1]["greedy"],
            "seconds": result.seconds, "curve": curve}


def draw(data, path):
    """Gap to the optimum against samples, on a log scale: mean of the seeds and their range."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "axes.edgecolor": grid})
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=160)
    runs = data["seeds"]
    x = np.array([c["samples"] for c in runs[0]["curve"]]) / 1e6
    for name, color, label in (("sampled", "#257de0", "agent, sampled actions"),
                               ("greedy", "#f47230", "agent, most likely action")):
        gap = 100 * (1 - np.array([[c[name] for c in r["curve"]] for r in runs]))
        ax.fill_between(x, gap.min(0), gap.max(0), color=color, alpha=0.18, lw=0)
        ax.plot(x, gap.mean(0), color=color, lw=2, label=label)
    # Each label sits on the side of the plot that the curves leave free.
    for key, label, at, side, up in (("symmetric", "best fixed spread", x[-1], "right", 4),
                                     ("skewed", "best pair with inventory skew", x[-1] * 0.01, "left", -12)):
        gap = 100 * (1 - data["baselines"][key]["score"])
        ax.axhline(gap, color=soft, lw=1, ls=(0, (4, 3)))
        ax.annotate(f"{label}: {gap:.1f}%", (at, gap), (0, up), textcoords="offset points", ha=side, color=soft, fontsize=9)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5%", "1%", "2%", "5%", "10%", "20%", "50%"])
    ax.minorticks_off()
    ax.set_xlim(0, x[-1])
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=soft, length=0)
    ax.set_xlabel("environment steps (millions)", color=soft)
    ax.set_title("Toy problem: value lost against the exact optimum", loc="left", color=ink, fontsize=11, pad=24)
    ax.text(0, 1.03, f"Exact policy evaluation. Line: mean of {len(runs)} seeds. Band: lowest to highest seed. Log scale.",
            transform=ax.transAxes, color=soft, fontsize=9)
    ax.legend(frameon=False, labelcolor=ink, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    print("wrote", path)


def main():
    p = arguments(__doc__, "results/toy.json")
    p.add_argument("--env", choices=["cpp", "numpy"], default="cpp")
    a = p.parse_args()
    from exrl import baselines, exact
    config = dict(CONFIG)
    slots = a.slots or SLOTS
    if a.smoke:
        a.seeds, slots, config["iterations"] = a.seeds[:2], a.slots or 64, 6
    if a.iterations:
        config["iterations"] = a.iterations
    params = exact.ToyParams()
    optimum = exact.start_value(exact.solve(params)[0], params)
    base = {}
    for name, rules in (("symmetric", baselines.symmetric_grid), ("skewed", baselines.skew_grid)):
        rule, value = baselines.tune_toy(rules(params.n_actions), params)
        base[name] = {"rule": asdict(rule), "score": value / optimum}
        print(f"{name:9s} score {value / optimum:.4f}  {rule}")
    runs = []
    for r in in_parallel(train_one, [(s, slots, config, a.env) for s in a.seeds], a.procs):
        runs.append(r)
        print(f"seed {r['seed']}: sampled {r['sampled']:.4f}, greedy {r['greedy']:.4f}, {r['seconds']:.0f} s", flush=True)
    data = {"what": "PPO on the toy problem, exact policy value over exact optimum", "smoke": a.smoke,
            "date": datetime.now().isoformat(timespec="seconds"), "machine": machine(),
            "settings": {"env": a.env, "slots": slots, "config": config, "toy": asdict(params), "procs": a.procs,
                         "tuning_seeds": TUNING_SEEDS},
            "optimum": optimum, "baselines": base,
            "sampled": mean_ci([r["sampled"] for r in runs]), "greedy": mean_ci([r["greedy"] for r in runs]), "seeds": runs}
    for k in ("sampled", "greedy"):
        print("{}: mean {mean:.4f}, 95% interval over seeds [{low:.4f}, {high:.4f}]".format(k, **data[k]))
    out = a.out or (None if a.smoke else ROOT / "results" / "toy.json")
    if out:
        write(out, data)
        draw(data, out.with_name(out.stem + "_curve.png"))


if __name__ == "__main__":
    main()
