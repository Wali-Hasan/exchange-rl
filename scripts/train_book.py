"""Train the agent on the order book environment and compare it with tuned quoting rules.

    .venv/bin/python scripts/train_book.py                # 5 seeds, results/book.json
    .venv/bin/python scripts/train_book.py --smoke        # a few seconds, writes nothing unless --out is given

Training, tuning of the rules and the final comparison use different environment seeds. Each trained agent and the
rules play the same held-out episodes, a new set for every training seed. Rewards are per episode, in ticks.
The market is synthetic, so the numbers say how well the agent learns, not what it would earn anywhere.
The hyperparameters were chosen on seeds 1001 and 1002. The reported seeds are 0 to 4.
"""
from dataclasses import asdict
from datetime import datetime
import math

from train_toy import ROOT, arguments, in_parallel, machine, mean_ci, write
import numpy as np

CONFIG = dict(iterations=200, epochs=4, minibatches=20, lr=3e-3, lam=0.5, ent_coef=0.007)
SLOTS = 512
TUNING_SEEDS = [1001, 1002]
RULE_SEED, HELD_OUT_SEED = 20_000, 10_000  # environment seeds, kept apart from the training seeds


def make_env(n, seed):
    from exrl.sim import BookEnv
    return BookEnv(n, n_threads=1, seed=seed)


def tune_rules(job):
    name, episodes, final = job
    from exrl import baselines
    grid = {"symmetric": baselines.symmetric_grid, "skewed": baselines.skew_grid}[name]
    return baselines.tune(make_env, grid(make_env(1, 0).n_actions), RULE_SEED, episodes, final)[0]


def train_one(job):
    """Train one seed, then play the held-out episodes with the agent and with the rules."""
    seed, slots, config, rules, episodes = job
    import torch
    torch.set_num_threads(1)
    from exrl import baselines, ppo
    result = ppo.train(make_env(slots, seed), ppo.Config(seed=seed, **config))
    held_out = HELD_OUT_SEED + seed
    actors = {"sampled": baselines.policy_actor(result.policy, seed), "greedy": baselines.policy_actor(result.policy, greedy=True)}
    actors.update({k: baselines.rule_actor(r, result.policy.n_actions) for k, r in rules.items()})
    reward = {k: baselines.episode_rewards(make_env(episodes, held_out), act) for k, act in actors.items()}
    out = {"seed": seed, "held_out_seed": held_out, "seconds": result.seconds,
           "reward": {k: over_episodes(r) for k, r in reward.items()},
           "gain": {k: {b: over_episodes(reward[k] - reward[b]) for b in rules} for k in ("sampled", "greedy")},
           "curve": [{"samples": h["samples"], "episode_reward": h["episode_reward"]} for h in result.history]}
    return out


def over_episodes(x):
    """Mean over episodes with a 95% interval, and the spread of single episodes."""
    half = 1.96 * x.std(ddof=1) / math.sqrt(len(x))
    return {"mean": float(x.mean()), "low": float(x.mean() - half), "high": float(x.mean() + half), "sd": float(x.std(ddof=1))}


def main():
    a = arguments(__doc__, "results/book.json").parse_args()
    config, slots, episodes, tuning = dict(CONFIG), a.slots or SLOTS, 8192, (128, 8192)
    if a.smoke:
        a.seeds, slots, config["iterations"], episodes, tuning = a.seeds[:2], a.slots or 32, 4, 128, (8, 32)
    if a.iterations:
        config["iterations"] = a.iterations
    names = ["symmetric", "skewed"]
    rules = dict(zip(names, in_parallel(tune_rules, [(n, *tuning) for n in names], a.procs)))
    for name, rule in rules.items():
        print(f"{name}: {rule}", flush=True)
    runs = []
    for r in in_parallel(train_one, [(s, slots, config, rules, episodes) for s in a.seeds], a.procs):
        runs.append(r)
        print(f"seed {r['seed']}: " + ", ".join(f"{k} {v['mean']:.1f}" for k, v in r["reward"].items())
              + f", {r['seconds']:.0f} s", flush=True)
    from exrl.sim import BookConfig
    seeds = {"reward": {k: mean_ci([r["reward"][k]["mean"] for r in runs]) for k in runs[0]["reward"]},
             "gain": {k: {b: mean_ci([r["gain"][k][b]["mean"] for r in runs]) for b in names} for k in ("sampled", "greedy")}}
    data = {"what": "PPO on the order book environment against tuned rules, reward per held-out episode in ticks",
            "smoke": a.smoke, "date": datetime.now().isoformat(timespec="seconds"), "machine": machine(),
            "settings": {"slots": slots, "config": config, "book": asdict(BookConfig()), "held_out_episodes": episodes,
                         "rule_tuning_episodes": tuning, "rule_seed": RULE_SEED, "procs": a.procs, "tuning_seeds": TUNING_SEEDS},
            "rules": {k: asdict(r) for k, r in rules.items()}, "over_seeds": seeds, "seeds": runs}
    for k in ("sampled", "greedy"):
        for b in names:
            print("{} minus {}: {mean:.2f} ticks an episode, 95% interval over seeds [{low:.2f}, {high:.2f}]"
                  .format(k, b, **seeds["gain"][k][b]))
    out = a.out or (None if a.smoke else ROOT / "results" / "book.json")
    if out:
        write(out, data)


if __name__ == "__main__":
    main()
