# Spec

An exchange simulator in C++20 that trains market-making agents in PyTorch, with the training split over several
processes. The point is measured, checkable engineering, not a trading claim. No market data, no profit claims.

## Parts and owners

| Part | Files | Depends on |
|---|---|---|
| A. Matching engine | `include/exrl/book.hpp`, `tests/cpp/test_book*.cpp`, `bench/bench_engine.cpp` | `types.hpp`, `naive_book.hpp` |
| B. Simulator | `include/exrl/{rng,toy_env,book_env,vec_sim}.hpp`, `src/_sim.cpp`, `python/exrl/{sim,pysim}.py`, `tests/cpp/test_sim*.cpp`, `tests/py/test_sim*.py`, `bench/bench_sim.py` | the Book interface |
| C. Agent | `python/exrl/{exact,numpy_toy,policy,ppo,baselines}.py`, `scripts/train_toy.py`, `scripts/train_book.py`, `tests/py/test_{exact,ppo}*.py` | the env and Reducer interfaces |
| D. Multi-process | `include/exrl/ring.hpp`, `src/_ring.cpp`, `python/exrl/{ring,launch,trace}.py`, `tests/cpp/test_ring*.cpp`, `tests/py/test_{ring,dist}*.py`, `bench/bench_dist.py`, `scripts/train_dist.py` | the Reducer interface, C's PPO |

Lead owns `types.hpp`, `naive_book.hpp`, `reducer.py`, `CMakeLists.txt`, `build.sh`, this file, the README and `results/`.
Edit only your own files. Need a change elsewhere: say so in your report, do not make it.
Do not commit. Do not install packages. Build in your own directory: `./build.sh build-a`, `build-b`, ...

## Order book

`class Book` in `book.hpp` has exactly the public interface and semantics of `NaiveBook` (read its header comment).
Until A is done, B codes against a `template <class BookT>` and uses `NaiveBook`; the default becomes `Book`.

## Environment interface

Every environment is a batch of N independent episodes. Python, same for the C++ simulator, the plain Python copy and
C's numpy toy:

```python
env.n, env.obs_dim, env.n_actions, env.horizon
obs = env.reset()                    # float32 [N, obs_dim]
obs, reward, done = env.step(action) # action int32 [N, 2]: (bid index, ask index), each in 0..n_actions-1
                                     # reward float32 [N], done uint8 [N]
```

- Episodes have a fixed length `horizon` (T steps). The end is a true end: value after it is 0, no bootstrapping.
- On `done`, the returned `obs` is already the first one of the next episode.
- The C++ version returns views of buffers it owns (no copy). They are overwritten by the next `step`.
- Randomness is one generator per episode slot, seeded from `(seed, slot)`. Results do not depend on the thread count,
  bit for bit. `first_slot` offsets the slots, so K processes with N/K slots each reproduce one process with N.

## Toy environment (exact answer known)

Avellaneda-Stoikov in discrete time. State: step t in 0..T-1, inventory q in -Q..Q, starting at q = 0.
Action: distances from mid `delta_a = a * d`, `delta_b = b * d` for grid step d and indices 0..n_actions-1.
At each step, independently: the ask fills with probability `1 - exp(-A * exp(-k * delta_a) * dt)` unless q = -Q, the bid
with `1 - exp(-A * exp(-k * delta_b) * dt)` unless q = +Q. With fills N^a, N^b in {0, 1}:

    reward = delta_a * N^a + delta_b * N^b - phi * q^2 * dt      (q before the fills)
    q     <- q - N^a + N^b

The mid price is a martingale and adds only zero-mean noise, so it is left out. Defaults:
`A=1.5, k=1.5, dt=0.1, T=100, Q=5, phi=0.05, d=0.1, n_actions=21`. Observation: `[q / Q, 1 - t / T]`.
Backward induction over the same grid gives the exact optimum `V_0(0)`. A learned policy is scored by **exact policy
evaluation** (the same recursion with the policy's action probabilities), not by sampling. Score = V^pi_0(0) / V*_0(0).

## Book environment (the full order book)

Each slot has its own order book and synthetic flow, in ticks. A fair value does a random walk. Background traders send
limit orders around it, cancel them, and send market orders; a set share of market orders is informed (they trade toward
the fair value, so stale quotes get picked off). Each step the agent cancels and replaces one bid and one ask of fixed
size at `action` ticks behind the best background quote on that side, or stands aside with the last action index. Then a
random number of background events arrive and match against everything in the book, the agent's orders included, with
real queue position. Reward: change in (cash + inventory * fair value) minus `phi * inventory^2`, in ticks. Inventory is
capped by not quoting the side that would breach it. B picks and documents the parameters and the observation (at most 16
features, only things a real trader could see: never the fair value itself), and keeps the book from going empty.
Conservation checks: cash and inventory equal what the fills say, and total quantity is conserved.

## Agent

PPO, two categorical heads (bid, ask) and a value head on a small MLP. Written here in PyTorch, no RL library.
Rollouts come from any env with the interface above. `ppo.train(env, cfg, reducer=SingleProcess()) -> result`.
All cross-rank communication goes through `reducer.sum_`: gradients are flattened into one buffer, summed, divided by the
global sample count; advantage mean and variance and all logged averages are global too. So K ranks with N/K slots each
compute the same update as one process with N slots, up to float32 rounding in the sum. Minibatches must split the slots
in a way that keeps this true (state how). Seeds make a run repeatable.
Baselines: the best fixed symmetric spread (tuned by grid search), and the best fixed pair with inventory skew.

## Multi-process training

`RingReducer(rank, world, port)`: ring all-reduce over TCP on localhost, in C++: reduce-scatter then all-gather on float32,
send and receive at the same time so large buffers cannot deadlock, same bits on every rank, clear errors when a peer dies
(no hang). Compared with PyTorch's Gloo on the same buffers. `trace.py` records spans (simulate, forward, backward,
all-reduce, optimizer) per rank with little overhead, writes Chrome trace JSON, and prints where the time went per rank.
`train_dist.py` runs C's PPO on K processes with one torch thread each.

## Benchmarks

Scripts write JSON to `results/` with the numbers, the settings, the machine and the date. During building, run them only
in a short smoke mode (`--smoke`): the lead runs the real ones alone at the end. Fair comparisons only: same work on both
sides, warm-up excluded, median and spread of repeated runs reported, compiler cannot optimise the work away.
