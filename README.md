# exchange-rl

An exchange simulator in C++20 that trains market-making agents in PyTorch, with training split over several processes.
It is a systems and learning exercise. No market data, no trading or profit claims.

![Toy agent against the exact optimum](results/toy_curve.png)

All numbers are from one laptop (Apple M4, 4 fast and 6 slow cores) and come from `results/`, written by `bench/run_all.sh`.
The laptop was not perfectly idle (load 2.5 to 4 at the start of each run), and order book simulator runs on 10 threads ranged from 4.7M to 8.4M steps/s.

| Part | Result |
|---|---|
| Matching engine, about 2,000 resting orders | 95M messages/s (85M with scrambled ids). p99 latency at most 83 ns, the clock ticks every 42 ns |
| Order book environment, 1024 books | 8.1M steps/s on 10 threads, 1.4M on 1 thread, 29x the same logic in plain Python |
| PPO agent, toy problem with an exact answer | 99.2% of the optimum. A tuned rule with inventory skew also gets 99.2% |
| PPO agent, full order book | 177 ticks of reward per episode, against 168 for the best inventory-skew rule and 136 for a fixed spread |
| Multi-process training, book environment | 1.6x on 2 processes, 2.1x on 4, against one process with one thread |
| Ring all-reduce over TCP against Gloo | About 4 to 10x faster up to 64 KB, about the same at 64 MB on 2 ranks |
| Gradients on 2 to 4 ranks against 1 | Largest difference 4e-7 on entries up to 0.2 |

## Build and test

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy pytest cmake ninja nanobind matplotlib
./build.sh && .venv/bin/ctest --test-dir build && .venv/bin/pytest
./bench/run_all.sh   # about 17 minutes, on an idle machine
```

## How it is checked

- The fast order book matches a slow, simple one fill for fill over millions of random operations.
- The C++ environments match plain Python copies bit for bit.
- The toy problem is solved exactly by backward induction, and learned policies are scored exactly, not by sampling.
- K processes compute the same update as one, up to float32 rounding.

## Limits

- The order flow is synthetic. Informed traders pick off stale quotes only mildly.
- On the toy problem the agent ties a hand-written rule. Its edge shows only on the full order book, and it is about 5%.
- The speedup is against a single thread. One process using several threads would narrow the gap. More than 4 processes were not tested. It is one laptop with 4 fast cores, everything over localhost. Not a cluster.
- AddressSanitizer and ThreadSanitizer do not run on this macOS toolchain, so those checks were not done. UBSan and libc++ hardening were.
- The ring all-reduce has no authentication and spins while waiting, which costs CPU.
- The latency comparison with the slow book is not interesting by itself: that one is linear in the number of orders on purpose.

Built with Claude Code. `docs/explain.md` walks through the design.
