# How it works, for an interview

## One paragraph
A limit order book in C++ runs many independent markets in parallel. In each, background traders post, cancel and take
liquidity around a moving fair value, and an agent places one bid and one ask. A small PyTorch network learns where to
place them with PPO. Training can be split over several processes that average their gradients with a ring all-reduce
written from scratch.

## Matching engine
- **Price-time priority.** Better price first, then earlier order. A trade prints at the resting order's price.
- **Speed.** One thread per book, all memory allocated up front, cancel in constant time, a structure that finds the best price quickly even when the book is sparse.
- **Correctness.** A second, deliberately slow book is the reference. Random operations go through both and every fill must match.
- **Latency.** macOS timers tick every 42 ns, so single readings can only say "at most". Averages over many replays give finer values.

## The learning problem
State: time and inventory. Action: how far to quote on each side. A quote at distance $\delta$ from mid fills with rate
$$\lambda(\delta) = A e^{-k\delta}$$
and the reward is spread earned minus an inventory penalty $\phi q^2$. On this toy version backward induction gives the exact best value:
$$V_T(q) = 0$$
$$V_t(q) = \max_{\delta^a,\delta^b} \mathbb{E}\left[\delta^a N^a + \delta^b N^b - \phi q^2 \Delta t + V_{t+1}(q - N^a + N^b)\right]$$
That is why the agent can be graded honestly: its policy is plugged into the same recursion.

## PPO in five lines
1. Collect a fixed number of steps from many environments.
2. Estimate how much better each action was than average (GAE).
3. Raise the probability of good actions, but clip how far the policy moves in one update.
4. Fit the value function to the returns.
5. Repeat.

## Multi-process training
Each process simulates its own share of books and computes a gradient. **All-reduce** sums them so every process applies the
same update. In a ring, each process sends a chunk to its neighbour: after one lap every chunk is summed, after a second
everyone has all of it. Each process sends about $2\frac{K-1}{K}$ times the buffer, nearly independent of $K$.

## What went wrong, or was weaker than hoped
- The agent only ties the inventory-skew rule on the toy problem (99.2% each). The rule is nearly optimal there.
- Scaling is 2.1x on 4 processes, not 4x. Simulation sped up 3.7x; the loss is in the forward pass (1.9x) and backward pass (1.6x). Four matrix products run at once each took about 2.7x longer, so they probably share one matrix unit (not confirmed).
- In the benchmark settings (2048 books, 4 minibatches) Gloo reaches 2.0x against the ring's 2.1x. With the smaller, more frequent updates used to train the agent, Gloo falls well behind in a reviewer's spot check, which is not saved in `results/`.
- Small messages are much faster on the ring than on Gloo, but the book policy's gradient is only about 23 KB and in the benchmark settings communication is a few percent of the time.
- Two memory and thread checkers do not work on this Mac.

## Questions to expect
- **Why not use Gloo?** To understand it and measure it. At large sizes they are about equal, which is the honest result.
- **How do you know 4 processes compute the same thing as 1?** Same seeds per environment slot, global averages, and a test comparing gradients and parameters.
- **What happens if a process dies mid-reduce?** A killed process closes its connection, so the others get an exception at once. A stuck process is caught by a timeout. There is a test that kills one.
- **Why is the book agent better than the rule?** It sees the spread, the imbalance and the sizes at the best quotes, which the rule ignores. A reviewer masked inputs and retrained (not saved in `results/`): without those three the agent only matched the rule, and time and recent flow added nothing measurable. It does not see queue position. The gain is about 5%.
- **What would you do on a GPU cluster?** Not tested here. Simulation would stay on CPUs, updates would move to GPUs, and the all-reduce would be NCCL.

## Your part
Built with Claude Code agents. Before an interview, read `include/exrl/book.hpp`, `python/exrl/ppo.py` and `include/exrl/ring.hpp` and be able to walk through each.
