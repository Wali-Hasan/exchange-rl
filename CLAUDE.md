# exchange-rl

- Build: `./build.sh`. C++ tests: `ctest --test-dir build`. Python tests: `.venv/bin/pytest`.
- `include/exrl/naive_book.hpp` is the truth for order book behaviour. Never change it to make a test pass.
- Numbers in the README come only from files in `results/`, each written by a script in `bench/` or `scripts/`.
- Never run a timing while anything else is running. Four fast cores are shared.
- The toy environment and the exact solution must use the same action grid, fill probabilities and rewards.
- No em dashes. Plain, short prose in docs and comments.
