#!/bin/bash
# Every measurement, one after another, on an otherwise idle machine. Writes results/*.json and results/run.log.
cd "$(dirname "$0")/.."
run() { name=$1; shift; echo "== $name $(date '+%H:%M:%S') load $(sysctl -n vm.loadavg)"; if perl -e 'alarm shift; exec @ARGV' 1500 "$@"; then echo "== $name done"; else echo "== $name FAILED ($?)"; fi; sleep 20; }
./build.sh build >/dev/null || exit 1
run bench_engine ./build/bench_engine results/bench_engine.json
run bench_sim .venv/bin/python bench/bench_sim.py --out results/bench_sim.json
run train_toy env PYTHONPATH=python .venv/bin/python scripts/train_toy.py
run train_book env PYTHONPATH=python .venv/bin/python scripts/train_book.py
run bench_dist env PYTHONPATH=python .venv/bin/python bench/bench_dist.py --out results/bench_dist.json
echo "== all done $(date '+%H:%M:%S')"
