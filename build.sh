#!/bin/bash
# ./build.sh [build dir] [cmake target ...]   Builders each use their own build dir so they never collide.
set -e
cd "$(dirname "$0")"
dir=${1:-build}; shift || true
export PATH="$PWD/.venv/bin:$PATH"
cmake -S . -B "$dir" -G Ninja -DPython_EXECUTABLE="$PWD/.venv/bin/python" $EXRL_CMAKE_ARGS >/dev/null
if [ $# -gt 0 ]; then cmake --build "$dir" --target "$@"; else cmake --build "$dir"; fi
