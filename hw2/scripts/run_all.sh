#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

NAME="${1:-local}"
GENERATOR=()
if command -v ninja > /dev/null; then
  GENERATOR=(-G Ninja)
fi

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "${GENERATOR[@]}"
cmake --build build -j
./build/demo "${HW2_GPU_VENDOR:-}"
ctest --test-dir build --output-on-failure

mkdir -p results
./build/hw2_bench --benchmark_repetitions=3 \
  --benchmark_report_aggregates_only=true \
  --benchmark_out="results/bench_${NAME}.json" \
  --benchmark_out_format=json | tee "results/bench_${NAME}.txt"
python3 scripts/make_tables.py "results/bench_${NAME}.json" \
  > "results/tables_${NAME}.md"
echo "Таблицы: results/tables_${NAME}.md"
