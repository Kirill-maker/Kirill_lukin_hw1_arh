#include "gpu/ops.hpp"

#include <benchmark/benchmark.h>

#include <cstdlib>
#include <type_traits>
#include <vector>

namespace {

using gpu::float32_t;
using gpu::float64_t;

const std::vector<int64_t> kSizes = {1 << 10, 1 << 14, 1 << 18, 1 << 22, 1 << 24};
const std::vector<int64_t> kBlocks = {32, 64, 128, 256};
const std::vector<int64_t> kMatSizes = {128, 256, 512, 1024, 2048};
const std::vector<int64_t> kTiles = {8, 16};

gpu::GPUManager &manager() {
  static gpu::GPUManager mgr = [] {
    const char *vendor = std::getenv("HW2_GPU_VENDOR");
    gpu::GPUManager m(vendor ? vendor : "");
    m.enable_profiling(true);
    return m;
  }();
  return mgr;
}

template <typename T> bool skip_unsupported(benchmark::State &state) {
  if constexpr (std::is_same_v<T, float64_t>) {
    if (!manager().supports_fp64()) {
      state.SkipWithMessage("float64 не поддерживается устройством");
      return true;
    }
  }
  return false;
}

template <typename Op>
void run_on_gpu(benchmark::State &state, Op &&op, double bytes, double flops) {
  auto &mgr = manager();
  benchmark::DoNotOptimize(op());
  mgr.take_kernel_time_ms();

  double total_s = 0.0;
  for (auto _ : state) {
    benchmark::DoNotOptimize(op());
    const double s = mgr.take_kernel_time_ms() / 1e3;
    state.SetIterationTime(s);
    total_s += s;
  }
  const double iters = double(state.iterations());
  if (bytes > 0) {
    state.counters["GB/s"] = bytes * iters / total_s / 1e9;
  }
  if (flops > 0) {
    state.counters["GFLOPS"] = flops * iters / total_s / 1e9;
  }
}

template <typename T> std::vector<T> filled(size_t n, T value) {
  return std::vector<T>(n, value);
}

template <typename T, typename Op> void BM_map2(benchmark::State &state) {
  if (skip_unsupported<T>(state)) {
    return;
  }
  const size_t n = size_t(state.range(0));
  const gpu::LaunchConfig cfg{size_t(state.range(1))};
  const auto a = manager().load_1d(filled<T>(n, T(3)));
  const auto b = manager().load_1d(filled<T>(n, T(2)));

  run_on_gpu(state, [&] { return gpu::gpu_map2<Op>(a, b, cfg); },
             3.0 * double(n * sizeof(T)), 0.0);
}

template <typename T, typename F> void BM_map(benchmark::State &state) {
  if (skip_unsupported<T>(state)) {
    return;
  }
  const size_t n = size_t(state.range(0));
  const gpu::LaunchConfig cfg{size_t(state.range(1))};
  const auto x = manager().load_1d(filled<T>(n, T(0.5)));

  run_on_gpu(state, [&] { return gpu::gpu_map<F>(x, cfg); },
             2.0 * double(n * sizeof(T)), 0.0);
}

template <typename T> void BM_sum(benchmark::State &state) {
  if (skip_unsupported<T>(state)) {
    return;
  }
  const size_t n = size_t(state.range(0));
  const gpu::LaunchConfig cfg{size_t(state.range(1))};
  const auto x = manager().load_1d(filled<T>(n, T(1)));

  run_on_gpu(state, [&] { return gpu::gpu_sum(x, cfg); },
             double(n * sizeof(T)), 0.0);
}

template <typename T, bool kTiled> void BM_matmul(benchmark::State &state) {
  if (skip_unsupported<T>(state)) {
    return;
  }
  const size_t n = size_t(state.range(0));
  const gpu::LaunchConfig cfg{256, size_t(state.range(1))};
  const auto a = manager().load_2d(n, n, filled<T>(n * n, T(1)));
  const auto b = manager().load_2d(n, n, filled<T>(n * n, T(2)));

  run_on_gpu(state,
             [&] {
               return kTiled ? gpu::gpu_matmul(n, n, n, a, b, cfg)
                             : gpu::gpu_matmul_naive(n, n, n, a, b, cfg);
             },
             0.0, 2.0 * double(n) * double(n) * double(n));
}

template <typename T> void BM_add_e2e(benchmark::State &state) {
  const size_t n = size_t(state.range(0));
  const auto a = filled<T>(n, T(3));
  const auto b = filled<T>(n, T(2));
  auto &mgr = manager();
  for (auto _ : state) {
    const auto c = gpu::gpu_add(mgr.load_1d(a), mgr.load_1d(b));
    benchmark::DoNotOptimize(c.store());
  }
  mgr.take_kernel_time_ms();
  state.SetBytesProcessed(int64_t(state.iterations()) * int64_t(3 * n * sizeof(T)));
}

constexpr int64_t kVectorIterations = 50;
constexpr int64_t kMatrixIterations = 10;

const auto vector_args = [](auto *b) {
  b->ArgsProduct({kSizes, kBlocks})
      ->ArgNames({"n", "block"})
      ->Iterations(kVectorIterations)
      ->UseManualTime()
      ->Unit(benchmark::kMicrosecond);
};

const auto matrix_args = [](auto *b) {
  b->ArgsProduct({kMatSizes, kTiles})
      ->ArgNames({"n", "tile"})
      ->Iterations(kMatrixIterations)
      ->UseManualTime()
      ->Unit(benchmark::kMillisecond);
};

}

using gpu::ops::Add;
using gpu::ops::Div;
using gpu::ops::Gelu;
using gpu::ops::Mul;
using gpu::ops::Silu;
using gpu::ops::Sub;

BENCHMARK_TEMPLATE(BM_map2, int32_t, Add)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, int32_t, Sub)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, int32_t, Mul)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, int32_t, Div)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float32_t, Add)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float32_t, Sub)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float32_t, Mul)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float32_t, Div)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float64_t, Add)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float64_t, Sub)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float64_t, Mul)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map2, float64_t, Div)->Apply(vector_args);

BENCHMARK_TEMPLATE(BM_map, float32_t, Silu)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map, float32_t, Gelu)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map, float64_t, Silu)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_map, float64_t, Gelu)->Apply(vector_args);

BENCHMARK_TEMPLATE(BM_sum, int32_t)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_sum, float32_t)->Apply(vector_args);
BENCHMARK_TEMPLATE(BM_sum, float64_t)->Apply(vector_args);

BENCHMARK_TEMPLATE(BM_matmul, int32_t, false)->Apply(matrix_args);
BENCHMARK_TEMPLATE(BM_matmul, int32_t, true)->Apply(matrix_args);
BENCHMARK_TEMPLATE(BM_matmul, float32_t, false)->Apply(matrix_args);
BENCHMARK_TEMPLATE(BM_matmul, float32_t, true)->Apply(matrix_args);
BENCHMARK_TEMPLATE(BM_matmul, float64_t, false)->Apply(matrix_args);
BENCHMARK_TEMPLATE(BM_matmul, float64_t, true)->Apply(matrix_args);

BENCHMARK_TEMPLATE(BM_add_e2e, float32_t)
    ->RangeMultiplier(16)
    ->Range(1 << 10, 1 << 24)
    ->ArgName("n")
    ->Unit(benchmark::kMicrosecond);

int main(int argc, char **argv) {
  benchmark::AddCustomContext("device", manager().device_name());
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
