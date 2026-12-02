#include "test_common.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <numeric>

using gpu::float32_t;
using gpu::float64_t;

namespace {

template <typename T>
void check_sum(gpu::acc_t<T> got, const std::vector<T> &x) {
  if constexpr (std::is_integral_v<T>) {
    CHECK(got == std::accumulate(x.begin(), x.end(), int64_t{0}));
  } else {
    const double want = std::accumulate(x.begin(), x.end(), 0.0);
    double abs_sum = 0.0;
    for (const T v : x) {
      abs_sum += std::abs(double(v));
    }
    const double tol = (std::is_same_v<T, float32_t> ? 1e-5 : 1e-12) * abs_sum;
    CAPTURE(got, want);
    CHECK(std::abs(double(got) - want) <= tol + 1e-6);
  }
}

}

TEMPLATE_TEST_CASE("gpu_sum / gpu_mean совпадают с CPU", "[reduce]", int32_t,
                   float32_t, float64_t) {
  test::skip_if_unsupported<TestType>();
  const size_t n = GENERATE(as<size_t>{}, 1, 7, 256, 257, 1000003);
  const size_t block = GENERATE(as<size_t>{}, 32, 128, 256);
  CAPTURE(n, block);

  const auto x = test::random_vector<TestType>(n, TestType(-1000), TestType(1000), 4);
  const auto buf = test::manager().load_1d(x);

  const auto sum = gpu::gpu_sum(buf, {block});
  check_sum(sum, x);

  const auto mean = gpu::gpu_mean(buf, {block});
  CHECK(mean == static_cast<gpu::mean_t<TestType>>(sum) /
                    static_cast<gpu::mean_t<TestType>>(n));
}

TEST_CASE("gpu_sum int32 копит в 64 битах (нет переполнения)", "[reduce]") {
  const std::vector<int32_t> x(1 << 20, 10000);

  const int64_t sum = gpu::gpu_sum(test::manager().load_1d(x));

  CHECK(sum == int64_t{10000} * (1 << 20));
}

TEST_CASE("gpu_sum: block_size не степень двойки -> gpu::Error", "[reduce]") {
  const auto x = test::manager().load_1d(std::vector<float>(100, 1.0f));

  CHECK_THROWS_AS(gpu::gpu_sum(x, {100}), gpu::Error);
}
