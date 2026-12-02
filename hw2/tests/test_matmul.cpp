#include "test_common.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <tuple>

using gpu::float32_t;
using gpu::float64_t;

namespace {

template <typename T>
std::vector<T> matmul_cpu(const std::vector<T> &a, const std::vector<T> &b,
                          size_t m, size_t n, size_t k) {
  using acc = std::conditional_t<std::is_integral_v<T>, int64_t, double>;
  std::vector<T> c(m * n);
  for (size_t r = 0; r < m; ++r) {
    for (size_t col = 0; col < n; ++col) {
      acc s = 0;
      for (size_t x = 0; x < k; ++x) {
        s += acc(a[r * k + x]) * acc(b[x * n + col]);
      }
      c[r * n + col] = T(s);
    }
  }
  return c;
}

template <typename T> double matmul_tolerance(size_t k) {
  return test::tolerance<T>() * double(k);
}

}

TEMPLATE_TEST_CASE("matmul naive / tiled совпадают с CPU", "[matmul]",
                   int32_t, float32_t, float64_t) {
  test::skip_if_unsupported<TestType>();
  const auto [m, n, k] = GENERATE(table<size_t, size_t, size_t>(
      {{1, 1, 1}, {16, 16, 16}, {17, 33, 65}, {64, 48, 100}, {128, 128, 128}}));
  const size_t tile = GENERATE(as<size_t>{}, 8, 16);
  CAPTURE(m, n, k, tile);

  const auto a = test::random_vector<TestType>(m * k, TestType(-5), TestType(5), 5);
  const auto b = test::random_vector<TestType>(k * n, TestType(-5), TestType(5), 6);
  const auto want = matmul_cpu(a, b, m, n, k);

  auto &mgr = test::manager();
  const auto ga = mgr.load_2d(m, k, a);
  const auto gb = mgr.load_2d(k, n, b);
  const gpu::LaunchConfig cfg{256, tile};

  SECTION("tiled") {
    const auto c = gpu::gpu_matmul(m, n, k, ga, gb, cfg);
    CHECK(c.rows() == m);
    CHECK(c.cols() == n);
    test::check_all_close(c.store(), want, matmul_tolerance<TestType>(k));
  }
  SECTION("naive") {
    const auto c = gpu::gpu_matmul_naive(m, n, k, ga, gb, cfg);
    test::check_all_close(c.store(), want, matmul_tolerance<TestType>(k));
  }
}

TEST_CASE("matmul: ошибки параметров", "[matmul]") {
  auto &mgr = test::manager();
  const auto a = mgr.load_2d(2, 3, std::vector<float>(6, 1.0f));
  const auto b = mgr.load_2d(3, 2, std::vector<float>(6, 1.0f));

  CHECK_THROWS_AS(gpu::gpu_matmul(2, 2, 4, a, b), gpu::Error);
  CHECK_THROWS_AS(gpu::gpu_matmul(2, 2, 3, a, b, {256, 64}), gpu::Error);
}
