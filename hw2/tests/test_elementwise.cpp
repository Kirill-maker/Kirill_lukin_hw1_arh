#include "test_common.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>

using gpu::float32_t;
using gpu::float64_t;

namespace {

template <typename Op, typename T> void check_map2(size_t n, size_t block) {
  const auto a = test::random_vector<T>(n, T(-100), T(100), 1);
  const auto b = test::random_vector<T>(n, T(1), T(100), 2);
  std::vector<T> want(n);
  std::transform(a.begin(), a.end(), b.begin(), want.begin(), Op{});

  auto &mgr = test::manager();
  const auto got =
      gpu::gpu_map2<Op>(mgr.load_1d(a), mgr.load_1d(b), {block}).store();

  test::check_all_close(got, want);
}

}

TEMPLATE_TEST_CASE("map2: + - * / совпадают с CPU", "[elementwise]", int32_t,
                   float32_t, float64_t) {
  test::skip_if_unsupported<TestType>();
  const size_t n = GENERATE(as<size_t>{}, 1, 255, 256, 257, 100003);
  const size_t block = GENERATE(as<size_t>{}, 64, 256);
  CAPTURE(n, block);

  SECTION("add") { check_map2<gpu::ops::Add, TestType>(n, block); }
  SECTION("sub") { check_map2<gpu::ops::Sub, TestType>(n, block); }
  SECTION("mul") { check_map2<gpu::ops::Mul, TestType>(n, block); }
  SECTION("div") { check_map2<gpu::ops::Div, TestType>(n, block); }
}

TEST_CASE("gpu_add / sub / mul / div: известные значения", "[elementwise]") {
  auto &mgr = test::manager();
  const auto a = mgr.load_1d(std::vector<float>{1, 2, 3});
  const auto b = mgr.load_1d(std::vector<float>{4, 5, 6});

  CHECK(gpu::gpu_add(a, b).store() == std::vector<float>{5, 7, 9});
  CHECK(gpu::gpu_sub(a, b).store() == std::vector<float>{-3, -3, -3});
  CHECK(gpu::gpu_mul(a, b).store() == std::vector<float>{4, 10, 18});
  CHECK(gpu::gpu_div(b, a).store() == std::vector<float>{4, 2.5f, 2});
}

TEST_CASE("gpu_div для int32 — целочисленное деление как в C++",
          "[elementwise]") {
  auto &mgr = test::manager();
  const auto a = mgr.load_1d(std::vector<int32_t>{7, -7, 9});
  const auto b = mgr.load_1d(std::vector<int32_t>{2, 2, 3});

  CHECK(gpu::gpu_div(a, b).store() == std::vector<int32_t>{3, -3, 3});
}

TEST_CASE("map2: ошибки параметров", "[elementwise]") {
  auto &mgr = test::manager();
  const auto a = mgr.load_1d(std::vector<float>(10, 1.0f));
  const auto b = mgr.load_1d(std::vector<float>(11, 1.0f));

  CHECK_THROWS_AS(gpu::gpu_add(a, b), gpu::Error);
  CHECK_THROWS_AS(gpu::gpu_add(a, a, {0}), gpu::Error);
  CHECK_THROWS_AS(gpu::gpu_add(a, a, {mgr.max_block_size() + 1}), gpu::Error);
}
