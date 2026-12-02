#include "test_common.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>

using gpu::float32_t;
using gpu::float64_t;

namespace {

template <typename F, typename T> void check_map(size_t n, size_t block) {
  const auto x = test::random_vector<T>(n, T(-8), T(8), 3);
  std::vector<T> want(n);
  std::transform(x.begin(), x.end(), want.begin(), F{});

  const auto got = gpu::gpu_map<F>(test::manager().load_1d(x), {block}).store();

  test::check_all_close(got, want);
}

}

TEMPLATE_TEST_CASE("SiLU / GELU совпадают с CPU", "[activations]", float32_t,
                   float64_t) {
  test::skip_if_unsupported<TestType>();
  const size_t n = GENERATE(as<size_t>{}, 1, 1000, 65537);
  const size_t block = GENERATE(as<size_t>{}, 32, 256);
  CAPTURE(n, block);

  SECTION("silu") { check_map<gpu::ops::Silu, TestType>(n, block); }
  SECTION("gelu") { check_map<gpu::ops::Gelu, TestType>(n, block); }
}

TEST_CASE("SiLU / GELU: известные значения", "[activations]") {
  const auto x = test::manager().load_1d(std::vector<float>{0.0f, 1.0f, 10.0f});

  const auto silu = gpu::gpu_silu(x).store();
  const auto gelu = gpu::gpu_gelu(x).store();

  test::check_all_close(silu, {0.0f, 0.7310586f, 9.999546f});
  test::check_all_close(gelu, {0.0f, 0.8411920f, 10.0f});
}
