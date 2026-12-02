#pragma once

#include "gpu/ops.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace test {

std::string vendor();
gpu::GPUManager &manager();

template <typename T> void skip_if_unsupported() {
  if constexpr (std::is_same_v<T, gpu::float64_t>) {
    if (!manager().supports_fp64()) {
      SKIP("устройство " << manager().device_name() << " без cl_khr_fp64");
    }
  }
}

template <typename T>
std::vector<T> random_vector(size_t n, T lo, T hi, unsigned seed = 42) {
  std::mt19937 gen(seed);
  std::vector<T> v(n);
  if constexpr (std::is_integral_v<T>) {
    std::uniform_int_distribution<T> dist(lo, hi);
    std::generate(v.begin(), v.end(), [&] { return dist(gen); });
  } else {
    std::uniform_real_distribution<T> dist(lo, hi);
    std::generate(v.begin(), v.end(), [&] { return dist(gen); });
  }
  return v;
}

template <typename T> constexpr double tolerance() {
  if constexpr (std::is_integral_v<T>) {
    return 0.0;
  } else if constexpr (std::is_same_v<T, gpu::float32_t>) {
    return 1e-5;
  } else {
    return 1e-12;
  }
}

template <typename T> bool close(T got, T want, double tol) {
  if constexpr (std::is_integral_v<T>) {
    return got == want;
  } else {
    const double diff = std::abs(double(got) - double(want));
    return diff <= tol * (1.0 + std::abs(double(want)));
  }
}

template <typename T>
size_t first_mismatch(const std::vector<T> &got, const std::vector<T> &want,
                      double tol = tolerance<T>()) {
  if (got.size() != want.size()) {
    return 0;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (!close(got[i], want[i], tol)) {
      return i;
    }
  }
  return got.size();
}

template <typename T>
void check_all_close(const std::vector<T> &got, const std::vector<T> &want,
                     double tol = tolerance<T>()) {
  REQUIRE(got.size() == want.size());
  const size_t i = first_mismatch(got, want, tol);
  INFO("первое расхождение в элементе " << i);
  if (i < got.size()) {
    INFO("got=" << got[i] << " want=" << want[i]);
  }
  CHECK(i == got.size());
}

}
