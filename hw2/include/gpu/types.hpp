#pragma once

#include <cstdint>

namespace gpu {

using float32_t = float;
using float64_t = double;

template <typename T> struct type_info;

template <> struct type_info<int32_t> {
  static constexpr const char *kClName = "int";
  using acc_t = int64_t;
  static constexpr const char *kAccClName = "long";
  using mean_t = double;
};

template <> struct type_info<float32_t> {
  static constexpr const char *kClName = "float";
  using acc_t = float32_t;
  static constexpr const char *kAccClName = "float";
  using mean_t = float32_t;
};

template <> struct type_info<float64_t> {
  static constexpr const char *kClName = "double";
  using acc_t = float64_t;
  static constexpr const char *kAccClName = "double";
  using mean_t = float64_t;
};

template <typename T> using acc_t = typename type_info<T>::acc_t;
template <typename T> using mean_t = typename type_info<T>::mean_t;

}
