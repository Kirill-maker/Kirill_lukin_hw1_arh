#pragma once

#include <cmath>

namespace gpu::ops {

struct Add {
  static constexpr const char *kExpr = "((a) + (b))";
  template <typename T> T operator()(T a, T b) const { return a + b; }
};

struct Sub {
  static constexpr const char *kExpr = "((a) - (b))";
  template <typename T> T operator()(T a, T b) const { return a - b; }
};

struct Mul {
  static constexpr const char *kExpr = "((a) * (b))";
  template <typename T> T operator()(T a, T b) const { return a * b; }
};

struct Div {
  static constexpr const char *kExpr = "((a) / (b))";
  template <typename T> T operator()(T a, T b) const { return a / b; }
};

struct Silu {
  static constexpr const char *kExpr = "((x) / ((T)1 + exp(-(x))))";
  template <typename T> T operator()(T x) const {
    return x / (T(1) + std::exp(-x));
  }
};

struct Gelu {
  static constexpr const char *kExpr =
      "((T)0.5 * (x) * ((T)1 + tanh((T)0.7978845608028654 * "
      "((x) + (T)0.044715 * (x) * (x) * (x)))))";
  template <typename T> T operator()(T x) const {
    const T inner = T(0.7978845608028654) * (x + T(0.044715) * x * x * x);
    return T(0.5) * x * (T(1) + std::tanh(inner));
  }
};

struct Sum {
  static constexpr const char *kExpr = "((a) + (b))";
  static constexpr const char *kIdentity = "0";
  template <typename T> T operator()(T a, T b) const { return a + b; }
};

}
