#pragma once

#include "gpu/buffer.hpp"
#include "gpu/config.hpp"
#include "gpu/errors.hpp"
#include "gpu/functors.hpp"
#include "gpu/manager.hpp"

#include <type_traits>

namespace gpu {

template <typename F, typename T>
GPUBuffer<T> gpu_map(const GPUBuffer<T> &x, const LaunchConfig &cfg = {}) {
  const auto spec = detail::type_spec<T>(detail::op_define<F>("F(x)"));
  return GPUBuffer<T>(
      detail::launch_map(spec, x.storage(), x.size(), sizeof(T), cfg.block_size),
      x.rows(), x.cols());
}

template <typename Op, typename T>
GPUBuffer<T> gpu_map2(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                      const LaunchConfig &cfg = {}) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) {
    throw Error("gpu_map2: размеры операндов не совпадают");
  }
  const auto spec = detail::type_spec<T>(detail::op_define<Op>("OP(a,b)"));
  return GPUBuffer<T>(detail::launch_map2(spec, a.storage(), b.storage(),
                                          a.size(), sizeof(T), cfg.block_size),
                      a.rows(), a.cols());
}

template <typename Op, typename T>
acc_t<T> gpu_reduce(const GPUBuffer<T> &x, const LaunchConfig &cfg = {}) {
  const auto spec = detail::type_spec<T>(
      detail::op_define<Op>("OP(a,b)") +
      std::string("#define IDENTITY ") + Op::kIdentity + "\n");
  acc_t<T> result{};
  detail::launch_reduce(spec, x.storage(), x.size(), sizeof(acc_t<T>),
                        cfg.block_size, &result);
  return result;
}

template <typename T>
GPUBuffer<T> gpu_add(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                     const LaunchConfig &cfg = {}) {
  return gpu_map2<ops::Add>(a, b, cfg);
}

template <typename T>
GPUBuffer<T> gpu_sub(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                     const LaunchConfig &cfg = {}) {
  return gpu_map2<ops::Sub>(a, b, cfg);
}

template <typename T>
GPUBuffer<T> gpu_mul(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                     const LaunchConfig &cfg = {}) {
  return gpu_map2<ops::Mul>(a, b, cfg);
}

template <typename T>
GPUBuffer<T> gpu_div(const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                     const LaunchConfig &cfg = {}) {
  return gpu_map2<ops::Div>(a, b, cfg);
}

template <typename T>
GPUBuffer<T> gpu_silu(const GPUBuffer<T> &x, const LaunchConfig &cfg = {}) {
  static_assert(std::is_floating_point_v<T>, "SiLU: только float32/float64");
  return gpu_map<ops::Silu>(x, cfg);
}

template <typename T>
GPUBuffer<T> gpu_gelu(const GPUBuffer<T> &x, const LaunchConfig &cfg = {}) {
  static_assert(std::is_floating_point_v<T>, "GELU: только float32/float64");
  return gpu_map<ops::Gelu>(x, cfg);
}

template <typename T>
acc_t<T> gpu_sum(const GPUBuffer<T> &x, const LaunchConfig &cfg = {}) {
  return gpu_reduce<ops::Sum>(x, cfg);
}

template <typename T>
mean_t<T> gpu_mean(const GPUBuffer<T> &x, const LaunchConfig &cfg = {}) {
  return static_cast<mean_t<T>>(gpu_sum(x, cfg)) /
         static_cast<mean_t<T>>(x.size());
}

namespace detail {
template <typename T>
GPUBuffer<T> matmul(const char *kernel, size_t m, size_t n, size_t k,
                    const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                    const LaunchConfig &cfg) {
  if (a.size() != m * k || b.size() != k * n) {
    throw Error("gpu_matmul: размеры A или B не совпадают с m, n, k");
  }
  return GPUBuffer<T>(launch_matmul(type_spec<T>(), kernel, a.storage(),
                                    b.storage(), m, n, k, sizeof(T),
                                    cfg.tile_size),
                      m, n);
}
}

template <typename T>
GPUBuffer<T> gpu_matmul(size_t m, size_t n, size_t k, const GPUBuffer<T> &a,
                        const GPUBuffer<T> &b, const LaunchConfig &cfg = {}) {
  return detail::matmul("tiled_matmul", m, n, k, a, b, cfg);
}

template <typename T>
GPUBuffer<T> gpu_matmul_naive(size_t m, size_t n, size_t k,
                              const GPUBuffer<T> &a, const GPUBuffer<T> &b,
                              const LaunchConfig &cfg = {}) {
  return detail::matmul("naive_matmul", m, n, k, a, b, cfg);
}

}
