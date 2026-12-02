#pragma once

#include "gpu/buffer.hpp"
#include "gpu/errors.hpp"

#include <string>
#include <type_traits>
#include <vector>

namespace gpu {

class GPUManager {
public:
  explicit GPUManager(const std::string &vendor = "", size_t index = 0);

  GPUManager(const GPUManager &) = delete;
  GPUManager &operator=(const GPUManager &) = delete;
  GPUManager(GPUManager &&) noexcept = default;
  GPUManager &operator=(GPUManager &&) noexcept = default;

  template <typename T>
  GPUBuffer<T> load_1d(const std::vector<T> &data) const {
    return load_2d(1, data.size(), data);
  }

  template <typename T>
  GPUBuffer<T> load_2d(size_t rows, size_t cols,
                       const std::vector<T> &data) const {
    if (rows * cols != data.size()) {
      throw Error("load_2d: rows * cols != data.size()");
    }
    if constexpr (std::is_same_v<T, float64_t>) {
      require_fp64();
    }
    return GPUBuffer<T>(detail::upload(ctx_, data.data(), data.size() * sizeof(T)),
                        rows, cols);
  }

  void sync() const;

  std::string device_name() const;
  bool supports_fp64() const;
  size_t max_block_size() const;
  size_t cached_programs() const;

  void enable_profiling(bool on);
  double take_kernel_time_ms();

private:
  void require_fp64() const;

  detail::ContextPtr ctx_;
};

}
