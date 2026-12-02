#pragma once

#include "gpu/detail/backend.hpp"
#include "gpu/errors.hpp"
#include "kernel_cache.hpp"

#include <CL/opencl.hpp>

#include <string>
#include <vector>

namespace gpu::detail {

class Context {
public:
  Context(const std::string &vendor, size_t index);

  const cl::Context &context() const { return context_; }
  const cl::Device &device() const { return device_; }
  cl::CommandQueue &queue() { return queue_; }

  bool supports_fp64() const { return fp64_; }
  size_t max_block_size() const { return max_block_; }

  cl::Kernel kernel(const std::string &file, const std::string &name,
                    const KernelSpec &spec) {
    return kernels_.get(file, name, spec);
  }
  size_t cached_programs() const { return kernels_.programs(); }

  void enqueue(const cl::Kernel &kernel, const cl::NDRange &global,
               const cl::NDRange &local);

  void enable_profiling(bool on) { profiling_ = on; }
  double take_kernel_time_ms();

private:
  cl::Device device_;
  cl::Context context_;
  cl::CommandQueue queue_;
  KernelCache kernels_;
  bool fp64_;
  size_t max_block_;
  bool profiling_ = false;
  std::vector<cl::Event> events_;
};

struct Storage {
  ContextPtr ctx;
  cl::Buffer buffer;
  size_t bytes;
};

template <typename F> auto translate_cl_errors(const char *where, F &&body) {
  try {
    return body();
  } catch (const cl::Error &e) {
    throw Error(std::string(where) + ": " + e.what() + " (код " +
                std::to_string(e.err()) + ")");
  }
}

}
