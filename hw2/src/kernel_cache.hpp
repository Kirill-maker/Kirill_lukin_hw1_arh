#pragma once

#include "gpu/detail/backend.hpp"

#include <CL/opencl.hpp>

#include <map>
#include <string>

namespace gpu::detail {

class KernelCache {
public:
  KernelCache(cl::Context context, cl::Device device);

  cl::Kernel get(const std::string &file, const std::string &name,
                 const KernelSpec &spec);
  size_t programs() const;

private:
  cl::Program build(const std::string &file, const KernelSpec &spec) const;

  cl::Context context_;
  cl::Device device_;
  std::map<std::string, cl::Program> programs_;
  std::map<std::string, cl::Kernel> kernels_;
};

}
