#pragma once

#include "gpu/types.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>

namespace gpu::detail {

class Context;
struct Storage;

using ContextPtr = std::shared_ptr<Context>;
using StoragePtr = std::shared_ptr<const Storage>;

struct KernelSpec {
  std::string defines;
  std::string options;
};

template <typename T> KernelSpec type_spec(const std::string &extra = "") {
  std::string defines;
  if constexpr (std::is_same_v<T, float64_t>) {
    defines += "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
  }
  defines += std::string("#define T ") + type_info<T>::kClName + "\n";
  defines += std::string("#define ACC_T ") + type_info<T>::kAccClName + "\n";

  return {defines + extra, "-cl-std=CL1.2"};
}

template <typename Op> std::string op_define(const char *signature) {
  return std::string("#define ") + signature + " " + Op::kExpr + "\n";
}

StoragePtr upload(const ContextPtr &ctx, const void *data, size_t bytes);
void download(const Storage &src, void *dst, size_t bytes);

StoragePtr launch_map(const KernelSpec &spec, const Storage &x, size_t n,
                      size_t elem_bytes, size_t block);
StoragePtr launch_map2(const KernelSpec &spec, const Storage &a,
                       const Storage &b, size_t n, size_t elem_bytes,
                       size_t block);
void launch_reduce(const KernelSpec &spec, const Storage &x, size_t n,
                   size_t acc_bytes, size_t block, void *result);
StoragePtr launch_matmul(const KernelSpec &spec, const char *kernel,
                         const Storage &a, const Storage &b, size_t m,
                         size_t n, size_t k, size_t elem_bytes, size_t tile);

}
