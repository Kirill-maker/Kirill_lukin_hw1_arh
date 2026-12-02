#include "kernel_cache.hpp"

#include "gpu/errors.hpp"

#include <fstream>
#include <iterator>
#include <utility>

namespace gpu::detail {

namespace {

std::string read_kernel_source(const std::string &path) {
  std::ifstream f(path);
  if (!f.is_open()) {
    throw Error("Невозможно открыть файл ядер: " + path);
  }
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

}

KernelCache::KernelCache(cl::Context context, cl::Device device)
    : context_(std::move(context)), device_(std::move(device)) {}

cl::Kernel KernelCache::get(const std::string &file, const std::string &name,
                            const KernelSpec &spec) {
  const std::string program_key = file + '\n' + spec.options + '\n' + spec.defines;
  const std::string kernel_key = program_key + '\n' + name;

  if (const auto it = kernels_.find(kernel_key); it != kernels_.end()) {
    return it->second;
  }
  auto program = programs_.find(program_key);
  if (program == programs_.end()) {
    program = programs_.emplace(program_key, build(file, spec)).first;
  }
  const cl::Kernel kernel(program->second, name.c_str());
  kernels_.emplace(kernel_key, kernel);
  return kernel;
}

size_t KernelCache::programs() const {
  return programs_.size();
}

cl::Program KernelCache::build(const std::string &file,
                               const KernelSpec &spec) const {
  const std::string source =
      spec.defines + read_kernel_source(std::string(HW2_KERNEL_DIR) + "/" + file);
  cl::Program program(context_, source);
  try {
    program.build({device_}, spec.options.c_str());
  } catch (const cl::BuildError &) {
    throw Error("Ошибка компиляции " + file + ":\n" +
                program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device_));
  }
  return program;
}

}
