#include "gpu/manager.hpp"

#include "context.hpp"

namespace gpu {

GPUManager::GPUManager(const std::string &vendor, size_t index)
    : ctx_(detail::translate_cl_errors("GPUManager", [&] {
        return std::make_shared<detail::Context>(vendor, index);
      })) {}

void GPUManager::sync() const {
  detail::translate_cl_errors("sync", [&] { ctx_->queue().finish(); });
}

std::string GPUManager::device_name() const {
  return ctx_->device().getInfo<CL_DEVICE_NAME>();
}

bool GPUManager::supports_fp64() const { return ctx_->supports_fp64(); }

size_t GPUManager::max_block_size() const { return ctx_->max_block_size(); }

size_t GPUManager::cached_programs() const { return ctx_->cached_programs(); }

void GPUManager::enable_profiling(bool on) { ctx_->enable_profiling(on); }

double GPUManager::take_kernel_time_ms() {
  return detail::translate_cl_errors("take_kernel_time_ms",
                                     [&] { return ctx_->take_kernel_time_ms(); });
}

void GPUManager::require_fp64() const {
  if (!supports_fp64()) {
    throw Error("устройство " + device_name() +
                " не поддерживает float64 (нет cl_khr_fp64)");
  }
}

}
