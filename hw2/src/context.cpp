#include "context.hpp"

#include <algorithm>
#include <cctype>

#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

namespace gpu::detail {

namespace {

double profiling_ns_per_unit() {
#ifdef __APPLE__
  mach_timebase_info_data_t timebase{};
  mach_timebase_info(&timebase);
  return double(timebase.numer) / double(timebase.denom);
#else
  return 1.0;
#endif
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

bool matches_vendor(const cl::Platform &platform, const cl::Device &device,
                    const std::string &vendor) {
  if (vendor.empty()) {
    return true;
  }
  const std::string where = to_lower(platform.getInfo<CL_PLATFORM_NAME>() + " " +
                                     device.getInfo<CL_DEVICE_VENDOR>() + " " +
                                     device.getInfo<CL_DEVICE_NAME>());
  return where.find(to_lower(vendor)) != std::string::npos;
}

cl::Device select_gpu_device(const std::string &vendor, size_t index) {
  std::vector<cl::Platform> platforms;
  cl::Platform::get(&platforms);

  std::vector<cl::Device> candidates;
  for (const auto &platform : platforms) {
    std::vector<cl::Device> devices;
    try {
      platform.getDevices(CL_DEVICE_TYPE_GPU, &devices);
    } catch (const cl::Error &) {
      continue;
    }
    for (const auto &device : devices) {
      if (matches_vendor(platform, device, vendor)) {
        candidates.push_back(device);
      }
    }
  }
  if (index >= candidates.size()) {
    throw Error("GPU-устройство не найдено: vendor='" + vendor +
                "', index=" + std::to_string(index));
  }
  return candidates[index];
}

bool has_fp64_extension(const cl::Device &device) {
  return device.getInfo<CL_DEVICE_EXTENSIONS>().find("cl_khr_fp64") !=
         std::string::npos;
}

}

Context::Context(const std::string &vendor, size_t index)
    : device_(select_gpu_device(vendor, index)), context_(device_),
      queue_(context_, device_, CL_QUEUE_PROFILING_ENABLE),
      kernels_(context_, device_), fp64_(has_fp64_extension(device_)),
      max_block_(device_.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>()) {}

void Context::enqueue(const cl::Kernel &kernel, const cl::NDRange &global,
                      const cl::NDRange &local) {
  if (!profiling_) {
    queue_.enqueueNDRangeKernel(kernel, cl::NullRange, global, local);
    return;
  }
  cl::Event event;
  queue_.enqueueNDRangeKernel(kernel, cl::NullRange, global, local, nullptr,
                              &event);
  events_.push_back(event);
}

double Context::take_kernel_time_ms() {
  static const double ns_per_unit = profiling_ns_per_unit();
  double total_units = 0.0;
  for (const auto &event : events_) {
    event.wait();
    total_units += double(event.getProfilingInfo<CL_PROFILING_COMMAND_END>() -
                          event.getProfilingInfo<CL_PROFILING_COMMAND_START>());
  }
  events_.clear();
  return total_units * ns_per_unit / 1e6;
}

}
