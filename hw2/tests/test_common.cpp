#include "test_common.hpp"

#include <cstdlib>

namespace test {

std::string vendor() {
  const char *env = std::getenv("HW2_GPU_VENDOR");
  return env ? env : "";
}

gpu::GPUManager &manager() {
  static gpu::GPUManager mgr(vendor());
  return mgr;
}

}
