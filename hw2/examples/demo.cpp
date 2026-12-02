#include "gpu/ops.hpp"

#include <iostream>
#include <vector>

using namespace gpu;

int main(int argc, char **argv) {
  try {
    GPUManager gpu_mgr(argc > 1 ? argv[1] : "", 0);
    std::cout << "Устройство: " << gpu_mgr.device_name()
              << (gpu_mgr.supports_fp64() ? " (fp64: да)" : " (fp64: нет)")
              << "\n";

    const std::vector<float32_t> x_data = {1, 2, 3, 4, 5, 6};
    const std::vector<float32_t> y_data = {6, 5, 4, 3, 2, 1};

    const auto x_vec = gpu_mgr.load_1d(x_data);
    const auto y_vec = gpu_mgr.load_1d(y_data);
    const auto z = gpu_add(x_vec, y_vec);

    const auto a = gpu_mgr.load_2d(2, 3, x_data);
    const auto b = gpu_mgr.load_2d(3, 2, y_data);
    const auto c = gpu_matmul(2, 2, 3, a, b);

    gpu_mgr.sync();

    std::cout << "x + y      =";
    for (const float v : z.store()) {
      std::cout << ' ' << v;
    }
    std::cout << "\nA * B      =";
    for (const float v : c.store()) {
      std::cout << ' ' << v;
    }
    std::cout << "\nsilu(x)    =";
    for (const float v : gpu_silu(x_vec).store()) {
      std::cout << ' ' << v;
    }
    std::cout << "\nsum(x)     = " << gpu_sum(x_vec)
              << "\nmean(x)    = " << gpu_mean(x_vec) << "\n";
  } catch (const Error &e) {
    std::cerr << "Ошибка: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
