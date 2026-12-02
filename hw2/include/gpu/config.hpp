#pragma once

#include <cstddef>

namespace gpu {

struct LaunchConfig {
  size_t block_size = 256;
  size_t tile_size = 16;
};

}
