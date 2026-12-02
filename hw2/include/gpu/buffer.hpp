#pragma once

#include "gpu/detail/backend.hpp"
#include "gpu/types.hpp"

#include <utility>
#include <vector>

namespace gpu {

template <typename T> class GPUBuffer {
  static_assert(sizeof(type_info<T>) > 0, "тип не поддерживается");

public:
  GPUBuffer(detail::StoragePtr storage, size_t rows, size_t cols)
      : storage_(std::move(storage)), rows_(rows), cols_(cols) {}

  size_t size() const { return rows_ * cols_; }
  size_t rows() const { return rows_; }
  size_t cols() const { return cols_; }

  std::vector<T> store() const {
    std::vector<T> host(size());
    detail::download(*storage_, host.data(), host.size() * sizeof(T));
    return host;
  }

  const detail::Storage &storage() const { return *storage_; }

private:
  detail::StoragePtr storage_;
  size_t rows_;
  size_t cols_;
};

}
