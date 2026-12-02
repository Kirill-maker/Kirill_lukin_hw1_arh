#include "context.hpp"

#include <algorithm>
#include <climits>
#include <initializer_list>

namespace gpu::detail {

namespace {

constexpr size_t kMaxReduceItems = 65536;

size_t reduce_groups(size_t len, size_t block) {
  return std::min((len + block - 1) / block, kMaxReduceItems / block);
}

size_t ceil_div(size_t a, size_t b) { return (a + b - 1) / b; }
size_t round_up(size_t a, size_t b) { return ceil_div(a, b) * b; }
bool is_power_of_two(size_t x) { return x != 0 && (x & (x - 1)) == 0; }

cl_uint to_cl_uint(size_t n) {
  if (n > UINT_MAX) {
    throw Error("размер массива больше UINT_MAX");
  }
  return static_cast<cl_uint>(n);
}

cl_int to_cl_int(size_t n) {
  if (n > INT_MAX) {
    throw Error("размер матрицы больше INT_MAX");
  }
  return static_cast<cl_int>(n);
}

void check_block(const Context &ctx, size_t block, const char *where) {
  if (block == 0 || block > ctx.max_block_size()) {
    throw Error(std::string(where) + ": block_size=" + std::to_string(block) +
                " вне диапазона [1, " + std::to_string(ctx.max_block_size()) +
                "]");
  }
}

void check_same_context(const Storage &a, const Storage &b) {
  if (a.ctx != b.ctx) {
    throw Error("операнды загружены через разные GPUManager");
  }
}

StoragePtr allocate(const ContextPtr &ctx, size_t bytes) {
  return std::make_shared<const Storage>(
      Storage{ctx, cl::Buffer(ctx->context(), CL_MEM_READ_WRITE, bytes), bytes});
}

StoragePtr run_elementwise(const char *name, const KernelSpec &spec,
                           std::initializer_list<const Storage *> inputs,
                           size_t n, size_t elem_bytes, size_t block) {
  const Storage &first = **inputs.begin();
  for (const Storage *in : inputs) {
    check_same_context(first, *in);
  }
  Context &ctx = *first.ctx;
  check_block(ctx, block, name);

  return translate_cl_errors(name, [&] {
    cl::Kernel kernel = ctx.kernel("elementwise.cl", name, spec);
    auto out = allocate(first.ctx, n * elem_bytes);
    cl_uint arg = 0;
    for (const Storage *in : inputs) {
      kernel.setArg(arg++, in->buffer);
    }
    kernel.setArg(arg++, out->buffer);
    kernel.setArg(arg++, to_cl_uint(n));
    ctx.enqueue(kernel, cl::NDRange(round_up(n, block)), cl::NDRange(block));
    return out;
  });
}

}

StoragePtr upload(const ContextPtr &ctx, const void *data, size_t bytes) {
  if (bytes == 0) {
    throw Error("нельзя загрузить пустой массив");
  }
  return translate_cl_errors("upload", [&] {
    auto storage = allocate(ctx, bytes);
    ctx->queue().enqueueWriteBuffer(storage->buffer, CL_TRUE, 0, bytes, data);
    return storage;
  });
}

void download(const Storage &src, void *dst, size_t bytes) {
  translate_cl_errors("store", [&] {
    src.ctx->queue().enqueueReadBuffer(src.buffer, CL_TRUE, 0, bytes, dst);
  });
}

StoragePtr launch_map(const KernelSpec &spec, const Storage &x, size_t n,
                      size_t elem_bytes, size_t block) {
  return run_elementwise("map", spec, {&x}, n, elem_bytes, block);
}

StoragePtr launch_map2(const KernelSpec &spec, const Storage &a,
                       const Storage &b, size_t n, size_t elem_bytes,
                       size_t block) {
  return run_elementwise("map2", spec, {&a, &b}, n, elem_bytes, block);
}

void launch_reduce(const KernelSpec &spec, const Storage &x, size_t n,
                   size_t acc_bytes, size_t block, void *result) {
  Context &ctx = *x.ctx;
  check_block(ctx, block, "gpu_reduce");
  if (!is_power_of_two(block)) {
    throw Error("gpu_reduce: block_size должен быть степенью двойки");
  }

  translate_cl_errors("gpu_reduce", [&] {
    const KernelSpec pass_spec{
        spec.defines + "#define WG_SIZE " + std::to_string(block) + "\n",
        spec.options};
    cl::Kernel first = ctx.kernel("reduce.cl", "reduce_first", pass_spec);
    cl::Kernel next = ctx.kernel("reduce.cl", "reduce_next", pass_spec);

    const auto run_pass = [&](cl::Kernel &kernel, const cl::Buffer &src,
                              const cl::Buffer &dst, size_t len) {
      const size_t groups = reduce_groups(len, block);
      kernel.setArg(0, src);
      kernel.setArg(1, dst);
      kernel.setArg(2, to_cl_uint(len));
      ctx.enqueue(kernel, cl::NDRange(groups * block), cl::NDRange(block));
      return groups;
    };

    const size_t max_groups = reduce_groups(n, block);
    const cl::Buffer partials[2] = {
        cl::Buffer(ctx.context(), CL_MEM_READ_WRITE, max_groups * acc_bytes),
        cl::Buffer(ctx.context(), CL_MEM_READ_WRITE, max_groups * acc_bytes)};

    size_t len = run_pass(first, x.buffer, partials[0], n);
    size_t src = 0;
    while (len > 1) {
      len = run_pass(next, partials[src], partials[1 - src], len);
      src = 1 - src;
    }
    ctx.queue().enqueueReadBuffer(partials[src], CL_TRUE, 0, acc_bytes, result);
  });
}

StoragePtr launch_matmul(const KernelSpec &spec, const char *kernel_name,
                         const Storage &a, const Storage &b, size_t m,
                         size_t n, size_t k, size_t elem_bytes, size_t tile) {
  check_same_context(a, b);
  Context &ctx = *a.ctx;
  if (tile == 0 || tile * tile > ctx.max_block_size()) {
    throw Error("gpu_matmul: tile_size^2 должен быть в [1, " +
                std::to_string(ctx.max_block_size()) + "]");
  }

  return translate_cl_errors("gpu_matmul", [&] {
    const KernelSpec tile_spec{
        spec.defines + "#define TS " + std::to_string(tile) + "\n",
        spec.options};
    cl::Kernel kernel = ctx.kernel("matmul.cl", kernel_name, tile_spec);
    auto c = allocate(a.ctx, m * n * elem_bytes);
    kernel.setArg(0, to_cl_int(m));
    kernel.setArg(1, to_cl_int(n));
    kernel.setArg(2, to_cl_int(k));
    kernel.setArg(3, a.buffer);
    kernel.setArg(4, b.buffer);
    kernel.setArg(5, c->buffer);
    ctx.enqueue(kernel, cl::NDRange(round_up(n, tile), round_up(m, tile)),
                cl::NDRange(tile, tile));
    return c;
  });
}

}
