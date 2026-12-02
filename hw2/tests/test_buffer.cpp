#include "test_common.hpp"

#include <catch2/catch_template_test_macros.hpp>

using gpu::float32_t;
using gpu::float64_t;

TEMPLATE_TEST_CASE("GPUBuffer: load_1d -> store возвращает те же данные",
                   "[buffer]", int32_t, float32_t, float64_t) {
  test::skip_if_unsupported<TestType>();
  const auto data = test::random_vector<TestType>(1000, TestType(-100), TestType(100));

  const auto buf = test::manager().load_1d(data);

  CHECK(buf.size() == data.size());
  CHECK(buf.rows() == 1);
  CHECK(buf.store() == data);
}

TEST_CASE("GPUBuffer: load_2d хранит форму и проверяет размер", "[buffer]") {
  const std::vector<float> data(6, 1.0f);

  const auto m = test::manager().load_2d(2, 3, data);

  CHECK(m.rows() == 2);
  CHECK(m.cols() == 3);
  CHECK_THROWS_AS(test::manager().load_2d(4, 4, data), gpu::Error);
}

TEST_CASE("GPUBuffer: пустой массив не загружается", "[buffer]") {
  CHECK_THROWS_AS(test::manager().load_1d(std::vector<float>{}), gpu::Error);
}

TEST_CASE("GPUBuffer: копия разделяет данные и переживает менеджер",
          "[buffer]") {
  std::vector<int32_t> result;
  {
    gpu::GPUManager mgr(test::vendor());
    const auto a = mgr.load_1d(std::vector<int32_t>{1, 2, 3});
    const auto copy = a;
    const auto sum = gpu::gpu_add(a, copy);
    result = sum.store();
  }
  CHECK(result == std::vector<int32_t>{2, 4, 6});
}

TEST_CASE("GPUManager: неизвестный вендор -> gpu::Error", "[manager]") {
  CHECK_THROWS_AS(gpu::GPUManager("no-such-vendor"), gpu::Error);
}

TEST_CASE("GPUManager: double без cl_khr_fp64 -> понятная ошибка",
          "[manager]") {
  if (test::manager().supports_fp64()) {
    SKIP("устройство поддерживает fp64");
  }
  CHECK_THROWS_AS(test::manager().load_1d(std::vector<double>{1.0}),
                  gpu::Error);
}

TEST_CASE("KernelCache: программа собирается один раз", "[cache]") {
  gpu::GPUManager mgr(test::vendor());
  const auto a = mgr.load_1d(std::vector<float>(100, 1.0f));

  (void)gpu::gpu_add(a, a);
  const size_t after_first = mgr.cached_programs();
  for (int i = 0; i < 5; ++i) {
    (void)gpu::gpu_add(a, a);
  }
  (void)gpu::gpu_sub(a, a);
  mgr.sync();

  CHECK(after_first == 1);
  CHECK(mgr.cached_programs() == 2);
}

TEST_CASE("Операнды из разных менеджеров -> gpu::Error", "[manager]") {
  gpu::GPUManager other(test::vendor());
  const auto a = test::manager().load_1d(std::vector<float>{1, 2});
  const auto b = other.load_1d(std::vector<float>{1, 2});

  CHECK_THROWS_AS(gpu::gpu_add(a, b), gpu::Error);
}
