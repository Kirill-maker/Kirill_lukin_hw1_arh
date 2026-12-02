cmake_minimum_required(VERSION 3.20)
project(hw2_gpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCL REQUIRED)

find_path(OPENCL_HPP_INCLUDE_DIR CL/opencl.hpp
  HINTS /opt/homebrew/opt/opencl-clhpp-headers/include
        /usr/local/opt/opencl-clhpp-headers/include)
if(NOT OPENCL_HPP_INCLUDE_DIR)
  message(FATAL_ERROR "Не найден CL/opencl.hpp: установите opencl-clhpp-headers")
endif()

include(FetchContent)

find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.7.1)
  FetchContent_MakeAvailable(Catch2)
endif()

find_package(benchmark QUIET)
if(NOT benchmark_FOUND)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1)
  FetchContent_MakeAvailable(benchmark)
endif()

add_library(gpu_ops STATIC
  src/context.cpp
  src/kernel_cache.cpp
  src/launch.cpp
  src/manager.cpp
)
target_include_directories(gpu_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(gpu_ops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(gpu_ops PRIVATE ${OPENCL_HPP_INCLUDE_DIR})
target_link_libraries(gpu_ops PRIVATE OpenCL::OpenCL)
target_compile_definitions(gpu_ops PRIVATE
  CL_HPP_TARGET_OPENCL_VERSION=120
  CL_HPP_MINIMUM_OPENCL_VERSION=120
  CL_HPP_ENABLE_EXCEPTIONS
  CL_SILENCE_DEPRECATION
  HW2_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels")

add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE gpu_ops)

add_executable(hw2_tests
  tests/test_common.cpp
  tests/test_buffer.cpp
  tests/test_elementwise.cpp
  tests/test_activations.cpp
  tests/test_reduce.cpp
  tests/test_matmul.cpp
)
target_link_libraries(hw2_tests PRIVATE gpu_ops Catch2::Catch2WithMain)

add_executable(hw2_bench bench/bench_main.cpp)
target_link_libraries(hw2_bench PRIVATE gpu_ops benchmark::benchmark)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME hw2_tests COMMAND hw2_tests)
endif()
