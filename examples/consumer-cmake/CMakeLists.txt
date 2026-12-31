# Consume an installed or unpacked Pi3D package without a CUDA toolkit:
#   cmake -S examples/consumer-cmake -B build-consumer -DCMAKE_PREFIX_PATH=/path/to/pi3d
#   cmake --build build-consumer && ctest --test-dir build-consumer --output-on-failure
cmake_minimum_required(VERSION 3.21)
project(Pi3DConsumer LANGUAGES C)

find_package(Pi3D 0.1 CONFIG REQUIRED)
if(NOT IS_DIRECTORY "${Pi3D_RUNTIME_DIR}")
  message(FATAL_ERROR "Invalid Pi3D_RUNTIME_DIR: ${Pi3D_RUNTIME_DIR}")
endif()
if(NOT "${Pi3D_CUDA_MAJOR}" MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "Invalid Pi3D_CUDA_MAJOR: ${Pi3D_CUDA_MAJOR}")
endif()

add_executable(pi3d_consumer main.c)
target_link_libraries(pi3d_consumer PRIVATE Pi3D::pi3d)

enable_testing()
add_test(NAME consumer COMMAND pi3d_consumer)
