cmake_minimum_required(VERSION 3.16)
project(Pi3DExample LANGUAGES C)

find_package(Pi3D CONFIG REQUIRED)
add_executable(pi3d-example-c main.c)
target_compile_features(pi3d-example-c PRIVATE c_std_99)
target_link_libraries(pi3d-example-c PRIVATE Pi3D::pi3d)
