include(CMakePackageConfigHelpers)
option(PI3D_BUNDLE_CUDA "Install CUDA runtime, cuBLAS and cuBLASLt in the cuda component" OFF)
set(PI3D_TURBOJPEG_LICENSE_DIR "${TURBOJPEG_PREFIX}/share/licenses/libjpeg-turbo" CACHE PATH "libjpeg-turbo source or license directory")
set(PI3D_JSON_LICENSE "/usr/share/licenses/nlohmann-json/LICENSE.MIT" CACHE FILEPATH "nlohmann/json license")
set(PI3D_CUDA_EULA "${CUDAToolkit_LIBRARY_ROOT}/EULA.txt" CACHE FILEPATH "CUDA toolkit EULA")

# Use the same layout for local prefixes, full archives and system-CUDA archives.
set_target_properties(pi3d pi3d-server pi3d_shared PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
install(TARGETS pi3d pi3d-server RUNTIME DESTINATION bin)
install(TARGETS pi3d_shared EXPORT Pi3DTargets LIBRARY DESTINATION lib NAMELINK_SKIP)
install(FILES include/pi3d/pi3d.h DESTINATION include/pi3d)
install(EXPORT Pi3DTargets NAMESPACE Pi3D:: DESTINATION lib/cmake/Pi3D)
configure_package_config_file(cmake/Pi3DConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/Pi3DConfig.cmake"
  INSTALL_DESTINATION lib/cmake/Pi3D)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/Pi3DConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/Pi3DConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/Pi3DConfigVersion.cmake"
  DESTINATION lib/cmake/Pi3D)

set(notices share/licenses/pi3d)
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION ${notices})
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION .)
# Ship the integration guides and the buildable SDK examples together. Links to
# source-only files in the guides point at the exact release, not a moving branch.
foreach(guide IN ITEMS integration c-api server-protocol)
  set(source "${PROJECT_SOURCE_DIR}/docs/${guide}.md")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
  file(READ "${source}" text)
  string(REGEX REPLACE "\\]\\(\\.\\./(README.md|tests/|tools/|src/|include/|cmake/|\\.github/)"
    "](https://github.com/AIGCPP/Pi3D.cpp/blob/v${PROJECT_VERSION}/\\1" text "${text}")
  file(WRITE "${PROJECT_BINARY_DIR}/docs/${guide}.md" "${text}")
  install(FILES "${PROJECT_BINARY_DIR}/docs/${guide}.md" DESTINATION share/doc/pi3d/docs)
endforeach()
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION share/doc/pi3d)
install(FILES examples/c/minimal.c DESTINATION share/doc/pi3d/examples/c)
install(FILES examples/consumer-cmake/CMakeLists.txt examples/consumer-cmake/main.c
  DESTINATION share/doc/pi3d/examples/consumer-cmake)
install(FILES "${xatlas_SOURCE_DIR}/LICENSE" DESTINATION ${notices}/xatlas)
install(FILES "${meshoptimizer_SOURCE_DIR}/LICENSE.md" DESTINATION ${notices}/meshoptimizer)
install(FILES "${PI3D_JSON_LICENSE}" DESTINATION ${notices}/nlohmann-json)
install(FILES "${PI3D_TURBOJPEG_LICENSE_DIR}/LICENSE.md" "${PI3D_TURBOJPEG_LICENSE_DIR}/README.ijg"
  DESTINATION ${notices}/libjpeg-turbo)

# Install the actual bytes under the SONAME, never an unresolvable symlink back into the build machine.
find_library(PI3D_TURBOJPEG_LIBRARY turbojpeg HINTS "${TURBOJPEG_LIBDIR}" REQUIRED)
file(REAL_PATH "${PI3D_TURBOJPEG_LIBRARY}" jpeg)
install(FILES "${jpeg}" DESTINATION lib RENAME libturbojpeg.so.0)
if(PI3D_BUNDLE_CUDA)
  foreach(lib IN ITEMS cudart cublas cublasLt)
    get_target_property(link CUDA::${lib} IMPORTED_LOCATION)
    file(REAL_PATH "${link}" resolved)
    if(NOT resolved MATCHES "lib${lib}\\.so\\.${CUDAToolkit_VERSION_MAJOR}([.]|$)")
      message(FATAL_ERROR "Expected a CUDA ${CUDAToolkit_VERSION_MAJOR} shared library, got ${resolved}")
    endif()
    install(FILES "${resolved}" DESTINATION lib RENAME lib${lib}.so.${CUDAToolkit_VERSION_MAJOR} COMPONENT cuda)
  endforeach()
  install(FILES "${PI3D_CUDA_EULA}" DESTINATION ${notices} RENAME EULA.txt COMPONENT cuda)
endif()
