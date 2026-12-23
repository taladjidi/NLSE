# The native core: one shared library per backend, each a plain C ABI loaded by NLSE/_native.py through
# ctypes, except _nlse_mlx, the MLX extension module. Built by scikit-build-core into the wheel's
# NLSE/_lib/, or alone: see docs/contributing.md.
cmake_minimum_required(VERSION 3.21)
project(nlse_native LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Only what a header marks NLSE_<BACKEND>_API is exported.
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Where every backend installs its library, relative to the install prefix
# (the wheel's platlib, or the source tree for a standalone build).
set(NLSE_LIB_INSTALL_DIR "NLSE/_lib")

add_subdirectory(cpu)
if(APPLE)
  add_subdirectory(metal)
  add_subdirectory(mlx)
endif()
