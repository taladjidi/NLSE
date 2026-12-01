# _nlse_mlx: the MLX primitive that encodes libnlse_metal's run into MLX's own
# command buffer. MLX has no stable C++ ABI, so it is built against the MLX of
# the build environment, the version pyproject.toml pins for both. A build
# without them fails: the MLX backend needs it. A standalone build names the
# Python that has them with -DPython_EXECUTABLE.
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT RESULT_VARIABLE nanobind_missing ERROR_QUIET)
execute_process(COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE MLX_ROOT RESULT_VARIABLE mlx_missing ERROR_QUIET)
if(nanobind_missing OR mlx_missing)
  message(FATAL_ERROR "_nlse_mlx needs mlx and nanobind, and ${Python_EXECUTABLE} lacks one: "
                      "install the versions pyproject.toml pins, or pass -DPython_EXECUTABLE=<that python>")
else()
  find_package(nanobind CONFIG REQUIRED)
  find_package(MLX CONFIG REQUIRED)
endif()

# Not STABLE_ABI: it shares MLX's nanobind domain, whose ABI tag is per Python.
nanobind_add_module(_nlse_mlx NB_STATIC LTO NOMINSIZE NB_DOMAIN mlx nlse_mlx.cpp)
target_link_libraries(_nlse_mlx PRIVATE mlx nlse_metal)
# libnlse_metal beside it in NLSE/_lib; libmlx in the mlx package beside NLSE.
set_target_properties(_nlse_mlx PROPERTIES INSTALL_RPATH "@loader_path;@loader_path/../../mlx/lib")
install(TARGETS _nlse_mlx LIBRARY DESTINATION ${NLSE_LIB_INSTALL_DIR})
