# libnlse_metal: the Apple GPU backend's step, on VkFFT's Metal backend.
include(vkfft.cmake)

# kernels.metal, embedded as a string and compiled at run time, so no Metal
# toolchain is needed to build. Its #include "chi_medium.h" is the package's
# shared source, inlined at complex64 (templating.FLOAT_TYPES["Metal"]); its
# #include "rotation.metal" the rotation MLX's kernels share, inlined as it is, as
# its #include "fused_axis.metal", the passes of a plane's axes. loss_series.h is
# shared source too, filled and inlined as chi_medium.h is.
set(NLSE_AXIS_SOURCE_FILE ${CMAKE_CURRENT_SOURCE_DIR}/fused_axis.metal)
set(NLSE_CHI_HEADER ${PROJECT_SOURCE_DIR}/../NLSE/kernels/shared_source/chi_medium.h)
set(NLSE_LOSS_HEADER ${PROJECT_SOURCE_DIR}/../NLSE/kernels/shared_source/loss_series.h)
set(NLSE_ROTATION_HEADER ${PROJECT_SOURCE_DIR}/../NLSE/kernels/mlx_source/rotation.metal)
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/kernels.metal NLSE_METAL_KERNELS_SOURCE)
file(READ ${NLSE_ROTATION_HEADER} NLSE_ROTATION_SOURCE)
string(REPLACE "#include \"rotation.metal\"" "${NLSE_ROTATION_SOURCE}" NLSE_METAL_KERNELS_SOURCE
               "${NLSE_METAL_KERNELS_SOURCE}")
file(READ ${NLSE_AXIS_SOURCE_FILE} NLSE_AXIS_SOURCE)
string(REPLACE "#include \"fused_axis.metal\"" "${NLSE_AXIS_SOURCE}" NLSE_METAL_KERNELS_SOURCE
               "${NLSE_METAL_KERNELS_SOURCE}")
file(READ ${NLSE_CHI_HEADER} NLSE_CHI_SOURCE)
string(REPLACE "{{FP2_TYPE}}" "float2" NLSE_CHI_SOURCE "${NLSE_CHI_SOURCE}")
string(REPLACE "{{FP_TYPE}}" "float" NLSE_CHI_SOURCE "${NLSE_CHI_SOURCE}")
# The header uses these two of templating.FLOAT_TYPES["Metal"]; any other
# placeholder would reach the Metal compiler, which fails only at run time.
string(FIND "${NLSE_CHI_SOURCE}" "{{" NLSE_CHI_PLACEHOLDER)
if(NOT NLSE_CHI_PLACEHOLDER EQUAL -1)
  message(FATAL_ERROR "${NLSE_CHI_HEADER}: a {{...}} placeholder this file does not fill")
endif()
string(REPLACE "#include \"chi_medium.h\"" "${NLSE_CHI_SOURCE}" NLSE_METAL_KERNELS_SOURCE
               "${NLSE_METAL_KERNELS_SOURCE}")
file(READ ${NLSE_LOSS_HEADER} NLSE_LOSS_SOURCE)
string(REPLACE "{{FP_TYPE}}" "float" NLSE_LOSS_SOURCE "${NLSE_LOSS_SOURCE}")
string(FIND "${NLSE_LOSS_SOURCE}" "{{" NLSE_LOSS_PLACEHOLDER)
if(NOT NLSE_LOSS_PLACEHOLDER EQUAL -1)
  message(FATAL_ERROR "${NLSE_LOSS_HEADER}: a {{...}} placeholder this file does not fill")
endif()
string(REPLACE "#include \"loss_series.h\"" "${NLSE_LOSS_SOURCE}" NLSE_METAL_KERNELS_SOURCE
               "${NLSE_METAL_KERNELS_SOURCE}")
configure_file(kernels_source.h.in ${CMAKE_CURRENT_BINARY_DIR}/kernels_source.h @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_CURRENT_SOURCE_DIR}/kernels.metal ${NLSE_AXIS_SOURCE_FILE}
             ${NLSE_CHI_HEADER} ${NLSE_ROTATION_HEADER}
             ${NLSE_LOSS_HEADER})

add_library(nlse_metal SHARED abi.cpp step.cpp)
add_dependencies(nlse_metal nlse_vkfft_source)
target_include_directories(nlse_metal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(nlse_metal SYSTEM PRIVATE ${CMAKE_CURRENT_BINARY_DIR}
                           ${NLSE_VKFFT_SOURCE}/vkFFT ${NLSE_VKFFT_SOURCE}/metal-cpp)
target_compile_definitions(nlse_metal PRIVATE VKFFT_BACKEND=5)
target_link_libraries(nlse_metal PRIVATE "-framework Foundation" "-framework Metal"
                      "-framework QuartzCore")
# metal-cpp marks its symbols for export; only the C ABI leaves the library.
target_link_options(nlse_metal PRIVATE
                    "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exports.txt")
set_property(TARGET nlse_metal APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exports.txt)
install(TARGETS nlse_metal LIBRARY DESTINATION ${NLSE_LIB_INSTALL_DIR})
# Both are compiled into the library, so their licences ship beside it.
install(FILES ${NLSE_VKFFT_SOURCE}/LICENSE DESTINATION ${NLSE_LIB_INSTALL_DIR}
        RENAME LICENSE.VkFFT)
install(FILES ${NLSE_VKFFT_SOURCE}/metal-cpp/LICENSE.txt DESTINATION ${NLSE_LIB_INSTALL_DIR}
        RENAME LICENSE.metal-cpp)
