# libnlse_metal: the Apple GPU backend's step, on VkFFT's Metal backend.
include(vkfft.cmake)

# kernels.metal, embedded as a string and compiled at run time, so no Metal
# toolchain is needed to build.
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/kernels.metal NLSE_METAL_KERNELS_SOURCE)
configure_file(kernels_source.h.in ${CMAKE_CURRENT_BINARY_DIR}/kernels_source.h @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_CURRENT_SOURCE_DIR}/kernels.metal)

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
