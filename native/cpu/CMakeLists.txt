# libnlse_cpu: the CPU kernels and the thread pool they run on. The kernels
# are compiled once per instruction set (the *_isa.cpp files) and
# the best one the CPU has is chosen at load: no -march=native.
set(NLSE_CPU_ISA_FLAGS_scalar "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(NLSE_CPU_ISAS scalar sse41 avx2)
  set(NLSE_CPU_ISA_FLAGS_sse41 -msse4.1)
  set(NLSE_CPU_ISA_FLAGS_avx2 -mavx2 -mfma)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
  set(NLSE_CPU_ISAS scalar neon)
  set(NLSE_CPU_ISA_FLAGS_neon "")
else()
  message(FATAL_ERROR "libnlse_cpu targets x86-64 and arm64, not ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# No contraction but the mad() a kernel asks for, so each ISA's bits follow
# from the source alone; no errno, so sqrt is one instruction.
set(NLSE_CPU_FP_FLAGS -ffp-contract=off -fno-math-errno)
set(NLSE_CPU_WARNINGS -Wall -Wextra -Wpedantic)

add_library(nlse_cpu SHARED abi.cpp blocked.cpp kernels.cpp line.cpp noise.cpp pool.cpp
  radial.cpp spectral.cpp)
# GCC keeps a float ?: that may trap as a branch, which leaves the noise's
# loops scalar (clang assumes no traps already); no operation rounds otherwise.
set_source_files_properties(noise.cpp PROPERTIES COMPILE_OPTIONS -fno-trapping-math)
foreach(isa IN LISTS NLSE_CPU_ISAS)
  string(TOUPPER "${isa}" ISA)
  add_library(nlse_cpu_${isa} OBJECT kernels_isa.cpp line_isa.cpp spectral_isa.cpp)
  target_include_directories(nlse_cpu_${isa} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_definitions(nlse_cpu_${isa} PRIVATE NLSE_ISA=${isa} NLSE_ISA_${ISA}=1)
  target_compile_options(nlse_cpu_${isa} PRIVATE
    ${NLSE_CPU_ISA_FLAGS_${isa}} ${NLSE_CPU_FP_FLAGS} ${NLSE_CPU_WARNINGS})
  set_target_properties(nlse_cpu_${isa} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_sources(nlse_cpu PRIVATE $<TARGET_OBJECTS:nlse_cpu_${isa}>)
endforeach()

find_package(Threads REQUIRED)
target_include_directories(nlse_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(nlse_cpu PRIVATE ${NLSE_CPU_FP_FLAGS} ${NLSE_CPU_WARNINGS})
target_link_libraries(nlse_cpu PRIVATE Threads::Threads)
install(TARGETS nlse_cpu LIBRARY DESTINATION "${NLSE_LIB_INSTALL_DIR}")
include(${CMAKE_CURRENT_SOURCE_DIR}/fftw.cmake)
