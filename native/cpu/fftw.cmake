# FFTW 3.3.11 (GPL-2.0-or-later, https://www.fftw.org/fftw3_doc/License-and-Copyright.html),
# built from its release tarball by its own configure: static, PIC, its symbols
# hidden, single and double, every SIMD flavour of the architecture compiled in
# and picked at run time. Linked into nlse_cpu with the transforms (fft.cpp).
#
# Built once per machine and key, at configure time, into a prefix kept
# between builds (NLSE_FFTW_PREFIX), so that wheels built in fresh directories
# (the packaging tests, CI) reuse it rather than rebuild FFTW each time.
# FFTW's configure needs a C compiler and make; the core's project enables only CXX.
enable_language(C)
include(ProcessorCount)
find_package(Threads REQUIRED)

# The release tarball and its SHA-256 (of https://www.fftw.org/fftw-3.3.11.tar.gz,
# whose published MD5 is 40ec8d0447d03b8f01f8c90aa77bd16f). A local path works
# too; the environment's NLSE_FFTW_URL is the default.
if(DEFINED ENV{NLSE_FFTW_URL})
  set(NLSE_FFTW_URL_DEFAULT "$ENV{NLSE_FFTW_URL}")
else()
  set(NLSE_FFTW_URL_DEFAULT "https://www.fftw.org/fftw-3.3.11.tar.gz")
endif()
set(NLSE_FFTW_URL "${NLSE_FFTW_URL_DEFAULT}" CACHE STRING
    "FFTW 3.3.11 release tarball: URL or local path")
set(NLSE_FFTW_SHA256 5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1)

# Where built FFTWs are kept, one directory per key: the environment's
# NLSE_FFTW_PREFIX, else the user's cache, as NLSE/utils.py's get_cache_dir.
if(DEFINED ENV{NLSE_FFTW_PREFIX})
  set(NLSE_FFTW_PREFIX_DEFAULT "$ENV{NLSE_FFTW_PREFIX}")
elseif(APPLE)
  set(NLSE_FFTW_PREFIX_DEFAULT "$ENV{HOME}/Library/Caches/NLSE/fftw")
elseif(DEFINED ENV{XDG_CACHE_HOME})
  set(NLSE_FFTW_PREFIX_DEFAULT "$ENV{XDG_CACHE_HOME}/NLSE/fftw")
else()
  set(NLSE_FFTW_PREFIX_DEFAULT "$ENV{HOME}/.cache/NLSE/fftw")
endif()
set(NLSE_FFTW_PREFIX "${NLSE_FFTW_PREFIX_DEFAULT}" CACHE PATH
    "Directory the built FFTW libraries are kept in, one per key")

# SIMD codelets compiled in, by architecture. FFTW chooses among them at run
# time (cpuid on x86); NEON is part of every arm64 core.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(NLSE_FFTW_SIMD --enable-sse2 --enable-avx --enable-avx2)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
  set(NLSE_FFTW_SIMD --enable-neon)
else()
  message(FATAL_ERROR "FFTW: no SIMD set for ${CMAKE_SYSTEM_PROCESSOR}")
endif()
set(NLSE_FFTW_OPTIONS --enable-threads --disable-shared --enable-static --with-pic
    --disable-fortran --disable-doc ${NLSE_FFTW_SIMD})
set(NLSE_FFTW_CPPFLAGS -fvisibility=hidden)

# The key: everything the libraries depend on. Another tarball, option,
# compiler or target builds into a directory of its own; the compiler by name
# and version, not path (cc and gcc, or cc and clang, are one compiler).
string(SHA256 NLSE_FFTW_KEY_HASH
  "${NLSE_FFTW_SHA256};${NLSE_FFTW_OPTIONS};${NLSE_FFTW_CPPFLAGS};\
${CMAKE_C_COMPILER_ID};${CMAKE_C_COMPILER_VERSION};${CMAKE_OSX_ARCHITECTURES};\
${CMAKE_OSX_DEPLOYMENT_TARGET};${CMAKE_OSX_SYSROOT}")
string(SUBSTRING "${NLSE_FFTW_KEY_HASH}" 0 16 NLSE_FFTW_KEY_HASH)
set(NLSE_FFTW_HOME
    "${NLSE_FFTW_PREFIX}/fftw-3.3.11-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}-${NLSE_FFTW_KEY_HASH}")
set(NLSE_FFTW_STAMP "${NLSE_FFTW_HOME}/nlse-fftw.stamp")

ProcessorCount(NLSE_FFTW_JOBS)
if(NLSE_FFTW_JOBS EQUAL 0)
  set(NLSE_FFTW_JOBS 1)
else()
  # ProcessorCount found the count.
endif()

# Runs one build step, its output in LOG; a failure stops the configure.
function(nlse_fftw_run LOG)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE result OUTPUT_FILE "${LOG}"
                  ERROR_FILE "${LOG}.err")
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "FFTW: `${ARGN}` failed (${result}); see ${LOG} and ${LOG}.err")
  else()
    # the step succeeded
  endif()
endfunction()

# Puts the tarball at TARBALL, checked against NLSE_FFTW_SHA256.
function(nlse_fftw_fetch TARBALL)
  if(EXISTS "${NLSE_FFTW_URL}")
    file(COPY_FILE "${NLSE_FFTW_URL}" "${TARBALL}")
  else()
    file(DOWNLOAD "${NLSE_FFTW_URL}" "${TARBALL}" STATUS status)
    list(GET status 0 code)
    if(NOT code EQUAL 0)
      message(FATAL_ERROR "FFTW: downloading ${NLSE_FFTW_URL} failed: ${status}. Set "
              "NLSE_FFTW_URL to a local copy of fftw-3.3.11.tar.gz (docs/installation.md).")
    else()
      # downloaded
    endif()
  endif()
  file(SHA256 "${TARBALL}" found)
  if(NOT found STREQUAL NLSE_FFTW_SHA256)
    message(FATAL_ERROR "FFTW: ${NLSE_FFTW_URL} has SHA-256 ${found}, not ${NLSE_FFTW_SHA256}")
  else()
    # the release tarball
  endif()
endfunction()

# Configures, builds and installs one precision from WORK's source into WORK/home.
function(nlse_fftw_build WORK PRECISION)
  set(options ${NLSE_FFTW_OPTIONS})
  if(PRECISION STREQUAL "float")
    list(APPEND options --enable-float)
  else()
    # double is the configure default
  endif()
  set(build "${WORK}/build-${PRECISION}")
  file(MAKE_DIRECTORY "${build}" "${WORK}/home")
  message(STATUS "FFTW: building ${PRECISION}, once for this key (a few minutes)")
  nlse_fftw_run("${build}/configure.log" ${CMAKE_COMMAND} -E chdir "${build}"
    "${WORK}/fftw-3.3.11/configure" "--prefix=${WORK}/home" ${options}
    "CC=${CMAKE_C_COMPILER}" "CPPFLAGS=${NLSE_FFTW_CPPFLAGS}")
  nlse_fftw_run("${build}/make.log" make -C "${build}" -j${NLSE_FFTW_JOBS})
  nlse_fftw_run("${build}/install.log" make -C "${build}" install)
endfunction()

# Builds both precisions in a scratch directory beside NLSE_FFTW_HOME, then
# renames it into place: a build killed midway leaves no half-built key.
function(nlse_fftw_publish)
  string(RANDOM LENGTH 12 token)
  set(work "${NLSE_FFTW_PREFIX}/.build-${token}")
  file(MAKE_DIRECTORY "${work}")
  nlse_fftw_fetch("${work}/fftw-3.3.11.tar.gz")
  file(ARCHIVE_EXTRACT INPUT "${work}/fftw-3.3.11.tar.gz" DESTINATION "${work}")
  nlse_fftw_build("${work}" float)
  nlse_fftw_build("${work}" double)
  file(COPY_FILE "${work}/fftw-3.3.11/COPYING" "${work}/home/COPYING")
  file(WRITE "${work}/home/nlse-fftw.stamp" "${NLSE_FFTW_URL}\n")
  file(RENAME "${work}/home" "${NLSE_FFTW_HOME}")
  file(REMOVE_RECURSE "${work}")
endfunction()

file(MAKE_DIRECTORY "${NLSE_FFTW_PREFIX}")
file(LOCK "${NLSE_FFTW_HOME}.lock" GUARD FILE TIMEOUT 3600 RESULT_VARIABLE locked)
if(NOT locked EQUAL 0)
  message(FATAL_ERROR "FFTW: could not lock ${NLSE_FFTW_HOME}.lock: ${locked}")
elseif(EXISTS "${NLSE_FFTW_STAMP}")
  message(STATUS "FFTW: reusing ${NLSE_FFTW_HOME}")
else()
  file(REMOVE_RECURSE "${NLSE_FFTW_HOME}")  # no stamp: not one this file published
  nlse_fftw_publish()
endif()
file(LOCK "${NLSE_FFTW_HOME}.lock" RELEASE)

foreach(LIB IN ITEMS f "")
  add_library(nlse_fftw3${LIB} STATIC IMPORTED)
  set_target_properties(nlse_fftw3${LIB} PROPERTIES
    IMPORTED_LOCATION "${NLSE_FFTW_HOME}/lib/libfftw3${LIB}.a"
    INTERFACE_INCLUDE_DIRECTORIES "${NLSE_FFTW_HOME}/include")
  add_library(nlse_fftw3${LIB}_threads STATIC IMPORTED)
  set_target_properties(nlse_fftw3${LIB}_threads PROPERTIES
    IMPORTED_LOCATION "${NLSE_FFTW_HOME}/lib/libfftw3${LIB}_threads.a"
    INTERFACE_LINK_LIBRARIES "nlse_fftw3${LIB};Threads::Threads")
endforeach()

target_sources(nlse_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/fft.cpp)
target_link_libraries(nlse_cpu PRIVATE nlse_fftw3f_threads nlse_fftw3_threads)
# FFTW's licence, shipped beside the library it is linked into.
install(FILES "${NLSE_FFTW_HOME}/COPYING" DESTINATION "${NLSE_LIB_INSTALL_DIR}"
        RENAME FFTW-COPYING)
