# VkFFT 1.3.4 (MIT, https://github.com/DTolm/VkFFT/blob/v1.3.4/LICENSE), header
# only, and the metal-cpp its tarball ships (Apache-2.0, metal-cpp/LICENSE.txt).
# Patched for upstream issue 226 (vkfft_metal_autorelease.patch) and for launch
# offsets on Metal (vkfft_metal_launch_offset.patch). Downloaded by
# the build (cmake --build), not at configure time, once per machine: the
# tarball is kept in NLSE_VKFFT_DOWNLOAD_DIR, which ExternalProject reads
# instead of downloading again while its SHA-256 matches.
include(ExternalProject)

# The release tarball and its SHA-256, measured on the download. A local path
# works too; the environment's NLSE_VKFFT_URL is the default.
if(DEFINED ENV{NLSE_VKFFT_URL})
  set(NLSE_VKFFT_URL_DEFAULT "$ENV{NLSE_VKFFT_URL}")
else()
  set(NLSE_VKFFT_URL_DEFAULT "https://github.com/DTolm/VkFFT/archive/refs/tags/v1.3.4.tar.gz")
endif()
set(NLSE_VKFFT_URL "${NLSE_VKFFT_URL_DEFAULT}" CACHE STRING
    "VkFFT 1.3.4 release tarball: URL or local path")
set(NLSE_VKFFT_SHA256 b61055393adb3adc79009fe12401cbfbbdfba584e665e9c35fcbf4b32fb31f30)

# Where the tarball is kept between builds: the environment's
# NLSE_VKFFT_DOWNLOAD_DIR, else the user's cache, as NLSE/utils.py's get_cache_dir.
if(DEFINED ENV{NLSE_VKFFT_DOWNLOAD_DIR})
  set(NLSE_VKFFT_DOWNLOAD_DIR_DEFAULT "$ENV{NLSE_VKFFT_DOWNLOAD_DIR}")
elseif(APPLE)
  set(NLSE_VKFFT_DOWNLOAD_DIR_DEFAULT "$ENV{HOME}/Library/Caches/NLSE/vkfft")
elseif(DEFINED ENV{XDG_CACHE_HOME})
  set(NLSE_VKFFT_DOWNLOAD_DIR_DEFAULT "$ENV{XDG_CACHE_HOME}/NLSE/vkfft")
else()
  set(NLSE_VKFFT_DOWNLOAD_DIR_DEFAULT "$ENV{HOME}/.cache/NLSE/vkfft")
endif()
set(NLSE_VKFFT_DOWNLOAD_DIR "${NLSE_VKFFT_DOWNLOAD_DIR_DEFAULT}" CACHE PATH
    "Directory the VkFFT tarball is kept in between builds")

set(NLSE_VKFFT_PATCHES ${CMAKE_CURRENT_SOURCE_DIR}/vkfft_metal_autorelease.patch
    ${CMAKE_CURRENT_SOURCE_DIR}/vkfft_metal_launch_offset.patch)
# The source directory is named by the patches' digest: another patch set extracts
# afresh (ExternalProject's urlinfo names it) instead of patching a patched tree.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${NLSE_VKFFT_PATCHES})
# patch: -N refuses a hunk already applied, -F 0 one that needs fuzz, -t asks
# nothing; any refusal exits non-zero and fails the build.
set(NLSE_VKFFT_PATCHED "")
set(NLSE_VKFFT_PATCH_COMMAND "")
foreach(patch_file IN LISTS NLSE_VKFFT_PATCHES)
  file(READ ${patch_file} patch_text)
  string(APPEND NLSE_VKFFT_PATCHED "${patch_text}")
  list(APPEND NLSE_VKFFT_PATCH_COMMAND COMMAND patch -p1 -N -F 0 -t -i ${patch_file})
endforeach()
list(REMOVE_AT NLSE_VKFFT_PATCH_COMMAND 0)  # the first is PATCH_COMMAND's own
string(SHA256 NLSE_VKFFT_DIGEST "${NLSE_VKFFT_PATCHED}")
string(SUBSTRING ${NLSE_VKFFT_DIGEST} 0 12 NLSE_VKFFT_DIGEST)
set(NLSE_VKFFT_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/vkfft-src-${NLSE_VKFFT_DIGEST})
ExternalProject_Add(nlse_vkfft_source
  URL ${NLSE_VKFFT_URL}
  URL_HASH SHA256=${NLSE_VKFFT_SHA256}
  DOWNLOAD_DIR ${NLSE_VKFFT_DOWNLOAD_DIR}
  DOWNLOAD_NAME vkfft-1.3.4.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_DIR ${NLSE_VKFFT_SOURCE}
  PATCH_COMMAND ${NLSE_VKFFT_PATCH_COMMAND}
  CONFIGURE_COMMAND ""
  BUILD_COMMAND ""
  INSTALL_COMMAND "")
