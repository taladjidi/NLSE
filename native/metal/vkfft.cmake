# VkFFT 1.3.4 (MIT, https://github.com/DTolm/VkFFT/blob/v1.3.4/LICENSE), header
# only, and the metal-cpp its tarball ships (Apache-2.0, metal-cpp/LICENSE.txt).
# Patched for upstream issue 226 (vkfft_metal_autorelease.patch). Downloaded by
# the build (cmake --build), not at configure time.
include(ExternalProject)

# The release tarball and its SHA-256, measured on the download. A local path works too.
set(NLSE_VKFFT_URL "https://github.com/DTolm/VkFFT/archive/refs/tags/v1.3.4.tar.gz"
    CACHE STRING "VkFFT 1.3.4 release tarball: URL or local path")
set(NLSE_VKFFT_SHA256 b61055393adb3adc79009fe12401cbfbbdfba584e665e9c35fcbf4b32fb31f30)

set(NLSE_VKFFT_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/vkfft-src)
# patch: -N refuses a hunk already applied, -F 0 one that needs fuzz, -t asks
# nothing; any refusal exits non-zero and fails the build.
ExternalProject_Add(nlse_vkfft_source
  URL ${NLSE_VKFFT_URL}
  URL_HASH SHA256=${NLSE_VKFFT_SHA256}
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_DIR ${NLSE_VKFFT_SOURCE}
  PATCH_COMMAND patch -p1 -N -F 0 -t -i ${CMAKE_CURRENT_SOURCE_DIR}/vkfft_metal_autorelease.patch
  CONFIGURE_COMMAND ""
  BUILD_COMMAND ""
  INSTALL_COMMAND "")
