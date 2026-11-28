/* Public C ABI of libnlse_cpu, loaded by NLSE/_native.py through ctypes. */
#ifndef NLSE_CPU_H
#define NLSE_CPU_H

/* Raised with any change to an exported signature; NLSE/_native.py's
   ABI_VERSIONS["cpu"] holds the same number and refuses any other. */
#define NLSE_CPU_ABI_VERSION 1

#if defined(__GNUC__)
#define NLSE_CPU_API __attribute__((visibility("default")))
#else
#error "libnlse_cpu builds with GCC or Clang only"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* NLSE_CPU_ABI_VERSION, as this build of the library was compiled. */
NLSE_CPU_API int nlse_cpu_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NLSE_CPU_H */
