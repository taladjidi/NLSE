// Public C ABI of libnlse_metal, loaded with ctypes (NLSE/_native.py).
// The Metal step: lossless 2D Lie steps on VkFFT's Metal backend.
#pragma once

#ifdef __cplusplus
#define NLSE_METAL_API extern "C" __attribute__((visibility("default")))
#else
#define NLSE_METAL_API __attribute__((visibility("default")))
#endif

// Bumped whenever a declaration here changes; NLSE/_native.py checks it.
#define NLSE_METAL_ABI_VERSION 1

// One grid's context: its device, queue, kernels, transform and buffers.
typedef struct nlse_metal_step nlse_metal_step;

NLSE_METAL_API int nlse_metal_abi_version(void);

// VkFFT's version as VkFFTGetVersion() gives it: 10304 for 1.3.4.
NLSE_METAL_API int nlse_metal_vkfft_version(void);

// The default Metal device's name into out; 0, or 1 where there is none.
NLSE_METAL_API int nlse_metal_device_name(char* out, int outlen);

// A context for ny x nx complex64 fields; coalesced_bytes is VkFFT's
// coalescedMemory, 0 keeps its own. 0 and *out set, or 1 and err filled.
NLSE_METAL_API int nlse_metal_create(int ny, int nx, int coalesced_bytes, nlse_metal_step** out,
                                     char* err, int errlen);

// Waits for the work in flight, then frees; nullptr is a no-op.
NLSE_METAL_API void nlse_metal_destroy(nlse_metal_step* step);

// Why the last call returned 1; "null step" for nullptr.
NLSE_METAL_API const char* nlse_metal_last_error(const nlse_metal_step* step);

// Shared buffers, valid until destroy: the field, ny * nx complex64 row-major;
NLSE_METAL_API void* nlse_metal_field(nlse_metal_step* step);
// the potential, ny * nx float32, already V * k / 2;
NLSE_METAL_API void* nlse_metal_potential(nlse_metal_step* step);
// the propagator's factors, ny complex64 carrying 1/(ny * nx), and nx complex64.
NLSE_METAL_API void* nlse_metal_rows(nlse_metal_step* step);
NLSE_METAL_API void* nlse_metal_columns(nlse_metal_step* step);

// nl(open_dz) if not 0, n_steps of [FFT, rows * columns, inverse FFT, nl(dz)],
// then nl(close_dz) if not 0; nl(d): A *= exp(i d (g|A|^2/(1+|A|^2 inv_isat)
// [+ V])). Returns once done: 0, or 1 with last_error set.
NLSE_METAL_API int nlse_metal_run(nlse_metal_step* step, int n_steps, float dz, float open_dz,
                                  float close_dz, float g, float inv_isat, int has_v);
