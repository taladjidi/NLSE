// The CPU backend's transforms: in-place, unnormalized complex DFTs on FFTW
// 3.3.11 (native/cpu/fft.cpp). Plans are made once and executed from any
// thread. A single-threaded execution waits for no other; a threaded one runs
// on the core's pool, which serves one call at a time (pool.h), so threaded
// executions wait for each other. Every call returns a status.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "nlse_cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nlse_cpu_fft_plan nlse_cpu_fft_plan;

// Status codes.
#define NLSE_CPU_FFT_OK 0
#define NLSE_CPU_FFT_EINVAL (-1)     // an argument out of range
#define NLSE_CPU_FFT_EPLAN (-2)      // FFTW made no plan
#define NLSE_CPU_FFT_ENOMEM (-3)     // no memory to plan with
#define NLSE_CPU_FFT_ENOWISDOM (-4)  // WISDOM_ONLY, and the wisdom has no plan

// Element types: interleaved complex of float or double.
#define NLSE_CPU_FFT_COMPLEX64 0
#define NLSE_CPU_FFT_COMPLEX128 1

// Directions, FFTW's sign of the exponent. The backward one is unnormalized.
#define NLSE_CPU_FFT_FORWARD (-1)
#define NLSE_CPU_FFT_BACKWARD 1

// Planners: ESTIMATE plans in microseconds and touches no memory; MEASURE
// times candidates on scratch, seconds at 4096x4096; WISDOM_ONLY is MEASURE
// taken from `wisdom` alone, ENOWISDOM where it holds no plan.
#define NLSE_CPU_FFT_ESTIMATE 0
#define NLSE_CPU_FFT_MEASURE 1
#define NLSE_CPU_FFT_WISDOM_ONLY 2
// OR'd into a planner, for one contiguous axis (rank 1, stride 1; else EINVAL):
// each row is copied into the calling thread's buffer and transformed from it
// back into the array, one execution a row. Read in order, cold rows take
// 0.66-0.90x scipy.fft's time at 1024-4096 points (docs/optimization-log.md).
#define NLSE_CPU_FFT_STAGED 4

// Plans the transform over `rank` axes (`axes`, each in [0, ndim), distinct)
// of an array of `ndim` dims, `shape` and `strides` in elements (each stride
// > 0, each transformed length > 0, a looped one may be 0), in place, looped
// over the other axes, split over `threads` threads (>= 1). FFTW loops over
// at most 2^20 points an execution; the rest of the batch is looped here, so
// planning costs one such chunk whatever the batch, twice: a second plan
// runs data off FFTW's alignment (FFTW_UNALIGNED). `wisdom` (NUL-ended, or
// NULL) is imported for the plan; where `learned` is not NULL it receives the
// wisdom after planning, freed with nlse_cpu_fft_free_string. On success
// *plan is set; free it with nlse_cpu_fft_plan_destroy.
NLSE_CPU_API int nlse_cpu_fft_plan_create(int precision, int ndim, const int64_t *shape,
                                          const int64_t *strides, int rank, const int *axes,
                                          int direction, int planner, int threads,
                                          const char *wisdom, char **learned,
                                          nlse_cpu_fft_plan **plan);

// Transforms `data` in place: an array of the planned layout, any alignment.
// Thread-safe, on one plan too, for distinct arrays; it plans nothing. A
// staged plan's first execution on a thread allocates its buffer: ENOMEM
// where it cannot.
NLSE_CPU_API int nlse_cpu_fft_execute(nlse_cpu_fft_plan *plan, void *data);

// Frees a plan; NULL is accepted and does nothing.
NLSE_CPU_API int nlse_cpu_fft_plan_destroy(nlse_cpu_fft_plan *plan);

// Frees a string nlse_cpu_fft_plan_create returned; NULL does nothing.
NLSE_CPU_API void nlse_cpu_fft_free_string(char *string);

// Writes FFTW's version and SIMD flavours ("fftw-3.3.11-neon"), NUL-ended,
// into `buffer` of `size` bytes; EINVAL where it does not fit.
NLSE_CPU_API int nlse_cpu_fft_version(char *buffer, size_t size);

// The blocked split step (NLSE/kernels/cpu_blocked.py) on a C-contiguous ny x nx
// field, in place, on the core's pool in `parts` tasks a pass, `rows` rows or
// columns a block: the forward transform of each row; per band of `rows`
// columns, gathered `tile` rows at a time into the task's `rows` x `width`
// block of `scratch` (`parts` blocks, width >= ny), the column transforms with
// row_factor (ny values, carrying 1/N) between them, written back times
// column_factor (nx values); then the inverse transform of each row and the
// step of nlse_cpu_square_mod_nl_prop(_v) (potential null for none). The four
// plans are staged single-row plans (NLSE_CPU_FFT_STAGED) of nx (rows) and ny
// (columns) points. `streamed` nonzero writes the columns back past the caches
// where nlse_cpu_blocked_streams() is 1, plainly elsewhere; the same bits either
// way. complex64 steps by increment: the transforms run on `increment` (ny x nx,
// the field left alone), the column pass multiplies by row_factor + offset[x]
// (nx values), and the third pass adds increment to the field before the
// nonlinear step; complex128 takes both null. An NLSE_CPU_* status
// (nlse_cpu.h): BAD_ARGUMENT for a null array or plan, a zero rows, parts or
// tile, width < ny, or an increment or offset of the other width's rule.
NLSE_CPU_API int nlse_cpu_blocked_step_c64(
    float *field, size_t ny, size_t nx, size_t rows, size_t parts, size_t tile,
    nlse_cpu_fft_plan *row_forward, nlse_cpu_fft_plan *row_inverse,
    nlse_cpu_fft_plan *column_forward, nlse_cpu_fft_plan *column_inverse, float *scratch,
    size_t width, const float *row_factor, const float *column_factor,
    const float *potential, float *increment, const float *offset, int complex_potential,
    int streamed, double dz, double alpha, double g, double isat);
NLSE_CPU_API int nlse_cpu_blocked_step_c128(
    double *field, size_t ny, size_t nx, size_t rows, size_t parts, size_t tile,
    nlse_cpu_fft_plan *row_forward, nlse_cpu_fft_plan *row_inverse,
    nlse_cpu_fft_plan *column_forward, nlse_cpu_fft_plan *column_inverse, double *scratch,
    size_t width, const double *row_factor, const double *column_factor,
    const double *potential, double *increment, const double *offset,
    int complex_potential, int streamed, double dz, double alpha, double g, double isat);

// The linear part of nlse_cpu_blocked_step_*, the same three passes with no
// nonlinear step after the third: the coupled and non-local solvers' linear
// step, one plane at a time. Its arguments and statuses are the split step's.
NLSE_CPU_API int nlse_cpu_blocked_linear_c64(
    float *field, size_t ny, size_t nx, size_t rows, size_t parts, size_t tile,
    nlse_cpu_fft_plan *row_forward, nlse_cpu_fft_plan *row_inverse,
    nlse_cpu_fft_plan *column_forward, nlse_cpu_fft_plan *column_inverse, float *scratch,
    size_t width, const float *row_factor, const float *column_factor, float *increment,
    const float *offset, int streamed);
NLSE_CPU_API int nlse_cpu_blocked_linear_c128(
    double *field, size_t ny, size_t nx, size_t rows, size_t parts, size_t tile,
    nlse_cpu_fft_plan *row_forward, nlse_cpu_fft_plan *row_inverse,
    nlse_cpu_fft_plan *column_forward, nlse_cpu_fft_plan *column_inverse, double *scratch,
    size_t width, const double *row_factor, const double *column_factor,
    double *increment, const double *offset, int streamed);

// The unblocked complex64 linear step on `count` elements, in place: `scratch`
// (count elements) = field, transformed by `forward`, multiplied by
// `multiplier` (period values, repeated over count / period members),
// transformed by `inverse`, then added to the field. The plans are in-place
// plans of the field's layout. BAD_ARGUMENT for a null array or plan, a zero
// period or one not dividing count; TRANSFORM_FAILED where a transform fails.
NLSE_CPU_API int nlse_cpu_linear_increment_c64(float *field, float *scratch,
                                               const float *multiplier, size_t count,
                                               size_t period, nlse_cpu_fft_plan *forward,
                                               nlse_cpu_fft_plan *inverse);

// 1 where the blocked step's `streamed` stores skip the caches (x86-64), else 0.
NLSE_CPU_API int nlse_cpu_blocked_streams(void);

#ifdef __cplusplus
}
#endif
