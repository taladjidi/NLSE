// The split step and RK4 on a power-of-two grid in the mixed domain
// (native/cpu/spectral.cpp): between its steps a run keeps the field
// transformed along x, so a split step, or an RK4 stage, is one pass over the
// columns and one over the rows, on transforms of the library's own. A plan
// holds the state and every buffer; one run at a time per plan.
#pragma once

#include <stddef.h>

#include "nlse_cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

// Points along either axis of the smallest grid a plan takes: both powers of two.
#define NLSE_CPU_SPECTRAL_MIN_POINTS 64

// Linear sub-steps of a step at most: Yoshida's.
#define NLSE_CPU_SPECTRAL_MAX_SUBSTEPS 3

typedef struct nlse_cpu_spectral_plan nlse_cpu_spectral_plan;

// What a run steps besides the field: n_steps times `substeps` linear
// sub-steps, each followed by its nonlinear lengths.
typedef struct {
    size_t n_steps, substeps;
    // Per sub-step the propagator's factors in FFT order: rows (ny complex,
    // carrying 1/(nx ny)) and columns (nx), P = rows columns; with offsets
    // (nx, carrying 1/(nx ny)), P - 1 = (rows + offsets) columns, and the run
    // adds increments. offsets null in every sub-step or in none.
    const void *rows[NLSE_CPU_SPECTRAL_MAX_SUBSTEPS];
    const void *columns[NLSE_CPU_SPECTRAL_MAX_SUBSTEPS];
    const void *offsets[NLSE_CPU_SPECTRAL_MAX_SUBSTEPS];
    // The lengths of the nonlinear steps after each sub-step, taken in turn; a
    // 0 is none, and only a run of one sub-step may take none. The last
    // sub-step of the run takes `closing` instead; `opening` comes first.
    double lengths[NLSE_CPU_SPECTRAL_MAX_SUBSTEPS][2];
    double opening;
    double closing[2];
    // The nonlinear step of nlse_cpu_square_mod_nl_prop(_v); potential null for none.
    const void *potential;
    int complex_potential;
    double alpha, g, isat;
} nlse_cpu_spectral_run;

// Makes a plan for ny x nx fields of `complex_bytes` (8 or 16) an element, its
// passes in `parts` tasks on the core's pool, on the instruction set in force.
// NULL where the grid is not one it takes, parts is not in [1, 2^20] or memory
// runs out.
NLSE_CPU_API nlse_cpu_spectral_plan *nlse_cpu_spectral_create(size_t ny, size_t nx,
                                                              size_t complex_bytes,
                                                              size_t parts);

// Frees a plan; NULL does nothing.
NLSE_CPU_API void nlse_cpu_spectral_destroy(nlse_cpu_spectral_plan *plan);

// Runs `run` on the C-contiguous field, in place. BAD_ARGUMENT for a null
// plan, field or factor, a count out of range, or a missing length; HALF_RUN
// where a pass failed after the first: the field holds neither state.
NLSE_CPU_API int nlse_cpu_spectral_execute(nlse_cpu_spectral_plan *plan, void *field,
                                           const nlse_cpu_spectral_run *run);

// n_steps classic RK4 steps of h on dA/dz = IFFT(D FFT(A)) + the slope of
// nlse_cpu_rk4_nl_rhs(_v) at g12 = 0.
typedef struct {
    size_t n_steps;
    double h;
    // D(ky, kx) = rows + offsets in FFT order, ny and nx complex, each carrying
    // the transforms' 1/(nx ny).
    const void *rows, *offsets;
    const void *potential;  // null for none
    int complex_potential;
    double alpha, g, isat;
} nlse_cpu_spectral_rk4_run;

// Runs `run` on the C-contiguous field, in place; the plan's first run
// allocates three more fields. BAD_ARGUMENT for a null plan, field or term, or
// no step; NO_MEMORY where they cannot be allocated.
NLSE_CPU_API int nlse_cpu_spectral_rk4(nlse_cpu_spectral_plan *plan, void *field,
                                       const nlse_cpu_spectral_rk4_run *run);

#ifdef __cplusplus
}
#endif
