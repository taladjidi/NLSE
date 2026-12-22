// Split steps of a batch of lines of a power of two points (native/cpu/line.cpp):
// a thread takes one line, with its own constants, through every step of the run
// on transforms of the library's own, so a line that fits a core's cache stays
// in it. A coupled member is a pair of lines, one a component, stepped together.
// A plan holds the transform's tables and the threads' scratch; one run at
// a time per plan.
#pragma once

#include <stddef.h>

#include "nlse_cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

// Points of the shortest line a plan takes, a power of two.
#define NLSE_CPU_LINE_MIN_POINTS 64

// Linear sub-steps of a step at most: Yoshida's.
#define NLSE_CPU_LINE_MAX_SUBSTEPS 3

typedef struct nlse_cpu_line_plan nlse_cpu_line_plan;

// One line's medium: the nonlinear step of nlse_cpu_square_mod_nl_prop(_v), or,
// of a pair, nlse_cpu_nl_prop_c's, g12 and isat2 the other component's, whose own
// alpha is read as alpha2.
typedef struct {
    const void *potential;  // nx elements at the field's width, null for none
    int complex_potential;
    double alpha, g, isat, g12, isat2;
    // Of a pair's first line: nlse_cpu_rabi_coupling's omega. The components turn
    // between two nonlinear lengths, over their sum.
    double omega;
} nlse_cpu_line_medium;

// What a run does to every line: n_steps times `substeps` linear sub-steps, each
// followed by its nonlinear lengths.
typedef struct {
    size_t n_steps, substeps;
    // Per sub-step nx complex a component from nlse_cpu_line_order: the propagator P with the
    // transforms' 1/nx in it, or (P - 1)/nx where the lines add their `increments`.
    const void *factors[NLSE_CPU_LINE_MAX_SUBSTEPS];
    int increments;
    // The lengths of the nonlinear steps after each sub-step, taken in turn, 0
    // for none; the run's last takes `closing` instead, `opening` comes first.
    double lengths[NLSE_CPU_LINE_MAX_SUBSTEPS][2];
    double opening;
    double closing[2];
    size_t members;  // lines or pairs, their lines nx elements apart
    const nlse_cpu_line_medium *media;  // one a line, in the field's order
} nlse_cpu_line_run;

// Makes a plan for members of `components` (1 or 2) lines of nx points of
// `complex_bytes` (8 or 16) an element, on up to `parts` threads of the core's pool
// and the instruction set in force. NULL where nx is not one it takes, components
// or parts (at most 2^20) is out of range or memory runs out.
NLSE_CPU_API nlse_cpu_line_plan *nlse_cpu_line_create(size_t nx, size_t complex_bytes,
                                                      size_t components, size_t parts);

// Frees a plan; NULL does nothing.
NLSE_CPU_API void nlse_cpu_line_destroy(nlse_cpu_line_plan *plan);

// Writes a propagator of (components, nx) complex in FFT order as this plan's runs read it.
NLSE_CPU_API int nlse_cpu_line_order(const nlse_cpu_line_plan *plan, const void *propagator,
                                     void *ordered);

// Runs `run` on the C-contiguous (members, components, nx) field, in place. BAD_ARGUMENT for a
// null plan, field, factor or medium, or a count out of range.
NLSE_CPU_API int nlse_cpu_line_execute(nlse_cpu_line_plan *plan, void *field,
                                       const nlse_cpu_line_run *run);

#ifdef __cplusplus
}
#endif
