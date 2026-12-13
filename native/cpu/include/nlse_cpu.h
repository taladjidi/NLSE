/* Public C ABI of libnlse_cpu, loaded by NLSE/_native.py through ctypes. */
#ifndef NLSE_CPU_H
#define NLSE_CPU_H

#include <stddef.h>
#include <stdint.h>

/* Raised with any change to the exports, a function added included;
   NLSE/_native.py's ABI_VERSIONS["cpu"] holds the same number and refuses
   any other. */
#define NLSE_CPU_ABI_VERSION 18

#if defined(__GNUC__)
#define NLSE_CPU_API __attribute__((visibility("default")))
#else
#error "libnlse_cpu builds with GCC or Clang only"
#endif

/* What every kernel returns. */
#define NLSE_CPU_OK 0
#define NLSE_CPU_NO_THREADS (-1) /* the pool could not start: nothing ran */
#define NLSE_CPU_BAD_ARGUMENT (-2) /* a null array or a bad size: start > stop, say */
#define NLSE_CPU_TRANSFORM_FAILED (-3) /* a transform of the blocked or increment step */

#ifdef __cplusplus
extern "C" {
#endif

/* NLSE_CPU_ABI_VERSION, as this build of the library was compiled. */
NLSE_CPU_API int nlse_cpu_abi_version(void);

/* Threads the parallel kernels run on, the caller's included; setting it
   (>= 1) returns 0, or -1 for less than 1. */
NLSE_CPU_API int nlse_cpu_threads(void);
NLSE_CPU_API int nlse_cpu_set_threads(int threads);

/* Elements per task of the parallel kernels. */
NLSE_CPU_API size_t nlse_cpu_span(void);

/* The lossy step's model: the largest |2 alpha dz| it is solved at, frozen
   above, and the passes of its fixed point. */
NLSE_CPU_API double nlse_cpu_loss_solved_limit(void);
NLSE_CPU_API int nlse_cpu_loss_passes(void);

/* Elements per task of each streaming kernel, SPAN until set; the best
   depends on the machine, so the caller measures it. Setting 0 elements or an
   unknown kernel returns -1 and changes nothing; any other value returns 0.
   An unknown kernel's grain reads 0. Results do not depend on it. */
#define NLSE_CPU_GRAIN_PROPAGATOR 0 /* apply_propagator */
#define NLSE_CPU_GRAIN_SQUARE_MOD 1 /* square_mod */
#define NLSE_CPU_GRAIN_RABI 2 /* rabi_coupling, reservoir_step */
#define NLSE_CPU_GRAIN_AXPY 3 /* rk4_axpy */
#define NLSE_CPU_GRAIN_SLOPE 4 /* rk4_nl_rhs */
#define NLSE_CPU_GRAINS 5
NLSE_CPU_API size_t nlse_cpu_grain(int kernel);
NLSE_CPU_API int nlse_cpu_set_grain(int kernel, size_t elements);

/* The instruction set the kernels run ("avx2", "sse41", "neon", "scalar"),
   chosen at load as the best this CPU has. Setting one this CPU lacks, or
   an unknown name, returns -1 and changes nothing: for tests. */
NLSE_CPU_API const char *nlse_cpu_isa(void);
NLSE_CPU_API int nlse_cpu_set_isa(const char *name);

/* Fields are interleaved (re, im) arrays of `count` complex elements, at the
   width the suffix names (c64: float, c128: double); a potential is real
   (`complex_potential` = 0, `count` values) or complex, at the same width.
   The scalars are rounded to that width first, as numpy would. */

/* field *= exp((-alpha + i g) dz |A|^2 / (1 + |A|^2 / isat)), the loss
   solved through the step when |2 alpha dz| <= 0.1. */
NLSE_CPU_API int nlse_cpu_square_mod_nl_prop_c64(float *field, size_t count,
                                                 double dz, double alpha,
                                                 double g, double isat);
NLSE_CPU_API int nlse_cpu_square_mod_nl_prop_c128(double *field, size_t count,
                                                  double dz, double alpha,
                                                  double g, double isat);

/* The same with the phase dz V added: dz Re V turns, dz Im V absorbs. */
NLSE_CPU_API int nlse_cpu_square_mod_nl_prop_v_c64(
    float *field, const float *potential, int complex_potential, size_t count,
    double dz, double alpha, double g, double isat);
NLSE_CPU_API int nlse_cpu_square_mod_nl_prop_v_c128(
    double *field, const double *potential, int complex_potential,
    size_t count, double dz, double alpha, double g, double isat);

/* The chi(I) medium over dz: per element, ds/dz = -2 Im(w + V) and
   dphi/dz = Re(w + V), s = ln |A|^2, phi the phase, integrated by RK4 in s
   (exact for a constant w), in the field's width (the rules of
   shared_source/chi_medium.h, which the GPU kernels compile). w(s) is read from
   `table`, `points` >= 2 interleaved complex values at the field's width of
   k/2 chi at the node coordinates u = s / step + offset (u = 0 the first
   node, step > 0 in ln I between nodes): linear between nodes, the last node
   above them, and table[0] + (1 - exp(u step)) (below_re + i below_im) below
   the first, the line in I down to |A|^2 = 0. potential null for none.
   *peak, a float as the GPU kernels' 32-bit atomic max keeps it, is raised
   to the largest |A|^2 the step read (in-out: a run's maximum; NaN wins). */
NLSE_CPU_API int nlse_cpu_chi_medium_c64(
    float *field, const float *potential, int complex_potential, size_t count,
    double dz, const float *table, size_t points, double offset, double step,
    double below_re, double below_im, float *peak);
NLSE_CPU_API int nlse_cpu_chi_medium_c128(
    double *field, const double *potential, int complex_potential, size_t count,
    double dz, const double *table, size_t points, double offset, double step,
    double below_re, double below_im, float *peak);

/* The step of square_mod_nl_prop(_v) with |A|^2 read from sq, one real of
   the field's width per element (a non-local response's, say); potential
   null for none. */
NLSE_CPU_API int nlse_cpu_nl_prop_c64(float *field, const float *sq,
                                      const float *potential,
                                      int complex_potential, size_t count,
                                      double dz, double alpha, double g,
                                      double isat);
NLSE_CPU_API int nlse_cpu_nl_prop_c128(double *field, const double *sq,
                                       const double *potential,
                                       int complex_potential, size_t count,
                                       double dz, double alpha, double g,
                                       double isat);

/* One component of two: field *= exp(dz (-alpha s + i ((g11 sq1 + g12 sq2)
   s + V))), s = 1 / (1 + sq1 / isat1 + sq2 / isat2), sq1 and sq2 the
   components' |A|^2 (or their non-local responses); potential null for
   none. */
NLSE_CPU_API int nlse_cpu_nl_prop_c_c64(float *field, const float *sq1,
                                        const float *sq2, const float *potential,
                                        int complex_potential, size_t count,
                                        double dz, double alpha, double g11,
                                        double g12, double isat1, double isat2);
NLSE_CPU_API int nlse_cpu_nl_prop_c_c128(double *field, const double *sq1,
                                         const double *sq2,
                                         const double *potential,
                                         int complex_potential, size_t count,
                                         double dz, double alpha, double g11,
                                         double g12, double isat1, double isat2);

/* nl_prop_c (sq2 non-null) or nl_prop (sq2, g12 and isat2 null) over a grid
   medium: alpha, g11, g12, isat1 and isat2 one real of the field's width per
   element, each element stepped at its own values in the branch they call
   for. */
NLSE_CPU_API int nlse_cpu_grid_nl_prop_c64(
    float *field, const float *sq1, const float *sq2, const float *potential,
    int complex_potential, size_t count, double dz, const float *alpha,
    const float *g11, const float *g12, const float *isat1, const float *isat2);
NLSE_CPU_API int nlse_cpu_grid_nl_prop_c128(
    double *field, const double *sq1, const double *sq2, const double *potential,
    int complex_potential, size_t count, double dz, const double *alpha,
    const double *g11, const double *g12, const double *isat1,
    const double *isat2);

/* sq = |field|^2, one real of the field's width per element. */
NLSE_CPU_API int nlse_cpu_square_mod_c64(const float *field, float *sq,
                                         size_t count);
NLSE_CPU_API int nlse_cpu_square_mod_c128(const double *field, double *sq,
                                          size_t count);

/* The columns of intensity_moments, w = |field|^2 (NLSE/kernels/moments.py
   holds the same; tests/test_native.py checks it). */
#define NLSE_CPU_MOMENT_SUM 0       /* sum w */
#define NLSE_CPU_MOMENT_PEAK 1      /* max w */
#define NLSE_CPU_MOMENT_FIRST 2     /* sum w first */
#define NLSE_CPU_MOMENT_SECOND 3    /* sum w second */
#define NLSE_CPU_MOMENT_SATURATED 4 /* sum w^2 / (1 + w / isat) */
#define NLSE_CPU_MOMENTS 5

/* The NLSE_CPU_MOMENTS moments of each member's w = |field|^2, member m the
   `size` elements from m size, into moments[NLSE_CPU_MOMENTS m ...] in double,
   at saturation isat[m]. first and second are reals at the field's width, one
   per element, null for none (that column 0); isat holds `members` doubles, inf for none, or is null for all
   inf. Blocks of a fixed size are summed in order: the moments do not depend
   on the thread count, and a member's are the same alone and in a batch. */
NLSE_CPU_API int nlse_cpu_intensity_moments_c64(const float *field,
                                                const float *first,
                                                const float *second,
                                                const double *isat, size_t members,
                                                size_t size, double *moments);
NLSE_CPU_API int nlse_cpu_intensity_moments_c128(const double *field,
                                                 const double *first,
                                                 const double *second,
                                                 const double *isat, size_t members,
                                                 size_t size, double *moments);

/* The columns of plaquette_vortices' list (NLSE/kernels/vortices.py holds the
   same; tests/test_native.py checks it). */
#define NLSE_CPU_VORTEX_PLANE 0     /* the plane's index in the stack */
#define NLSE_CPU_VORTEX_PLAQUETTE 1 /* its first corner, r cols + c */
#define NLSE_CPU_VORTEX_CHARGE 2    /* the winding */
#define NLSE_CPU_VORTEX_COLUMNS 3

/* The plaquettes of `planes` rows x cols planes of field whose field winds
   about 0 along (r, c) -> (r, c + 1) -> (r + 1, c + 1) -> (r + 1, c), periodic,
   kept where |field|^2 summed at the field's width over the 2 half_rows x
   2 half_cols box about the plaquette (rows r - half_rows + 1 to r + half_rows,
   periodic) reaches threshold[plane]; a threshold <= 0 keeps every one
   (native/cpu/vortices.cpp, NLSE/kernels/shared_source/vortices.h). Each kept
   one takes a slot and is written as NLSE_CPU_VORTEX_COLUMNS int32 at
   found[NLSE_CPU_VORTEX_COLUMNS slot ...], and its corners in path order as
   8 reals at corners[8 slot ...], if the slot is under capacity, in no order;
   *count is set to the true number. The winding is a crossing count whose
   products are compared, never subtracted: any contraction finds the same.
   rows, cols >= 2, 1 <= half_rows <= rows / 2, 1 <= half_cols <= cols / 2,
   and planes rows cols <= INT32_MAX. */
NLSE_CPU_API int nlse_cpu_plaquette_vortices_c64(const float *field,
                                                 const double *threshold,
                                                 size_t planes, size_t rows,
                                                 size_t cols, size_t half_rows,
                                                 size_t half_cols, int32_t *found,
                                                 float *corners, size_t capacity,
                                                 size_t *count);
NLSE_CPU_API int nlse_cpu_plaquette_vortices_c128(const double *field,
                                                  const double *threshold,
                                                  size_t planes, size_t rows,
                                                  size_t cols, size_t half_rows,
                                                  size_t half_cols, int32_t *found,
                                                  double *corners, size_t capacity,
                                                  size_t *count);

/* With c = cos(omega dz) and s = sin(omega dz) in double: a1 = c a1 - i s a2
   and a2 = c a2 - i s a1, both with the old values, in double at either
   width. a1 and a2 must not overlap. */
NLSE_CPU_API int nlse_cpu_rabi_coupling_c64(float *a1, float *a2, size_t count,
                                            double dz, double omega);
NLSE_CPU_API int nlse_cpu_rabi_coupling_c128(double *a1, double *a2,
                                             size_t count, double dz,
                                             double omega);

/* The DDGPE reservoir's exact sub-flow, in double at either width, from the
   old values: I0 = |a1|^2 + |a2|^2, a1 = amplitude e^(i (phase_n n + phase_i
   I0)) a1, a2 = amplitude a2 and n = decay n + gain I0. reservoir is n, one
   real per element; no two of the three arrays may overlap. The phase is
   reduced exactly up to 2^29 rad in modulus (sincos, kernels_math.h). */
NLSE_CPU_API int nlse_cpu_reservoir_step_c64(float *a1, float *a2, float *reservoir,
                                             size_t count, double amplitude,
                                             double decay, double gain,
                                             double phase_n, double phase_i);
NLSE_CPU_API int nlse_cpu_reservoir_step_c128(double *a1, double *a2,
                                              double *reservoir, size_t count,
                                              double amplitude, double decay,
                                              double gain, double phase_n,
                                              double phase_i);

/* NLSE_radial's linear step on rows x nodes interleaved complex values:
   field <- [field +] (T (m * (T (scale * field)))) / scale, the + where
   increment is nonzero. packed is T (nodes x nodes, real, symmetric) as
   nlse_cpu_radial_pack lays it out, scale (nodes) real, multiplier m (nodes)
   interleaved complex. The bits depend on neither the thread count nor the
   row count, only on the ISA (nlse_cpu_isa) and nodes. */
NLSE_CPU_API int nlse_cpu_radial_multiply_c64(float *field, size_t rows,
                                              size_t nodes, const float *packed,
                                              const float *scale,
                                              const float *multiplier,
                                              int increment);
NLSE_CPU_API int nlse_cpu_radial_multiply_c128(double *field, size_t rows,
                                               size_t nodes,
                                               const double *packed,
                                               const double *scale,
                                               const double *multiplier,
                                               int increment);

/* Reals nlse_cpu_radial_pack writes for a matrix of nodes x nodes. */
NLSE_CPU_API size_t nlse_cpu_radial_packed_size(size_t nodes);

/* packed <- T's upper triangle (matrix, nodes x nodes, row-major) in the
   tiles nlse_cpu_radial_multiply reads, nlse_cpu_radial_packed_size reals. */
NLSE_CPU_API int nlse_cpu_radial_pack_c64(const float *matrix, size_t nodes,
                                          float *packed);
NLSE_CPU_API int nlse_cpu_radial_pack_c128(const double *matrix, size_t nodes,
                                           double *packed);

/* out = a + c k, c rounded to the width first; out may be a (acc += c k)
   or k, element for element. */
NLSE_CPU_API int nlse_cpu_rk4_axpy_c64(float *out, const float *a, double c,
                                       const float *k, size_t count);
NLSE_CPU_API int nlse_cpu_rk4_axpy_c128(double *out, const double *a, double c,
                                        const double *k, size_t count);

/* k += (-alpha s + i ((g11 y1 + g12 y2) s + V)) field, RK4's nonlinear
   slope, s = 1 / (1 + y1 / isat1 + y2 / isat2): y1 = |field|^2 where sq1 is
   null (sq2 null too), else sq1, one real per element; y2 = sq2, 0 where it
   is null (g12 and isat2 then unread). potential as nl_prop's. */
NLSE_CPU_API int nlse_cpu_rk4_nl_rhs_c64(float *k, const float *field,
                                         const float *sq1, const float *sq2,
                                         const float *potential,
                                         int complex_potential, size_t count,
                                         double alpha, double g11, double g12,
                                         double isat1, double isat2);
NLSE_CPU_API int nlse_cpu_rk4_nl_rhs_c128(double *k, const double *field,
                                          const double *sq1, const double *sq2,
                                          const double *potential,
                                          int complex_potential, size_t count,
                                          double alpha, double g11, double g12,
                                          double isat1, double isat2);

/* rk4_nl_rhs from sq1 (and sq2) over a grid medium, its terms as
   nlse_cpu_grid_nl_prop's. */
NLSE_CPU_API int nlse_cpu_grid_rk4_nl_rhs_c64(
    float *k, const float *field, const float *sq1, const float *sq2,
    const float *potential, int complex_potential, size_t count,
    const float *alpha, const float *g11, const float *g12, const float *isat1,
    const float *isat2);
NLSE_CPU_API int nlse_cpu_grid_rk4_nl_rhs_c128(
    double *k, const double *field, const double *sq1, const double *sq2,
    const double *potential, int complex_potential, size_t count,
    const double *alpha, const double *g11, const double *g12,
    const double *isat1, const double *isat2);

/* field *= propagator, element by element. */
NLSE_CPU_API int nlse_cpu_apply_propagator_c64(float *field,
                                               const float *propagator,
                                               size_t count);
NLSE_CPU_API int nlse_cpu_apply_propagator_c128(double *field,
                                                const double *propagator,
                                                size_t count);

/* field += scales[i / size] * n_i for its `count` elements, n_i a standard
   complex normal: Philox4x32-10 at counter (i / 2, draw) and key seed, then
   Box-Muller (native/cpu/noise.cpp), the bits of every backend's noise kernel.
   scales holds count / size values at the field's width; size divides count,
   and size 1 (a map, one scale per element) runs its own loop. */
NLSE_CPU_API int nlse_cpu_add_noise_c64(float *field, const float *scales,
                                        size_t count, size_t size, uint64_t seed,
                                        uint64_t draw);
NLSE_CPU_API int nlse_cpu_add_noise_c128(double *field, const double *scales,
                                         size_t count, size_t size,
                                         uint64_t seed, uint64_t draw);

/* LossNoise's deviations (NLSE/callbacks.py): scales[i] = sqrt(v), v read from
   `table`, `points` >= 2 reals at the field's width (sigma^2 times the noise's
   variance per quadrature), at |field_i|^2 by nlse_cpu_chi_medium_*'s rules:
   node coordinate u = ln |field_i|^2 / step + offset, linear between nodes,
   the last node above them, table[0] + (1 - exp(u step)) below under the
   first; 0 where v < 0. One table: call once per row of a batched one. */
NLSE_CPU_API int nlse_cpu_chi_noise_scales_c64(const float *field, float *scales,
                                               size_t count, const float *table,
                                               size_t points, double offset,
                                               double step, double below);
NLSE_CPU_API int nlse_cpu_chi_noise_scales_c128(const double *field, double *scales,
                                                size_t count, const double *table,
                                                size_t points, double offset,
                                                double step, double below);

/* The roofline's FMA probe (benchmarks/roofline.py): each block of
   nlse_cpu_fma_probe_floats() floats of `chains` (count / that blocks, the
   rest untouched) is one task, each float a chain of `reps` FMAs
   x = x + x 1e-7, written back. */
NLSE_CPU_API int nlse_cpu_fma_probe(float *chains, size_t count, size_t reps);
NLSE_CPU_API size_t nlse_cpu_fma_probe_floats(void);

#ifdef __cplusplus
}
#endif

#endif /* NLSE_CPU_H */
