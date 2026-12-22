// The kernels each ISA's translation unit (kernels_isa.cpp) provides, on one
// span of a flat field, serially; kernels.cpp picks the ISA and runs spans
// on the pool. A fused native step loop calls these tables the same way.
#pragma once

#include <cstddef>
#include <limits>

namespace nlse::kernels {

// Elements per task of the parallel kernels (cpu.py _SPAN), the nonlinear step's
// included: larger tasks lose up to 67% at 1024x1024 on an M3 Max for at most
// 13% at 4096x4096, and tie on a Zen 2 (commit 1b804a29's sweep, whose files were
// not kept). The dispatch is lost against 4096 elements.
constexpr std::size_t SPAN = 4096;

// Largest |2 alpha dz| the lossy step is solved at, frozen above: the fixed
// point contracts only for small losses. Exported (nlse_cpu_loss_solved_limit)
// as cpu.py _LOSS_SOLVED_LIMIT, the value the other backends copy.
constexpr double LOSS_SOLVED_LIMIT = 0.1;

// Passes of the lossy step's fixed point (loss_factor in kernels_math.h), each
// one order more: three give fourth order, all Yoshida can use. Exported
// (nlse_cpu_loss_passes) as cpu.py _LOSS_PASSES.
constexpr int LOSS_PASSES = 3;

// Floats one task of the FMA probe (nlse_cpu_fma_probe) keeps in registers, one
// chain each: 12 AVX2 or 24 NEON vectors, enough to hide the FMA's latency.
// Exported (nlse_cpu_fma_probe_floats) for benchmarks/roofline.py's FLOP count.
constexpr std::size_t PROBE_FLOATS = 96;

// Bytes of a node of NLSE_radial's product (radial.cpp): a group of rows, each
// interleaved complex, one AVX2 register (two of NEON or SSE, four scalars).
constexpr std::size_t RADIAL_NODE_BYTES = 32;

// Rows of T radial_rows takes at most at once: each node of in and out is
// loaded once for all of them. 4 keeps the sums in 16 AVX2 or 32 NEON registers.
constexpr std::size_t RADIAL_ROWS = 4;

// Growth of each probe chain per FMA, x = x + x PROBE_EPS: small enough that
// the chains stay near their start for any reps the roofline runs.
constexpr float PROBE_EPS = 1e-7f;

// Elements per task of intensity_moments, fixed: a member's blocks are summed
// in order, so its moments depend on this and not on the thread count, and a
// member reduces alike alone and in a batch. 4 SPANs cut 1024x1024 into 64
// tasks, more than an M3 Max has threads.
constexpr std::size_t MOMENTS_GRAIN = 4 * SPAN;

// Tasks of intensity_moments a round, their partials on the caller's stack
// (NLSE_CPU_MOMENTS doubles each: 10 KiB) and folded before the next round, so
// that a call allocates nothing. 2048x2048 is one round of 256 tasks.
constexpr std::size_t MOMENTS_ROUND = 256;

// A + 1 B: the complex64 step adds its increment whole, which rounds once; the
// unblocked (nlse_cpu_linear_increment_c64) and blocked steps both.
constexpr double INCREMENT_WEIGHT = 1.0;

// The nonlinear step's constants, at the field's width; g12, isat2 and alpha2
// are the other component's, read by the coupled step only (alpha2 not by the
// slope).
template <class T>
struct Scalars {
    T dz, alpha, g, isat, g12, isat2, alpha2;
};

// A grid medium (nlse_cpu_grid_* in include/nlse_cpu.h): one value per element
// of each of Scalars' terms but dz, at the field's width. g12, isat2 and alpha2
// are the other component's, null for one component, alpha2 for a slope too.
template <class T>
struct Medium {
    const T *alpha, *g, *isat, *g12, *isat2, *alpha2;
};

// The chi(I) medium of nlse_cpu_chi_medium_* (include/nlse_cpu.h) at the
// field's width: its table of `points` interleaved (re, im) values of k/2 chi
// at the node coordinates u = ln |A|^2 / step + offset, the rise `below` of the
// line under the first node, and the step dz.
template <class T>
struct Chi {
    const T *values;
    std::size_t points;
    T offset, step, below_re, below_im, dz;
};

template <class T>
struct Spectral;           // spectral.h
enum class RowPass : int;  // spectral.h
enum class Stage : int;    // spectral.h
template <class T>
struct Line;  // line.h
template <class T>
struct LineMedium;  // line.h

// Field and potential are flat arrays of T: complex ones interleaved
// (re, im), indexed by element; each call steps elements [start, stop), the
// two last arguments of every entry (kernels.cpp's Job).
template <class T>
struct Table {
    // The nonlinear step, |A|^2 read off the field; potential null for
    // none, else real or complex as complex_potential says.
    void (*step)(T *field, const T *potential, bool complex_potential,
                 Scalars<T> scalars, std::size_t start, std::size_t stop);
    // The same, |A|^2 read from sq (one T per element) instead.
    void (*step_given)(T *field, const T *sq, const T *potential,
                       bool complex_potential, Scalars<T> scalars, std::size_t start,
                       std::size_t stop);
    // One component of two: |A1|^2 from sq, |A2|^2 from sq2, saturated by both.
    void (*step_coupled)(T *field, const T *sq, const T *sq2, const T *potential,
                         bool complex_potential, Scalars<T> scalars, std::size_t start,
                         std::size_t stop);
    // |A|^2 into sq, one T per element.
    void (*square_mod)(const T *field, T *sq, std::size_t start, std::size_t stop);
    // The Rabi rotation of two components by angle (cos, sin), in place.
    void (*rabi)(T *a1, T *a2, double cos, double sin, std::size_t start,
                 std::size_t stop);
    // The DDGPE reservoir's exact sub-flow, in place: a1 and a2 complex, the
    // reservoir one T per element, mapped by the five coefficients (nlse_cpu.h).
    void (*reservoir)(T *a1, T *a2, T *reservoir, double amplitude, double decay,
                      double gain, double phase_n, double phase_i, std::size_t start,
                      std::size_t stop);
    // out = a + c k, complex arrays and a real c; out may be a or k.
    void (*axpy)(T *out, const T *a, T c, const T *k, std::size_t start,
                 std::size_t stop);
    // k += RK4's nonlinear slope of field: |A|^2 off the field where sq is
    // null, from sq where sq2 is, else coupled (sq this component's, sq2 the
    // other's); dz unread.
    void (*slope)(T *k, const T *field, const T *sq, const T *sq2, const T *potential,
                  bool complex_potential, Scalars<T> scalars, std::size_t start,
                  std::size_t stop);
    void (*propagate)(T *field, const T *propagator, std::size_t start,
                      std::size_t stop);
    // field *= propagator + offset, offset one complex (re, im): the blocked
    // complex64 column pass, whose factor is (P_y - 1)/N + the column's offset.
    void (*propagate_offset)(T *field, const T *propagator, T offset_re, T offset_im,
                             std::size_t start, std::size_t stop);
    // block[j][i] = field[i][first + j] for i < ny, j < columns: field rows nx
    // apart, block rows width apart, `tile` rows of the field at a time (>= 1).
    void (*gather_columns)(const T *field, std::size_t nx, std::size_t ny,
                           std::size_t first, T *block, std::size_t columns,
                           std::size_t width, std::size_t tile);
    // field[i][first + j] = block[j][i] factor[first + j], the inverse of
    // gather_columns with the propagator's factor along x on the way; streamed,
    // its stores skip the caches on x86-64 and are fenced before it returns.
    void (*scatter_columns)(const T *block, std::size_t columns, std::size_t width,
                            const T *factor, T *field, std::size_t nx, std::size_t ny,
                            std::size_t first, bool streamed);
    // The chi(I) medium's step over chi.dz, in place; potential as step's.
    // Returns the largest |A|^2 read, as a float; NaN wins.
    float (*chi)(T *field, const T *potential, bool complex_potential, Chi<T> chi,
                 std::size_t start, std::size_t stop);
    // step_given (sq2 null) or step_coupled over a grid medium: each element
    // takes the branch its own values call for.
    void (*grid_step)(T *field, const T *sq, const T *sq2, const T *potential,
                      bool complex_potential, Medium<T> medium, T dz, std::size_t start,
                      std::size_t stop);
    // slope from sq (and sq2, coupled) over a grid medium.
    void (*grid_slope)(T *k, const T *field, const T *sq, const T *sq2,
                       const T *potential, bool complex_potential, Medium<T> medium,
                       std::size_t start, std::size_t stop);
    // rows (1..RADIAL_ROWS) rows of a tile of T, entries `stride` apart, on
    // count nodes of RADIAL_NODE_BYTES: dots[k] = sum_j T_kj in[j] in j order,
    // and out[j] += T_kj mine[k] for k in order, by mad().
    void (*radial_rows)(const T *entries, std::size_t stride, std::size_t rows,
                        const T *in, T *out, const T *mine, T *dots, std::size_t count);
    // step on count elements (whole vectors) of split vectors, `lanes` reals
    // then `lanes` imaginary parts: out = scale (step(in) - old), old null for 0.
    void (*step_split)(const T *in, T *out, const T *old, T scale, const T *potential,
                       bool complex_potential, Scalars<T> scalars, std::size_t count);
    // out = scale slope(in), RK4's nonlinear one, on elements as step_split's.
    void (*slope_split)(const T *in, T *out, T scale, const T *potential,
                        bool complex_potential, Scalars<T> scalars, std::size_t count);
    std::size_t lanes;  // Ts of this ISA's vector
    // One task of a pass of spectral.h: over columns, of a split step or of an
    // RK4 stage, and over rows.
    void (*spectral_columns)(const Spectral<T> &run, std::size_t task, T *scratch);
    void (*spectral_stage)(const Spectral<T> &run, Stage stage, std::size_t task, T *scratch);
    void (*spectral_rows)(const Spectral<T> &run, RowPass pass, std::size_t j, T *scratch);
    // step_coupled and rabi on both components at once, count elements (whole
    // vectors) of split vectors, in place; both potentials null or neither.
    void (*step_pair_split)(T *const (&fields)[2], const T *const (&potentials)[2],
                            bool complex_potential, const Scalars<T> (&scalars)[2],
                            std::size_t count);
    void (*rabi_split)(T *a1, T *a2, double cos, double sin, std::size_t count);
    // A whole run of line.h on one line of the field, or on one pair, a medium each.
    void (*line_run)(const Line<T> &line, const LineMedium<T> *media, T *field, T *scratch);
};

struct Isa {
    const char *name;
    Table<float> c64;
    Table<double> c128;
    // PROBE_FLOATS floats, each replaced by itself after reps FMAs x + x eps.
    void (*fma_probe)(float *chains, std::size_t reps);
};

#if defined(__x86_64__)
namespace scalar { extern const Isa isa; }
namespace sse41 { extern const Isa isa; }
namespace avx2 { extern const Isa isa; }
#elif defined(__aarch64__)
namespace scalar { extern const Isa isa; }
namespace neon { extern const Isa isa; }
#else
#error "libnlse_cpu targets x86-64 and arm64"
#endif

// The table of the ISA the kernels run on (nlse_cpu_set_isa), at one width.
template <class T>
const Table<T> &table();

// One component's scalars leave the other's out: no interaction, no saturation.
template <class T>
Scalars<T> at_width(double dz, double alpha, double g, double isat, double g12 = 0,
                    double isat2 = std::numeric_limits<double>::infinity(),
                    double alpha2 = 0) {
    return {static_cast<T>(dz),   static_cast<T>(alpha), static_cast<T>(g),
            static_cast<T>(isat), static_cast<T>(g12),   static_cast<T>(isat2),
            static_cast<T>(alpha2)};
}

}  // namespace nlse::kernels
