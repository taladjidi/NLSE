// The kernels each ISA's translation unit (kernels_isa.cpp) provides, on one
// span of a flat field, serially; kernels.cpp picks the ISA and runs spans
// on the pool. A fused native step loop calls these tables the same way.
#pragma once

#include <cstddef>

namespace nlse::kernels {

// Elements per task of the parallel kernels (cpu.py _SPAN), the nonlinear step's
// included: larger tasks lose up to 67% at 1024x1024 on an M3 Max for at most
// 13% at 4096x4096, and tie on a Zen 2 (results/stage23_fix/*grain_sweep* in
// the cpu_kernels spec). The dispatch is lost against 4096 elements.
constexpr std::size_t SPAN = 4096;

// Largest |2 alpha dz| the lossy step is solved at, frozen above: the fixed
// point contracts only for small losses. Exported (nlse_cpu_loss_solved_limit)
// as cpu.py _LOSS_SOLVED_LIMIT, the value the other backends copy.
constexpr double LOSS_SOLVED_LIMIT = 0.1;

// Passes of the lossy step's fixed point (loss_factor in kernels_math.h), each
// one order more: three give fourth order, all Yoshida can use. Exported
// (nlse_cpu_loss_passes) as cpu.py _LOSS_PASSES.
constexpr int LOSS_PASSES = 3;

// The nonlinear step's constants, at the field's width; g12 and isat2 are the
// other component's, read by the coupled step only.
template <class T>
struct Scalars {
    T dz, alpha, g, isat, g12, isat2;
};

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
};

struct Isa {
    const char *name;
    Table<float> c64;
    Table<double> c128;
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

}  // namespace nlse::kernels
