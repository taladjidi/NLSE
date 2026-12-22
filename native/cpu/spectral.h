// The split step on a power-of-two grid held transformed along x between steps
// (spectral.cpp): what its two passes read, and where each ISA's are.
//
// The transforms are radix-4, one radix-8 where the length is no power of 4,
// on vectors: the levels run across them, so nothing is shuffled but the
// lanes of the row transform's last level, and leave the frequencies in
// bit-reversed order, which the propagator's factors are put in. Forward then
// inverse, the order cancels.
//
// The row pass takes the column transform's outermost level, on the `outer`
// rows it joins, so that the column pass works on one of `outer` blocks at a
// time: a whole column of a 4096 grid leaves L2.
#pragma once

#include <algorithm>
#include <cstddef>

#include "kernels.h"

namespace nlse::kernels {

// Bytes of a cache line, x86-64's; an Apple core's is two.
constexpr std::size_t LINE_BYTES = 64;

// Lines of each row a band of columns takes: 32 complex64 or 16 complex128
// columns. docs/optimization-log.md, "The CPU split step held in the mixed domain".
constexpr std::size_t BAND_LINES = 4;

// Complex values of a twiddle block: w, w^2 and w^3 of one radix-4 butterfly.
constexpr std::size_t TWIDDLES = 3;

// Bytes of a leg of the row transform's outer butterfly that a row pass steps
// at once, and legs of the largest: 16 KiB stay in the smallest L1 between the
// two transforms.
constexpr std::size_t CHUNK_BYTES = 2048;
constexpr std::size_t LEGS = 8;

// The radix of the outermost level of n points, 8 where n is no power of 4.
constexpr std::size_t first_radix(std::size_t n) {
    std::size_t radix = n;
    while (radix > LEGS) radix /= 4;
    return radix;
}

// What a row pass does between the inverse and the forward transform along x.
enum class RowPass : int {
    Enter,  // state = FFT(field), after the opening nonlinear step
    Turn,   // state = FFT(N(IFFT(state))), by its increment at complex64
    Leave,  // field = N(IFFT(state))
    Add,    // field = N(field + IFFT(state)): the state is an increment
    Slope,  // into = FFT(slope(IFFT(state))), RK4's nonlinear one
};

// What the column pass of an RK4 stage does with its slope K: L state, the
// linear part, added to the nonlinear one the row pass left.
enum class Stage : int {
    First,   // sum = K = sum + L state; next = base + reach K
    Middle,  // K = slopes + L state; sum += 2 K; next = base + reach K
    Last,    // next = keep base + reach (sum + L state)
};

// One plan and what its next pass reads. Lengths in elements of T; vectors are
// split, `lanes` reals then `lanes` imaginary parts.
template <class T>
struct Spectral {
    const Table<T> *kernels;
    std::size_t ny, nx;
    std::size_t outer;   // legs of the column transform's outermost level, which rows join
    std::size_t stride;  // from a row of the state to the next
    // The butterflies' twiddles, 2 TWIDDLES reals a block in bit-reversed
    // order, and those between the row transform's levels across vectors and
    // the one across lanes, split, nx of them.
    const T *twiddles, *lane_twiddles;
    T *state;
    // The propagator's factors in the transforms' order: rows interleaved,
    // columns and offsets split. offsets null: rows columns, columns null:
    // rows + offsets, else (rows + offsets) columns.
    const T *rows, *columns, *offsets;
    T *into;          // laid out as the state: what the row pass writes, or adds to
    bool accumulate;  // whether a pass adds: the column pass to the state, a row pass to `into`
    // An RK4 stage's (Stage), laid out as the state; `next` may be the state or `base`.
    T *base, *slopes, *sum, *next;
    T reach, keep;
    T *field;
    const T *potential;
    bool complex_potential;
    Scalars<T> scalars;  // but dz, read off `lengths`
    T lengths[2];        // of the pass's nonlinear steps, 0 for none
};

// Ts either pass writes of the scratch it is given: a block of a band, or the
// rows it joins, the legs of one and a chunk between two steps.
template <class T>
std::size_t spectral_scratch(const Spectral<T> &run) {
    return std::max(run.ny / run.outer * BAND_LINES * LINE_BYTES / sizeof(T),
                    run.outer * run.stride + (LEGS + 1) * CHUNK_BYTES / sizeof(T));
}

#if defined(NLSE_ISA)
namespace NLSE_ISA {
// spectral_isa.cpp's, for the table of this ISA. A column pass is a task a
// block of a band, a row pass one a row j < ny / outer and those it joins.
template <class T>
void spectral_columns(const Spectral<T> &run, std::size_t task, T *scratch);
template <class T>
void spectral_stage(const Spectral<T> &run, Stage stage, std::size_t task, T *scratch);
template <class T>
void spectral_rows(const Spectral<T> &run, RowPass pass, std::size_t j, T *scratch);
}  // namespace NLSE_ISA
#endif

}  // namespace nlse::kernels
