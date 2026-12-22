// The split step of lines of a power of two points, each stepped through a whole
// run by one thread (line.cpp): what a run reads, and where each ISA's is.
#pragma once

#include <algorithm>
#include <cstddef>

#include "kernels.h"
#include "nlse_cpu_line.h"
#include "spectral.h"

namespace nlse::kernels {

// Bytes of a line transformed level by level; a longer one is split into blocks
// of at most as many, each forward, times the factor and back before the next:
// block, twiddles and factor together stay near a 32 KiB L1.
constexpr std::size_t LEAF_BYTES = 16384;

// Lines stepped together at most: a coupled pair.
constexpr std::size_t MAX_COMPONENTS = 2;

// What stands between two linear steps: two nonlinear lengths, 0 for none, and,
// of a pair, the Rabi rotation in between, by an angle of cos and sin.
template <class T>
struct Between {
    T first, second;
    double cos, sin;
};

// One run, the same for every line but a pair's rotations. Vectors as in spectral.h.
template <class T>
struct Line {
    const Table<T> *kernels;
    std::size_t nx, components;
    // The butterflies' twiddles and those of the level across lanes (twiddles.h).
    const T *twiddles, *lane_twiddles;
    std::size_t turns, substeps;  // linear sub-steps of the run, and of a step
    // Each sub-step's propagator with 1/nx in it, in the transform's order, less
    // 1/nx where the line adds its increment; a pair's two, one after the other.
    const T *factors[NLSE_CPU_LINE_MAX_SUBSTEPS];
    bool increments;
    Between<T> opening, after[NLSE_CPU_LINE_MAX_SUBSTEPS], closing;
};

// What a line's nonlinear steps read; the scalars' dz is unread.
template <class T>
struct LineMedium {
    const T *potential;  // nx elements, or null
    bool complex_potential;
    Scalars<T> scalars;
};

// Ts a line in space and its transform are apart in the scratch: legs of the two
// a power of two apart would share cache sets.
template <class T>
constexpr std::size_t LINE_PAD = 5 * LINE_BYTES / sizeof(T);

// Ts of the scratch line_run is given a component.
template <class T>
std::size_t line_scratch(std::size_t nx) {
    return 2 * (2 * nx + LINE_PAD<T>);
}

#if defined(NLSE_ISA)
namespace NLSE_ISA {
// line_isa.cpp's, for the table of this ISA: the whole run on one member, in place.
template <class T>
void line_run(const Line<T> &line, const LineMedium<T> *media, T *field, T *scratch);
}  // namespace NLSE_ISA
#endif

}  // namespace nlse::kernels
