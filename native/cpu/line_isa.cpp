// A run of split steps on one line (line.h), for one instruction set: NLSE_ISA,
// as kernels_isa.cpp.
#include <algorithm>
#include <cstddef>

#include "kernels.h"
#include "kernels_simd.h"
#include "kernels_transform.h"
#include "line.h"

namespace nlse::kernels::NLSE_ISA {
namespace {

// The level across lanes joins lanes^2 points.
static_assert(NLSE_CPU_LINE_MIN_POINTS >= F32::lanes * F32::lanes);

// The nonlinear steps of `between` on `count` elements from `first` on, in place.
template <class T>
void step_between(const Line<T> &line, const LineMedium<T> &medium, const Between<T> &between,
                  T *x, std::size_t first, std::size_t count) {
    const T *potential = medium.potential;
    if (potential != nullptr) potential += medium.complex_potential ? 2 * first : first;
    Scalars<T> s = medium.scalars;
    for (const T length : {between.first, between.second}) {
        if (length != 0) {
            s.dz = length;
            line.kernels->step_split(x, x, nullptr, T(1), potential, medium.complex_potential,
                                     s, count);
        }
    }
}

// The level across lanes of one group of vectors, times `factor`, and back.
template <class T>
void filter_lanes(T *y, const T *twiddles, const T *factor) {
    constexpr std::size_t GROUP = Vector<T>::lanes * SPLIT<T>;
    alignas(LINE_BYTES) T group[GROUP];
    forward_lanes(y, group, twiddles);
    for (std::size_t c = 0; c < GROUP; c += SPLIT<T>) {
        put(group + c, get(group + c) * get(factor + c));
    }
    inverse_lanes(group, y, twiddles);
}

// The levels below the first of `blocks` blocks of n vectors, the first at
// T `at` of y and the `block`th of its level, times `factor`, and back.
template <class T>
void filter(const Line<T> &line, const T *factor, T *y, std::size_t at, std::size_t n,
            std::size_t blocks, std::size_t block) {
    constexpr std::size_t GROUP = Vector<T>::lanes * SPLIT<T>;
    const std::size_t size = n * SPLIT<T>, leg = size / 4;
    if (blocks * size <= LEAF_BYTES / sizeof(T)) {
        forward_levels(y + at, n, 1, blocks, block, line.twiddles);
        for (std::size_t g = at; g < at + blocks * size; g += GROUP) {
            filter_lanes(y + g, line.lane_twiddles + g, factor + g);
        }
        inverse_levels(y + at, n, 1, blocks, block, line.twiddles);
    } else {
        for (std::size_t k = 0; k < blocks; ++k) {
            const T *twiddles = line.twiddles + 2 * TWIDDLES * (block + k);
            T *own = y + at + k * size;
            forward4<false>(own, leg, own, leg, n / 4, twiddles);
            filter(line, factor, y, at + k * size, n / 4, 4, 4 * (block + k));
            inverse4<false, false>(own, leg, own, leg, n / 4, twiddles);
        }
    }
}

// The line in space, x, between two transforms, a chunk of each leg at a time:
// the transform y back on its last level (ADD: added to x), or, FIRST, the
// field; the nonlinear steps; y forward on its first level, or, LAST, the field.
template <bool FIRST, bool LAST, bool ADD, class T>
void turn(const Line<T> &line, const LineMedium<T> &medium, const Between<T> &between, T *field,
          T *x, T *y) {
    constexpr std::size_t W = Vector<T>::lanes, CHUNK = CHUNK_BYTES / sizeof(T) / SPLIT<T>;
    const std::size_t radix = first_radix(line.nx / W), rest = line.nx / W / radix;
    const std::size_t leg = rest * SPLIT<T>;
    // A short line's legs are one chunk, stepped in one go.
    const std::size_t parts = rest <= CHUNK ? 1 : radix;
    for (std::size_t i = 0; i < rest; i += CHUNK) {
        const std::size_t count = std::min(CHUNK, rest - i), own = count * radix / parts;
        T *xi = x + i * SPLIT<T>, *yi = y + i * SPLIT<T>;
        if constexpr (!FIRST) {
            inverse_last<ADD>(radix, yi, leg, xi, leg, count, line.twiddles);
        }
        for (std::size_t k = 0; k < parts; ++k) {
            const std::size_t first = (k * rest + i) * W;
            if constexpr (FIRST) read_field(field + 2 * first, x + 2 * first, own, T(1));
            step_between(line, medium, between, x + 2 * first, first, own * W);
            if constexpr (LAST) write_field<false>(field + 2 * first, x + 2 * first, own);
        }
        if constexpr (!LAST) {
            forward_first(radix, xi, leg, yi, leg, count, line.twiddles);
        }
    }
}

template <bool ADD, class T>
void steps(const Line<T> &line, const LineMedium<T> &medium, T *field, T *scratch) {
    const std::size_t vectors = line.nx / Vector<T>::lanes, radix = first_radix(vectors);
    T *x = scratch, *y = scratch + 2 * line.nx + LINE_PAD<T>;
    turn<true, false, ADD>(line, medium, line.opening, field, x, y);
    for (std::size_t i = 0; i < line.turns; ++i) {
        const std::size_t k = i % line.substeps;
        filter(line, line.factors[k], y, 0, vectors / radix, radix, 0);
        if (i + 1 < line.turns) {
            turn<false, false, ADD>(line, medium, line.after[k], field, x, y);
        } else {
            turn<false, true, ADD>(line, medium, line.closing, field, x, y);
        }
    }
}

}  // namespace

template <class T>
void line_run(const Line<T> &line, const LineMedium<T> &medium, T *field, T *scratch) {
    if (line.increments) {
        steps<true>(line, medium, field, scratch);
    } else {
        steps<false>(line, medium, field, scratch);
    }
}

template void line_run(const Line<float> &, const LineMedium<float> &, float *, float *);
template void line_run(const Line<double> &, const LineMedium<double> &, double *, double *);

}  // namespace nlse::kernels::NLSE_ISA
