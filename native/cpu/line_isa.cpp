// A run of split steps on one line or pair (line.h), for one instruction set: NLSE_ISA,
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

// Where element `first` of a medium's potential is, null for none.
template <class T>
const T *potential_from(const LineMedium<T> &medium, std::size_t first) {
    if (medium.potential == nullptr) {
        return nullptr;
    } else {
        return medium.potential + (medium.complex_potential ? 2 * first : first);
    }
}

// What `between` says on `count` elements of the line in space, x, from `first` on.
template <class T>
void step_line(const Line<T> &line, const LineMedium<T> &medium, const Between<T> &between, T *x,
               std::size_t first, std::size_t count) {
    Scalars<T> s = medium.scalars;
    for (const T length : {between.first, between.second}) {
        if (length != 0) {
            s.dz = length;
            line.kernels->step_split(x + 2 * first, x + 2 * first, nullptr, T(1),
                                     potential_from(medium, first), medium.complex_potential, s,
                                     count);
        }
    }
}

// The same on a pair, the second component's line line_scratch from the first's.
template <class T>
void step_pair(const Line<T> &line, const LineMedium<T> *media, const Between<T> &between, T *x,
               std::size_t first, std::size_t count) {
    T *const fields[2] = {x + 2 * first, x + line_scratch<T>(line.nx) + 2 * first};
    const T *const potentials[2] = {potential_from(media[0], first),
                                    potential_from(media[1], first)};
    Scalars<T> s[2] = {media[0].scalars, media[1].scalars};
    s[0].dz = s[1].dz = between.first;
    if (between.first != 0) {
        line.kernels->step_pair_split(fields, potentials, media[0].complex_potential, s, count);
    }
    if (between.sin != 0 || between.cos != 1) {
        line.kernels->rabi_split(fields[0], fields[1], between.cos, between.sin, count);
    }
    s[0].dz = s[1].dz = between.second;
    if (between.second != 0) {
        line.kernels->step_pair_split(fields, potentials, media[0].complex_potential, s, count);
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

// N lines in space, x, between two transforms, a chunk of each leg at a time:
// the transforms y back on their last level (ADD: added to x), or, FIRST, the
// field; what stands between; y forward on its first level, or, LAST, the field.
template <std::size_t N, bool FIRST, bool LAST, bool ADD, class T>
void turn(const Line<T> &line, const LineMedium<T> *media, const Between<T> &between, T *field,
          T *x, T *y) {
    constexpr std::size_t W = Vector<T>::lanes, CHUNK = CHUNK_BYTES / sizeof(T) / SPLIT<T>;
    const std::size_t radix = first_radix(line.nx / W), rest = line.nx / W / radix;
    const std::size_t leg = rest * SPLIT<T>, apart = line_scratch<T>(line.nx);
    // A short line's legs are one chunk, stepped in one go.
    const std::size_t parts = rest <= CHUNK ? 1 : radix;
    for (std::size_t i = 0; i < rest; i += CHUNK) {
        const std::size_t count = std::min(CHUNK, rest - i), own = count * radix / parts;
        const std::size_t at = i * SPLIT<T>;
        if constexpr (!FIRST) {
            for (std::size_t c = 0; c < N * apart; c += apart) {
                inverse_last<ADD>(radix, y + c + at, leg, x + c + at, leg, count, line.twiddles);
            }
        }
        for (std::size_t k = 0; k < parts; ++k) {
            const std::size_t first = (k * rest + i) * W;
            for (std::size_t c = 0; FIRST && c < N; ++c) {
                read_field(field + 2 * (c * line.nx + first), x + c * apart + 2 * first, own, T(1));
            }
            if constexpr (N == 1) {
                step_line(line, *media, between, x, first, own * W);
            } else {
                step_pair(line, media, between, x, first, own * W);
            }
            for (std::size_t c = 0; LAST && c < N; ++c) {
                write_field<false>(field + 2 * (c * line.nx + first), x + c * apart + 2 * first,
                                   own);
            }
        }
        if constexpr (!LAST) {
            for (std::size_t c = 0; c < N * apart; c += apart) {
                forward_first(radix, x + c + at, leg, y + c + at, leg, count, line.twiddles);
            }
        }
    }
}

template <std::size_t N, bool ADD, class T>
void steps(const Line<T> &line, const LineMedium<T> *media, T *field, T *scratch) {
    const std::size_t vectors = line.nx / Vector<T>::lanes, radix = first_radix(vectors);
    T *x = scratch, *y = scratch + 2 * line.nx + LINE_PAD<T>;
    turn<N, true, false, ADD>(line, media, line.opening, field, x, y);
    for (std::size_t i = 0; i < line.turns; ++i) {
        const std::size_t k = i % line.substeps;
        for (std::size_t c = 0; c < N; ++c) {
            filter(line, line.factors[k] + 2 * c * line.nx, y + c * line_scratch<T>(line.nx), 0,
                   vectors / radix, radix, 0);
        }
        if (i + 1 < line.turns) {
            turn<N, false, false, ADD>(line, media, line.after[k], field, x, y);
        } else {
            turn<N, false, true, ADD>(line, media, line.closing, field, x, y);
        }
    }
}

}  // namespace

template <class T>
void line_run(const Line<T> &line, const LineMedium<T> *media, T *field, T *scratch) {
    if (line.components == 1 && line.increments) {
        steps<1, true>(line, media, field, scratch);
    } else if (line.components == 1) {
        steps<1, false>(line, media, field, scratch);
    } else if (line.increments) {
        steps<2, true>(line, media, field, scratch);
    } else {
        steps<2, false>(line, media, field, scratch);
    }
}

template void line_run(const Line<float> &, const LineMedium<float> *, float *, float *);
template void line_run(const Line<double> &, const LineMedium<double> *, double *, double *);

}  // namespace nlse::kernels::NLSE_ISA
