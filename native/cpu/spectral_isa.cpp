// The passes of the split step in the mixed domain (spectral.h), for one
// instruction set: NLSE_ISA, as kernels_isa.cpp.
#include <algorithm>
#include <cstddef>

#include "kernels.h"
#include "kernels_simd.h"
#include "kernels_transform.h"
#include "nlse_cpu_spectral.h"
#include "spectral.h"

namespace nlse::kernels::NLSE_ISA {
namespace {

// The row transform's level across lanes joins lanes^2 points.
static_assert(NLSE_CPU_SPECTRAL_MIN_POINTS >= F32::lanes * F32::lanes);

// __builtin_prefetch's arguments.
constexpr int FOR_WRITE = 1;
constexpr int INTO_L1 = 3;

// Groups of lanes x lanes elements the row pass prefetches ahead in each of the
// rows it joins: more streams than the hardware prefetcher follows.
constexpr std::size_t GROUPS_AHEAD = 4;

inline void prefetch(const void *p) { __builtin_prefetch(p, FOR_WRITE, INTO_L1); }

// A block of the column pass: rows [k inner, (k + 1) inner) of the state, a
// band of `row` Ts of each, `width` vectors, from T `first` on.
template <class T>
struct Block {
    static constexpr std::size_t row = BAND_LINES * LINE_BYTES / sizeof(T);
    static constexpr std::size_t width = row / SPLIT<T>;
    std::size_t k, first, inner, leg;  // leg: rows from one leg of its first level to the next
    std::size_t start;                 // of the block in a state
    Block(const Spectral<T> &run, std::size_t task)
        : k(task % run.outer), first(task / run.outer * row), inner(run.ny / run.outer),
          leg(inner / 4), start(k * inner * run.stride + first) {}
    // Its rows i of the four legs, `step` Ts from one leg to the next in a state.
    std::size_t step(const Spectral<T> &run) const { return leg * run.stride; }
};

// The block's lines of the rows after row i of each leg of the arrays.
template <class T, class... Arrays>
void prefetch_rows(const Spectral<T> &run, const Block<T> &b, std::size_t i, Arrays... arrays) {
    for (std::size_t m = 0; m < 4; ++m) {
        const std::size_t next = b.start + (i + 1) * run.stride + m * b.step(run);
        for (std::size_t c = 0; c < b.row; c += LINE_BYTES / sizeof(T)) {
            (prefetch(arrays + next + c), ...);
        }
    }
}

// The rows of the block times the propagator's factors.
template <class T>
void multiply(const Spectral<T> &run, const Block<T> &b, T *rows) {
    using F = Vector<T>;
    for (std::size_t i = 0; i < b.inner; ++i) {
        const T *at = run.rows + 2 * (b.k * b.inner + i);
        const Complex<F> row{F(at[0]), F(at[1])};
        T *x = rows + i * b.row;
        if (run.offsets == nullptr) {
            const T *columns = run.columns + b.first;
            for (std::size_t c = 0; c < b.row; c += SPLIT<T>) {
                put(x + c, get(x + c) * (row * get(columns + c)));
            }
        } else if (run.columns == nullptr) {
            const T *offsets = run.offsets + b.first;
            for (std::size_t c = 0; c < b.row; c += SPLIT<T>) {
                put(x + c, get(x + c) * (row + get(offsets + c)));
            }
        } else {
            const T *columns = run.columns + b.first, *offsets = run.offsets + b.first;
            for (std::size_t c = 0; c < b.row; c += SPLIT<T>) {
                put(x + c, get(x + c) * ((row + get(offsets + c)) * get(columns + c)));
            }
        }
    }
}

// The rest of the block's transform along y, left packed in `rows`, times the
// propagator and transformed back but for its last level, unpack's.
template <class T>
void filter(const Spectral<T> &run, const Block<T> &b, T *rows) {
    const T *own = run.twiddles + 2 * TWIDDLES * b.k;
    for (std::size_t i = 0; i < b.leg; ++i) {
        prefetch_rows(run, b, i, run.state);
        forward4<false>(run.state + b.start + i * run.stride, b.step(run), rows + i * b.row,
                        b.leg * b.row, b.width, own);
    }
    forward_levels(rows, b.leg, b.width, 4, 4 * b.k, run.twiddles);
    multiply(run, b, rows);
    inverse_levels(rows, b.leg, b.width, 4, 4 * b.k, run.twiddles);
}

// The last level on rows i of the four legs, onto `out`, `step` Ts from one to
// the next, or, ADD, added to it.
template <bool ADD, class T>
void unpack(const Spectral<T> &run, const Block<T> &b, const T *rows, std::size_t i, T *out,
            std::size_t step) {
    inverse4<false, ADD>(rows + i * b.row, b.leg * b.row, out, step, b.width,
                         run.twiddles + 2 * TWIDDLES * b.k);
}

template <bool ADD, class T>
void columns(const Spectral<T> &run, const Block<T> &b, T *rows) {
    filter(run, b, rows);
    for (std::size_t i = 0; i < b.leg; ++i) {
        unpack<ADD>(run, b, rows, i, run.state + b.start + i * run.stride, b.step(run));
    }
}

// What a stage does with the linear slope of rows i of the four legs, packed in
// `linear`.
template <Stage STAGE, class T>
void finish_stage(const Spectral<T> &run, const Block<T> &b, const T *linear, std::size_t i) {
    using F = Vector<T>;
    const F reach(run.reach), keep(run.keep), two(T(2));
    T *const found = STAGE == Stage::Middle ? run.slopes : run.sum;
    prefetch_rows(run, b, i, STAGE == Stage::First ? run.next : run.base, run.sum);
    if (STAGE == Stage::Middle) prefetch_rows(run, b, i, run.slopes);
    for (std::size_t m = 0; m < 4; ++m) {
        for (std::size_t c = 0; c < b.row; c += SPLIT<T>) {
            const std::size_t at = b.start + i * run.stride + m * b.step(run) + c;
            const Complex<F> slope = get(linear + m * b.row + c) + get(found + at);
            Complex<F> from = get(run.base + at);
            if constexpr (STAGE == Stage::First) {
                put(run.sum + at, slope);
            } else if constexpr (STAGE == Stage::Middle) {
                const Complex<F> sum = get(run.sum + at);
                put(run.sum + at,
                    Complex<F>{mad(two, slope.re, sum.re), mad(two, slope.im, sum.im)});
            } else {
                static_assert(STAGE == Stage::Last);
                from = {keep * from.re, keep * from.im};
            }
            put(run.next + at,
                Complex<F>{mad(reach, slope.re, from.re), mad(reach, slope.im, from.im)});
        }
    }
}

template <Stage STAGE, class T>
void stage(const Spectral<T> &run, const Block<T> &b, T *rows) {
    alignas(LINE_BYTES) T linear[4 * Block<T>::row];
    filter(run, b, rows);
    for (std::size_t i = 0; i < b.leg; ++i) {
        unpack<false>(run, b, rows, i, linear, b.row);
        finish_stage<STAGE>(run, b, linear, i);
    }
}

// The potential from element `first` on, null for none.
template <class T>
const T *potential_at(const Spectral<T> &run, std::size_t first) {
    return run.potential == nullptr
               ? nullptr
               : run.potential + (run.complex_potential ? 2 * first : first);
}

// The nonlinear steps of a turning row on `count` elements at `first`, in
// place: x = scale N(x), or scale (N(x) - x) where the state takes increments.
template <class T>
void turn(const Spectral<T> &run, T *x, T *between, std::size_t first, std::size_t count,
          T scale) {
    const T *potential = potential_at(run, first);
    const T *old = run.accumulate ? x : nullptr;
    const T *in = x;
    Scalars<T> s = run.scalars;
    s.dz = run.lengths[0];
    if (run.lengths[1] != 0) {
        run.kernels->step_split(x, between, nullptr, T(1), potential, run.complex_potential, s,
                                count);
        in = between;
        s.dz = run.lengths[1];
    }
    run.kernels->step_split(in, x, old, scale, potential, run.complex_potential, s, count);
}

// The pass's nonlinear steps on elements [first, last) of the field.
template <class T>
void step_field(const Spectral<T> &run, std::size_t first, std::size_t last) {
    Scalars<T> s = run.scalars;
    for (const T length : run.lengths) {
        if (length != 0) {
            s.dz = length;
            run.kernels->step(run.field, run.potential, run.complex_potential, s, first, last);
        }
    }
}

// The field's `count` vectors at p, or p's sum with them, and back, split.
template <class T>
void read_field(const T *p, T *split, std::size_t count, T scale) {
    using F = Vector<T>;
    for (std::size_t c = 0; c < count * SPLIT<T>; c += SPLIT<T>) {
        Complex<F> z;
        load_complex(p + c, z.re, z.im);
        put(split + c, Complex<F>{F(scale) * z.re, F(scale) * z.im});
    }
}
template <bool ADD, class T>
void write_field(T *p, const T *split, std::size_t count) {
    using F = Vector<T>;
    for (std::size_t c = 0; c < count * SPLIT<T>; c += SPLIT<T>) {
        Complex<F> z = get(split + c);
        if constexpr (ADD) {
            Complex<F> before;
            load_complex(p + c, before.re, before.im);
            z = before + z;
        }
        store_complex(p + c, z.re, z.im);
    }
}

// Whether a pass transforms the rows forward last.
template <RowPass PASS>
constexpr bool FORWARD =
    PASS == RowPass::Enter || PASS == RowPass::Turn || PASS == RowPass::Slope;

// The outer butterflies of row y between its two transforms, `x` its vectors
// in the transform's order: the last inverse level, what the pass does to the
// row in space, and the first forward level, a chunk of each leg at a time.
template <RowPass PASS, class T>
void middle(const Spectral<T> &run, std::size_t y, std::size_t radix, T *x, T *legs) {
    constexpr std::size_t W = Vector<T>::lanes, CHUNK = CHUNK_BYTES / sizeof(T) / SPLIT<T>;
    constexpr std::size_t LEG = CHUNK * SPLIT<T>;
    const T scale = T(1) / static_cast<T>(run.nx * run.outer);
    const std::size_t rest = run.nx / W / radix;
    T *const between = legs + LEGS * LEG;
    for (std::size_t i = 0; i < rest; i += CHUNK) {
        const std::size_t count = std::min(CHUNK, rest - i);
        if constexpr (PASS != RowPass::Enter) {
            inverse_last(radix, x + i * SPLIT<T>, rest * SPLIT<T>, legs, LEG, count,
                         run.twiddles);
        }
        for (std::size_t k = 0; k < radix; ++k) {
            const std::size_t first = y * run.nx + (k * rest + i) * W;
            T *leg = legs + k * LEG, *field = run.field + 2 * first;
            if constexpr (PASS == RowPass::Enter) {
                read_field(field, leg, count, scale);
            } else if constexpr (PASS == RowPass::Turn) {
                turn(run, leg, between, first, count * W, scale);
            } else if constexpr (PASS == RowPass::Slope) {
                run.kernels->slope_split(leg, leg, scale, potential_at(run, first),
                                         run.complex_potential, run.scalars, count * W);
            } else {
                write_field<PASS != RowPass::Leave>(field, leg, count);
                step_field(run, first, first + count * W);
            }
        }
        if constexpr (FORWARD<PASS>) {
            forward_first(radix, legs, LEG, x + i * SPLIT<T>, rest * SPLIT<T>, count,
                          run.twiddles);
        }
    }
}

// `outer` groups of the state at p, `step` Ts apart, less those of the rows `x`,
// a group into their vectors, onto `group`: x forward on its levels first.
template <class T>
void subtract_rows(const Spectral<T> &run, const T *p, std::size_t step, const T *x,
                   std::size_t x_step, const T *lane_twiddles, T *group) {
    constexpr std::size_t W = Vector<T>::lanes, GROUP = W * SPLIT<T>;
    for (std::size_t k = 0; k < run.outer; ++k) {
        forward_lanes(x + k * x_step, group + k * GROUP, lane_twiddles);
    }
    forward_first(run.outer, group, GROUP, group, GROUP, W, run.twiddles);
    for (std::size_t k = 0; k < run.outer; ++k) {
        for (std::size_t c = k * GROUP; c < (k + 1) * GROUP; c += SPLIT<T>) {
            put(group + c, get(p + k * step + c - k * GROUP) - get(group + c));
        }
    }
}

// Rows j, j + inner, ... of the state on their last levels back to the frequencies
// along x, `x` theirs, x_step Ts apart: across the rows, then across lanes.
// SINCE: of the state less what x holds, close_rows' input.
template <bool SINCE, class T>
void open_rows(const Spectral<T> &run, std::size_t j, T *x, std::size_t x_step, bool writes) {
    constexpr std::size_t W = Vector<T>::lanes, GROUP = W * SPLIT<T>;
    const std::size_t step = run.ny / run.outer * run.stride, at = j * run.stride;
    alignas(LINE_BYTES) T group[LEGS * GROUP];
    for (std::size_t g = 0; g < 2 * run.nx; g += GROUP) {
        for (std::size_t k = 0; k < run.outer; ++k) {
            const std::size_t next = at + k * step + g + GROUPS_AHEAD * GROUP;
            for (std::size_t c = 0; c < GROUP; c += LINE_BYTES / sizeof(T)) {
                prefetch(run.state + next + c);
                if (writes) prefetch(run.into + next + c);
            }
        }
        if constexpr (SINCE) {
            subtract_rows(run, run.state + at + g, step, x + g, x_step, run.lane_twiddles + g,
                          group);
            inverse_last(run.outer, group, GROUP, group, GROUP, W, run.twiddles);
        } else {
            inverse_last(run.outer, run.state + at + g, step, group, GROUP, W, run.twiddles);
        }
        for (std::size_t k = 0; k < run.outer; ++k) {
            inverse_lanes(group + k * GROUP, x + k * x_step + g, run.lane_twiddles + g);
        }
    }
}

// Its adjoint, onto run.into or, ADD, added to it.
template <bool ADD, class T>
void close_rows(const Spectral<T> &run, std::size_t j, const T *x, std::size_t x_step) {
    constexpr std::size_t W = Vector<T>::lanes, GROUP = W * SPLIT<T>;
    const std::size_t step = run.ny / run.outer * run.stride, at = j * run.stride;
    alignas(LINE_BYTES) T group[LEGS * GROUP];
    for (std::size_t g = 0; g < 2 * run.nx; g += GROUP) {
        for (std::size_t k = 0; k < run.outer; ++k) {
            forward_lanes(x + k * x_step + g, group + k * GROUP, run.lane_twiddles + g);
        }
        forward_first<ADD>(run.outer, group, GROUP, run.into + at + g, step, W, run.twiddles);
    }
}

// Rows j, j + inner, ... of the field forward, `x` theirs as close_rows takes them.
template <class T>
void read_rows(const Spectral<T> &run, std::size_t j, T *x, std::size_t x_step, T *legs) {
    const std::size_t vectors = run.nx / Vector<T>::lanes, radix = first_radix(vectors);
    for (std::size_t k = 0; k < run.outer; ++k) {
        const std::size_t y = j + k * (run.ny / run.outer);
        middle<RowPass::Enter>(run, y, radix, x + k * x_step, legs);
        forward_levels(x + k * x_step, vectors / radix, 1, radix, 0, run.twiddles);
    }
}

// The pass on rows j, j + inner, ...: `outer` of them.
template <RowPass PASS, class T>
void rows(const Spectral<T> &run, std::size_t j, T *scratch) {
    const std::size_t vectors = run.nx / Vector<T>::lanes, radix = first_radix(vectors);
    const std::size_t rest = vectors / radix, x_step = run.stride;
    T *const legs = scratch + run.outer * x_step;
    if constexpr (PASS == RowPass::Settle) read_rows(run, j, scratch, x_step, legs);
    if constexpr (PASS != RowPass::Enter) {
        open_rows<PASS == RowPass::Settle>(run, j, scratch, x_step, PASS == RowPass::Slope);
    }
    for (std::size_t k = 0; k < run.outer; ++k) {
        const std::size_t y = j + k * (run.ny / run.outer);
        T *x = scratch + k * x_step;
        if constexpr (PASS == RowPass::Enter) {
            step_field(run, y * run.nx, (y + 1) * run.nx);
        } else {
            inverse_levels(x, rest, 1, radix, 0, run.twiddles);
        }
        middle<PASS>(run, y, radix, x, legs);
        if constexpr (FORWARD<PASS>) forward_levels(x, rest, 1, radix, 0, run.twiddles);
    }
    if constexpr (FORWARD<PASS>) {
        if (PASS != RowPass::Enter && run.accumulate) {
            close_rows<true>(run, j, scratch, x_step);
        } else {
            close_rows<false>(run, j, scratch, x_step);
        }
    }
}

}  // namespace

template <class T>
void spectral_columns(const Spectral<T> &run, std::size_t task, T *scratch) {
    const Block<T> b(run, task);
    return run.accumulate ? columns<true>(run, b, scratch) : columns<false>(run, b, scratch);
}

template <class T>
void spectral_stage(const Spectral<T> &run, Stage kind, std::size_t task, T *scratch) {
    const Block<T> b(run, task);
    switch (kind) {
    case Stage::First:
        return stage<Stage::First>(run, b, scratch);
    case Stage::Middle:
        return stage<Stage::Middle>(run, b, scratch);
    case Stage::Last:
        return stage<Stage::Last>(run, b, scratch);
    }
}

template <class T>
void spectral_rows(const Spectral<T> &run, RowPass pass, std::size_t task, T *scratch) {
    switch (pass) {
    case RowPass::Enter:
        return rows<RowPass::Enter>(run, task, scratch);
    case RowPass::Turn:
        return rows<RowPass::Turn>(run, task, scratch);
    case RowPass::Leave:
        return rows<RowPass::Leave>(run, task, scratch);
    case RowPass::Add:
        return rows<RowPass::Add>(run, task, scratch);
    case RowPass::Settle:
        return rows<RowPass::Settle>(run, task, scratch);
    case RowPass::Slope:
        return rows<RowPass::Slope>(run, task, scratch);
    }
}

template void spectral_columns(const Spectral<float> &, std::size_t, float *);
template void spectral_columns(const Spectral<double> &, std::size_t, double *);
template void spectral_stage(const Spectral<float> &, Stage, std::size_t, float *);
template void spectral_stage(const Spectral<double> &, Stage, std::size_t, double *);
template void spectral_rows(const Spectral<float> &, RowPass, std::size_t, float *);
template void spectral_rows(const Spectral<double> &, RowPass, std::size_t, double *);

}  // namespace nlse::kernels::NLSE_ISA
