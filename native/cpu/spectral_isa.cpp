// The passes of the split step in the mixed domain (spectral.h), for one
// instruction set: NLSE_ISA, as kernels_isa.cpp.
#include <algorithm>
#include <cstddef>

#include "kernels.h"
#include "kernels_simd.h"
#include "kernels_transform.h"
#include "spectral.h"

namespace nlse::kernels::NLSE_ISA {
namespace {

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

// The block's lines of the rows after row i of each leg.
template <class T>
void prefetch_rows(const Spectral<T> &run, const Block<T> &b, std::size_t i) {
    for (std::size_t m = 0; m < 4; ++m) {
        const std::size_t next = b.start + (i + 1) * run.stride + m * b.step(run);
        for (std::size_t c = 0; c < b.row; c += LINE_BYTES / sizeof(T)) {
            prefetch(run.state + next + c);
        }
    }
}

// The rows of the block times the propagator's factors.
template <class T>
void multiply(const Spectral<T> &run, const Block<T> &b, T *rows) {
    using F = Vector<T>;
    const T *columns = run.columns + b.first, *offsets = run.offsets + b.first;
    for (std::size_t i = 0; i < b.inner; ++i) {
        const T *at = run.rows + 2 * (b.k * b.inner + i);
        const Complex<F> row{F(at[0]), F(at[1])};
        T *x = rows + i * b.row;
        if (run.offsets == nullptr) {
            for (std::size_t c = 0; c < b.row; c += SPLIT<T>) {
                put(x + c, get(x + c) * (row * get(columns + c)));
            }
        } else {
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
        prefetch_rows(run, b, i);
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

// The nonlinear steps of a turning row on `count` elements at `first`, in
// place: x = scale N(x), or scale (N(x) - x) where the state takes increments.
template <class T>
void turn(const Spectral<T> &run, T *x, T *between, std::size_t first, std::size_t count,
          T scale) {
    const T *potential = run.potential == nullptr
                             ? nullptr
                             : run.potential + (run.complex_potential ? 2 * first : first);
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
constexpr bool FORWARD = PASS == RowPass::Enter || PASS == RowPass::Turn;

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
            inverse_last<false>(radix, x + i * SPLIT<T>, rest * SPLIT<T>, legs, LEG, count,
                                run.twiddles);
        }
        for (std::size_t k = 0; k < radix; ++k) {
            const std::size_t first = y * run.nx + (k * rest + i) * W;
            T *leg = legs + k * LEG, *field = run.field + 2 * first;
            if constexpr (PASS == RowPass::Enter) {
                read_field(field, leg, count, scale);
            } else if constexpr (PASS == RowPass::Turn) {
                turn(run, leg, between, first, count * W, scale);
            } else {
                write_field<PASS == RowPass::Add>(field, leg, count);
                step_field(run, first, first + count * W);
            }
        }
        if constexpr (FORWARD<PASS>) {
            forward_first(radix, legs, LEG, x + i * SPLIT<T>, rest * SPLIT<T>, count,
                          run.twiddles);
        }
    }
}

// Rows j, j + inner, ... of the state on their last levels back to the frequencies
// along x, `x` theirs, x_step Ts apart: across the rows, then across lanes.
template <class T>
void open_rows(const Spectral<T> &run, std::size_t j, T *x, std::size_t x_step) {
    constexpr std::size_t W = Vector<T>::lanes, GROUP = W * SPLIT<T>;
    const std::size_t step = run.ny / run.outer * run.stride, at = j * run.stride;
    alignas(LINE_BYTES) T group[LEGS * GROUP];
    for (std::size_t g = 0; g < 2 * run.nx; g += GROUP) {
        for (std::size_t k = 0; k < run.outer; ++k) {
            const std::size_t next = at + k * step + g + GROUPS_AHEAD * GROUP;
            for (std::size_t c = 0; c < GROUP; c += LINE_BYTES / sizeof(T)) {
                prefetch(run.state + next + c);
            }
        }
        inverse_last<false>(run.outer, run.state + at + g, step, group, GROUP, W, run.twiddles);
        for (std::size_t k = 0; k < run.outer; ++k) {
            inverse_lanes(group + k * GROUP, x + k * x_step + g, run.lane_twiddles + g);
        }
    }
}

// Its adjoint, onto the state or, ADD, added to it.
template <bool ADD, class T>
void close_rows(const Spectral<T> &run, std::size_t j, const T *x, std::size_t x_step) {
    constexpr std::size_t W = Vector<T>::lanes, GROUP = W * SPLIT<T>;
    const std::size_t step = run.ny / run.outer * run.stride, at = j * run.stride;
    alignas(LINE_BYTES) T group[LEGS * GROUP];
    for (std::size_t g = 0; g < 2 * run.nx; g += GROUP) {
        for (std::size_t k = 0; k < run.outer; ++k) {
            forward_lanes(x + k * x_step + g, group + k * GROUP, run.lane_twiddles + g);
        }
        forward_first<ADD>(run.outer, group, GROUP, run.state + at + g, step, W, run.twiddles);
    }
}

// The pass on rows j, j + inner, ...: `outer` of them.
template <RowPass PASS, class T>
void rows(const Spectral<T> &run, std::size_t j, T *scratch) {
    const std::size_t vectors = run.nx / Vector<T>::lanes, radix = first_radix(vectors);
    const std::size_t rest = vectors / radix, x_step = run.stride;
    T *const legs = scratch + run.outer * x_step;
    if constexpr (PASS != RowPass::Enter) {
        open_rows(run, j, scratch, x_step);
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
    }
}

template void spectral_columns(const Spectral<float> &, std::size_t, float *);
template void spectral_columns(const Spectral<double> &, std::size_t, double *);
template void spectral_rows(const Spectral<float> &, RowPass, std::size_t, float *);
template void spectral_rows(const Spectral<double> &, RowPass, std::size_t, double *);

}  // namespace nlse::kernels::NLSE_ISA
