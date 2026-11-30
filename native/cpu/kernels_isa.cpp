// The kernels of kernels.h for one ISA: compiled once per ISA by
// CMakeLists.txt, each copy in its own namespace nlse::kernels::NLSE_ISA.
#include "kernels.h"
#include "kernels_math.h"

#define NLSE_STRING(x) #x
#define NLSE_NAME(x) NLSE_STRING(x)

namespace nlse::kernels::NLSE_ISA {
namespace {

template <class T>
struct Vec;
template <>
struct Vec<float> {
    using type = F32;
};
template <>
struct Vec<double> {
    using type = F64;
};

// The step's constants as vectors, and those derived from them once a span.
template <class F>
struct Coefficients {
    F dz, alpha, neg_alpha, g, dz_g, inv_isat, u, g12, inv_isat2;
};

template <class T>
Coefficients<typename Vec<T>::type> broadcast(const Scalars<T> &s) {
    return {s.dz, s.alpha, -s.alpha, s.g, s.dz * s.g, T(1) / s.isat,
            T(2) * s.alpha * s.dz, s.g12, T(1) / s.isat2};
}

template <class F>
F intensity(F re, F im) {
    return mad(re, re, im * im);
}

template <class F>
F saturation(F sq, const Coefficients<F> &c) {
    using T = typename F::Scalar;
    return F(T(1)) / mad(sq, c.inv_isat, F(T(1)));
}

// What a point of the step reads besides the field: |A|^2, the other
// component's (sq2, coupled only), and the potential (vr = vi = 0 where there
// is none, vi = 0 where it is real).
template <class F>
struct Point {
    F sq, sq2, vr, vi;
};

enum class Potential { None, Real, Complex };

// Ts of the potential per element.
constexpr std::size_t width(Potential p) { return p == Potential::Complex ? 2 : 1; }

// alpha = 0: a rotation, not an exponential.
struct Lossless {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        rotate(re, im, c.dz_g * p.sq * saturation(p.sq, c));
    }
};

// |2 alpha dz| > LOSS_SOLVED_LIMIT: |A|^2 frozen through the step.
struct Frozen {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sat = saturation(p.sq, c);
        mul_cexp(re, im, F(T(1)), c.dz * (c.neg_alpha * sat), c.dz * (c.g * p.sq * sat));
    }
};

// Lossy and solved: see loss_factor.
struct Solved {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F P = loss_factor(saturation(p.sq, c), c.u);
        mul_cis(re, im, sqrt(nmad(P, c.u, F(T(1)))), c.dz_g * p.sq * P);
    }
};

// With a potential V: the phase gains dz Re V, and the amplitude loses dz Im V.
template <bool ComplexV>
struct FrozenV {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sat = saturation(p.sq, c);
        F decay = ComplexV ? nmad(c.alpha, sat, -p.vi) : c.neg_alpha * sat;
        mul_cexp(re, im, F(T(1)), c.dz * decay, c.dz * mad(c.g * p.sq, sat, p.vr));
    }
};

template <bool ComplexV>
struct SolvedV {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F P = loss_factor(saturation(p.sq, c), c.u);
        F scale = sqrt(nmad(P, c.u, F(T(1))));
        // Rounded as Lossless and Solved, so that V = 0 gives their bits; dz V
        // rounded apart costs up to ~2x the error at |dz V| >> |dz g |A|^2|.
        F phase = mad(c.dz_g * p.sq, P, c.dz * p.vr);
        if constexpr (ComplexV) {
            mul_cexp(re, im, scale, c.dz * -p.vi, phase);
        } else {
            mul_cis(re, im, scale, phase);
        }
    }
};

// One component of two, saturated by both and interacting with both.
template <class F>
F coupled_saturation(const Point<F> &p, const Coefficients<F> &c) {
    using T = typename F::Scalar;
    return F(T(1)) / mad(p.sq2, c.inv_isat2, mad(p.sq, c.inv_isat, F(T(1))));
}

template <class F>
F coupled_interaction(const Point<F> &p, const Coefficients<F> &c) {
    return mad(c.g, p.sq, c.g12 * p.sq2);
}

// Coupled, alpha = 0 and no potential: a rotation.
struct CoupledLossless {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        rotate(re, im, c.dz * (coupled_interaction(p, c) * coupled_saturation(p, c)));
    }
};

// Coupled otherwise: |A|^2 frozen through the step; vr and vi
// are 0 without a potential, adding nothing.
struct CoupledFrozen {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sat = coupled_saturation(p, c);
        F decay = nmad(c.alpha, sat, -p.vi);
        F phase = mad(coupled_interaction(p, c), sat, p.vr);
        mul_cexp(re, im, F(T(1)), c.dz * decay, c.dz * phase);
    }
};

template <class T>
void copy(T *to, const T *from, std::size_t values) {
    __builtin_memcpy(to, from, values * sizeof(T));
}

// Where |A|^2 comes from: the field itself, or an array given with it (the
// non-local response's, say), or two (one per component).
enum class Source { Field, Given, Pair };

// The arrays a step reads besides the field, null where it reads none.
template <class T>
struct Reads {
    const T *sq;
    const T *sq2;
    const T *potential;
};

template <Source S, Potential P, class F, class T>
Point<F> load_point(const Reads<T> &r, std::size_t i, F re, F im) {
    Point<F> p{S == Source::Field ? intensity(re, im) : F(T(0)), F(T(0)), F(T(0)),
               F(T(0))};
    if constexpr (S == Source::Pair) {
        p.sq = load(r.sq + i);
        p.sq2 = load(r.sq2 + i);
    } else if constexpr (S == Source::Given) {
        p.sq = load(r.sq + i);
    } else {
        static_assert(S == Source::Field);
    }
    if constexpr (P == Potential::Complex) {
        load_complex(r.potential + 2 * i, p.vr, p.vi);
    } else if constexpr (P == Potential::Real) {
        p.vr = load(r.potential + i);
    } else {
        static_assert(P == Potential::None);  // vr and vi stay 0
    }
    return p;
}

// Elements [i, i + n) of what r reads into the zero-filled parts, n < one
// vector; returns the reads of the parts.
template <Source S, Potential P, class T, std::size_t W>
Reads<T> copy_reads(const Reads<T> &r, std::size_t i, std::size_t n, T (&sq)[W],
                    T (&sq2)[W], T (&potential)[2 * W]) {
    if constexpr (S == Source::Pair) {
        copy(sq, r.sq + i, n);
        copy(sq2, r.sq2 + i, n);
    } else if constexpr (S == Source::Given) {
        copy(sq, r.sq + i, n);
    } else {
        static_assert(S == Source::Field);
    }
    if constexpr (P != Potential::None) {
        copy(potential, r.potential + width(P) * i, width(P) * n);
    } else {
        static_assert(P == Potential::None);
    }
    return {sq, sq2, potential};
}

// One vector of the step at element i.
template <class Step, Source S, Potential P, class T>
void step_at(T *field, const Reads<T> &r, std::size_t i,
             const Coefficients<typename Vec<T>::type> &c) {
    using F = typename Vec<T>::type;
    F re, im;
    load_complex(field + 2 * i, re, im);
    Point<F> p = load_point<S, P>(r, i, re, im);
    Step::apply(re, im, p, c);
    store_complex(field + 2 * i, re, im);
}

// The vector body over whole vectors, then the last partial one through
// zero-padded copies: every element takes the same instructions wherever it is.
template <class Step, Source S, Potential P, class T>
void run(T *field, const Reads<T> &r, const Scalars<T> &s, std::size_t start,
         std::size_t stop) {
    using F = typename Vec<T>::type;
    constexpr std::size_t W = F::lanes;
    Coefficients<F> c = broadcast(s);
    std::size_t i = start;
    for (; i + W <= stop; i += W) {
        step_at<Step, S, P>(field, r, i, c);
    }
    if (i < stop) {
        std::size_t n = stop - i;
        T part[2 * W] = {}, sq_part[W] = {}, sq2_part[W] = {}, v_part[2 * W] = {};
        copy(part, field + 2 * i, 2 * n);
        Reads<T> parts = copy_reads<S, P>(r, i, n, sq_part, sq2_part, v_part);
        step_at<Step, S, P>(part, parts, 0, c);
        copy(field + 2 * i, part, 2 * n);
    } else {
        return;
    }
}

// RK4's nonlinear slope: k += (-alpha s + i (inter s + V)) A, the coupled
// saturation and interaction serving one component too (sq2 = 0, inv_isat2 =
// 0 add nothing). Read at element i, k may be the field.
template <Source S, Potential P, class T>
void slope_at(T *k, const T *field, const Reads<T> &r, std::size_t i,
              const Coefficients<typename Vec<T>::type> &c) {
    using F = typename Vec<T>::type;
    F re, im, kr, ki;
    load_complex(field + 2 * i, re, im);
    load_complex(k + 2 * i, kr, ki);
    Point<F> p = load_point<S, P>(r, i, re, im);
    F sat = coupled_saturation(p, c);
    F wr = nmad(c.alpha, sat, -p.vi);
    F wi = mad(coupled_interaction(p, c), sat, p.vr);
    store_complex(k + 2 * i, nmad(wi, im, mad(wr, re, kr)), mad(wi, re, mad(wr, im, ki)));
}

// As run: the vector body, then the last partial vector through zero-padded copies.
template <Source S, Potential P, class T>
void run_slope(T *k, const T *field, const Reads<T> &r, const Scalars<T> &s,
               std::size_t start, std::size_t stop) {
    using F = typename Vec<T>::type;
    constexpr std::size_t W = F::lanes;
    Coefficients<F> c = broadcast(s);
    std::size_t i = start;
    for (; i + W <= stop; i += W) {
        slope_at<S, P>(k, field, r, i, c);
    }
    if (i < stop) {
        std::size_t n = stop - i;
        T k_part[2 * W] = {}, part[2 * W] = {}, sq_part[W] = {}, sq2_part[W] = {},
          v_part[2 * W] = {};
        copy(k_part, k + 2 * i, 2 * n);
        copy(part, field + 2 * i, 2 * n);
        Reads<T> parts = copy_reads<S, P>(r, i, n, sq_part, sq2_part, v_part);
        slope_at<S, P>(k_part, part, parts, 0, c);
        copy(k + 2 * i, k_part, 2 * n);
    } else {
        return;
    }
}

template <class F>
void multiply(F &re, F &im, F pr, F pi) {
    F x = mad(re, pr, -(im * pi));
    im = mad(re, pi, im * pr);
    re = x;
}

template <class T>
void propagate(T *field, const T *propagator, std::size_t start, std::size_t stop) {
    using F = typename Vec<T>::type;
    constexpr std::size_t W = F::lanes;
    std::size_t i = start;
    for (; i + W <= stop; i += W) {
        F re, im, pr, pi;
        load_complex(field + 2 * i, re, im);
        load_complex(propagator + 2 * i, pr, pi);
        multiply(re, im, pr, pi);
        store_complex(field + 2 * i, re, im);
    }
    if (i < stop) {
        T part[2 * W] = {}, p_part[2 * W] = {};
        std::size_t bytes = 2 * (stop - i) * sizeof(T);
        __builtin_memcpy(part, field + 2 * i, bytes);
        __builtin_memcpy(p_part, propagator + 2 * i, bytes);
        F re, im, pr, pi;
        load_complex(part, re, im);
        load_complex(p_part, pr, pi);
        multiply(re, im, pr, pi);
        store_complex(part, re, im);
        __builtin_memcpy(field + 2 * i, part, bytes);
    } else {
        return;
    }
}

// |A|^2 of elements [start, stop) of the field, into sq.
template <class T>
void square_mod(const T *field, T *sq, std::size_t start, std::size_t stop) {
    using F = typename Vec<T>::type;
    constexpr std::size_t W = F::lanes;
    std::size_t i = start;
    for (; i + W <= stop; i += W) {
        F re, im;
        load_complex(field + 2 * i, re, im);
        store(sq + i, intensity(re, im));
    }
    if (i < stop) {
        std::size_t n = stop - i;
        T part[2 * W] = {}, sq_part[W];
        copy(part, field + 2 * i, 2 * n);
        F re, im;
        load_complex(part, re, im);
        store(sq_part, intensity(re, im));
        copy(sq + i, sq_part, n);
    } else {
        return;
    }
}

// a1 = c a1 - i s a2 and a2 = c a2 - i s a1 at once, in double at either
// width: rounded to float, c and s leave the unit circle by up to 2**-24 and
// every step moves the total power the same way. The compiler vectorizes it.
template <class T>
void rabi(T *__restrict a1, T *__restrict a2, double c, double s, std::size_t start,
          std::size_t stop) {
    for (std::size_t i = start; i < stop; ++i) {
        double r1 = a1[2 * i], i1 = a1[2 * i + 1];
        double r2 = a2[2 * i], i2 = a2[2 * i + 1];
        a1[2 * i] = static_cast<T>(c * r1 + s * i2);
        a1[2 * i + 1] = static_cast<T>(c * i1 - s * r2);
        a2[2 * i] = static_cast<T>(c * r2 + s * i1);
        a2[2 * i + 1] = static_cast<T>(c * i2 - s * r1);
    }
}

// out = a + c k on the reals of elements [start, stop): complex arrays, a
// real c. out may be a (an accumulation) or k.
template <class T>
void axpy(T *out, const T *a, T c, const T *k, std::size_t start, std::size_t stop) {
    using F = typename Vec<T>::type;
    constexpr std::size_t W = F::lanes;
    F cv(c);
    std::size_t j = 2 * start, end = 2 * stop;
    for (; j + W <= end; j += W) {
        store(out + j, mad(cv, load(k + j), load(a + j)));
    }
    if (j < end) {
        std::size_t n = end - j;
        T a_part[W] = {}, k_part[W] = {};
        copy(a_part, a + j, n);
        copy(k_part, k + j, n);
        store(a_part, mad(cv, load(k_part), load(a_part)));
        copy(out + j, a_part, n);
    } else {
        return;
    }
}

template <class T>
bool solved(const Scalars<T> &s) {
    T u = T(2) * s.alpha * s.dz;
    return static_cast<double>(u < 0 ? -u : u) <= LOSS_SOLVED_LIMIT;
}

// The branch the scalars and the potential call for: a potential takes the
// solved form even lossless (u = 0).
template <Source S, class T>
void branch(T *field, const Reads<T> &r, bool complex_potential, const Scalars<T> &s,
            std::size_t start, std::size_t stop) {
    bool lossy_solved = solved(s);
    if (r.potential == nullptr && s.alpha == 0) {
        run<Lossless, S, Potential::None>(field, r, s, start, stop);
    } else if (r.potential == nullptr && lossy_solved) {
        run<Solved, S, Potential::None>(field, r, s, start, stop);
    } else if (r.potential == nullptr) {
        run<Frozen, S, Potential::None>(field, r, s, start, stop);
    } else if (complex_potential && lossy_solved) {
        run<SolvedV<true>, S, Potential::Complex>(field, r, s, start, stop);
    } else if (complex_potential) {
        run<FrozenV<true>, S, Potential::Complex>(field, r, s, start, stop);
    } else if (lossy_solved) {
        run<SolvedV<false>, S, Potential::Real>(field, r, s, start, stop);
    } else {
        run<FrozenV<false>, S, Potential::Real>(field, r, s, start, stop);
    }
}

template <class T>
void step(T *field, const T *potential, bool complex_potential, Scalars<T> s,
          std::size_t start, std::size_t stop) {
    branch<Source::Field>(field, Reads<T>{nullptr, nullptr, potential}, complex_potential, s,
                          start, stop);
}

template <class T>
void step_given(T *field, const T *sq, const T *potential, bool complex_potential,
                Scalars<T> s, std::size_t start, std::size_t stop) {
    branch<Source::Given>(field, Reads<T>{sq, nullptr, potential}, complex_potential, s, start,
                          stop);
}

template <class T>
void step_coupled(T *field, const T *sq, const T *sq2, const T *potential,
                  bool complex_potential, Scalars<T> s, std::size_t start,
                  std::size_t stop) {
    Reads<T> r{sq, sq2, potential};
    if (potential == nullptr && s.alpha == 0) {
        run<CoupledLossless, Source::Pair, Potential::None>(field, r, s, start, stop);
    } else if (potential == nullptr) {
        run<CoupledFrozen, Source::Pair, Potential::None>(field, r, s, start, stop);
    } else if (complex_potential) {
        run<CoupledFrozen, Source::Pair, Potential::Complex>(field, r, s, start, stop);
    } else {
        run<CoupledFrozen, Source::Pair, Potential::Real>(field, r, s, start, stop);
    }
}

template <Source S, class T>
void slope_from(T *k, const T *field, const Reads<T> &r, bool complex_potential,
                const Scalars<T> &s, std::size_t start, std::size_t stop) {
    if (r.potential == nullptr) {
        run_slope<S, Potential::None>(k, field, r, s, start, stop);
    } else if (complex_potential) {
        run_slope<S, Potential::Complex>(k, field, r, s, start, stop);
    } else {
        run_slope<S, Potential::Real>(k, field, r, s, start, stop);
    }
}

template <class T>
void slope(T *k, const T *field, const T *sq, const T *sq2, const T *potential,
           bool complex_potential, Scalars<T> s, std::size_t start, std::size_t stop) {
    Reads<T> r{sq, sq2, potential};
    if (sq == nullptr) {
        slope_from<Source::Field>(k, field, r, complex_potential, s, start, stop);
    } else if (sq2 == nullptr) {
        slope_from<Source::Given>(k, field, r, complex_potential, s, start, stop);
    } else {
        slope_from<Source::Pair>(k, field, r, complex_potential, s, start, stop);
    }
}

}  // namespace

// One complex element, copied as a pair: one load and one store.
template <class T>
struct Pair {
    T re, im;
};

template <class T>
void gather_columns(const T *field, std::size_t nx, std::size_t ny, std::size_t first,
                    T *block, std::size_t columns, std::size_t width, std::size_t tile) {
    const auto *in = reinterpret_cast<const Pair<T> *>(field) + first;
    auto *out = reinterpret_cast<Pair<T> *>(block);
    for (std::size_t i0 = 0; i0 < ny; i0 += tile) {
        const std::size_t i1 = i0 + tile < ny ? i0 + tile : ny;
        for (std::size_t j = 0; j < columns; ++j) {
            Pair<T> *column = out + j * width;
            for (std::size_t i = i0; i < i1; ++i) column[i] = in[i * nx + j];
        }
    }
}

// Row by row: tiled like the gather, its strided writes were 5x slower on an M3 Max.
template <class T>
void scatter_columns(const T *block, std::size_t columns, std::size_t width,
                     const T *factor, T *field, std::size_t nx, std::size_t ny,
                     std::size_t first) {
    const auto *in = reinterpret_cast<const Pair<T> *>(block);
    const auto *along_x = reinterpret_cast<const Pair<T> *>(factor) + first;
    auto *out = reinterpret_cast<Pair<T> *>(field) + first;
    for (std::size_t i = 0; i < ny; ++i) {
        Pair<T> *row = out + i * nx;
        for (std::size_t j = 0; j < columns; ++j) {
            Pair<T> x = in[j * width + i];
            multiply(x.re, x.im, along_x[j].re, along_x[j].im);
            row[j] = x;
        }
    }
}

void fma_probe(float *chains, std::size_t reps) {
    constexpr std::size_t VECTORS = PROBE_FLOATS / F32::lanes;
    const F32 eps(PROBE_EPS);
    F32 acc[VECTORS];
    for (std::size_t c = 0; c < VECTORS; ++c) acc[c] = load(chains + c * F32::lanes);
    for (std::size_t r = 0; r < reps; ++r) {
        for (std::size_t c = 0; c < VECTORS; ++c) acc[c] = mad(acc[c], eps, acc[c]);
    }
    for (std::size_t c = 0; c < VECTORS; ++c) store(chains + c * F32::lanes, acc[c]);
}

extern const Isa isa = {
    NLSE_NAME(NLSE_ISA),
    {step<float>, step_given<float>, step_coupled<float>, square_mod<float>,
     rabi<float>, axpy<float>, slope<float>, propagate<float>,
     gather_columns<float>, scatter_columns<float>},
    {step<double>, step_given<double>, step_coupled<double>, square_mod<double>,
     rabi<double>, axpy<double>, slope<double>, propagate<double>,
     gather_columns<double>, scatter_columns<double>},
    fma_probe,
};

}  // namespace nlse::kernels::NLSE_ISA
