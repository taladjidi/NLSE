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
    F dz, alpha, neg_alpha, g, dz_g, inv_isat, u;
};

template <class T>
Coefficients<typename Vec<T>::type> broadcast(const Scalars<T> &s) {
    return {s.dz,      s.alpha,          -s.alpha,           s.g,
            s.dz * s.g, T(1) / s.isat, T(2) * s.alpha * s.dz};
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

// What a point of the step reads besides the field: |A|^2, and the potential
// (vr = vi = 0 where there is none, vi = 0 where it is real).
template <class F>
struct Point {
    F sq, vr, vi;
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
        F decay = sqrt(nmad(P, c.u, F(T(1))));
        rotate(re, im, c.dz_g * p.sq * P);
        re = decay * re;
        im = decay * im;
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
        F phase = c.dz * mad(c.g * p.sq, P, p.vr);
        if constexpr (ComplexV) {
            mul_cexp(re, im, scale, c.dz * -p.vi, phase);
        } else {
            mul_cis(re, im, scale, phase);
        }
    }
};

template <class T>
void copy(T *to, const T *from, std::size_t values) {
    __builtin_memcpy(to, from, values * sizeof(T));
}

// Where |A|^2 comes from: the field itself, or an array given with it (the
// non-local response's, say).
enum class Source { Field, Given };

// The arrays a step reads besides the field, null where it reads none.
template <class T>
struct Reads {
    const T *sq;
    const T *potential;
};

template <Source S, Potential P, class F, class T>
Point<F> load_point(const Reads<T> &r, std::size_t i, F re, F im) {
    Point<F> p{S == Source::Field ? intensity(re, im) : F(T(0)), F(T(0)), F(T(0))};
    if constexpr (S == Source::Given) {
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
                    T (&potential)[2 * W]) {
    if constexpr (S == Source::Given) {
        copy(sq, r.sq + i, n);
    } else {
        static_assert(S == Source::Field);
    }
    if constexpr (P != Potential::None) {
        copy(potential, r.potential + width(P) * i, width(P) * n);
    } else {
        static_assert(P == Potential::None);
    }
    return {sq, potential};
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
        T part[2 * W] = {}, sq_part[W] = {}, v_part[2 * W] = {};
        copy(part, field + 2 * i, 2 * n);
        Reads<T> parts = copy_reads<S, P>(r, i, n, sq_part, v_part);
        step_at<Step, S, P>(part, parts, 0, c);
        copy(field + 2 * i, part, 2 * n);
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

template <class T>
bool solved(const Scalars<T> &s) {
    T u = T(2) * s.alpha * s.dz;
    return static_cast<double>(u < 0 ? -u : u) <= LOSS_SOLVED_LIMIT;
}

// The branch the scalars and the potential call for, as cpu.py's numba kernels
// took them: a potential takes the solved form even lossless (u = 0).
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
    branch<Source::Field>(field, Reads<T>{nullptr, potential}, complex_potential, s,
                          start, stop);
}

template <class T>
void step_given(T *field, const T *sq, const T *potential, bool complex_potential,
                Scalars<T> s, std::size_t start, std::size_t stop) {
    branch<Source::Given>(field, Reads<T>{sq, potential}, complex_potential, s, start,
                          stop);
}

}  // namespace

extern const Isa isa = {
    NLSE_NAME(NLSE_ISA),
    {step<float>, step_given<float>, square_mod<float>, propagate<float>},
    {step<double>, step_given<double>, square_mod<double>, propagate<double>},
};

}  // namespace nlse::kernels::NLSE_ISA
