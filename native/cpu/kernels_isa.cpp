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
F saturation(F intensity, const Coefficients<F> &c) {
    using T = typename F::Scalar;
    return F(T(1)) / mad(intensity, c.inv_isat, F(T(1)));
}

// alpha = 0: a rotation, not an exponential.
struct Lossless {
    template <class F>
    static void apply(F &re, F &im, const Coefficients<F> &c) {
        F sq = intensity(re, im);
        rotate(re, im, c.dz_g * sq * saturation(sq, c));
    }
};

// |2 alpha dz| > LOSS_SOLVED_LIMIT: |A|^2 frozen through the step.
struct Frozen {
    template <class F>
    static void apply(F &re, F &im, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sq = intensity(re, im);
        F sat = saturation(sq, c);
        mul_cexp(re, im, F(T(1)), c.dz * (c.neg_alpha * sat), c.dz * (c.g * sq * sat));
    }
};

// Lossy and solved: see loss_factor.
struct Solved {
    template <class F>
    static void apply(F &re, F &im, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sq = intensity(re, im);
        F P = loss_factor(saturation(sq, c), c.u);
        F decay = sqrt(nmad(P, c.u, F(T(1))));
        rotate(re, im, c.dz_g * sq * P);
        re = decay * re;
        im = decay * im;
    }
};

// With a potential V (vi = 0 for a real one): the phase gains dz Re V, and
// the amplitude loses dz Im V.
template <bool ComplexV>
struct FrozenV {
    template <class F>
    static void apply(F &re, F &im, F vr, F vi, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sq = intensity(re, im);
        F sat = saturation(sq, c);
        F decay = ComplexV ? nmad(c.alpha, sat, -vi) : c.neg_alpha * sat;
        mul_cexp(re, im, F(T(1)), c.dz * decay, c.dz * mad(c.g * sq, sat, vr));
    }
};

template <bool ComplexV>
struct SolvedV {
    template <class F>
    static void apply(F &re, F &im, F vr, F vi, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sq = intensity(re, im);
        F P = loss_factor(saturation(sq, c), c.u);
        F scale = sqrt(nmad(P, c.u, F(T(1))));
        F phase = c.dz * mad(c.g * sq, P, vr);
        if constexpr (ComplexV) {
            mul_cexp(re, im, scale, c.dz * -vi, phase);
        } else {
            mul_cis(re, im, scale, phase);
        }
    }
};

// The vector body over whole vectors, then the last partial one through a
// zero-padded copy: every element takes the same instructions wherever it is.
template <class Step, class T>
void run(T *field, std::size_t start, std::size_t stop, const Scalars<T> &s) {
    using F = typename Vec<T>::type;
    constexpr std::size_t W = F::lanes;
    Coefficients<F> c = broadcast(s);
    std::size_t i = start;
    for (; i + W <= stop; i += W) {
        F re, im;
        load_complex(field + 2 * i, re, im);
        Step::apply(re, im, c);
        store_complex(field + 2 * i, re, im);
    }
    if (i < stop) {
        T part[2 * W] = {};
        std::size_t bytes = 2 * (stop - i) * sizeof(T);
        __builtin_memcpy(part, field + 2 * i, bytes);
        F re, im;
        load_complex(part, re, im);
        Step::apply(re, im, c);
        store_complex(part, re, im);
        __builtin_memcpy(field + 2 * i, part, bytes);
    } else {
        return;
    }
}

template <class F, bool ComplexV, class T>
void load_potential(const T *potential, std::size_t i, F &vr, F &vi) {
    if constexpr (ComplexV) {
        load_complex(potential + 2 * i, vr, vi);
    } else {
        vr = load(potential + i);
        vi = F(T(0));
    }
}

template <class Step, bool ComplexV, class T>
void run_v(T *field, const T *potential, std::size_t start, std::size_t stop,
           const Scalars<T> &s) {
    using F = typename Vec<T>::type;
    constexpr std::size_t W = F::lanes;
    constexpr std::size_t V_WIDTH = ComplexV ? 2 : 1;
    Coefficients<F> c = broadcast(s);
    std::size_t i = start;
    for (; i + W <= stop; i += W) {
        F re, im, vr, vi;
        load_complex(field + 2 * i, re, im);
        load_potential<F, ComplexV>(potential, i, vr, vi);
        Step::apply(re, im, vr, vi, c);
        store_complex(field + 2 * i, re, im);
    }
    if (i < stop) {
        T part[2 * W] = {}, v_part[V_WIDTH * W] = {};
        std::size_t n = stop - i;
        __builtin_memcpy(part, field + 2 * i, 2 * n * sizeof(T));
        __builtin_memcpy(v_part, potential + V_WIDTH * i, V_WIDTH * n * sizeof(T));
        F re, im, vr, vi;
        load_complex(part, re, im);
        load_potential<F, ComplexV>(v_part, 0, vr, vi);
        Step::apply(re, im, vr, vi, c);
        store_complex(part, re, im);
        __builtin_memcpy(field + 2 * i, part, 2 * n * sizeof(T));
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

template <class T>
bool solved(const Scalars<T> &s) {
    T u = T(2) * s.alpha * s.dz;
    return static_cast<double>(u < 0 ? -u : u) <= LOSS_SOLVED_LIMIT;
}

template <class T>
void nonlinear(T *field, std::size_t start, std::size_t stop, const Scalars<T> &s) {
    if (s.alpha == 0) {
        run<Lossless>(field, start, stop, s);
    } else if (solved(s)) {
        run<Solved>(field, start, stop, s);
    } else {
        run<Frozen>(field, start, stop, s);
    }
}

template <class T>
void nonlinear_v(T *field, const T *potential, bool complex_potential,
                 std::size_t start, std::size_t stop, const Scalars<T> &s) {
    bool lossy_solved = solved(s);
    if (complex_potential && lossy_solved) {
        run_v<SolvedV<true>, true>(field, potential, start, stop, s);
    } else if (complex_potential) {
        run_v<FrozenV<true>, true>(field, potential, start, stop, s);
    } else if (lossy_solved) {
        run_v<SolvedV<false>, false>(field, potential, start, stop, s);
    } else {
        run_v<FrozenV<false>, false>(field, potential, start, stop, s);
    }
}

}  // namespace

extern const Isa isa = {
    NLSE_NAME(NLSE_ISA),
    {nonlinear<float>, nonlinear_v<float>, propagate<float>},
    {nonlinear<double>, nonlinear_v<double>, propagate<double>},
};

}  // namespace nlse::kernels::NLSE_ISA
