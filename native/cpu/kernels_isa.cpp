// The kernels of kernels.h for one ISA: compiled once per ISA by
// CMakeLists.txt, each copy in its own namespace nlse::kernels::NLSE_ISA.
#include <cmath>

#include "kernels.h"
#include "kernels_group.h"
#include "kernels_math.h"
#include "line.h"
#include "spectral.h"

#define NLSE_STRING(x) #x
#define NLSE_NAME(x) NLSE_STRING(x)

namespace nlse::kernels::NLSE_ISA {
namespace {

// Classical RK4: four stages, weighted 1, 2, 2, 1 over 6 (Butcher tableau).
constexpr std::size_t RK4_STAGES = 4;
constexpr double RK4_WEIGHTS[RK4_STAGES] = {1, 2, 2, 1};
// Reals per element of an interleaved (re, im) complex array.
constexpr std::size_t COMPLEX_STRIDE = 2;
// Elements the reservoir map widens to double at a time: a whole number of
// vectors on every ISA (8 lanes at most, kernels_simd.h).
constexpr std::size_t RESERVOIR_BLOCK = 64;
// Vectors a chi step takes together: 8 is within 5% of the fastest on neon
// (M3 Max, 8 to 12) and avx2 (Ryzen 4100, 2 or 8) at 2048^2.
constexpr std::size_t CHI_VECTORS = 8;

// What the nonlinear step and slope take together: two vectors cost 1.34 to
// 3.5 ns a point where one costs 1.65 to 4.1 (complex64, Ryzen 4100); four lose
// up to 2x on an M3 Max.
template <class T>
using Vecs = Twin<Vector<T>>;

// LOSS_SOLVED_LIMIT at T, rounded down: a lane's |u| is at most this exactly
// where solved() takes that u.
template <class T>
T solved_limit() {
    T limit = static_cast<T>(LOSS_SOLVED_LIMIT);
    return static_cast<double>(limit) > LOSS_SOLVED_LIMIT ? std::nextafter(limit, T(0))
                                                          : limit;
}

// loss_factor's P, and the amplitude the solved step adds, sqrt(1 - P u) - 1.
template <class F>
struct Loss {
    F P, d;
};

// sqrt(1 - x) rounds with a bias near 1: d = sqrt(1 - x) - 1 times the rotated
// field is added instead, d small and the one rounding near |A| the final add.
template <class F>
Loss<F> solve_loss(F sat, F u) {
    using T = typename F::Scalar;
    F P = loss_factor(sat, u);
    return {P, -(P * u) / (F(T(1)) + sqrt(nmad(P, u, F(T(1)))))};
}

// The step's constants as vectors, and those derived from them once a span;
// limit is solved_limit's, read by the grid medium's per-lane branch, loss the
// solved step's where nothing saturates it, read by LossOf::Span, and m1 and m2
// the loss moments of the coupled solved step.
template <class F>
struct Coefficients {
    F dz, alpha, neg_alpha, g, dz_g, inv_isat, u, g12, inv_isat2, u2, limit;
    Loss<F> loss;
    LossMoments<F> m1, m2;
};


template <class T>
Coefficients<Vector<T>> broadcast(const Scalars<T> &s) {
    using F = Vector<T>;
    const F whole(T(1));
    F u(T(2) * s.alpha * s.dz), u2(T(2) * s.alpha2 * s.dz);
    return {s.dz,          s.alpha,
            -s.alpha,      s.g,
            s.dz * s.g,    T(1) / s.isat,
            u,             s.g12,
            T(1) / s.isat2, u2,
            solved_limit<T>(), solve_loss(whole, u),
            loss_moments(F(T(1) / s.isat), u),
            loss_moments(F(T(1) / s.isat2), u2)};
}

// A grid medium's coefficients (kernels.h Medium), read lane by lane at the
// element run reaches: broadcast's, each element at its own values.
template <class T>
struct Graded {
    Medium<T> medium;
    T dz, limit;
};

// Medium's terms; a whole Coefficients where the medium is uniform.
constexpr std::size_t MEDIUM_TERMS = 6;

template <class F>
Coefficients<F> coefficients_at(const Coefficients<Vector<typename F::Scalar>> &c,
                                std::size_t) {
    auto all = [](auto x) { return spread<F>(x); };
    return {all(c.dz),  all(c.alpha),     all(c.neg_alpha), all(c.g),
            all(c.dz_g), all(c.inv_isat), all(c.u),         all(c.g12),
            all(c.inv_isat2), all(c.u2), all(c.limit), {all(c.loss.P), all(c.loss.d)},
            {all(c.m1.first), all(c.m1.second), all(c.m1.third)},
            {all(c.m2.first), all(c.m2.second), all(c.m2.third)}};
}

// As broadcast, rounded alike: the same operations on the same values.
template <class F>
Coefficients<F> coefficients_at(const Graded<typename F::Scalar> &c, std::size_t i) {
    using T = typename F::Scalar;
    const Medium<T> &m = c.medium;
    F dz(c.dz), alpha = load_as<F>(m.alpha + i), g = load_as<F>(m.g + i);
    F g12 = m.g12 == nullptr ? F(T(0)) : load_as<F>(m.g12 + i);
    F inv_isat2 = m.isat2 == nullptr ? F(T(0)) : F(T(1)) / load_as<F>(m.isat2 + i);
    F alpha2 = m.alpha2 == nullptr ? F(T(0)) : load_as<F>(m.alpha2 + i);
    F inv_isat = F(T(1)) / load_as<F>(m.isat + i);
    F u = F(T(2)) * alpha * dz, u2 = F(T(2)) * alpha2 * dz;
    return {dz,       alpha, -alpha,    g,  dz * g,     inv_isat,
            u,        g12,   inv_isat2, u2, F(c.limit), {},
            loss_moments(inv_isat, u), loss_moments(inv_isat2, u2)};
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

// |2 alpha dz| > LOSS_SOLVED_LIMIT: |A|^2 frozen through the step.
struct Frozen {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F sat = saturation(p.sq, c);
        mul_cexp(re, im, F(T(1)), c.dz * (c.neg_alpha * sat), c.dz * (c.g * p.sq * sat));
    }
};

// How the solved step finds its Loss: one for every point where nothing
// saturates it, none at alpha = 0, and each point its own otherwise.
enum class LossOf { None, Span, Point };

// |2 alpha dz| <= LOSS_SOLVED_LIMIT: a rotation, by dz V too, and the loss
// solved along it. alpha = 0 or V = 0 gives the bits of the step without it.
template <LossOf L, Potential V>
struct Solved {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        Loss<F> loss{F(T(1)), F(T(0))};
        if constexpr (L == LossOf::None) {
            loss.P = saturation(p.sq, c);
        } else if constexpr (L == LossOf::Span) {
            loss = c.loss;
        } else {
            static_assert(L == LossOf::Point);
            loss = solve_loss(saturation(p.sq, c), c.u);
        }
        // dz V rounded apart costs up to ~2x the error at |dz V| >> |dz g |A|^2|.
        F phase = c.dz_g * p.sq * loss.P;
        if constexpr (V != Potential::None) {
            phase = mad(c.dz_g * p.sq, loss.P, c.dz * p.vr);
        }
        if constexpr (V == Potential::Complex) {
            mul_cexp(re, im, F(T(1)), c.dz * -p.vi, phase);
        } else {
            rotate(re, im, phase);
        }
        if constexpr (L != LossOf::None) {
            re = mad(re, loss.d, re);
            im = mad(im, loss.d, im);
        }
    }
};

// A grid medium's step: each lane in SolvedStep's form or FrozenStep's by its
// own u, as branch picks for one u (LossOf::None's bits are Point's at u = 0); a
// NaN u is not solved(), so frozen there too.
template <class SolvedStep, class FrozenStep>
struct PerLane {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        auto frozen = (max(c.u, -c.u) > c.limit) | (c.u != c.u);
        if (any(frozen)) {
            F frozen_re = re, frozen_im = im;
            FrozenStep::apply(frozen_re, frozen_im, p, c);
            SolvedStep::apply(re, im, p, c);
            re = select(frozen, frozen_re, re);
            im = select(frozen, frozen_im, im);
        } else {
            SolvedStep::apply(re, im, p, c);
        }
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

// Coupled, a loss past LOSS_SOLVED_LIMIT: |A|^2 frozen through the step (exact
// without loss); vr and vi are 0 without a potential, adding nothing.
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

// Coupled, one loss at least and none past LOSS_SOLVED_LIMIT: Solved's step for
// two components, the other one's decay turning this one less and less too.
template <LossOf L, Potential V>
struct CoupledSolved {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F P(T(1));  // LossOf::Span: nothing saturates
        if constexpr (L == LossOf::Point) {
            P = pair_loss(coupled_saturation(p, c), p.sq, p.sq2, c.m1, c.m2);
        } else {
            static_assert(L == LossOf::Span);
        }
        F lost = P * c.u;
        F turn = mad(c.g * p.sq, mean_decay(lost),
                     c.g12 * p.sq2 * mean_decay(P * c.u2));
        F phase = c.dz * mad(turn, P, p.vr);
        if constexpr (V == Potential::Complex) {
            mul_cexp(re, im, F(T(1)), c.dz * -p.vi, phase);
        } else {
            rotate(re, im, phase);
        }
        F d = half_decay(lost);
        re = mad(re, d, re);
        im = mad(im, d, im);
    }
};

// A grid medium's coupled step without V, its loss frozen: CoupledLossless's
// rotation in a lane of alpha = 0, as step_coupled picks for one alpha.
struct CoupledPerLane {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        auto lossless = F(T(0)) >= max(c.alpha, -c.alpha);
        if (any(lossless)) {
            F lossless_re = re, lossless_im = im;
            CoupledLossless::apply(lossless_re, lossless_im, p, c);
            CoupledFrozen::apply(re, im, p, c);
            re = select(lossless, lossless_re, re);
            im = select(lossless, lossless_im, im);
        } else {
            CoupledFrozen::apply(re, im, p, c);
        }
    }
};

// A grid medium's coupled step: each lane in SolvedStep's form or FrozenStep's
// by its own losses, as step_coupled picks for one pair of them.
template <class SolvedStep, class FrozenStep>
struct CoupledPerLoss {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        using T = typename F::Scalar;
        F u = max(c.u, -c.u), u2 = max(c.u2, -c.u2);
        auto frozen = (u > c.limit) | (u2 > c.limit) | (c.u != c.u) | (c.u2 != c.u2) |
                      (F(T(0)) >= max(u, u2));
        if (!any(frozen)) {
            SolvedStep::apply(re, im, p, c);
        } else {
            F solved_re = re, solved_im = im;
            FrozenStep::apply(re, im, p, c);
            if (any(select(frozen, F(T(0)), F(T(1))) > F(T(0)))) {
                SolvedStep::apply(solved_re, solved_im, p, c);
                re = select(frozen, re, solved_re);
                im = select(frozen, im, solved_im);
            }
        }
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
        p.sq = load_as<F>(r.sq + i);
        p.sq2 = load_as<F>(r.sq2 + i);
    } else if constexpr (S == Source::Given) {
        p.sq = load_as<F>(r.sq + i);
    } else {
        static_assert(S == Source::Field);
    }
    if constexpr (P == Potential::Complex) {
        load_complex(r.potential + 2 * i, p.vr, p.vi);
    } else if constexpr (P == Potential::Real) {
        p.vr = load_as<F>(r.potential + i);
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

// The coefficients of elements [i, i + n) for a partial vector: uniform ones
// as they are, a grid medium's copied into the zero-filled parts (their padding
// lanes divide by 0, and are never stored).
template <class F, class T, std::size_t W>
Coefficients<F> copy_coefficients(const Coefficients<F> &c, std::size_t, std::size_t,
                                  T (&)[MEDIUM_TERMS][W]) {
    return c;
}

template <class T, std::size_t W>
Graded<T> copy_coefficients(const Graded<T> &c, std::size_t i, std::size_t n,
                            T (&parts)[MEDIUM_TERMS][W]) {
    const T *terms[MEDIUM_TERMS] = {c.medium.alpha, c.medium.g, c.medium.isat,
                                    c.medium.g12, c.medium.isat2, c.medium.alpha2};
    for (std::size_t t = 0; t < MEDIUM_TERMS; ++t) {
        if (terms[t] != nullptr) {
            copy(parts[t], terms[t] + i, n);
        }
    }
    Medium<T> medium{parts[0], parts[1], parts[2],
                     c.medium.g12 == nullptr ? nullptr : parts[3],
                     c.medium.isat2 == nullptr ? nullptr : parts[4],
                     c.medium.alpha2 == nullptr ? nullptr : parts[5]};
    return {medium, c.dz, c.limit};
}

// Where a step reads and writes its elements: the field, in place, whose last
// partial vector goes through a zero-padded copy.
template <class T>
struct InPlace {
    static constexpr bool WHOLE_VECTORS = false;
    T *field;
    template <class F>
    void read(std::size_t i, F &re, F &im) const {
        load_complex(field + 2 * i, re, im);
    }
    template <class F>
    void write(std::size_t i, F re, F im) const {
        store_complex(field + 2 * i, re, im);
    }
};

// Or split vectors, whole ones: in, to out = scale (step(in) - old), old taken
// as 0 where DIFFERENCE is false. out may be in or old.
template <class T, bool DIFFERENCE>
struct Split {
    static constexpr bool WHOLE_VECTORS = true;
    const T *in;
    T *out;
    const T *old;
    T scale;
    template <class F>
    void read(std::size_t i, F &re, F &im) const {
        load_split(in + 2 * i, re, im);
    }
    template <class F>
    void write(std::size_t i, F re, F im) const {
        if constexpr (DIFFERENCE) {
            F old_re, old_im;
            load_split(old + 2 * i, old_re, old_im);
            store_split(out + 2 * i, F(scale) * (re - old_re), F(scale) * (im - old_im));
        } else {
            store_split(out + 2 * i, F(scale) * re, F(scale) * im);
        }
    }
};

// The step on the elements of F from element i.
template <class F, class Step, Source S, Potential P, class Elements, class T, class C>
void step_at(const Elements &elements, const Reads<T> &r, std::size_t i, const C &c) {
    F re, im;
    elements.read(i, re, im);
    Point<F> p = load_point<S, P>(r, i, re, im);
    Step::apply(re, im, p, coefficients_at<F>(c, i));
    elements.write(i, re, im);
}

// The vector body over whole groups, whole vectors, then the last partial one
// through zero-padded copies: every element takes the same instructions wherever it is.
// c: broadcast's Coefficients, or a grid medium's Graded.
template <class Step, Source S, Potential P, class Elements, class T, class C>
void run_with(const Elements &elements, const Reads<T> &r, const C &c, std::size_t start,
              std::size_t stop) {
    using F = Vector<T>;
    constexpr std::size_t W = F::lanes;
    using G = Vecs<T>;
    std::size_t i = start;
    for (; i + G::lanes <= stop; i += G::lanes) {
        step_at<G, Step, S, P>(elements, r, i, c);
    }
    for (; i + W <= stop; i += W) {
        step_at<F, Step, S, P>(elements, r, i, c);
    }
    if constexpr (!Elements::WHOLE_VECTORS) {
        if (i < stop) {
            std::size_t n = stop - i;
            T part[2 * W] = {}, sq_part[W] = {}, sq2_part[W] = {}, v_part[2 * W] = {};
            T medium_parts[MEDIUM_TERMS][W] = {};
            copy(part, elements.field + 2 * i, 2 * n);
            Reads<T> parts = copy_reads<S, P>(r, i, n, sq_part, sq2_part, v_part);
            auto c_parts = copy_coefficients(c, i, n, medium_parts);
            step_at<F, Step, S, P>(InPlace<T>{part}, parts, 0, c_parts);
            copy(elements.field + 2 * i, part, 2 * n);
        }
    }
}

template <class Step, Source S, Potential P, class Elements, class T>
void run(const Elements &elements, const Reads<T> &r, const Scalars<T> &s, std::size_t start,
         std::size_t stop) {
    run_with<Step, S, P>(elements, r, broadcast(s), start, stop);
}

// RK4's nonlinear slope, k = w A with w = -alpha s + i (inter s + V), the coupled
// saturation and interaction serving one component too (sq2 = 0, inv_isat2 =
// 0 add nothing).
template <class F>
void slope_factor(F &wr, F &wi, const Point<F> &p, const Coefficients<F> &c) {
    F sat = coupled_saturation(p, c);
    wr = nmad(c.alpha, sat, -p.vi);
    wi = mad(coupled_interaction(p, c), sat, p.vr);
}

// It in the field's place, as a step.
struct Slope {
    template <class F>
    static void apply(F &re, F &im, const Point<F> &p, const Coefficients<F> &c) {
        F wr, wi;
        slope_factor(wr, wi, p, c);
        F x = nmad(wi, im, wr * re);
        im = mad(wi, re, wr * im);
        re = x;
    }
};

// It added to k, read at element i: k may be the field.
template <class F, Source S, Potential P, class T, class C>
void slope_at(T *k, const T *field, const Reads<T> &r, std::size_t i, const C &coefficients) {
    F re, im, kr, ki, wr, wi;
    load_complex(field + 2 * i, re, im);
    load_complex(k + 2 * i, kr, ki);
    Point<F> p = load_point<S, P>(r, i, re, im);
    slope_factor(wr, wi, p, coefficients_at<F>(coefficients, i));
    store_complex(k + 2 * i, nmad(wi, im, mad(wr, re, kr)), mad(wi, re, mad(wr, im, ki)));
}

// As run: the vector body, then the last partial vector through zero-padded copies.
template <Source S, Potential P, class T, class C>
void run_slope(T *k, const T *field, const Reads<T> &r, const C &c, std::size_t start,
               std::size_t stop) {
    using F = Vector<T>;
    constexpr std::size_t W = F::lanes;
    using G = Vecs<T>;
    std::size_t i = start;
    for (; i + G::lanes <= stop; i += G::lanes) {
        slope_at<G, S, P>(k, field, r, i, c);
    }
    for (; i + W <= stop; i += W) {
        slope_at<F, S, P>(k, field, r, i, c);
    }
    if (i < stop) {
        std::size_t n = stop - i;
        T k_part[2 * W] = {}, part[2 * W] = {}, sq_part[W] = {}, sq2_part[W] = {},
          v_part[2 * W] = {};
        T medium_parts[MEDIUM_TERMS][W] = {};
        copy(k_part, k + 2 * i, 2 * n);
        copy(part, field + 2 * i, 2 * n);
        Reads<T> parts = copy_reads<S, P>(r, i, n, sq_part, sq2_part, v_part);
        auto c_parts = copy_coefficients(c, i, n, medium_parts);
        slope_at<F, S, P>(k_part, part, parts, 0, c_parts);
        copy(k + 2 * i, k_part, 2 * n);
    }
}

template <class F>
void multiply(F &re, F &im, F pr, F pi) {
    F x = mad(re, pr, -(im * pi));
    im = mad(re, pi, im * pr);
    re = x;
}

template <bool Offset, class T>
void propagate_lanes(T *field, const T *propagator, T offset_re, T offset_im,
                     std::size_t start, std::size_t stop) {
    using F = Vector<T>;
    constexpr std::size_t W = F::lanes;
    const F shift_re(offset_re), shift_im(offset_im);
    std::size_t i = start;
    for (; i + W <= stop; i += W) {
        F re, im, pr, pi;
        load_complex(field + 2 * i, re, im);
        load_complex(propagator + 2 * i, pr, pi);
        if constexpr (Offset) {
            multiply(re, im, pr + shift_re, pi + shift_im);
        } else {
            multiply(re, im, pr, pi);
        }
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
        if constexpr (Offset) {
            multiply(re, im, pr + shift_re, pi + shift_im);
        } else {
            multiply(re, im, pr, pi);
        }
        store_complex(part, re, im);
        __builtin_memcpy(field + 2 * i, part, bytes);
    }
}

template <class T>
void propagate(T *field, const T *propagator, std::size_t start, std::size_t stop) {
    propagate_lanes<false>(field, propagator, T(0), T(0), start, stop);
}

template <class T>
void propagate_offset(T *field, const T *propagator, T offset_re, T offset_im,
                      std::size_t start, std::size_t stop) {
    propagate_lanes<true>(field, propagator, offset_re, offset_im, start, stop);
}

// |A|^2 of elements [start, stop) of the field, into sq.
template <class T>
void square_mod(const T *field, T *sq, std::size_t start, std::size_t stop) {
    using F = Vector<T>;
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
    }
}

// a1 = c a1 - i s a2 and a2 = c a2 - i s a1 at once, in double at either
// width: rounded to float, c and s leave the unit circle by up to 2**-24 and
// every step moves the total power the same way. The compiler vectorizes it.
// LANES: the elements between an element's two parts, 1 interleaved, else a split
// vector's.
template <std::size_t LANES, class T>
void rabi_elements(T *__restrict a1, T *__restrict a2, double c, double s, std::size_t start,
                   std::size_t stop) {
    for (std::size_t v = 2 * start; v < 2 * stop; v += 2 * LANES) {
        for (std::size_t re = v; re < v + LANES; ++re) {
            const std::size_t im = re + LANES;
            double r1 = a1[re], i1 = a1[im];
            double r2 = a2[re], i2 = a2[im];
            a1[re] = static_cast<T>(c * r1 + s * i2);
            a1[im] = static_cast<T>(c * i1 - s * r2);
            a2[re] = static_cast<T>(c * r2 + s * i1);
            a2[im] = static_cast<T>(c * i2 - s * r1);
        }
    }
}

template <class T>
void rabi(T *a1, T *a2, double c, double s, std::size_t start, std::size_t stop) {
    rabi_elements<1>(a1, a2, c, s, start, stop);
}

template <class T>
void rabi_split(T *a1, T *a2, double c, double s, std::size_t count) {
    rabi_elements<Vector<T>::lanes>(a1, a2, c, s, 0, count);
}

// The reservoir map's five coefficients (nlse_cpu.h), as vectors.
struct ReservoirMap {
    F64 amplitude, decay, gain, phase_n, phase_i;
};

// A block of the reservoir map's elements, widened to double and split into
// rows, so that the map runs on whole vectors. Lanes past a short block's end
// hold zeros or the last block's values, and are never written back.
struct ReservoirBlock {
    double re1[RESERVOIR_BLOCK], im1[RESERVOIR_BLOCK], re2[RESERVOIR_BLOCK],
        im2[RESERVOIR_BLOCK], n[RESERVOIR_BLOCK];
};

// Elements [i, i + count) of a1, a2 and n into the block, in double.
template <class T>
void widen(const T *a1, const T *a2, const T *n, std::size_t i, std::size_t count,
           ReservoirBlock &b) {
    constexpr std::size_t S = COMPLEX_STRIDE;
    for (std::size_t j = 0; j < count; ++j) {
        b.re1[j] = a1[S * (i + j)];
        b.im1[j] = a1[S * (i + j) + 1];
        b.re2[j] = a2[S * (i + j)];
        b.im2[j] = a2[S * (i + j) + 1];
        b.n[j] = n[i + j];
    }
}

// The block's first count elements, rounded to T once, into a1, a2 and n.
template <class T>
void narrow(const ReservoirBlock &b, std::size_t i, std::size_t count, T *a1, T *a2,
            T *n) {
    constexpr std::size_t S = COMPLEX_STRIDE;
    for (std::size_t j = 0; j < count; ++j) {
        a1[S * (i + j)] = static_cast<T>(b.re1[j]);
        a1[S * (i + j) + 1] = static_cast<T>(b.im1[j]);
        a2[S * (i + j)] = static_cast<T>(b.re2[j]);
        a2[S * (i + j) + 1] = static_cast<T>(b.im2[j]);
        n[i + j] = static_cast<T>(b.n[j]);
    }
}

// The map on the block's vector at j, from the old values: I0 = |a1|^2 +
// |a2|^2, then a1, a2 and n at once.
void reservoir_vector(ReservoirBlock &b, std::size_t j, const ReservoirMap &m) {
    F64 re1 = load(b.re1 + j), im1 = load(b.im1 + j);
    F64 re2 = load(b.re2 + j), im2 = load(b.im2 + j), n0 = load(b.n + j);
    F64 sq = mad(re1, re1, mad(im1, im1, mad(re2, re2, im2 * im2)));
    mul_cis(re1, im1, m.amplitude, mad(m.phase_n, n0, m.phase_i * sq));
    store(b.re1 + j, re1);
    store(b.im1 + j, im1);
    store(b.re2 + j, m.amplitude * re2);
    store(b.im2 + j, m.amplitude * im2);
    store(b.n + j, mad(m.decay, n0, m.gain * sq));
}

// The reservoir map on elements [start, stop), in double at either width,
// RESERVOIR_BLOCK elements at a time.
template <class T>
void reservoir(T *__restrict a1, T *__restrict a2, T *__restrict n, double amplitude,
               double decay, double gain, double phase_n, double phase_i,
               std::size_t start, std::size_t stop) {
    const ReservoirMap m{amplitude, decay, gain, phase_n, phase_i};
    ReservoirBlock b = {};
    for (std::size_t i = start; i < stop; i += RESERVOIR_BLOCK) {
        std::size_t count = stop - i < RESERVOIR_BLOCK ? stop - i : RESERVOIR_BLOCK;
        widen(a1, a2, n, i, count, b);
        for (std::size_t j = 0; j < count; j += F64::lanes) reservoir_vector(b, j, m);
        narrow(b, i, count, a1, a2, n);
    }
}

// out = a + c k on the reals of elements [start, stop): complex arrays, a
// real c. out may be a (an accumulation) or k.
template <class T>
void axpy(T *out, const T *a, T c, const T *k, std::size_t start, std::size_t stop) {
    using F = Vector<T>;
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
    }
}

// Whether the step of loss alpha over dz is solved; NaN is not.
template <class T>
bool solved(T alpha, T dz) {
    T u = T(2) * alpha * dz;
    return static_cast<double>(u < 0 ? -u : u) <= LOSS_SOLVED_LIMIT;
}

template <LossOf L, Source S, class Elements, class T>
void run_solved(const Elements &elements, const Reads<T> &r, bool complex_potential, const Scalars<T> &s,
                std::size_t start, std::size_t stop) {
    if (r.potential == nullptr) {
        run<Solved<L, Potential::None>, S, Potential::None>(elements, r, s, start, stop);
    } else if (complex_potential) {
        run<Solved<L, Potential::Complex>, S, Potential::Complex>(elements, r, s, start, stop);
    } else {
        run<Solved<L, Potential::Real>, S, Potential::Real>(elements, r, s, start, stop);
    }
}

// The branch the scalars and the potential call for.
template <Source S, class Elements, class T>
void branch(const Elements &elements, const Reads<T> &r, bool complex_potential, const Scalars<T> &s,
            std::size_t start, std::size_t stop) {
    if (solved(s.alpha, s.dz) && std::isinf(s.isat)) {
        run_solved<LossOf::Span, S>(elements, r, complex_potential, s, start, stop);
    } else if (s.alpha == 0) {
        run_solved<LossOf::None, S>(elements, r, complex_potential, s, start, stop);
    } else if (solved(s.alpha, s.dz)) {
        run_solved<LossOf::Point, S>(elements, r, complex_potential, s, start, stop);
    } else if (r.potential == nullptr) {
        run<Frozen, S, Potential::None>(elements, r, s, start, stop);
    } else if (complex_potential) {
        run<FrozenV<true>, S, Potential::Complex>(elements, r, s, start, stop);
    } else {
        run<FrozenV<false>, S, Potential::Real>(elements, r, s, start, stop);
    }
}

template <class T>
void step(T *field, const T *potential, bool complex_potential, Scalars<T> s,
          std::size_t start, std::size_t stop) {
    branch<Source::Field>(InPlace<T>{field}, Reads<T>{nullptr, nullptr, potential},
                          complex_potential, s, start, stop);
}

template <class T>
void step_split(const T *in, T *out, const T *old, T scale, const T *potential,
                bool complex_potential, Scalars<T> s, std::size_t count) {
    const Reads<T> r{nullptr, nullptr, potential};
    if (old == nullptr) {
        branch<Source::Field>(Split<T, false>{in, out, old, scale}, r, complex_potential, s, 0,
                              count);
    } else {
        branch<Source::Field>(Split<T, true>{in, out, old, scale}, r, complex_potential, s, 0,
                              count);
    }
}

template <class T>
void slope_split(const T *in, T *out, T scale, const T *potential, bool complex_potential,
                 Scalars<T> s, std::size_t count) {
    const Split<T, false> elements{in, out, nullptr, scale};
    const Reads<T> r{nullptr, nullptr, potential};
    if (potential == nullptr) {
        run<Slope, Source::Field, Potential::None>(elements, r, s, 0, count);
    } else if (complex_potential) {
        run<Slope, Source::Field, Potential::Complex>(elements, r, s, 0, count);
    } else {
        run<Slope, Source::Field, Potential::Real>(elements, r, s, 0, count);
    }
}

template <class T>
void step_given(T *field, const T *sq, const T *potential, bool complex_potential,
                Scalars<T> s, std::size_t start, std::size_t stop) {
    branch<Source::Given>(InPlace<T>{field}, Reads<T>{sq, nullptr, potential},
                          complex_potential, s, start, stop);
}

// Whether a coupled step is CoupledSolved's, for either of its components.
template <class T>
bool pair_solved(const Scalars<T> &s) {
    return (s.alpha != 0 || s.alpha2 != 0) && solved(s.alpha, s.dz) && solved(s.alpha2, s.dz);
}

template <LossOf L, class T>
void run_coupled_solved(const InPlace<T> &elements, const Reads<T> &r, bool complex_potential,
                        const Scalars<T> &s, std::size_t start, std::size_t stop) {
    if (r.potential == nullptr) {
        run<CoupledSolved<L, Potential::None>, Source::Pair, Potential::None>(elements, r, s,
                                                                              start, stop);
    } else if (complex_potential) {
        run<CoupledSolved<L, Potential::Complex>, Source::Pair, Potential::Complex>(
            elements, r, s, start, stop);
    } else {
        run<CoupledSolved<L, Potential::Real>, Source::Pair, Potential::Real>(elements, r, s,
                                                                              start, stop);
    }
}

template <class T>
void step_coupled(T *field, const T *sq, const T *sq2, const T *potential,
                  bool complex_potential, Scalars<T> s, std::size_t start,
                  std::size_t stop) {
    const InPlace<T> elements{field};
    Reads<T> r{sq, sq2, potential};
    const bool solves = pair_solved(s);
    if (solves && std::isinf(s.isat) && std::isinf(s.isat2)) {
        run_coupled_solved<LossOf::Span>(elements, r, complex_potential, s, start, stop);
    } else if (solves) {
        run_coupled_solved<LossOf::Point>(elements, r, complex_potential, s, start, stop);
    } else if (potential == nullptr && s.alpha == 0) {
        run<CoupledLossless, Source::Pair, Potential::None>(elements, r, s, start, stop);
    } else if (potential == nullptr) {
        run<CoupledFrozen, Source::Pair, Potential::None>(elements, r, s, start, stop);
    } else if (complex_potential) {
        run<CoupledFrozen, Source::Pair, Potential::Complex>(elements, r, s, start, stop);
    } else {
        run<CoupledFrozen, Source::Pair, Potential::Real>(elements, r, s, start, stop);
    }
}

// Both components on the elements of F from element i, each by the other's |A|^2.
template <class F, class Step, Potential P, class T, class C>
void pair_at(T *const (&fields)[2], const T *const (&potentials)[2], std::size_t i,
             const C (&c)[2]) {
    F re[2], im[2];
    Point<F> p[2];
    for (std::size_t k = 0; k < 2; ++k) {
        load_split(fields[k] + 2 * i, re[k], im[k]);
        p[k] = load_point<Source::Field, P>(Reads<T>{nullptr, nullptr, potentials[k]}, i, re[k],
                                            im[k]);
    }
    for (std::size_t k = 0; k < 2; ++k) {
        p[k].sq2 = p[1 - k].sq;
        Step::apply(re[k], im[k], p[k], coefficients_at<F>(c[k], i));
        store_split(fields[k] + 2 * i, re[k], im[k]);
    }
}

template <class Step, Potential P, class T>
void run_pair(T *const (&fields)[2], const T *const (&potentials)[2], const Scalars<T> (&s)[2],
              std::size_t count) {
    using G = Vecs<T>;
    using F = Vector<T>;
    const Coefficients<F> c[2] = {broadcast(s[0]), broadcast(s[1])};
    std::size_t i = 0;
    for (; i + G::lanes <= count; i += G::lanes) {
        pair_at<G, Step, P>(fields, potentials, i, c);
    }
    for (; i < count; i += F::lanes) {
        pair_at<F, Step, P>(fields, potentials, i, c);
    }
}

template <LossOf L, class T>
void run_pair_solved(T *const (&fields)[2], const T *const (&potentials)[2],
                     bool complex_potential, const Scalars<T> (&s)[2], std::size_t count) {
    if (potentials[0] == nullptr) {
        run_pair<CoupledSolved<L, Potential::None>, Potential::None>(fields, potentials, s,
                                                                     count);
    } else if (complex_potential) {
        run_pair<CoupledSolved<L, Potential::Complex>, Potential::Complex>(fields, potentials,
                                                                           s, count);
    } else {
        run_pair<CoupledSolved<L, Potential::Real>, Potential::Real>(fields, potentials, s,
                                                                     count);
    }
}

// step_coupled's branches, the same for both components but where the frozen loss
// of one is none; one potential goes with the other.
template <class T>
void step_pair_split(T *const (&fields)[2], const T *const (&potentials)[2],
                     bool complex_potential, const Scalars<T> (&s)[2], std::size_t count) {
    const bool solves = pair_solved(s[0]);
    if (solves && std::isinf(s[0].isat) && std::isinf(s[0].isat2)) {
        run_pair_solved<LossOf::Span>(fields, potentials, complex_potential, s, count);
    } else if (solves) {
        run_pair_solved<LossOf::Point>(fields, potentials, complex_potential, s, count);
    } else if (potentials[0] == nullptr && s[0].alpha == 0 && s[1].alpha == 0) {
        run_pair<CoupledLossless, Potential::None>(fields, potentials, s, count);
    } else if (potentials[0] == nullptr) {
        run_pair<CoupledPerLane, Potential::None>(fields, potentials, s, count);
    } else if (complex_potential) {
        run_pair<CoupledFrozen, Potential::Complex>(fields, potentials, s, count);
    } else {
        run_pair<CoupledFrozen, Potential::Real>(fields, potentials, s, count);
    }
}

// c: broadcast's Coefficients, or a grid medium's Graded.
template <Source S, class T, class C>
void slope_from(T *k, const T *field, const Reads<T> &r, bool complex_potential,
                const C &c, std::size_t start, std::size_t stop) {
    if (r.potential == nullptr) {
        run_slope<S, Potential::None>(k, field, r, c, start, stop);
    } else if (complex_potential) {
        run_slope<S, Potential::Complex>(k, field, r, c, start, stop);
    } else {
        run_slope<S, Potential::Real>(k, field, r, c, start, stop);
    }
}

template <class T>
void slope(T *k, const T *field, const T *sq, const T *sq2, const T *potential,
           bool complex_potential, Scalars<T> s, std::size_t start, std::size_t stop) {
    Reads<T> r{sq, sq2, potential};
    auto c = broadcast(s);
    if (sq == nullptr) {
        slope_from<Source::Field>(k, field, r, complex_potential, c, start, stop);
    } else if (sq2 == nullptr) {
        slope_from<Source::Given>(k, field, r, complex_potential, c, start, stop);
    } else {
        slope_from<Source::Pair>(k, field, r, complex_potential, c, start, stop);
    }
}

// step_given's and step_coupled's branches, chosen per lane over a grid medium.
template <class T>
void grid_step(T *field, const T *sq, const T *sq2, const T *potential,
               bool complex_potential, Medium<T> medium, T dz, std::size_t start,
               std::size_t stop) {
    Reads<T> r{sq, sq2, potential};
    const InPlace<T> elements{field};
    Graded<T> c{medium, dz, solved_limit<T>()};
    if (sq2 != nullptr && potential == nullptr) {
        run_with<CoupledPerLoss<CoupledSolved<LossOf::Point, Potential::None>, CoupledPerLane>,
                 Source::Pair, Potential::None>(elements, r, c, start, stop);
    } else if (sq2 != nullptr && complex_potential) {
        run_with<CoupledPerLoss<CoupledSolved<LossOf::Point, Potential::Complex>, CoupledFrozen>,
                 Source::Pair, Potential::Complex>(elements, r, c, start, stop);
    } else if (sq2 != nullptr) {
        run_with<CoupledPerLoss<CoupledSolved<LossOf::Point, Potential::Real>, CoupledFrozen>,
                 Source::Pair, Potential::Real>(elements, r, c, start, stop);
    } else if (potential == nullptr) {
        run_with<PerLane<Solved<LossOf::Point, Potential::None>, Frozen>, Source::Given,
                 Potential::None>(elements, r, c, start, stop);
    } else if (complex_potential) {
        run_with<PerLane<Solved<LossOf::Point, Potential::Complex>, FrozenV<true>>,
                 Source::Given, Potential::Complex>(elements, r, c, start, stop);
    } else {
        run_with<PerLane<Solved<LossOf::Point, Potential::Real>, FrozenV<false>>,
                 Source::Given, Potential::Real>(elements, r, c, start, stop);
    }
}

template <class T>
void grid_slope(T *k, const T *field, const T *sq, const T *sq2, const T *potential,
                bool complex_potential, Medium<T> medium, std::size_t start,
                std::size_t stop) {
    Reads<T> r{sq, sq2, potential};
    Graded<T> c{medium, T(0), solved_limit<T>()};
    if (sq2 == nullptr) {
        slope_from<Source::Given>(k, field, r, complex_potential, c, start, stop);
    } else {
        slope_from<Source::Pair>(k, field, r, complex_potential, c, start, stop);
    }
}

// The chi(I) step's constants as vectors (kernels.h Chi): the coordinate of
// the last node, the first and last nodes' k/2 chi, and the step's scales.
template <class F>
struct ChiConstants {
    const typename F::Scalar *values;
    F last, first_re, first_im, last_re, last_im, below_re, below_im;
    F step, inverse, offset, du, half_du, sixth_dz;
};

template <class T>
ChiConstants<Vector<T>> chi_constants(const Chi<T> &chi) {
    std::size_t last = chi.points - 1;
    T inverse = T(1) / chi.step;
    T du = chi.dz * inverse;
    return {chi.values,          T(last),     chi.values[0], chi.values[1],
            chi.values[2 * last], chi.values[2 * last + 1], chi.below_re, chi.below_im,
            chi.step,            inverse,     chi.offset,    du,
            du / T(2),           chi.dz / T(6)};
}

// k/2 chi at node coordinate u, as shared_source/chi_medium.h's chi_rate
// reads it: linear between nodes, the last node above them, and below the
// first (NaN too) the line in I to chi(0), I / I_min = exp(u step).
template <class F>
void chi_at(const ChiConstants<F> &c, F u, F &wr, F &wi) {
    using T = typename F::Scalar;
    auto inside = (u >= F(T(0))) & (u < c.last);
    auto above = u >= c.last;
    auto below = (u < F(T(0))) | (u != u);
    F node = select(inside, floor(u), F(T(0)));
    F frac = u - node;
    F low_re, low_im, high_re, high_im;
    load_nodes(c.values, node, low_re, low_im, high_re, high_im);
    wr = mad(frac, high_re - low_re, low_re);
    wi = mad(frac, high_im - low_im, low_im);
    if (any(below)) {
        F fall = F(T(1)) - exp(u * c.step);
        wr = select(below, mad(fall, c.below_re, c.first_re), wr);
        wi = select(below, mad(fall, c.below_im, c.first_im), wi);
    }
    wr = select(above, c.last_re, wr);
    wi = select(above, c.last_im, wi);
}

// (ds/dz, dphi/dz) at u: -2 Im(w + V) and Re(w + V).
template <class F>
void chi_rate(const ChiConstants<F> &c, F u, F vr, F vi, F &ds, F &dphi) {
    using T = typename F::Scalar;
    F wr, wi;
    chi_at(c, u, wr, wi);
    ds = F(T(-2)) * (wi + vi);
    dphi = wr + vr;
}


// U vectors of the chi step from element i: RK4 in s = ln |A|^2 over dz (exact
// for a constant chi), then A exp(ds / 2 + i dphi), peak raised by each |A|^2.
// Stage by stage together, so one vector's lookups overlap another's. A zero
// pixel reads chi(0) (its log the smallest normal's) and stays zero.
template <std::size_t U, Potential P, class T>
void chi_steps_at(T *field, const Reads<T> &r, std::size_t i,
                  const ChiConstants<Vector<T>> &c,
                  Vector<T> &peak) {
    using F = Vector<T>;
    constexpr std::size_t W = F::lanes;
    // RK4's stages: how far along the last slope each one reads, and its weight.
    const F reach[RK4_STAGES] = {F(T(0)), c.half_du, c.half_du, c.du};
    const F weight[RK4_STAGES] = {F(T(RK4_WEIGHTS[0])), F(T(RK4_WEIGHTS[1])),
                                 F(T(RK4_WEIGHTS[2])), F(T(RK4_WEIGHTS[3]))};
    F re[U], im[U], vr[U], vi[U], u[U], slope[U], ds[U], dphi[U];
    for (std::size_t j = 0; j < U; ++j) {
        load_complex(field + 2 * (i + j * W), re[j], im[j]);
        Point<F> p = load_point<Source::Field, P>(r, i + j * W, re[j], im[j]);
        vr[j] = p.vr;
        vi[j] = p.vi;
        u[j] = mad(log(max(p.sq, F(std::numeric_limits<T>::min()))), c.inverse, c.offset);
        peak = max_nan(peak, p.sq);
        slope[j] = ds[j] = dphi[j] = F(T(0));
    }
    for (std::size_t stage = 0; stage < RK4_STAGES; ++stage) {
        for (std::size_t j = 0; j < U; ++j) {
            F turn;
            chi_rate(c, mad(reach[stage], slope[j], u[j]), vr[j], vi[j], slope[j], turn);
            ds[j] = mad(weight[stage], slope[j], ds[j]);
            dphi[j] = mad(weight[stage], turn, dphi[j]);
        }
    }
    for (std::size_t j = 0; j < U; ++j) {
        mul_cexp(re[j], im[j], F(T(1)), c.sixth_dz * ds[j] * F(T(0.5)), c.sixth_dz * dphi[j]);
        store_complex(field + 2 * (i + j * W), re[j], im[j]);
    }
}

// As run, CHI_VECTORS vectors at a time, then one, then the last partial one
// through zero-padded copies, whose padding reads |A|^2 = 0 and raises no peak.
template <Potential P, class T>
float chi_run(T *field, const Reads<T> &r, const Chi<T> &chi, std::size_t start,
              std::size_t stop) {
    using F = Vector<T>;
    constexpr std::size_t W = F::lanes;
    ChiConstants<F> c = chi_constants(chi);
    F peak(T(0));
    std::size_t i = start;
    for (; i + CHI_VECTORS * W <= stop; i += CHI_VECTORS * W) {
        chi_steps_at<CHI_VECTORS, P>(field, r, i, c, peak);
    }
    for (; i + W <= stop; i += W) {
        chi_steps_at<1, P>(field, r, i, c, peak);
    }
    if (i < stop) {
        std::size_t n = stop - i;
        T part[2 * W] = {}, sq_part[W] = {}, sq2_part[W] = {}, v_part[2 * W] = {};
        copy(part, field + 2 * i, 2 * n);
        Reads<T> parts = copy_reads<Source::Field, P>(r, i, n, sq_part, sq2_part, v_part);
        chi_steps_at<1, P>(part, parts, 0, c, peak);
        copy(field + 2 * i, part, 2 * n);
    }
    return static_cast<float>(largest_lane(peak));
}

template <class T>
float chi_medium(T *field, const T *potential, bool complex_potential, Chi<T> chi,
                 std::size_t start, std::size_t stop) {
    Reads<T> r{nullptr, nullptr, potential};
    if (potential == nullptr) {
        return chi_run<Potential::None>(field, r, chi, start, stop);
    } else if (complex_potential) {
        return chi_run<Potential::Complex>(field, r, chi, start, stop);
    } else {
        return chi_run<Potential::Real>(field, r, chi, start, stop);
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

// Row by row: tiled like the gather, its strided writes were 5x slower on an M3
// Max. STREAMED stores past the caches, which the tuner keeps where it wins: a
// field larger than they are is read from memory by the next pass anyway.
template <bool STREAMED, class T>
void scatter_rows(const T *block, std::size_t columns, std::size_t width, const T *factor,
                  T *field, std::size_t nx, std::size_t ny, std::size_t first) {
    const auto *in = reinterpret_cast<const Pair<T> *>(block);
    const auto *along_x = reinterpret_cast<const Pair<T> *>(factor) + first;
    auto *out = reinterpret_cast<Pair<T> *>(field) + first;
    for (std::size_t i = 0; i < ny; ++i) {
        Pair<T> *row = out + i * nx;
        for (std::size_t j = 0; j < columns; ++j) {
            Pair<T> x = in[j * width + i];
            multiply(x.re, x.im, along_x[j].re, along_x[j].im);
            if constexpr (STREAMED) {
                store_streamed(row + j, x);
            } else {
                row[j] = x;
            }
        }
    }
    if constexpr (STREAMED) fence_streamed();
}

template <class T>
void scatter_columns(const T *block, std::size_t columns, std::size_t width,
                     const T *factor, T *field, std::size_t nx, std::size_t ny,
                     std::size_t first, bool streamed) {
    if (streamed) {
        scatter_rows<true>(block, columns, width, factor, field, nx, ny, first);
    } else {
        scatter_rows<false>(block, columns, width, factor, field, nx, ny, first);
    }
}

// radial_rows on ROWS rows: each node of in and out loaded once for all of them.
template <class T, std::size_t ROWS>
void radial_block(const T *__restrict entries, std::size_t stride, const T *__restrict in,
                  T *__restrict out, const T *__restrict mine, T *__restrict dots,
                  std::size_t count) {
    using F = Vector<T>;
    constexpr std::size_t NODE = RADIAL_NODE_BYTES / sizeof(T);  // reals a node
    constexpr std::size_t PARTS = NODE / F::lanes;
    F own[ROWS][PARTS], dot[ROWS][PARTS];
    for (std::size_t k = 0; k < ROWS; ++k) {
        for (std::size_t p = 0; p < PARTS; ++p) {
            own[k][p] = load(mine + k * NODE + p * F::lanes);
            dot[k][p] = F(T(0));
        }
    }
    for (std::size_t j = 0; j < count; ++j) {
        F entry[ROWS];
        for (std::size_t k = 0; k < ROWS; ++k) entry[k] = F(entries[k * stride + j]);
        for (std::size_t p = 0; p < PARTS; ++p) {
            const F x = load(in + j * NODE + p * F::lanes);
            F y = load(out + j * NODE + p * F::lanes);
            for (std::size_t k = 0; k < ROWS; ++k) {
                dot[k][p] = mad(entry[k], x, dot[k][p]);
                y = mad(entry[k], own[k][p], y);
            }
            store(out + j * NODE + p * F::lanes, y);
        }
    }
    for (std::size_t k = 0; k < ROWS; ++k) {
        for (std::size_t p = 0; p < PARTS; ++p) store(dots + k * NODE + p * F::lanes, dot[k][p]);
    }
}

template <class T>
void radial_rows(const T *entries, std::size_t stride, std::size_t rows, const T *in,
                 T *out, const T *mine, T *dots, std::size_t count) {
    static_assert(RADIAL_ROWS == 4, "one case a row count below");
    switch (rows) {
    case 1:
        return radial_block<T, 1>(entries, stride, in, out, mine, dots, count);
    case 2:
        return radial_block<T, 2>(entries, stride, in, out, mine, dots, count);
    case 3:
        return radial_block<T, 3>(entries, stride, in, out, mine, dots, count);
    default:  // RADIAL_ROWS: radial.cpp asks for no more
        return radial_block<T, RADIAL_ROWS>(entries, stride, in, out, mine, dots, count);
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
     rabi<float>, reservoir<float>, axpy<float>, slope<float>, propagate<float>,
     propagate_offset<float>, gather_columns<float>, scatter_columns<float>,
     chi_medium<float>, grid_step<float>, grid_slope<float>, radial_rows<float>,
     step_split<float>, slope_split<float>, F32::lanes, spectral_columns<float>,
     spectral_stage<float>, spectral_rows<float>, step_pair_split<float>,
     rabi_split<float>, line_run<float>},
    {step<double>, step_given<double>, step_coupled<double>, square_mod<double>,
     rabi<double>, reservoir<double>, axpy<double>, slope<double>, propagate<double>,
     propagate_offset<double>, gather_columns<double>, scatter_columns<double>,
     chi_medium<double>, grid_step<double>, grid_slope<double>, radial_rows<double>,
     step_split<double>, slope_split<double>, F64::lanes, spectral_columns<double>,
     spectral_stage<double>, spectral_rows<double>, step_pair_split<double>,
     rabi_split<double>, line_run<double>},
    fma_probe,
};

}  // namespace nlse::kernels::NLSE_ISA
