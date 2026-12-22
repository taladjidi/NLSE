// sin, cos, exp and log as arithmetic on the ISA's vectors, with fdlibm's algorithms
// and constants for double and cephes' for float, each step one rounding:
// mad() fuses only on an FMA ISA.
#pragma once

#include <concepts>
#include <cstddef>

#include "cephes_constants.h"
#include "kernels.h"
#include "kernels_simd.h"

namespace nlse::kernels::NLSE_ISA {

// float32 and float64 vectors, one or a Twin of them (kernels_group.h).
template <class F>
concept Single = std::same_as<typename F::Scalar, float>;
template <class F>
concept Double = std::same_as<typename F::Scalar, double>;

// pi/2 in pieces of 24 bits (k * piece exact for |k| < 2**29), and fdlibm's
// __kernel_sin / __kernel_cos minimax polynomials on |r| <= pi/4.
constexpr double TWO_OVER_PI = 6.36619772367581382433e-01;
constexpr double PIO2_1 = 1.5707963705062866;
constexpr double PIO2_2 = -4.371138828673793e-08;
constexpr double PIO2_3 = -1.7151245100058819e-15;
constexpr double PIO2_4 = 1.056299898220315e-23;
constexpr double S1 = -1.66666666666666324348e-01;
constexpr double S2 = 8.33333333332248946124e-03;
constexpr double S3 = -1.98412698298579493134e-04;
constexpr double S4 = 2.75573137070700676789e-06;
constexpr double S5 = -2.50507602534068634195e-08;
constexpr double S6 = 1.58969099521155010221e-10;
constexpr double C1 = 4.16666666666666019037e-02;
constexpr double C2 = -1.38888888888741095749e-03;
constexpr double C3 = 2.48015872894767294178e-05;
constexpr double C4 = -2.75573143513906633035e-07;
constexpr double C5 = 2.08757232129817482790e-09;
constexpr double C6 = -1.13596475577881948265e-11;

// cephes sinf.c: pi/2 in three pieces (k * piece exact for |k| < 2**13).
// https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/sinf.c#L108-L122
constexpr float TWO_OVER_PI_32 = 6.36619772367581382433e-01f;
constexpr float PIO2_1_32 = 1.5703125f;
constexpr float PIO2_2_32 = 4.837512969970703125e-4f;
constexpr float PIO2_3_32 = 7.54978995489188216e-8f;

// fdlibm __ieee754_exp on |r| <= ln2/2, and the clamp of its argument (exp
// saturates past it, and k stays inside the exponent field).
constexpr double INV_LN2 = 1.44269504088896338700e00;
constexpr double LN2_HI = 6.93147180369123816490e-01;
constexpr double LN2_LO = 1.90821492927058770002e-10;
constexpr double E1 = 1.66666666666666019037e-01;
constexpr double E2 = -2.77777777770155933842e-03;
constexpr double E3 = 6.61375632143793436117e-05;
constexpr double E4 = -1.65339022054652515390e-06;
constexpr double E5 = 4.13813679705723846039e-08;
constexpr double EXP_HI = 710.0;
constexpr double EXP_LO = -746.0;

// cephes expf.c, and where float32 exp leaves the range.
// https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/expf.c#L70-L122
constexpr float INV_LN2_32 = 1.44269504088896341f;
constexpr float EXP32_C0 = 5.0000001201e-1f;
constexpr float EXP32_C1 = 1.6666665459e-1f;
constexpr float EXP32_C2 = 4.1665795894e-2f;
constexpr float EXP32_C3 = 8.3334519073e-3f;
constexpr float EXP32_C4 = 1.3981999507e-3f;
constexpr float EXP32_C5 = 1.9875691500e-4f;
constexpr float EXP_HI_32 = 89.0f;
constexpr float EXP_LO_32 = -105.0f;

// fdlibm __ieee754_log's R(z) on s = f / (2 + f), |f| < sqrt(2) - 1, and the
// fraction below which it doubles the mantissa; ln 2 is exp's LN2_HI + LN2_LO.
// https://www.netlib.org/fdlibm/e_log.c (lines 72-81)
constexpr double LG1 = 6.666666666666735130e-01;
constexpr double LG2 = 3.999999999940941908e-01;
constexpr double LG3 = 2.857142874366239149e-01;
constexpr double LG4 = 2.222219843214978396e-01;
constexpr double LG5 = 1.818357216161805012e-01;
constexpr double LG6 = 1.531383769920937332e-01;
constexpr double LG7 = 1.479819860511658591e-01;
constexpr double SQRT_HALF = 0.70710678118654752440;

// a * exp(i theta) in float32, |theta| < 8192: a + a*(cos r - 1 + i sin r),
// so a is rounded once, then times i**k.
template <Single F>
inline void rotate(F &re, F &im, F theta) {
    F k = rint(theta * F(TWO_OVER_PI_32));
    F r = nmad(k, PIO2_1_32, theta);
    r = nmad(k, PIO2_2_32, r);
    r = nmad(k, PIO2_3_32, r);
    F z = r * r;
    F sin_r = mad(z * r, mad(z, mad(z, S3_32, S2_32), S1_32), r);
    F cosm1 = mad(z * z, mad(z, mad(z, C3_32, C2_32), C1_32), -(F(0.5f) * z));
    F x = re + mad(re, cosm1, -(im * sin_r));
    F y = im + mad(re, sin_r, im * cosm1);
    quarter_turns(x, y, k);
    re = x;
    im = y;
}

// sin x and cos x in float64, 1.5 ulp for |x| < 2**29.
template <Double F>
inline void sincos(F x, F &sin_x, F &cos_x) {
    F k = rint(x * F(TWO_OVER_PI));
    F r = nmad(k, PIO2_1, x);
    r = nmad(k, PIO2_2, r);
    r = nmad(k, PIO2_3, r);
    r = nmad(k, PIO2_4, r);
    F z = r * r;
    F sin_poly = mad(z, mad(z, mad(z, mad(z, mad(z, S6, S5), S4), S3), S2), S1);
    F cos_poly = mad(z, mad(z, mad(z, mad(z, mad(z, C6, C5), C4), C3), C2), C1);
    F s = mad(z * r, sin_poly, r);
    F c = mad(z * z, cos_poly, nmad(F(0.5), z, F(1.0)));
    quarter_turns(c, s, k);
    sin_x = s;
    cos_x = c;
}

// a * exp(i theta) in float64.
template <Double F>
inline void rotate(F &re, F &im, F theta) {
    F s = 0.0, c = 0.0;
    sincos(theta, s, c);
    F x = mad(re, c, -(im * s));
    im = mad(re, s, im * c);
    re = x;
}

// exp x, saturating to inf and 0: y * 2**k applied in two halves, so the
// exponent field cannot wrap.
template <Single F>
inline F exp(F x) {
    x = min(max(x, EXP_LO_32), EXP_HI_32);
    F k = rint(x * F(INV_LN2_32));
    F r = nmad(k, LN2_LO_32, nmad(k, LN2_HI_32, x));
    F poly = mad(r, EXP32_C5, EXP32_C4);
    poly = mad(r, poly, EXP32_C3);
    poly = mad(r, poly, EXP32_C2);
    poly = mad(r, poly, EXP32_C1);
    poly = mad(r, poly, EXP32_C0);
    F y = mad(r * r, poly, r) + F(1.0f);
    F half = floor(k * F(0.5f));
    return y * two_pow(half) * two_pow(k - half);
}

template <Double F>
inline F exp(F x) {
    x = min(max(x, EXP_LO), EXP_HI);
    F k = rint(x * F(INV_LN2));
    F hi = nmad(k, LN2_HI, x);
    F lo = k * F(LN2_LO);
    F r = hi - lo;
    F z = r * r;
    F c = nmad(z, mad(z, mad(z, mad(z, mad(z, E5, E4), E3), E2), E1), r);
    F y = F(1.0) - ((lo - (r * c) / (F(2.0) - c)) - hi);
    F half = floor(k * F(0.5));
    return y * two_pow(half) * two_pow(k - half);
}

// ln x for x positive and normal, +inf or NaN (each kept); zero, subnormals
// and negatives are the caller's to keep out. The mantissa is taken to
// [sqrt(1/2), sqrt(2)) and f = mantissa - 1 into cephes' polynomial.
inline F32 log(F32 x) {
    F32 e;
    F32 m = frexp(x, e);
    auto low = m < F32(SQRT_HALF_32);
    e = select(low, e - F32(1.0f), e);
    F32 f = select(low, m + m, m) - F32(1.0f);
    F32 z = f * f;
    F32 poly = mad(f, LOG32_P0, LOG32_P1);
    poly = mad(f, poly, LOG32_P2);
    poly = mad(f, poly, LOG32_P3);
    poly = mad(f, poly, LOG32_P4);
    poly = mad(f, poly, LOG32_P5);
    poly = mad(f, poly, LOG32_P6);
    poly = mad(f, poly, LOG32_P7);
    poly = mad(f, poly, LOG32_P8);
    F32 y = poly * f * z;
    y = mad(e, LN2_LO_32, y);
    y = nmad(F32(0.5f), z, y);
    F32 ln = mad(e, LN2_HI_32, f + y);
    return select(x < F32(__builtin_inff()), ln, x);
}

// fdlibm's: ln x = k ln2 + ln(1 + f), from s = f / (2 + f), in its form for
// the larger f at every f (the other is the same sum rounded otherwise).
inline F64 log(F64 x) {
    F64 k;
    F64 m = frexp(x, k);
    auto low = m < F64(SQRT_HALF);
    k = select(low, k - F64(1.0), k);
    F64 f = select(low, m + m, m) - F64(1.0);
    F64 s = f / (F64(2.0) + f);
    F64 z = s * s;
    F64 w = z * z;
    F64 t1 = w * mad(w, mad(w, LG6, LG4), LG2);
    F64 t2 = z * mad(w, mad(w, mad(w, LG7, LG5), LG3), LG1);
    F64 R = t2 + t1;
    F64 hfsq = F64(0.5) * f * f;
    F64 ln = k * F64(LN2_HI) - ((hfsq - (s * (hfsq + R) + k * F64(LN2_LO))) - f);
    return select(x < F64(__builtin_inf()), ln, x);
}

// The larger of a and b lane by lane, a NaN in either winning (numpy's max).
template <class F>
inline F max_nan(F a, F b) {
    return select((b > a) | (b != b), b, a);
}

// The largest of a's lanes, a NaN winning.
template <class F>
inline typename F::Scalar largest_lane(F a) {
    using T = typename F::Scalar;
    T lanes[F::lanes];
    store(lanes, a);
    T largest = lanes[0];
    for (std::size_t lane = 1; lane < F::lanes; ++lane) {
        largest = (lanes[lane] > largest || lanes[lane] != lanes[lane]) ? lanes[lane] : largest;
    }
    return largest;
}

// a * scale * exp(i wi): the rotation, then the real factor.
template <Single F>
inline void mul_cis(F &re, F &im, F scale, F wi) {
    rotate(re, im, wi);
    re = scale * re;
    im = scale * im;
}

// a * (scale * (cos wi + i sin wi)), scale folded into cos and sin.
template <Double F>
inline void mul_cis(F &re, F &im, F scale, F wi) {
    F s = 0.0, c = 0.0;
    sincos(wi, s, c);
    F fr = scale * c, fi = scale * s;
    F x = mad(re, fr, -(im * fi));
    im = mad(re, fi, im * fr);
    re = x;
}

// a * scale * exp(wr + i wi).
template <Single F>
inline void mul_cexp(F &re, F &im, F scale, F wr, F wi) {
    mul_cis(re, im, scale * exp(wr), wi);
}

template <Double F>
inline void mul_cexp(F &re, F &im, F scale, F wr, F wi) {
    F decay = exp(wr);
    F s = 0.0, c = 0.0;
    sincos(wi, s, c);
    F fr = scale * (decay * c), fi = scale * (decay * s);
    F x = mad(re, fr, -(im * fi));
    im = mad(re, fi, im * fr);
    re = x;
}

// The mean saturation over a lossy step, u = 2 alpha dz, its series in u to u^3;
// sat at u = 0, to the bit. Holds while |u| <= LOSS_SOLVED_LIMIT. Derived in
// "Solving the lossy real-space step", docs/optimization-log.md.
template <class F>
inline F loss_factor(F sat, F u) {
    using T = typename F::Scalar;
    F w = sat * u;
    F cubic = mad(sat, nmad(sat, F(T(0.625)), F(T(5) / T(6))), F(T(-0.25)));
    F square = mad(sat, F(T(0.5)), F(T(-1) / T(3)));
    return mad(sat * (sat * w), mad(w, mad(w, cubic, square), F(T(-0.5))), sat);
}

// (1 - exp(-v)) / v, the mean of exp(-v t) over t in [0, 1], to v^3 as
// loss_factor is.
template <class F>
inline F mean_decay(F v) {
    using T = typename F::Scalar;
    return mad(v, mad(v, nmad(v, F(T(1) / T(24)), F(T(1) / T(6))), F(T(-0.5))), F(T(1)));
}

// sqrt(1 - z) - 1 up to z^5: off by 21/1024 z^6.
template <class F>
inline F loss_root(F z) {
    using T = typename F::Scalar;
    F series = mad(z, F(T(-7) / T(256)), F(T(-5) / T(128)));
    series = mad(z, series, F(T(-0.0625)));
    series = mad(z, series, F(T(-0.125)));
    return z * mad(z, series, F(T(-0.5)));
}

// exp(-v / 2) - 1 to v^4: the amplitude a loss of v of the intensity adds.
template <class F>
inline F half_decay(F v) {
    using T = typename F::Scalar;
    F series = mad(v, mad(v, F(T(1) / T(384)), F(T(-1) / T(48))), F(T(0.125)));
    return v * mad(v, series, F(T(-0.5)));
}

// The pair's loss moments per unit intensity: u / (2 Isat), u^2 / (6 Isat) and
// u^3 / (24 Isat).
template <class F>
struct LossMoments {
    F first, second, third;
};

template <class F>
inline LossMoments<F> loss_moments(F inv_isat, F u) {
    using T = typename F::Scalar;
    F first = inv_isat * u * F(T(0.5));
    F second = first * u * F(T(1) / T(3));
    return {first, second, second * u * F(T(0.25))};
}

// loss_factor for two components of intensities sq1, sq2 and sat = 1 / (1 + x1 +
// x2), x = sq / Isat: the mean saturation to u^3. Derived in "Solving the coupled
// lossy step", docs/optimization-log.md.
template <class F>
inline F pair_loss(F sat, F sq1, F sq2, const LossMoments<F> &m1,
                   const LossMoments<F> &m2) {
    using T = typename F::Scalar;
    F t = sat * sat;
    F h1 = mad(sq1, m1.first, sq2 * m2.first);
    F h2 = sat * mad(sq1, m1.second, sq2 * m2.second);
    F h3 = mad(sq1, m1.third, sq2 * m2.third);
    F a = t * h1;
    F lead = mad(a, mad(a, F(T(5)), F(T(2))), nmad(t * h2, F(T(5)), F(T(1))));
    return mad(sat * t, mad(h1, lead, mad(t, h3, -h2)), sat);
}

}  // namespace nlse::kernels::NLSE_ISA
