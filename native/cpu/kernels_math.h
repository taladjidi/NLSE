// sin, cos and exp as arithmetic on the ISA's vectors, the algorithms and
// constants of NLSE/kernels/cpu.py's numba kernels (fdlibm for double, cephes
// for float), each step one rounding: mad() fuses only on an FMA ISA.
#pragma once

#include "kernels_simd.h"

namespace nlse::kernels::NLSE_ISA {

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
constexpr float S1_32 = -1.6666654611e-1f;
constexpr float S2_32 = 8.3321608736e-3f;
constexpr float S3_32 = -1.9515295891e-4f;
constexpr float C1_32 = 4.166664568298827e-2f;
constexpr float C2_32 = -1.388731625493765e-3f;
constexpr float C3_32 = 2.443315711809948e-5f;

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
constexpr float LN2_HI_32 = 0.693359375f;
constexpr float LN2_LO_32 = -2.12194440e-4f;
constexpr float EXP32_C0 = 5.0000001201e-1f;
constexpr float EXP32_C1 = 1.6666665459e-1f;
constexpr float EXP32_C2 = 4.1665795894e-2f;
constexpr float EXP32_C3 = 8.3334519073e-3f;
constexpr float EXP32_C4 = 1.3981999507e-3f;
constexpr float EXP32_C5 = 1.9875691500e-4f;
constexpr float EXP_HI_32 = 89.0f;
constexpr float EXP_LO_32 = -105.0f;

// Passes of the lossy step's fixed point (cpu.py _LOSS_PASSES).
constexpr int LOSS_PASSES = 3;

// a * exp(i theta) in float32, |theta| < 8192: a + a*(cos r - 1 + i sin r),
// so a is rounded once, then times i**k.
inline void rotate(F32 &re, F32 &im, F32 theta) {
    F32 k = rint(theta * F32(TWO_OVER_PI_32));
    F32 r = nmad(k, PIO2_1_32, theta);
    r = nmad(k, PIO2_2_32, r);
    r = nmad(k, PIO2_3_32, r);
    F32 z = r * r;
    F32 sin_r = mad(z * r, mad(z, mad(z, S3_32, S2_32), S1_32), r);
    F32 cosm1 = mad(z * z, mad(z, mad(z, C3_32, C2_32), C1_32), -(F32(0.5f) * z));
    F32 x = re + mad(re, cosm1, -(im * sin_r));
    F32 y = im + mad(re, sin_r, im * cosm1);
    quarter_turns(x, y, k);
    re = x;
    im = y;
}

// sin x and cos x in float64, 1.5 ulp for |x| < 2**29.
inline void sincos(F64 x, F64 &sin_x, F64 &cos_x) {
    F64 k = rint(x * F64(TWO_OVER_PI));
    F64 r = nmad(k, PIO2_1, x);
    r = nmad(k, PIO2_2, r);
    r = nmad(k, PIO2_3, r);
    r = nmad(k, PIO2_4, r);
    F64 z = r * r;
    F64 sin_poly = mad(z, mad(z, mad(z, mad(z, mad(z, S6, S5), S4), S3), S2), S1);
    F64 cos_poly = mad(z, mad(z, mad(z, mad(z, mad(z, C6, C5), C4), C3), C2), C1);
    F64 s = mad(z * r, sin_poly, r);
    F64 c = mad(z * z, cos_poly, nmad(F64(0.5), z, F64(1.0)));
    quarter_turns(c, s, k);
    sin_x = s;
    cos_x = c;
}

// a * exp(i theta) in float64.
inline void rotate(F64 &re, F64 &im, F64 theta) {
    F64 s = 0.0, c = 0.0;
    sincos(theta, s, c);
    F64 x = mad(re, c, -(im * s));
    im = mad(re, s, im * c);
    re = x;
}

// exp x, saturating to inf and 0: y * 2**k applied in two halves, so the
// exponent field cannot wrap.
inline F32 exp(F32 x) {
    x = min(max(x, EXP_LO_32), EXP_HI_32);
    F32 k = rint(x * F32(INV_LN2_32));
    F32 r = nmad(k, LN2_LO_32, nmad(k, LN2_HI_32, x));
    F32 poly = mad(r, EXP32_C5, EXP32_C4);
    poly = mad(r, poly, EXP32_C3);
    poly = mad(r, poly, EXP32_C2);
    poly = mad(r, poly, EXP32_C1);
    poly = mad(r, poly, EXP32_C0);
    F32 y = mad(r * r, poly, r) + F32(1.0f);
    F32 half = floor(k * F32(0.5f));
    return y * two_pow(half) * two_pow(k - half);
}

inline F64 exp(F64 x) {
    x = min(max(x, EXP_LO), EXP_HI);
    F64 k = rint(x * F64(INV_LN2));
    F64 hi = nmad(k, LN2_HI, x);
    F64 lo = k * F64(LN2_LO);
    F64 r = hi - lo;
    F64 z = r * r;
    F64 c = nmad(z, mad(z, mad(z, mad(z, mad(z, E5, E4), E3), E2), E1), r);
    F64 y = F64(1.0) - ((lo - (r * c) / (F64(2.0) - c)) - hi);
    F64 half = floor(k * F64(0.5));
    return y * two_pow(half) * two_pow(k - half);
}

// a * scale * exp(i wi): the rotation, then the real factor.
inline void mul_cis(F32 &re, F32 &im, F32 scale, F32 wi) {
    rotate(re, im, wi);
    re = scale * re;
    im = scale * im;
}

// a * (scale * (cos wi + i sin wi)), as cpu.py's _mul_cexp64 at decay 1.
inline void mul_cis(F64 &re, F64 &im, F64 scale, F64 wi) {
    F64 s = 0.0, c = 0.0;
    sincos(wi, s, c);
    F64 fr = scale * c, fi = scale * s;
    F64 x = mad(re, fr, -(im * fi));
    im = mad(re, fi, im * fr);
    re = x;
}

// a * scale * exp(wr + i wi).
inline void mul_cexp(F32 &re, F32 &im, F32 scale, F32 wr, F32 wi) {
    mul_cis(re, im, scale * exp(wr), wi);
}

inline void mul_cexp(F64 &re, F64 &im, F64 scale, F64 wr, F64 wi) {
    F64 decay = exp(wr);
    F64 s = 0.0, c = 0.0;
    sincos(wi, s, c);
    F64 fr = scale * (decay * c), fi = scale * (decay * s);
    F64 x = mad(re, fr, -(im * fi));
    im = mad(re, fi, im * fr);
    re = x;
}

// The saturation the interaction sees over a lossy step, u = 2 alpha dz: the
// fixed point of P = sat (1 - P^2 u (1/2 + P u/3 + P^2 u^2/4)), sat at u = 0;
// it contracts while |u| <= LOSS_SOLVED_LIMIT. Derived in "Solving the lossy
// real-space step", docs/optimization-log.md.
template <class F>
inline F loss_factor(F sat, F u) {
    using T = typename F::Scalar;
    F P = sat;
    for (int pass = 0; pass < LOSS_PASSES; ++pass) {
        F Pu = P * u;
        F bracket = mad(Pu * Pu, F(T(0.25)), mad(Pu, F(T(1) / T(3)), F(T(0.5))));
        P = sat * nmad(Pu * P, bracket, F(T(1)));
    }
    return P;
}

}  // namespace nlse::kernels::NLSE_ISA
