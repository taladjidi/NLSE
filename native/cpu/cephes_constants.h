// The float constants of cephes' sinf, expf's ln 2 and logf that kernels_math.h and
// noise.cpp both use, each defined here once.
#pragma once

namespace nlse::kernels {

// cephes sinf.c: the minimax polynomials of sin and cos on [-pi/4, pi/4].
// https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/sinf.c#L108-L122
constexpr float S1_32 = -1.6666654611e-1f;
constexpr float S2_32 = 8.3321608736e-3f;
constexpr float S3_32 = -1.9515295891e-4f;
constexpr float C1_32 = 4.166664568298827e-2f;
constexpr float C2_32 = -1.388731625493765e-3f;
constexpr float C3_32 = 2.443315711809948e-5f;

// cephes expf.c: ln 2 in two pieces.
// https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/expf.c#L70-L122
constexpr float LN2_HI_32 = 0.693359375f;
constexpr float LN2_LO_32 = -2.12194440e-4f;

// cephes logf.c's polynomial in f = mantissa - 1, and its SQRTHF (constf.c).
// https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/logf.c#L88-L134
// https://github.com/jeremybarnes/cephes/blob/60f27df395b8322c2da22c83751a2366b82d50d1/single/constf.c#L16
constexpr float LOG32_P0 = 7.0376836292e-2f;
constexpr float LOG32_P1 = -1.1514610310e-1f;
constexpr float LOG32_P2 = 1.1676998740e-1f;
constexpr float LOG32_P3 = -1.2420140846e-1f;
constexpr float LOG32_P4 = 1.4249322787e-1f;
constexpr float LOG32_P5 = -1.6668057665e-1f;
constexpr float LOG32_P6 = 2.0000714765e-1f;
constexpr float LOG32_P7 = -2.4999993993e-1f;
constexpr float LOG32_P8 = 3.3333331174e-1f;
constexpr float SQRT_HALF_32 = 0.707106781186547524f;

}  // namespace nlse::kernels
