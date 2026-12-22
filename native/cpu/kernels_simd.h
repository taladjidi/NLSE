// The vector types the kernels are written in, for the one instruction set
// this translation unit is compiled for (NLSE_ISA_<NAME>, set by
// CMakeLists.txt). F32 and F64 hold `lanes` values of one width.
#pragma once

#include <cstddef>
#include <cstdint>

#ifndef NLSE_ISA
#error "compile through native/cpu/CMakeLists.txt, which names the ISA"
#endif

#if defined(NLSE_ISA_AVX2) || defined(NLSE_ISA_SSE41)
#include <immintrin.h>
#elif defined(NLSE_ISA_NEON)
#include <arm_neon.h>
#elif !defined(NLSE_ISA_SCALAR)
#error "unknown NLSE_ISA"
#endif
#if defined(__x86_64__)
#include <emmintrin.h>  // movnti and sfence: SSE2, on every x86-64
#endif

// Everything here is inline and compiled once per ISA: the namespace keeps
// one ISA's copy from standing in for another's at link time.
namespace nlse::kernels::NLSE_ISA {

// IEEE 754-2019 binary32 and binary64 (table 3.5): exponent bias, and the
// fraction bits below the exponent field, for two_pow.
constexpr int BIAS_32 = 127;
constexpr int FRACTION_BITS_32 = 23;
constexpr int BIAS_64 = 1023;
constexpr int FRACTION_BITS_64 = 52;
// quarter_turns: shifts that put bit 0 (swap) and bit 1 (negate) of k on the
// lane's sign bit, and that sign bit.
constexpr int SWAP_SHIFT_32 = 31;
constexpr int NEGATE_SHIFT_32 = 30;
constexpr int SWAP_SHIFT_64 = 63;
constexpr int NEGATE_SHIFT_64 = 62;
constexpr std::uint32_t SIGN_32 = 0x80000000u;
constexpr std::uint64_t SIGN_64 = 0x8000000000000000u;
// The scalar whole(): magnitudes kept, just inside int32 and int64 (2**31 and
// 2**63 less a margin), as the SIMD conversions give INT_MIN past them.
constexpr float WHOLE_LIMIT_32 = 2.1e9f;
constexpr double WHOLE_LIMIT_64 = 9.2e18;
constexpr int SWAP_BIT = 1;    // bit 0 of k: swap re and im
constexpr int NEGATE_BIT = 2;  // bit 1 of k: negate both
// frexp: the fraction field, and the exponent field of 1/2 that puts the
// fraction in [1/2, 1) (IEEE 754-2019 binary32 and binary64).
constexpr std::uint32_t FRACTION_MASK_32 = 0x007FFFFFu;
constexpr std::uint32_t HALF_BITS_32 = 0x3F000000u;
constexpr std::uint64_t FRACTION_MASK_64 = 0x000FFFFFFFFFFFFFu;
constexpr std::uint64_t HALF_BITS_64 = 0x3FE0000000000000u;
// 2**52 and its bits: an integer n < 2**52 or'd into its fraction field reads
// 2**52 + n, the int64-to-double conversion x86 lacks below AVX-512.
constexpr std::uint64_t TWO_52_BITS = 0x4330000000000000u;
constexpr double TWO_52 = 4503599627370496.0;

#if defined(NLSE_ISA_AVX2)

struct F32 {
    static constexpr std::size_t lanes = 8;
    using Scalar = float;
    F32() = default;
    __m256 v;
    F32(__m256 x) : v(x) {}
    F32(float x) : v(_mm256_set1_ps(x)) {}
};
struct F64 {
    static constexpr std::size_t lanes = 4;
    using Scalar = double;
    F64() = default;
    __m256d v;
    F64(__m256d x) : v(x) {}
    F64(double x) : v(_mm256_set1_pd(x)) {}
};

inline F32 operator+(F32 a, F32 b) { return _mm256_add_ps(a.v, b.v); }
inline F32 operator-(F32 a, F32 b) { return _mm256_sub_ps(a.v, b.v); }
inline F32 operator*(F32 a, F32 b) { return _mm256_mul_ps(a.v, b.v); }
inline F32 operator/(F32 a, F32 b) { return _mm256_div_ps(a.v, b.v); }
inline F32 operator-(F32 a) { return _mm256_xor_ps(a.v, _mm256_set1_ps(-0.0f)); }
inline F32 mad(F32 a, F32 b, F32 c) { return _mm256_fmadd_ps(a.v, b.v, c.v); }
inline F32 nmad(F32 a, F32 b, F32 c) { return _mm256_fnmadd_ps(a.v, b.v, c.v); }
inline F32 sqrt(F32 a) { return _mm256_sqrt_ps(a.v); }
inline F32 min(F32 a, F32 b) { return _mm256_min_ps(a.v, b.v); }
inline F32 max(F32 a, F32 b) { return _mm256_max_ps(a.v, b.v); }
inline F32 rint(F32 a) {
    return _mm256_round_ps(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline F32 floor(F32 a) {
    return _mm256_round_ps(a.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}

inline F64 operator+(F64 a, F64 b) { return _mm256_add_pd(a.v, b.v); }
inline F64 operator-(F64 a, F64 b) { return _mm256_sub_pd(a.v, b.v); }
inline F64 operator*(F64 a, F64 b) { return _mm256_mul_pd(a.v, b.v); }
inline F64 operator/(F64 a, F64 b) { return _mm256_div_pd(a.v, b.v); }
inline F64 operator-(F64 a) { return _mm256_xor_pd(a.v, _mm256_set1_pd(-0.0)); }
inline F64 mad(F64 a, F64 b, F64 c) { return _mm256_fmadd_pd(a.v, b.v, c.v); }
inline F64 nmad(F64 a, F64 b, F64 c) { return _mm256_fnmadd_pd(a.v, b.v, c.v); }
// One lane of mad(), rounded as the vectors' (scatter_columns' complex multiply).
inline float mad(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
inline double mad(double a, double b, double c) { return __builtin_fma(a, b, c); }
inline F64 sqrt(F64 a) { return _mm256_sqrt_pd(a.v); }
inline F64 min(F64 a, F64 b) { return _mm256_min_pd(a.v, b.v); }
inline F64 max(F64 a, F64 b) { return _mm256_max_pd(a.v, b.v); }
inline F64 rint(F64 a) {
    return _mm256_round_pd(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline F64 floor(F64 a) {
    return _mm256_round_pd(a.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}

inline F32 load(const float *p) { return _mm256_loadu_ps(p); }
inline F64 load(const double *p) { return _mm256_loadu_pd(p); }
inline void store(float *p, F32 a) { _mm256_storeu_ps(p, a.v); }
inline void store(double *p, F64 a) { _mm256_storeu_pd(p, a.v); }

// Interleaved (re, im) pairs to a vector of each, in element order.
inline void load_complex(const float *p, F32 &re, F32 &im) {
    __m256 a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 8);
    __m256d even = _mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88));
    __m256d odd = _mm256_castps_pd(_mm256_shuffle_ps(a, b, 0xDD));
    re = _mm256_castpd_ps(_mm256_permute4x64_pd(even, 0xD8));
    im = _mm256_castpd_ps(_mm256_permute4x64_pd(odd, 0xD8));
}
inline void store_complex(float *p, F32 re, F32 im) {
    __m256 r = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(re.v), 0xD8));
    __m256 i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(im.v), 0xD8));
    _mm256_storeu_ps(p, _mm256_unpacklo_ps(r, i));
    _mm256_storeu_ps(p + 8, _mm256_unpackhi_ps(r, i));
}
inline void load_complex(const double *p, F64 &re, F64 &im) {
    __m256d a = _mm256_loadu_pd(p), b = _mm256_loadu_pd(p + 4);
    re = _mm256_permute4x64_pd(_mm256_unpacklo_pd(a, b), 0xD8);
    im = _mm256_permute4x64_pd(_mm256_unpackhi_pd(a, b), 0xD8);
}
inline void store_complex(double *p, F64 re, F64 im) {
    __m256d r = _mm256_permute4x64_pd(re.v, 0xD8);
    __m256d i = _mm256_permute4x64_pd(im.v, 0xD8);
    _mm256_storeu_pd(p, _mm256_unpacklo_pd(r, i));
    _mm256_storeu_pd(p + 4, _mm256_unpackhi_pd(r, i));
}

// The table nodes `node` and `node + 1` of each lane, (re, im) each, from
// interleaved values: node whole, in [0, INT_MAX). One 128-bit row a lane (f32)
// or two (f64) holds both nodes, transposed in registers.
inline void load_nodes(const float *values, F32 node, F32 &low_re, F32 &low_im,
                       F32 &high_re, F32 &high_im) {
    alignas(32) std::int32_t at[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(at), _mm256_cvttps_epi32(node.v));
    __m256 row[4];
    for (int j = 0; j < 4; ++j) {
        __m128 lane = _mm_loadu_ps(values + 2 * static_cast<std::size_t>(at[j]));
        __m128 upper = _mm_loadu_ps(values + 2 * static_cast<std::size_t>(at[j + 4]));
        row[j] = _mm256_insertf128_ps(_mm256_castps128_ps256(lane), upper, 1);
    }
    __m256d low = _mm256_castps_pd(_mm256_unpacklo_ps(row[0], row[1]));
    __m256d high = _mm256_castps_pd(_mm256_unpackhi_ps(row[0], row[1]));
    __m256d low2 = _mm256_castps_pd(_mm256_unpacklo_ps(row[2], row[3]));
    __m256d high2 = _mm256_castps_pd(_mm256_unpackhi_ps(row[2], row[3]));
    low_re = _mm256_castpd_ps(_mm256_unpacklo_pd(low, low2));
    low_im = _mm256_castpd_ps(_mm256_unpackhi_pd(low, low2));
    high_re = _mm256_castpd_ps(_mm256_unpacklo_pd(high, high2));
    high_im = _mm256_castpd_ps(_mm256_unpackhi_pd(high, high2));
}
inline void load_nodes(const double *values, F64 node, F64 &low_re, F64 &low_im,
                       F64 &high_re, F64 &high_im) {
    alignas(16) std::int32_t at[4];
    _mm_store_si128(reinterpret_cast<__m128i *>(at), _mm256_cvttpd_epi32(node.v));
    __m256d row[4];
    for (int j = 0; j < 2; ++j) {
        const double *lane = values + 2 * static_cast<std::size_t>(at[j]);
        const double *upper = values + 2 * static_cast<std::size_t>(at[j + 2]);
        row[j] = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(lane)),
                                      _mm_loadu_pd(upper), 1);
        row[j + 2] = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(lane + 2)),
                                          _mm_loadu_pd(upper + 2), 1);
    }
    low_re = _mm256_unpacklo_pd(row[0], row[1]);
    low_im = _mm256_unpackhi_pd(row[0], row[1]);
    high_re = _mm256_unpacklo_pd(row[2], row[3]);
    high_im = _mm256_unpackhi_pd(row[2], row[3]);
}

// (re, im) times i**k, k a whole number: bit 0 of k swaps, bit 1 negates.
inline void quarter_turns(F32 &re, F32 &im, F32 k) {
    __m256i n = _mm256_cvtps_epi32(k.v);
    __m256 swap = _mm256_castsi256_ps(_mm256_slli_epi32(n, SWAP_SHIFT_32));
    __m256 flip = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(n, NEGATE_SHIFT_32)),
                                _mm256_set1_ps(-0.0f));
    __m256 x = _mm256_blendv_ps(re.v, (-im).v, swap);
    __m256 y = _mm256_blendv_ps(im.v, re.v, swap);
    re = _mm256_xor_ps(x, flip);
    im = _mm256_xor_ps(y, flip);
}
inline void quarter_turns(F64 &re, F64 &im, F64 k) {
    __m256i n = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k.v));
    __m256d swap = _mm256_castsi256_pd(_mm256_slli_epi64(n, SWAP_SHIFT_64));
    __m256d flip = _mm256_and_pd(_mm256_castsi256_pd(_mm256_slli_epi64(n, NEGATE_SHIFT_64)),
                                 _mm256_set1_pd(-0.0));
    __m256d x = _mm256_blendv_pd(re.v, (-im).v, swap);
    __m256d y = _mm256_blendv_pd(im.v, re.v, swap);
    re = _mm256_xor_pd(x, flip);
    im = _mm256_xor_pd(y, flip);
}

// 2**k by writing the exponent field, k a whole number inside the normal range.
inline F32 two_pow(F32 k) {
    __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(k.v), _mm256_set1_epi32(BIAS_32));
    return _mm256_castsi256_ps(_mm256_slli_epi32(n, FRACTION_BITS_32));
}
inline F64 two_pow(F64 k) {
    __m256i n = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k.v));
    n = _mm256_add_epi64(n, _mm256_set1_epi64x(BIAS_64));
    return _mm256_castsi256_pd(_mm256_slli_epi64(n, FRACTION_BITS_64));
}

// x = fraction * 2**exponent, the fraction in [1/2, 1), for x positive and
// normal (frexp's); other x give some fraction and exponent.
inline F32 frexp(F32 x, F32 &exponent) {
    __m256i bits = _mm256_castps_si256(x.v);
    __m256i biased = _mm256_srli_epi32(bits, FRACTION_BITS_32);
    exponent = _mm256_cvtepi32_ps(_mm256_sub_epi32(biased, _mm256_set1_epi32(BIAS_32 - 1)));
    __m256i fraction = _mm256_and_si256(bits, _mm256_set1_epi32(FRACTION_MASK_32));
    return _mm256_castsi256_ps(_mm256_or_si256(fraction, _mm256_set1_epi32(HALF_BITS_32)));
}
inline F64 frexp(F64 x, F64 &exponent) {
    __m256i bits = _mm256_castpd_si256(x.v);
    __m256i biased = _mm256_srli_epi64(bits, FRACTION_BITS_64);
    __m256d shifted = _mm256_castsi256_pd(
        _mm256_or_si256(biased, _mm256_set1_epi64x(static_cast<long long>(TWO_52_BITS))));
    exponent = _mm256_sub_pd(shifted, _mm256_set1_pd(TWO_52 + (BIAS_64 - 1)));
    __m256i fraction =
        _mm256_and_si256(bits, _mm256_set1_epi64x(static_cast<long long>(FRACTION_MASK_64)));
    return _mm256_castsi256_pd(
        _mm256_or_si256(fraction, _mm256_set1_epi64x(static_cast<long long>(HALF_BITS_64))));
}

// A lane-wise condition: all bits set where it holds. The comparisons are
// false where a lane is NaN, but != (true).
struct M32 {
    __m256 v;
};
struct M64 {
    __m256d v;
};
inline M32 operator<(F32 a, F32 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
inline M32 operator>(F32 a, F32 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)}; }
inline M32 operator>=(F32 a, F32 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ)}; }
inline M32 operator!=(F32 a, F32 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_NEQ_UQ)}; }
inline M32 operator&(M32 a, M32 b) { return {_mm256_and_ps(a.v, b.v)}; }
inline M32 operator|(M32 a, M32 b) { return {_mm256_or_ps(a.v, b.v)}; }
inline F32 select(M32 m, F32 yes, F32 no) { return _mm256_blendv_ps(no.v, yes.v, m.v); }
inline bool any(M32 m) { return _mm256_movemask_ps(m.v) != 0; }
inline M64 operator<(F64 a, F64 b) { return {_mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ)}; }
inline M64 operator>(F64 a, F64 b) { return {_mm256_cmp_pd(a.v, b.v, _CMP_GT_OQ)}; }
inline M64 operator>=(F64 a, F64 b) { return {_mm256_cmp_pd(a.v, b.v, _CMP_GE_OQ)}; }
inline M64 operator!=(F64 a, F64 b) { return {_mm256_cmp_pd(a.v, b.v, _CMP_NEQ_UQ)}; }
inline M64 operator&(M64 a, M64 b) { return {_mm256_and_pd(a.v, b.v)}; }
inline M64 operator|(M64 a, M64 b) { return {_mm256_or_pd(a.v, b.v)}; }
inline F64 select(M64 m, F64 yes, F64 no) { return _mm256_blendv_pd(no.v, yes.v, m.v); }
inline bool any(M64 m) { return _mm256_movemask_pd(m.v) != 0; }

#elif defined(NLSE_ISA_SSE41)

struct F32 {
    static constexpr std::size_t lanes = 4;
    using Scalar = float;
    F32() = default;
    __m128 v;
    F32(__m128 x) : v(x) {}
    F32(float x) : v(_mm_set1_ps(x)) {}
};
struct F64 {
    static constexpr std::size_t lanes = 2;
    using Scalar = double;
    F64() = default;
    __m128d v;
    F64(__m128d x) : v(x) {}
    F64(double x) : v(_mm_set1_pd(x)) {}
};

inline F32 operator+(F32 a, F32 b) { return _mm_add_ps(a.v, b.v); }
inline F32 operator-(F32 a, F32 b) { return _mm_sub_ps(a.v, b.v); }
inline F32 operator*(F32 a, F32 b) { return _mm_mul_ps(a.v, b.v); }
inline F32 operator/(F32 a, F32 b) { return _mm_div_ps(a.v, b.v); }
inline F32 operator-(F32 a) { return _mm_xor_ps(a.v, _mm_set1_ps(-0.0f)); }
// No FMA at this level: two roundings, as the scalar build on x86-64.
inline F32 mad(F32 a, F32 b, F32 c) { return a * b + c; }
inline F32 nmad(F32 a, F32 b, F32 c) { return c - a * b; }
inline F32 sqrt(F32 a) { return _mm_sqrt_ps(a.v); }
inline F32 min(F32 a, F32 b) { return _mm_min_ps(a.v, b.v); }
// x86 max returns b when either is NaN (neon returns NaN): callers that need
// NaN to win test for it themselves.
inline F32 max(F32 a, F32 b) { return _mm_max_ps(a.v, b.v); }
inline F32 rint(F32 a) {
    return _mm_round_ps(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline F32 floor(F32 a) {
    return _mm_round_ps(a.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}

inline F64 operator+(F64 a, F64 b) { return _mm_add_pd(a.v, b.v); }
inline F64 operator-(F64 a, F64 b) { return _mm_sub_pd(a.v, b.v); }
inline F64 operator*(F64 a, F64 b) { return _mm_mul_pd(a.v, b.v); }
inline F64 operator/(F64 a, F64 b) { return _mm_div_pd(a.v, b.v); }
inline F64 operator-(F64 a) { return _mm_xor_pd(a.v, _mm_set1_pd(-0.0)); }
inline F64 mad(F64 a, F64 b, F64 c) { return a * b + c; }
inline F64 nmad(F64 a, F64 b, F64 c) { return c - a * b; }
// One lane of mad(), rounded as the vectors' (scatter_columns' complex multiply).
inline float mad(float a, float b, float c) { return a * b + c; }
inline double mad(double a, double b, double c) { return a * b + c; }
inline F64 sqrt(F64 a) { return _mm_sqrt_pd(a.v); }
inline F64 min(F64 a, F64 b) { return _mm_min_pd(a.v, b.v); }
inline F64 max(F64 a, F64 b) { return _mm_max_pd(a.v, b.v); }
inline F64 rint(F64 a) {
    return _mm_round_pd(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline F64 floor(F64 a) {
    return _mm_round_pd(a.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}

inline F32 load(const float *p) { return _mm_loadu_ps(p); }
inline F64 load(const double *p) { return _mm_loadu_pd(p); }
inline void store(float *p, F32 a) { _mm_storeu_ps(p, a.v); }
inline void store(double *p, F64 a) { _mm_storeu_pd(p, a.v); }

inline void load_complex(const float *p, F32 &re, F32 &im) {
    __m128 a = _mm_loadu_ps(p), b = _mm_loadu_ps(p + 4);
    re = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
    im = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
}
inline void store_complex(float *p, F32 re, F32 im) {
    _mm_storeu_ps(p, _mm_unpacklo_ps(re.v, im.v));
    _mm_storeu_ps(p + 4, _mm_unpackhi_ps(re.v, im.v));
}
inline void load_complex(const double *p, F64 &re, F64 &im) {
    __m128d a = _mm_loadu_pd(p), b = _mm_loadu_pd(p + 2);
    re = _mm_unpacklo_pd(a, b);
    im = _mm_unpackhi_pd(a, b);
}
inline void store_complex(double *p, F64 re, F64 im) {
    _mm_storeu_pd(p, _mm_unpacklo_pd(re.v, im.v));
    _mm_storeu_pd(p + 2, _mm_unpackhi_pd(re.v, im.v));
}

// As AVX2's: one row a lane, transposed in registers.
inline void load_nodes(const float *values, F32 node, F32 &low_re, F32 &low_im,
                       F32 &high_re, F32 &high_im) {
    __m128i at = _mm_cvttps_epi32(node.v);
    __m128 r0 = _mm_loadu_ps(values + 2 * static_cast<std::size_t>(_mm_extract_epi32(at, 0)));
    __m128 r1 = _mm_loadu_ps(values + 2 * static_cast<std::size_t>(_mm_extract_epi32(at, 1)));
    __m128 r2 = _mm_loadu_ps(values + 2 * static_cast<std::size_t>(_mm_extract_epi32(at, 2)));
    __m128 r3 = _mm_loadu_ps(values + 2 * static_cast<std::size_t>(_mm_extract_epi32(at, 3)));
    __m128 low = _mm_unpacklo_ps(r0, r1), low2 = _mm_unpacklo_ps(r2, r3);
    __m128 high = _mm_unpackhi_ps(r0, r1), high2 = _mm_unpackhi_ps(r2, r3);
    low_re = _mm_movelh_ps(low, low2);
    low_im = _mm_movehl_ps(low2, low);
    high_re = _mm_movelh_ps(high, high2);
    high_im = _mm_movehl_ps(high2, high);
}
inline void load_nodes(const double *values, F64 node, F64 &low_re, F64 &low_im,
                       F64 &high_re, F64 &high_im) {
    __m128i at = _mm_cvttpd_epi32(node.v);
    const double *p0 = values + 2 * static_cast<std::size_t>(_mm_extract_epi32(at, 0));
    const double *p1 = values + 2 * static_cast<std::size_t>(_mm_extract_epi32(at, 1));
    __m128d low = _mm_loadu_pd(p0), low2 = _mm_loadu_pd(p1);
    __m128d high = _mm_loadu_pd(p0 + 2), high2 = _mm_loadu_pd(p1 + 2);
    low_re = _mm_unpacklo_pd(low, low2);
    low_im = _mm_unpackhi_pd(low, low2);
    high_re = _mm_unpacklo_pd(high, high2);
    high_im = _mm_unpackhi_pd(high, high2);
}

inline void quarter_turns(F32 &re, F32 &im, F32 k) {
    __m128i n = _mm_cvtps_epi32(k.v);
    __m128 swap = _mm_castsi128_ps(_mm_slli_epi32(n, SWAP_SHIFT_32));
    __m128 flip =
        _mm_and_ps(_mm_castsi128_ps(_mm_slli_epi32(n, NEGATE_SHIFT_32)), _mm_set1_ps(-0.0f));
    __m128 x = _mm_blendv_ps(re.v, (-im).v, swap);
    __m128 y = _mm_blendv_ps(im.v, re.v, swap);
    re = _mm_xor_ps(x, flip);
    im = _mm_xor_ps(y, flip);
}
inline void quarter_turns(F64 &re, F64 &im, F64 k) {
    __m128i n = _mm_cvtepi32_epi64(_mm_cvtpd_epi32(k.v));
    __m128d swap = _mm_castsi128_pd(_mm_slli_epi64(n, SWAP_SHIFT_64));
    __m128d flip =
        _mm_and_pd(_mm_castsi128_pd(_mm_slli_epi64(n, NEGATE_SHIFT_64)), _mm_set1_pd(-0.0));
    __m128d x = _mm_blendv_pd(re.v, (-im).v, swap);
    __m128d y = _mm_blendv_pd(im.v, re.v, swap);
    re = _mm_xor_pd(x, flip);
    im = _mm_xor_pd(y, flip);
}

inline F32 two_pow(F32 k) {
    __m128i n = _mm_add_epi32(_mm_cvtps_epi32(k.v), _mm_set1_epi32(BIAS_32));
    return _mm_castsi128_ps(_mm_slli_epi32(n, FRACTION_BITS_32));
}
inline F64 two_pow(F64 k) {
    __m128i n = _mm_add_epi64(_mm_cvtepi32_epi64(_mm_cvtpd_epi32(k.v)),
                              _mm_set1_epi64x(BIAS_64));
    return _mm_castsi128_pd(_mm_slli_epi64(n, FRACTION_BITS_64));
}

inline F32 frexp(F32 x, F32 &exponent) {
    __m128i bits = _mm_castps_si128(x.v);
    __m128i biased = _mm_srli_epi32(bits, FRACTION_BITS_32);
    exponent = _mm_cvtepi32_ps(_mm_sub_epi32(biased, _mm_set1_epi32(BIAS_32 - 1)));
    __m128i fraction = _mm_and_si128(bits, _mm_set1_epi32(FRACTION_MASK_32));
    return _mm_castsi128_ps(_mm_or_si128(fraction, _mm_set1_epi32(HALF_BITS_32)));
}
inline F64 frexp(F64 x, F64 &exponent) {
    __m128i bits = _mm_castpd_si128(x.v);
    __m128i biased = _mm_srli_epi64(bits, FRACTION_BITS_64);
    __m128d shifted = _mm_castsi128_pd(
        _mm_or_si128(biased, _mm_set1_epi64x(static_cast<long long>(TWO_52_BITS))));
    exponent = _mm_sub_pd(shifted, _mm_set1_pd(TWO_52 + (BIAS_64 - 1)));
    __m128i fraction =
        _mm_and_si128(bits, _mm_set1_epi64x(static_cast<long long>(FRACTION_MASK_64)));
    return _mm_castsi128_pd(
        _mm_or_si128(fraction, _mm_set1_epi64x(static_cast<long long>(HALF_BITS_64))));
}

struct M32 {
    __m128 v;
};
struct M64 {
    __m128d v;
};
inline M32 operator<(F32 a, F32 b) { return {_mm_cmplt_ps(a.v, b.v)}; }
inline M32 operator>(F32 a, F32 b) { return {_mm_cmpgt_ps(a.v, b.v)}; }
inline M32 operator>=(F32 a, F32 b) { return {_mm_cmpge_ps(a.v, b.v)}; }
inline M32 operator!=(F32 a, F32 b) { return {_mm_cmpneq_ps(a.v, b.v)}; }
inline M32 operator&(M32 a, M32 b) { return {_mm_and_ps(a.v, b.v)}; }
inline M32 operator|(M32 a, M32 b) { return {_mm_or_ps(a.v, b.v)}; }
inline F32 select(M32 m, F32 yes, F32 no) { return _mm_blendv_ps(no.v, yes.v, m.v); }
inline bool any(M32 m) { return _mm_movemask_ps(m.v) != 0; }
inline M64 operator<(F64 a, F64 b) { return {_mm_cmplt_pd(a.v, b.v)}; }
inline M64 operator>(F64 a, F64 b) { return {_mm_cmpgt_pd(a.v, b.v)}; }
inline M64 operator>=(F64 a, F64 b) { return {_mm_cmpge_pd(a.v, b.v)}; }
inline M64 operator!=(F64 a, F64 b) { return {_mm_cmpneq_pd(a.v, b.v)}; }
inline M64 operator&(M64 a, M64 b) { return {_mm_and_pd(a.v, b.v)}; }
inline M64 operator|(M64 a, M64 b) { return {_mm_or_pd(a.v, b.v)}; }
inline F64 select(M64 m, F64 yes, F64 no) { return _mm_blendv_pd(no.v, yes.v, m.v); }
inline bool any(M64 m) { return _mm_movemask_pd(m.v) != 0; }

#elif defined(NLSE_ISA_NEON)

struct F32 {
    static constexpr std::size_t lanes = 4;
    using Scalar = float;
    F32() = default;
    float32x4_t v;
    F32(float32x4_t x) : v(x) {}
    F32(float x) : v(vdupq_n_f32(x)) {}
};
struct F64 {
    static constexpr std::size_t lanes = 2;
    using Scalar = double;
    F64() = default;
    float64x2_t v;
    F64(float64x2_t x) : v(x) {}
    F64(double x) : v(vdupq_n_f64(x)) {}
};

inline F32 operator+(F32 a, F32 b) { return vaddq_f32(a.v, b.v); }
inline F32 operator-(F32 a, F32 b) { return vsubq_f32(a.v, b.v); }
inline F32 operator*(F32 a, F32 b) { return vmulq_f32(a.v, b.v); }
inline F32 operator/(F32 a, F32 b) { return vdivq_f32(a.v, b.v); }
inline F32 operator-(F32 a) { return vnegq_f32(a.v); }
inline F32 mad(F32 a, F32 b, F32 c) { return vfmaq_f32(c.v, a.v, b.v); }
inline F32 nmad(F32 a, F32 b, F32 c) { return vfmsq_f32(c.v, a.v, b.v); }
inline F32 sqrt(F32 a) { return vsqrtq_f32(a.v); }
inline F32 min(F32 a, F32 b) { return vminq_f32(a.v, b.v); }
inline F32 max(F32 a, F32 b) { return vmaxq_f32(a.v, b.v); }
inline F32 rint(F32 a) { return vrndnq_f32(a.v); }
inline F32 floor(F32 a) { return vrndmq_f32(a.v); }

inline F64 operator+(F64 a, F64 b) { return vaddq_f64(a.v, b.v); }
inline F64 operator-(F64 a, F64 b) { return vsubq_f64(a.v, b.v); }
inline F64 operator*(F64 a, F64 b) { return vmulq_f64(a.v, b.v); }
inline F64 operator/(F64 a, F64 b) { return vdivq_f64(a.v, b.v); }
inline F64 operator-(F64 a) { return vnegq_f64(a.v); }
inline F64 mad(F64 a, F64 b, F64 c) { return vfmaq_f64(c.v, a.v, b.v); }
inline F64 nmad(F64 a, F64 b, F64 c) { return vfmsq_f64(c.v, a.v, b.v); }
// One lane of mad(), rounded as the vectors' (scatter_columns' complex multiply).
inline float mad(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
inline double mad(double a, double b, double c) { return __builtin_fma(a, b, c); }
inline F64 sqrt(F64 a) { return vsqrtq_f64(a.v); }
inline F64 min(F64 a, F64 b) { return vminq_f64(a.v, b.v); }
inline F64 max(F64 a, F64 b) { return vmaxq_f64(a.v, b.v); }
inline F64 rint(F64 a) { return vrndnq_f64(a.v); }
inline F64 floor(F64 a) { return vrndmq_f64(a.v); }

inline F32 load(const float *p) { return vld1q_f32(p); }
inline F64 load(const double *p) { return vld1q_f64(p); }
inline void store(float *p, F32 a) { vst1q_f32(p, a.v); }
inline void store(double *p, F64 a) { vst1q_f64(p, a.v); }

inline void load_complex(const float *p, F32 &re, F32 &im) {
    float32x4x2_t pair = vld2q_f32(p);
    re = pair.val[0];
    im = pair.val[1];
}
inline void store_complex(float *p, F32 re, F32 im) {
    float32x4x2_t pair = {{re.v, im.v}};
    vst2q_f32(p, pair);
}
inline void load_complex(const double *p, F64 &re, F64 &im) {
    float64x2x2_t pair = vld2q_f64(p);
    re = pair.val[0];
    im = pair.val[1];
}
inline void store_complex(double *p, F64 re, F64 im) {
    float64x2x2_t pair = {{re.v, im.v}};
    vst2q_f64(p, pair);
}

// As AVX2's: one 128-bit row a lane (two for f64), transposed by trn and zip.
inline void load_nodes(const float *values, F32 node, F32 &low_re, F32 &low_im,
                       F32 &high_re, F32 &high_im) {
    uint32x4_t at = vcvtq_u32_f32(node.v);
    float32x4_t r0 = vld1q_f32(values + 2 * static_cast<std::size_t>(vgetq_lane_u32(at, 0)));
    float32x4_t r1 = vld1q_f32(values + 2 * static_cast<std::size_t>(vgetq_lane_u32(at, 1)));
    float32x4_t r2 = vld1q_f32(values + 2 * static_cast<std::size_t>(vgetq_lane_u32(at, 2)));
    float32x4_t r3 = vld1q_f32(values + 2 * static_cast<std::size_t>(vgetq_lane_u32(at, 3)));
    float64x2_t re = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1));
    float64x2_t im = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
    float64x2_t re2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3));
    float64x2_t im2 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));
    low_re = vreinterpretq_f32_f64(vzip1q_f64(re, re2));
    high_re = vreinterpretq_f32_f64(vzip2q_f64(re, re2));
    low_im = vreinterpretq_f32_f64(vzip1q_f64(im, im2));
    high_im = vreinterpretq_f32_f64(vzip2q_f64(im, im2));
}
inline void load_nodes(const double *values, F64 node, F64 &low_re, F64 &low_im,
                       F64 &high_re, F64 &high_im) {
    uint64x2_t at = vcvtq_u64_f64(node.v);
    const double *p0 = values + 2 * vgetq_lane_u64(at, 0);
    const double *p1 = values + 2 * vgetq_lane_u64(at, 1);
    float64x2_t low = vld1q_f64(p0), low2 = vld1q_f64(p1);
    float64x2_t high = vld1q_f64(p0 + 2), high2 = vld1q_f64(p1 + 2);
    low_re = vzip1q_f64(low, low2);
    low_im = vzip2q_f64(low, low2);
    high_re = vzip1q_f64(high, high2);
    high_im = vzip2q_f64(high, high2);
}

inline void quarter_turns(F32 &re, F32 &im, F32 k) {
    int32x4_t n = vcvtnq_s32_f32(k.v);
    uint32x4_t swap = vreinterpretq_u32_s32(vshrq_n_s32(vshlq_n_s32(n, SWAP_SHIFT_32), SWAP_SHIFT_32));
    uint32x4_t flip = vandq_u32(vreinterpretq_u32_s32(vshlq_n_s32(n, NEGATE_SHIFT_32)),
                                vdupq_n_u32(SIGN_32));
    float32x4_t x = vbslq_f32(swap, vnegq_f32(im.v), re.v);
    float32x4_t y = vbslq_f32(swap, re.v, im.v);
    re = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x), flip));
    im = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(y), flip));
}
inline void quarter_turns(F64 &re, F64 &im, F64 k) {
    int64x2_t n = vcvtnq_s64_f64(k.v);
    uint64x2_t swap = vreinterpretq_u64_s64(vshrq_n_s64(vshlq_n_s64(n, SWAP_SHIFT_64), SWAP_SHIFT_64));
    uint64x2_t flip = vandq_u64(vreinterpretq_u64_s64(vshlq_n_s64(n, NEGATE_SHIFT_64)),
                                vdupq_n_u64(SIGN_64));
    float64x2_t x = vbslq_f64(swap, vnegq_f64(im.v), re.v);
    float64x2_t y = vbslq_f64(swap, re.v, im.v);
    re = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), flip));
    im = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(y), flip));
}

inline F32 two_pow(F32 k) {
    int32x4_t n = vaddq_s32(vcvtnq_s32_f32(k.v), vdupq_n_s32(BIAS_32));
    return vreinterpretq_f32_s32(vshlq_n_s32(n, FRACTION_BITS_32));
}
inline F64 two_pow(F64 k) {
    int64x2_t n = vaddq_s64(vcvtnq_s64_f64(k.v), vdupq_n_s64(BIAS_64));
    return vreinterpretq_f64_s64(vshlq_n_s64(n, FRACTION_BITS_64));
}

inline F32 frexp(F32 x, F32 &exponent) {
    uint32x4_t bits = vreinterpretq_u32_f32(x.v);
    int32x4_t biased = vreinterpretq_s32_u32(vshrq_n_u32(bits, FRACTION_BITS_32));
    exponent = vcvtq_f32_s32(vsubq_s32(biased, vdupq_n_s32(BIAS_32 - 1)));
    uint32x4_t fraction = vandq_u32(bits, vdupq_n_u32(FRACTION_MASK_32));
    return vreinterpretq_f32_u32(vorrq_u32(fraction, vdupq_n_u32(HALF_BITS_32)));
}
inline F64 frexp(F64 x, F64 &exponent) {
    uint64x2_t bits = vreinterpretq_u64_f64(x.v);
    int64x2_t biased = vreinterpretq_s64_u64(vshrq_n_u64(bits, FRACTION_BITS_64));
    exponent = vcvtq_f64_s64(vsubq_s64(biased, vdupq_n_s64(BIAS_64 - 1)));
    uint64x2_t fraction = vandq_u64(bits, vdupq_n_u64(FRACTION_MASK_64));
    return vreinterpretq_f64_u64(vorrq_u64(fraction, vdupq_n_u64(HALF_BITS_64)));
}

struct M32 {
    uint32x4_t v;
};
struct M64 {
    uint64x2_t v;
};
inline M32 operator<(F32 a, F32 b) { return {vcltq_f32(a.v, b.v)}; }
inline M32 operator>(F32 a, F32 b) { return {vcgtq_f32(a.v, b.v)}; }
inline M32 operator>=(F32 a, F32 b) { return {vcgeq_f32(a.v, b.v)}; }
inline M32 operator!=(F32 a, F32 b) { return {vmvnq_u32(vceqq_f32(a.v, b.v))}; }
inline M32 operator&(M32 a, M32 b) { return {vandq_u32(a.v, b.v)}; }
inline M32 operator|(M32 a, M32 b) { return {vorrq_u32(a.v, b.v)}; }
inline F32 select(M32 m, F32 yes, F32 no) { return vbslq_f32(m.v, yes.v, no.v); }
inline bool any(M32 m) { return vmaxvq_u32(m.v) != 0; }
inline M64 operator<(F64 a, F64 b) { return {vcltq_f64(a.v, b.v)}; }
inline M64 operator>(F64 a, F64 b) { return {vcgtq_f64(a.v, b.v)}; }
inline M64 operator>=(F64 a, F64 b) { return {vcgeq_f64(a.v, b.v)}; }
inline M64 operator!=(F64 a, F64 b) {
    return {vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a.v, b.v))))};
}
inline M64 operator&(M64 a, M64 b) { return {vandq_u64(a.v, b.v)}; }
inline M64 operator|(M64 a, M64 b) { return {vorrq_u64(a.v, b.v)}; }
inline F64 select(M64 m, F64 yes, F64 no) { return vbslq_f64(m.v, yes.v, no.v); }
inline bool any(M64 m) { return vmaxvq_u32(vreinterpretq_u32_u64(m.v)) != 0; }

#else  // NLSE_ISA_SCALAR: one lane, any CPU; the reference the others match.

struct F32 {
    static constexpr std::size_t lanes = 1;
    using Scalar = float;
    F32() = default;
    float v;
    F32(float x) : v(x) {}
};
struct F64 {
    static constexpr std::size_t lanes = 1;
    using Scalar = double;
    F64() = default;
    double v;
    F64(double x) : v(x) {}
};

inline F32 operator+(F32 a, F32 b) { return a.v + b.v; }
inline F32 operator-(F32 a, F32 b) { return a.v - b.v; }
inline F32 operator*(F32 a, F32 b) { return a.v * b.v; }
inline F32 operator/(F32 a, F32 b) { return a.v / b.v; }
inline F32 operator-(F32 a) { return -a.v; }
inline F64 operator+(F64 a, F64 b) { return a.v + b.v; }
inline F64 operator-(F64 a, F64 b) { return a.v - b.v; }
inline F64 operator*(F64 a, F64 b) { return a.v * b.v; }
inline F64 operator/(F64 a, F64 b) { return a.v / b.v; }
inline F64 operator-(F64 a) { return -a.v; }
#if defined(__aarch64__)
// Fused, as NEON is, so that scalar and NEON agree to the bit on arm64.
inline F32 mad(F32 a, F32 b, F32 c) { return __builtin_fmaf(a.v, b.v, c.v); }
inline F32 nmad(F32 a, F32 b, F32 c) { return __builtin_fmaf(-a.v, b.v, c.v); }
inline F64 mad(F64 a, F64 b, F64 c) { return __builtin_fma(a.v, b.v, c.v); }
inline F64 nmad(F64 a, F64 b, F64 c) { return __builtin_fma(-a.v, b.v, c.v); }
// One lane of mad(), rounded as the vectors' (scatter_columns' complex multiply).
inline float mad(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
inline double mad(double a, double b, double c) { return __builtin_fma(a, b, c); }
#else
inline F32 mad(F32 a, F32 b, F32 c) { return a * b + c; }
inline F32 nmad(F32 a, F32 b, F32 c) { return c - a * b; }
inline F64 mad(F64 a, F64 b, F64 c) { return a * b + c; }
inline F64 nmad(F64 a, F64 b, F64 c) { return c - a * b; }
// One lane of mad(), rounded as the vectors' (scatter_columns' complex multiply).
inline float mad(float a, float b, float c) { return a * b + c; }
inline double mad(double a, double b, double c) { return a * b + c; }
#endif
inline F32 sqrt(F32 a) { return __builtin_sqrtf(a.v); }
inline F64 sqrt(F64 a) { return __builtin_sqrt(a.v); }
inline F32 min(F32 a, F32 b) { return a.v < b.v ? a.v : b.v; }
inline F32 max(F32 a, F32 b) { return a.v > b.v ? a.v : b.v; }
inline F64 min(F64 a, F64 b) { return a.v < b.v ? a.v : b.v; }
inline F64 max(F64 a, F64 b) { return a.v > b.v ? a.v : b.v; }
inline F32 rint(F32 a) { return __builtin_rintf(a.v); }
inline F64 rint(F64 a) { return __builtin_rint(a.v); }
inline F32 floor(F32 a) { return __builtin_floorf(a.v); }
inline F64 floor(F64 a) { return __builtin_floor(a.v); }

inline F32 load(const float *p) { return *p; }
inline F64 load(const double *p) { return *p; }
inline void store(float *p, F32 a) { *p = a.v; }
inline void store(double *p, F64 a) { *p = a.v; }
inline void load_complex(const float *p, F32 &re, F32 &im) { re = p[0]; im = p[1]; }
inline void store_complex(float *p, F32 re, F32 im) { p[0] = re.v; p[1] = im.v; }
inline void load_complex(const double *p, F64 &re, F64 &im) { re = p[0]; im = p[1]; }
inline void store_complex(double *p, F64 re, F64 im) { p[0] = re.v; p[1] = im.v; }
// As AVX2's: the lane's four reals, read in place.
inline void load_nodes(const float *values, F32 node, F32 &low_re, F32 &low_im,
                       F32 &high_re, F32 &high_im) {
    const float *p = values + 2 * static_cast<std::size_t>(node.v);
    low_re = p[0];
    low_im = p[1];
    high_re = p[2];
    high_im = p[3];
}
inline void load_nodes(const double *values, F64 node, F64 &low_re, F64 &low_im,
                       F64 &high_re, F64 &high_im) {
    const double *p = values + 2 * static_cast<std::size_t>(node.v);
    low_re = p[0];
    low_im = p[1];
    high_re = p[2];
    high_im = p[3];
}

// The SIMD conversions give INT_MIN outside the int range; so does this.
inline std::int64_t whole(double k) {
    return (k > -WHOLE_LIMIT_64 && k < WHOLE_LIMIT_64) ? static_cast<std::int64_t>(k)
                                                       : INT64_MIN;
}
inline std::int32_t whole(float k) {
    return (k > -WHOLE_LIMIT_32 && k < WHOLE_LIMIT_32) ? static_cast<std::int32_t>(k)
                                                       : INT32_MIN;
}

template <class F, class N>
inline void turn(F &re, F &im, N n) {
    F x = (n & SWAP_BIT) ? -im : re;
    F y = (n & SWAP_BIT) ? re : im;
    re = (n & NEGATE_BIT) ? -x : x;
    im = (n & NEGATE_BIT) ? -y : y;
}
inline void quarter_turns(F32 &re, F32 &im, F32 k) { turn(re, im, whole(k.v)); }
inline void quarter_turns(F64 &re, F64 &im, F64 k) { turn(re, im, whole(k.v)); }

inline F32 two_pow(F32 k) {
    std::uint32_t bits = static_cast<std::uint32_t>(whole(k.v) + BIAS_32) << FRACTION_BITS_32;
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}
inline F64 two_pow(F64 k) {
    std::uint64_t bits = static_cast<std::uint64_t>(whole(k.v) + BIAS_64) << FRACTION_BITS_64;
    double out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

inline F32 frexp(F32 x, F32 &exponent) {
    std::uint32_t bits;
    __builtin_memcpy(&bits, &x.v, sizeof(bits));
    exponent = static_cast<float>(static_cast<std::int32_t>(bits >> FRACTION_BITS_32) -
                                  (BIAS_32 - 1));
    bits = (bits & FRACTION_MASK_32) | HALF_BITS_32;
    float fraction;
    __builtin_memcpy(&fraction, &bits, sizeof(fraction));
    return fraction;
}
inline F64 frexp(F64 x, F64 &exponent) {
    std::uint64_t bits;
    __builtin_memcpy(&bits, &x.v, sizeof(bits));
    exponent = static_cast<double>(static_cast<std::int64_t>(bits >> FRACTION_BITS_64) -
                                   (BIAS_64 - 1));
    bits = (bits & FRACTION_MASK_64) | HALF_BITS_64;
    double fraction;
    __builtin_memcpy(&fraction, &bits, sizeof(fraction));
    return fraction;
}

struct M32 {
    bool v;
};
struct M64 {
    bool v;
};
inline M32 operator<(F32 a, F32 b) { return {a.v < b.v}; }
inline M32 operator>(F32 a, F32 b) { return {a.v > b.v}; }
inline M32 operator>=(F32 a, F32 b) { return {a.v >= b.v}; }
inline M32 operator!=(F32 a, F32 b) { return {a.v != b.v}; }
inline M32 operator&(M32 a, M32 b) { return {a.v && b.v}; }
inline M32 operator|(M32 a, M32 b) { return {a.v || b.v}; }
inline F32 select(M32 m, F32 yes, F32 no) { return m.v ? yes : no; }
inline bool any(M32 m) { return m.v; }
inline M64 operator<(F64 a, F64 b) { return {a.v < b.v}; }
inline M64 operator>(F64 a, F64 b) { return {a.v > b.v}; }
inline M64 operator>=(F64 a, F64 b) { return {a.v >= b.v}; }
inline M64 operator!=(F64 a, F64 b) { return {a.v != b.v}; }
inline M64 operator&(M64 a, M64 b) { return {a.v && b.v}; }
inline M64 operator|(M64 a, M64 b) { return {a.v || b.v}; }
inline F64 select(M64 m, F64 yes, F64 no) { return m.v ? yes : no; }
inline bool any(M64 m) { return m.v; }

#endif

// A store of one value of whole 8 B words that skips the caches on x86-64
// (movnti), where the line would otherwise be read before it is written; a
// plain store elsewhere. fence_streamed() orders such stores before later ones.
template <class P>
inline void store_streamed(P *to, const P &value) {
#if defined(__x86_64__)
    constexpr std::size_t WORDS = sizeof(P) / sizeof(long long);
    static_assert(sizeof(P) == WORDS * sizeof(long long), "whole 8 B words only");
    long long words[WORDS];
    __builtin_memcpy(words, &value, sizeof(P));
    // movnti takes a long long *: the words are written through it, never read.
    for (std::size_t w = 0; w < WORDS; ++w) {
#if defined(__clang__)
        // clang stores a word it holds in a vector register plainly:
        // the empty asm moves it to a general one, where the store is movnti.
        __asm__("" : "+r"(words[w]));
#endif
        _mm_stream_si64(reinterpret_cast<long long *>(to) + w, words[w]);
    }
#else
    *to = value;
#endif
}

inline void fence_streamed() {
#if defined(__x86_64__)
    _mm_sfence();
#endif
}

// The ISA's vector of a scalar type.
template <class T>
struct VectorOf;
template <>
struct VectorOf<float> {
    using type = F32;
};
template <>
struct VectorOf<double> {
    using type = F64;
};
template <class T>
using Vector = typename VectorOf<T>::type;

}  // namespace nlse::kernels::NLSE_ISA
