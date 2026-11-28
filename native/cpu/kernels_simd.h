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

// Everything here is inline and compiled once per ISA: the namespace keeps
// one ISA's copy from standing in for another's at link time.
namespace nlse::kernels::NLSE_ISA {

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

// (re, im) times i**k, k a whole number: bit 0 of k swaps, bit 1 negates.
inline void quarter_turns(F32 &re, F32 &im, F32 k) {
    __m256i n = _mm256_cvtps_epi32(k.v);
    __m256 swap = _mm256_castsi256_ps(_mm256_slli_epi32(n, 31));
    __m256 flip = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(n, 30)),
                                _mm256_set1_ps(-0.0f));
    __m256 x = _mm256_blendv_ps(re.v, (-im).v, swap);
    __m256 y = _mm256_blendv_ps(im.v, re.v, swap);
    re = _mm256_xor_ps(x, flip);
    im = _mm256_xor_ps(y, flip);
}
inline void quarter_turns(F64 &re, F64 &im, F64 k) {
    __m256i n = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k.v));
    __m256d swap = _mm256_castsi256_pd(_mm256_slli_epi64(n, 63));
    __m256d flip = _mm256_and_pd(_mm256_castsi256_pd(_mm256_slli_epi64(n, 62)),
                                 _mm256_set1_pd(-0.0));
    __m256d x = _mm256_blendv_pd(re.v, (-im).v, swap);
    __m256d y = _mm256_blendv_pd(im.v, re.v, swap);
    re = _mm256_xor_pd(x, flip);
    im = _mm256_xor_pd(y, flip);
}

// 2**k by writing the exponent field, k a whole number inside the normal range.
inline F32 two_pow(F32 k) {
    __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(k.v), _mm256_set1_epi32(127));
    return _mm256_castsi256_ps(_mm256_slli_epi32(n, 23));
}
inline F64 two_pow(F64 k) {
    __m256i n = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k.v));
    n = _mm256_add_epi64(n, _mm256_set1_epi64x(1023));
    return _mm256_castsi256_pd(_mm256_slli_epi64(n, 52));
}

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

inline void quarter_turns(F32 &re, F32 &im, F32 k) {
    __m128i n = _mm_cvtps_epi32(k.v);
    __m128 swap = _mm_castsi128_ps(_mm_slli_epi32(n, 31));
    __m128 flip =
        _mm_and_ps(_mm_castsi128_ps(_mm_slli_epi32(n, 30)), _mm_set1_ps(-0.0f));
    __m128 x = _mm_blendv_ps(re.v, (-im).v, swap);
    __m128 y = _mm_blendv_ps(im.v, re.v, swap);
    re = _mm_xor_ps(x, flip);
    im = _mm_xor_ps(y, flip);
}
inline void quarter_turns(F64 &re, F64 &im, F64 k) {
    __m128i n = _mm_cvtepi32_epi64(_mm_cvtpd_epi32(k.v));
    __m128d swap = _mm_castsi128_pd(_mm_slli_epi64(n, 63));
    __m128d flip =
        _mm_and_pd(_mm_castsi128_pd(_mm_slli_epi64(n, 62)), _mm_set1_pd(-0.0));
    __m128d x = _mm_blendv_pd(re.v, (-im).v, swap);
    __m128d y = _mm_blendv_pd(im.v, re.v, swap);
    re = _mm_xor_pd(x, flip);
    im = _mm_xor_pd(y, flip);
}

inline F32 two_pow(F32 k) {
    __m128i n = _mm_add_epi32(_mm_cvtps_epi32(k.v), _mm_set1_epi32(127));
    return _mm_castsi128_ps(_mm_slli_epi32(n, 23));
}
inline F64 two_pow(F64 k) {
    __m128i n = _mm_add_epi64(_mm_cvtepi32_epi64(_mm_cvtpd_epi32(k.v)),
                              _mm_set1_epi64x(1023));
    return _mm_castsi128_pd(_mm_slli_epi64(n, 52));
}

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
inline F64 sqrt(F64 a) { return vsqrtq_f64(a.v); }
inline F64 min(F64 a, F64 b) { return vminq_f64(a.v, b.v); }
inline F64 max(F64 a, F64 b) { return vmaxq_f64(a.v, b.v); }
inline F64 rint(F64 a) { return vrndnq_f64(a.v); }
inline F64 floor(F64 a) { return vrndmq_f64(a.v); }

inline F32 load(const float *p) { return vld1q_f32(p); }
inline F64 load(const double *p) { return vld1q_f64(p); }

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

inline void quarter_turns(F32 &re, F32 &im, F32 k) {
    int32x4_t n = vcvtnq_s32_f32(k.v);
    uint32x4_t swap = vreinterpretq_u32_s32(vshrq_n_s32(vshlq_n_s32(n, 31), 31));
    uint32x4_t flip = vandq_u32(vreinterpretq_u32_s32(vshlq_n_s32(n, 30)),
                                vdupq_n_u32(0x80000000u));
    float32x4_t x = vbslq_f32(swap, vnegq_f32(im.v), re.v);
    float32x4_t y = vbslq_f32(swap, re.v, im.v);
    re = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x), flip));
    im = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(y), flip));
}
inline void quarter_turns(F64 &re, F64 &im, F64 k) {
    int64x2_t n = vcvtnq_s64_f64(k.v);
    uint64x2_t swap = vreinterpretq_u64_s64(vshrq_n_s64(vshlq_n_s64(n, 63), 63));
    uint64x2_t flip = vandq_u64(vreinterpretq_u64_s64(vshlq_n_s64(n, 62)),
                                vdupq_n_u64(0x8000000000000000u));
    float64x2_t x = vbslq_f64(swap, vnegq_f64(im.v), re.v);
    float64x2_t y = vbslq_f64(swap, re.v, im.v);
    re = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), flip));
    im = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(y), flip));
}

inline F32 two_pow(F32 k) {
    int32x4_t n = vaddq_s32(vcvtnq_s32_f32(k.v), vdupq_n_s32(127));
    return vreinterpretq_f32_s32(vshlq_n_s32(n, 23));
}
inline F64 two_pow(F64 k) {
    int64x2_t n = vaddq_s64(vcvtnq_s64_f64(k.v), vdupq_n_s64(1023));
    return vreinterpretq_f64_s64(vshlq_n_s64(n, 52));
}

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
#else
inline F32 mad(F32 a, F32 b, F32 c) { return a * b + c; }
inline F32 nmad(F32 a, F32 b, F32 c) { return c - a * b; }
inline F64 mad(F64 a, F64 b, F64 c) { return a * b + c; }
inline F64 nmad(F64 a, F64 b, F64 c) { return c - a * b; }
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
inline void load_complex(const float *p, F32 &re, F32 &im) { re = p[0]; im = p[1]; }
inline void store_complex(float *p, F32 re, F32 im) { p[0] = re.v; p[1] = im.v; }
inline void load_complex(const double *p, F64 &re, F64 &im) { re = p[0]; im = p[1]; }
inline void store_complex(double *p, F64 re, F64 im) { p[0] = re.v; p[1] = im.v; }

// The SIMD conversions give INT_MIN outside the int range; so does this.
inline std::int64_t whole(double k) {
    return (k > -9.2e18 && k < 9.2e18) ? static_cast<std::int64_t>(k) : INT64_MIN;
}
inline std::int32_t whole(float k) {
    return (k > -2.1e9f && k < 2.1e9f) ? static_cast<std::int32_t>(k) : INT32_MIN;
}

template <class F, class N>
inline void turn(F &re, F &im, N n) {
    F x = (n & 1) ? -im : re;
    F y = (n & 1) ? re : im;
    re = (n & 2) ? -x : x;
    im = (n & 2) ? -y : y;
}
inline void quarter_turns(F32 &re, F32 &im, F32 k) { turn(re, im, whole(k.v)); }
inline void quarter_turns(F64 &re, F64 &im, F64 k) { turn(re, im, whole(k.v)); }

inline F32 two_pow(F32 k) {
    std::uint32_t bits = static_cast<std::uint32_t>(whole(k.v) + 127) << 23;
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}
inline F64 two_pow(F64 k) {
    std::uint64_t bits = static_cast<std::uint64_t>(whole(k.v) + 1023) << 52;
    double out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

#endif

}  // namespace nlse::kernels::NLSE_ISA
