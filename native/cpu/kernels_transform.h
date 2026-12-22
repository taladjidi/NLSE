// The butterflies of the power-of-two transforms (spectral.h) on split complex
// vectors: forward levels take natural order and leave bit-reversed
// frequencies, the inverse ones are their adjoints, unnormalized.
#pragma once

#include <cstddef>
#include <type_traits>

#include "kernels_group.h"
#include "kernels_math.h"
#include "kernels_simd.h"
#include "spectral.h"

namespace nlse::kernels::NLSE_ISA {

constexpr double SQRT_HALF_HIGH = 181.0 / 256;  // the first 8 bits of sqrt(1/2)
constexpr std::size_t BIT_REVERSED_8[8] = {0, 4, 2, 6, 1, 5, 3, 7};

template <class F>
struct Complex {
    F re, im;
};

// Ts of a split complex vector.
template <class T>
constexpr std::size_t SPLIT = 2 * Vector<T>::lanes;

template <class T, class F = Vector<T>>
Complex<F> get(const T *p) {
    Complex<F> x;
    load_split(p, x.re, x.im);
    return x;
}
template <class T, class F>
void put(T *p, Complex<F> x) {
    store_split(p, x.re, x.im);
}
template <class F>
Complex<F> operator+(Complex<F> a, Complex<F> b) {
    return {a.re + b.re, a.im + b.im};
}
template <class F>
Complex<F> operator-(Complex<F> a, Complex<F> b) {
    return {a.re - b.re, a.im - b.im};
}
template <class F>
Complex<F> operator*(Complex<F> a, Complex<F> w) {
    return {nmad(a.im, w.im, a.re * w.re), mad(a.im, w.re, a.re * w.im)};
}
// a conj(w)
template <class F>
Complex<F> times_conjugate(Complex<F> a, Complex<F> w) {
    return {mad(a.im, w.im, a.re * w.re), nmad(a.re, w.im, a.im * w.re)};
}
// a + i b, a - i b
template <class F>
Complex<F> plus_i(Complex<F> a, Complex<F> b) {
    return {a.re - b.im, a.im + b.re};
}
template <class F>
Complex<F> minus_i(Complex<F> a, Complex<F> b) {
    return {a.re + b.im, a.im - b.re};
}
// The inverse transform is the forward one between two of these.
template <class F>
Complex<F> swapped(Complex<F> a) {
    return {a.im, a.re};
}

// The twiddles of one block, on every lane.
template <class F>
struct Twiddles {
    Complex<F> w1, w2, w3;
    template <class T>
    explicit Twiddles(const T *w)
        : w1{F(w[0]), F(w[1])}, w2{F(w[2]), F(w[3])}, w3{F(w[4]), F(w[5])} {}
};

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

// p = x, or p += x.
template <bool ADD, class T, class F>
void leave(T *p, Complex<F> x) {
    if constexpr (ADD) {
        put(p, get(p) + x);
    } else {
        put(p, x);
    }
}

// Radix-4 butterflies on `count` vectors, legs in_step and out_step apart: the
// first level of a transform (FIRST) has unit twiddles. ADD: added to out.
template <bool FIRST, bool ADD = false, class T>
void forward4(const T *in, std::size_t in_step, T *out, std::size_t out_step,
              std::size_t count, const T *twiddles) {
    using F = Vector<T>;
    const Twiddles<F> w(twiddles);
    for (std::size_t i = 0; i < count * SPLIT<T>; i += SPLIT<T>) {
        Complex<F> x0 = get(in + i), x1 = get(in + in_step + i);
        Complex<F> x2 = get(in + 2 * in_step + i), x3 = get(in + 3 * in_step + i);
        if constexpr (!FIRST) {
            x1 = x1 * w.w1;
            x2 = x2 * w.w2;
            x3 = x3 * w.w3;
        }
        const Complex<F> a = x0 + x2, b = x0 - x2, c = x1 + x3, d = x1 - x3;
        leave<ADD>(out + i, a + c);
        leave<ADD>(out + out_step + i, a - c);
        leave<ADD>(out + 2 * out_step + i, minus_i(b, d));
        leave<ADD>(out + 3 * out_step + i, plus_i(b, d));
    }
}

// forward4's adjoint; a transform's last level (LAST) has unit twiddles.
template <bool LAST, bool ADD, class T>
void inverse4(const T *in, std::size_t in_step, T *out, std::size_t out_step,
              std::size_t count, const T *twiddles) {
    using F = Vector<T>;
    const Twiddles<F> w(twiddles);
    for (std::size_t i = 0; i < count * SPLIT<T>; i += SPLIT<T>) {
        const Complex<F> y0 = get(in + i), y1 = get(in + in_step + i);
        const Complex<F> y2 = get(in + 2 * in_step + i), y3 = get(in + 3 * in_step + i);
        const Complex<F> a = y0 + y1, c = y0 - y1, b = y2 + y3, d = y2 - y3;
        const Complex<F> x0 = a + b;
        Complex<F> x1 = plus_i(c, d), x2 = a - b, x3 = minus_i(c, d);
        if constexpr (!LAST) {
            x1 = times_conjugate(x1, w.w1);
            x2 = times_conjugate(x2, w.w2);
            x3 = times_conjugate(x3, w.w3);
        }
        leave<ADD>(out + i, x0);
        leave<ADD>(out + out_step + i, x1);
        leave<ADD>(out + 2 * out_step + i, x2);
        leave<ADD>(out + 3 * out_step + i, x3);
    }
}

// x / sqrt(2), in two terms at float32: the nearest one is 1.7e-8 low, always the
// same way, which every transform with a radix-8 level would take off the norm.
template <class F>
F over_sqrt2(F x) {
    using T = typename F::Scalar;
    if constexpr (std::is_same_v<T, float>) {
        return mad(F(T(SQRT_HALF_HIGH)), x, F(T(SQRT_HALF - SQRT_HALF_HIGH)) * x);
    } else {
        return F(T(SQRT_HALF)) * x;
    }
}

// The transforms of 8, 4, 2 and 1 points, natural order in and out.
template <class F>
void dft(Complex<F> (&x)[8]) {
    const Complex<F> a0 = x[0] + x[4], a1 = x[0] - x[4], a2 = x[2] + x[6], a3 = x[2] - x[6];
    const Complex<F> b0 = x[1] + x[5], b1 = x[1] - x[5], b2 = x[3] + x[7], b3 = x[3] - x[7];
    const Complex<F> e0 = a0 + a2, e2 = a0 - a2, e1 = minus_i(a1, a3), e3 = plus_i(a1, a3);
    const Complex<F> o0 = b0 + b2, o2 = b0 - b2, o1 = minus_i(b1, b3), o3 = plus_i(b1, b3);
    x[0] = e0 + o0;
    x[4] = e0 - o0;
    x[2] = minus_i(e2, o2);
    x[6] = plus_i(e2, o2);
    const F p1 = over_sqrt2(o1.re + o1.im), m1 = over_sqrt2(o1.im - o1.re);
    x[1] = {e1.re + p1, e1.im + m1};
    x[5] = {e1.re - p1, e1.im - m1};
    const F p3 = over_sqrt2(o3.re + o3.im), m3 = over_sqrt2(o3.im - o3.re);
    x[3] = {e3.re + m3, e3.im - p3};
    x[7] = {e3.re - m3, e3.im + p3};
}
template <class F>
void dft(Complex<F> (&x)[4]) {
    const Complex<F> a = x[0] + x[2], b = x[0] - x[2], c = x[1] + x[3], d = x[1] - x[3];
    x[0] = a + c;
    x[2] = a - c;
    x[1] = minus_i(b, d);
    x[3] = plus_i(b, d);
}
template <class F>
void dft(Complex<F> (&x)[2]) {
    const Complex<F> a = x[0];
    x[0] = a + x[1];
    x[1] = a - x[1];
}
template <class F>
void dft(Complex<F> (&)[1]) {}

// Radix-8 butterflies: the first level, or the last inverse one, of a length
// that is no power of 4.
template <bool ADD, class T>
void forward8(const T *in, std::size_t in_step, T *out, std::size_t out_step,
              std::size_t count) {
    for (std::size_t i = 0; i < count * SPLIT<T>; i += SPLIT<T>) {
        Complex<Vector<T>> x[8];
        for (std::size_t k = 0; k < 8; ++k) x[k] = get(in + k * in_step + i);
        dft(x);
        for (std::size_t k = 0; k < 8; ++k) {
            leave<ADD>(out + k * out_step + i, x[BIT_REVERSED_8[k]]);
        }
    }
}
template <bool ADD, class T>
void inverse8(const T *in, std::size_t in_step, T *out, std::size_t out_step,
              std::size_t count) {
    for (std::size_t i = 0; i < count * SPLIT<T>; i += SPLIT<T>) {
        Complex<Vector<T>> x[8];
        for (std::size_t k = 0; k < 8; ++k) {
            x[BIT_REVERSED_8[k]] = swapped(get(in + k * in_step + i));
        }
        dft(x);
        for (std::size_t k = 0; k < 8; ++k) leave<ADD>(out + k * out_step + i, swapped(x[k]));
    }
}

template <bool ADD = false, class T>
void forward_first(std::size_t radix, const T *in, std::size_t in_step, T *out,
                   std::size_t out_step, std::size_t count, const T *twiddles) {
    if (radix == 8) {
        forward8<ADD>(in, in_step, out, out_step, count);
    } else {
        forward4<true, ADD>(in, in_step, out, out_step, count, twiddles);
    }
}
template <bool ADD = false, class T>
void inverse_last(std::size_t radix, const T *in, std::size_t in_step, T *out,
                  std::size_t out_step, std::size_t count, const T *twiddles) {
    if (radix == 8) {
        inverse8<ADD>(in, in_step, out, out_step, count);
    } else {
        inverse4<true, ADD>(in, in_step, out, out_step, count, twiddles);
    }
}

// The levels below the first on n rows (a power of 4) of `width` vectors, in
// place, of each of `blocks` transforms, the first one the `block`th of its
// level.
template <class T>
void forward_levels(T *data, std::size_t n, std::size_t width, std::size_t blocks,
                    std::size_t block, const T *twiddles) {
    for (; n > 1; n /= 4, blocks *= 4, block *= 4) {
        const std::size_t count = n / 4 * width, leg = count * SPLIT<T>;
        for (std::size_t k = 0; k < blocks; ++k) {
            T *at = data + 4 * k * leg;
            forward4<false>(at, leg, at, leg, count, twiddles + 2 * TWIDDLES * (block + k));
        }
    }
}
// Its adjoint.
template <class T>
void inverse_levels(T *data, std::size_t n, std::size_t width, std::size_t blocks,
                    std::size_t block, const T *twiddles) {
    for (std::size_t m = 4; m <= n; m *= 4) {
        const std::size_t count = m / 4 * width, leg = count * SPLIT<T>, split = n / m;
        for (std::size_t k = 0; k < blocks * split; ++k) {
            T *at = data + 4 * k * leg;
            inverse4<false, false>(at, leg, at, leg, count,
                                   twiddles + 2 * TWIDDLES * (block * split + k));
        }
    }
}

// Transposes of as many vectors as lanes.
inline void transpose(F32 (&)[1]) {}
inline void transpose(F64 (&)[1]) {}
#if defined(NLSE_ISA_AVX2)
inline void transpose(F32 (&r)[8]) {
    __m256 pairs[8], fours[8];
    for (int i = 0; i < 8; i += 2) {
        pairs[i] = _mm256_unpacklo_ps(r[i].v, r[i + 1].v);
        pairs[i + 1] = _mm256_unpackhi_ps(r[i].v, r[i + 1].v);
    }
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            fours[i + 2 * j] =
                _mm256_shuffle_ps(pairs[i + j], pairs[i + j + 2], _MM_SHUFFLE(1, 0, 1, 0));
            fours[i + 2 * j + 1] =
                _mm256_shuffle_ps(pairs[i + j], pairs[i + j + 2], _MM_SHUFFLE(3, 2, 3, 2));
        }
    }
    for (int i = 0; i < 4; ++i) {
        r[i] = _mm256_permute2f128_ps(fours[i], fours[i + 4], 0x20);
        r[i + 4] = _mm256_permute2f128_ps(fours[i], fours[i + 4], 0x31);
    }
}
inline void transpose(F64 (&r)[4]) {
    const __m256d a = _mm256_unpacklo_pd(r[0].v, r[1].v), b = _mm256_unpackhi_pd(r[0].v, r[1].v);
    const __m256d c = _mm256_unpacklo_pd(r[2].v, r[3].v), d = _mm256_unpackhi_pd(r[2].v, r[3].v);
    r[0] = _mm256_permute2f128_pd(a, c, 0x20);
    r[1] = _mm256_permute2f128_pd(b, d, 0x20);
    r[2] = _mm256_permute2f128_pd(a, c, 0x31);
    r[3] = _mm256_permute2f128_pd(b, d, 0x31);
}
#elif defined(NLSE_ISA_SSE41)
inline void transpose(F32 (&r)[4]) { _MM_TRANSPOSE4_PS(r[0].v, r[1].v, r[2].v, r[3].v); }
inline void transpose(F64 (&r)[2]) {
    const __m128d low = _mm_unpacklo_pd(r[0].v, r[1].v);
    r[1] = _mm_unpackhi_pd(r[0].v, r[1].v);
    r[0] = low;
}
#elif defined(NLSE_ISA_NEON)
inline void transpose(F32 (&r)[4]) {
    const float32x4_t a = vzip1q_f32(r[0].v, r[2].v), b = vzip2q_f32(r[0].v, r[2].v);
    const float32x4_t c = vzip1q_f32(r[1].v, r[3].v), d = vzip2q_f32(r[1].v, r[3].v);
    r[0] = vzip1q_f32(a, c);
    r[1] = vzip2q_f32(a, c);
    r[2] = vzip1q_f32(b, d);
    r[3] = vzip2q_f32(b, d);
}
inline void transpose(F64 (&r)[2]) {
    const float64x2_t low = vzip1q_f64(r[0].v, r[1].v);
    r[1] = vzip2q_f64(r[0].v, r[1].v);
    r[0] = low;
}
#endif

template <class F, std::size_t W>
void transpose(Complex<F> (&x)[W]) {
    F re[W], im[W];
    for (std::size_t l = 0; l < W; ++l) {
        re[l] = x[l].re;
        im[l] = x[l].im;
    }
    transpose(re);
    transpose(im);
    for (std::size_t l = 0; l < W; ++l) x[l] = {re[l], im[l]};
}

// The level across lanes: the vectors of a group hold one element of each of W
// transforms of W points a lane; forward, `twiddles` first, and its adjoint.
template <class T>
void forward_lanes(const T *in, T *out, const T *twiddles) {
    using F = Vector<T>;
    constexpr std::size_t W = F::lanes;
    Complex<F> x[W];
    for (std::size_t l = 0; l < W; ++l) x[l] = get(in + l * SPLIT<T>);
    transpose(x);
    for (std::size_t l = 1; l < W; ++l) x[l] = x[l] * get(twiddles + l * SPLIT<T>);
    dft(x);
    for (std::size_t l = 0; l < W; ++l) put(out + l * SPLIT<T>, x[l]);
}
template <class T>
void inverse_lanes(const T *in, T *out, const T *twiddles) {
    using F = Vector<T>;
    constexpr std::size_t W = F::lanes;
    Complex<F> x[W];
    for (std::size_t l = 0; l < W; ++l) x[l] = swapped(get(in + l * SPLIT<T>));
    dft(x);
    x[0] = swapped(x[0]);
    for (std::size_t l = 1; l < W; ++l) {
        x[l] = times_conjugate(swapped(x[l]), get(twiddles + l * SPLIT<T>));
    }
    transpose(x);
    for (std::size_t l = 0; l < W; ++l) put(out + l * SPLIT<T>, x[l]);
}

}  // namespace nlse::kernels::NLSE_ISA
