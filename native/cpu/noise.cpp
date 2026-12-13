// The noise of include/nlse_cpu.h: Philox4x32-10 (Salmon et al., SC'11) and
// Box-Muller of + and * only, as NLSE/kernels/*_source/noise.* compute it, so
// one seed draws the same bits on every backend. Built with -ffp-contract=off,
// as they are without contraction: a fused multiply-add rounds differently.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "kernels.h"
#include "nlse_cpu.h"
#include "pool.h"

namespace {

using nlse::kernels::SPAN;

// Philox4x32's multipliers and Weyl key increments (Random123's philox.h).
constexpr std::uint32_t PHILOX_M0 = 0xD2511F53u;
constexpr std::uint32_t PHILOX_M1 = 0xCD9E8D57u;
constexpr std::uint32_t PHILOX_W0 = 0x9E3779B9u;
constexpr std::uint32_t PHILOX_W1 = 0xBB67AE85u;
constexpr int PHILOX_ROUNDS = 10;
// The unit draw (k + 1) 2^-24 of a word's top 24 bits: in (0, 1], so its log
// is finite.
constexpr int UNIT_SHIFT = 8;
constexpr float UNIT_STEP = 5.9604644775390625e-8f;  // 2^-24
// The angle 2 pi t / 2^24 of a word's top 24 bits t, cut into quadrants: t
// plus half a quadrant (2^21), over a quadrant (2^22), picks the nearest one.
constexpr std::int32_t HALF_QUADRANT = 0x200000;
constexpr int QUADRANT_SHIFT = 22;
constexpr float ANGLE_STEP = 3.7450702e-07f;  // 2 pi / 2^24
// Cephes logf (cephes/single/logf.c): the mantissa in [sqrt(1/2), sqrt(2)).
constexpr float SQRT_HALF = 0.707106781186547524f;
constexpr float LOG_P[9] = {7.0376836292e-2f,  -1.1514610310e-1f, 1.1676998740e-1f,
                            -1.2420140846e-1f, 1.4249322787e-1f,  -1.6668057665e-1f,
                            2.0000714765e-1f,  -2.4999993993e-1f, 3.3333331174e-1f};
constexpr float LN2_LOW = -2.12194440e-4f;
constexpr float LN2_HIGH = 0.693359375f;
// Cephes sinf and cosf (cephes/single/sinf.c) on [-pi/4, pi/4].
constexpr float SIN_P[3] = {-1.9515295891e-4f, 8.3321608736e-3f, -1.6666654611e-1f};
constexpr float COS_P[3] = {2.443315711809948e-5f, -1.388731625493765e-3f,
                            4.166664568298827e-2f};
// 1/sqrt by Newton's method from the bit-level guess (Lomont, "Fast inverse
// square root", 2003): three steps reach float's precision.
constexpr std::uint32_t RSQRT_MAGIC = 0x5F3759DFu;
constexpr int RSQRT_STEPS = 3;
// Newton's step y (3/2 - (v/2) y^2) towards 1/sqrt v (Lomont, 2003).
constexpr float NEWTON_HALF = 0.5f;
constexpr float NEWTON_THREE_HALVES = 1.5f;
// float32's layout (IEEE 754 binary32): u = m 2^e, m in [1/2, 1), takes u's
// mantissa bits under the exponent bits of 1/2; e is the biased one less 126.
constexpr int MANTISSA_BITS = 23;
constexpr std::uint32_t MANTISSA_MASK = 0x7FFFFFu;
constexpr std::uint32_t HALF_EXPONENT = 0x3F000000u;  // the bits of 0.5f
constexpr std::int32_t EXPONENT_OFFSET = 126;
// The 1/2 of ln(1 + x) = x - x^2/2 + ... and of cos a = 1 - a^2/2 + ...
constexpr float TAYLOR_HALF = 0.5f;
// Box-Muller's radius sqrt(-2 ln u) (Box and Muller, 1958), and its angle's
// quadrant, two bits.
constexpr float RADIUS_LOG_FACTOR = -2.0f;
constexpr std::int32_t QUADRANT_MASK = 3;
// Bits of a Philox word: a 64-bit counter or key is two words.
constexpr int WORD_BITS = 32;

float as_float(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

std::uint32_t as_bits(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

// Pairs drawn per block: their words, then their normals, are kept in arrays
// on the stack so that each stage is a loop the compiler vectorizes.
constexpr std::size_t BLOCK = 256;

// Philox4x32-10 of counter (pair, draw) and key seed: the four words of pairs
// first .. first + n - 1.
void philox(std::uint64_t first, std::size_t n, std::uint64_t draw,
            std::uint64_t seed, std::uint32_t (*words)[BLOCK]) {
    // clang's cost model keeps this loop scalar; vectorized, the kernel takes
    // 15% less time on an M3 Max.
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t pair = first + i;
        std::uint32_t c0 = static_cast<std::uint32_t>(pair);
        std::uint32_t c1 = static_cast<std::uint32_t>(pair >> WORD_BITS);
        std::uint32_t c2 = static_cast<std::uint32_t>(draw);
        std::uint32_t c3 = static_cast<std::uint32_t>(draw >> WORD_BITS);
        std::uint32_t k0 = static_cast<std::uint32_t>(seed);
        std::uint32_t k1 = static_cast<std::uint32_t>(seed >> WORD_BITS);
        for (int round = 0; round < PHILOX_ROUNDS; ++round) {
            std::uint64_t p0 = static_cast<std::uint64_t>(PHILOX_M0) * c0;
            std::uint64_t p1 = static_cast<std::uint64_t>(PHILOX_M1) * c2;
            std::uint32_t n0 = static_cast<std::uint32_t>(p1 >> WORD_BITS) ^ c1 ^ k0;
            std::uint32_t n2 = static_cast<std::uint32_t>(p0 >> WORD_BITS) ^ c3 ^ k1;
            c1 = static_cast<std::uint32_t>(p1);
            c3 = static_cast<std::uint32_t>(p0);
            c0 = n0;
            c2 = n2;
            k0 += PHILOX_W0;
            k1 += PHILOX_W1;
        }
        words[0][i] = c0;
        words[1][i] = c1;
        words[2][i] = c2;
        words[3][i] = c3;
    }
}

// ln u for u in (0, 1], Cephes' logf without its range checks.
inline float log_unit(float u) {
    std::uint32_t bits = as_bits(u);
    std::int32_t e = static_cast<std::int32_t>(bits >> MANTISSA_BITS) - EXPONENT_OFFSET;
    float m = as_float((bits & MANTISSA_MASK) | HALF_EXPONENT);
    bool low = m < SQRT_HALF;
    e -= static_cast<std::int32_t>(low);
    float x = low ? m + m - 1.0f : m - 1.0f;
    float z = x * x;
    float y = LOG_P[0] * x + LOG_P[1];
    for (int i = 2; i < 9; ++i) {
        y = y * x + LOG_P[i];
    }
    y = y * x * z;
    float fe = static_cast<float>(e);
    y = y + LN2_LOW * fe;
    y = y - TAYLOR_HALF * z;
    x = x + y;
    return x + LN2_HIGH * fe;
}

// sqrt v for v >= 0, v times its reciprocal root.
inline float root(float v) {
    float y = as_float(RSQRT_MAGIC - (as_bits(v) >> 1));
    float h = NEWTON_HALF * v;
    for (int step = 0; step < RSQRT_STEPS; ++step) {
        y = y * (NEWTON_THREE_HALVES - h * y * y);
    }
    return v * y;
}

// Standard complex normals, each quadrature N(0, 1), from word pairs (x, y):
// the radius from x, the angle from y, by selects rather than branches.
void normals(const std::uint32_t *xs, const std::uint32_t *ys, std::size_t n,
             float *re, float *im) {
    for (std::size_t i = 0; i < n; ++i) {
        float u = static_cast<float>((xs[i] >> UNIT_SHIFT) + 1u) * UNIT_STEP;
        float r = root(RADIUS_LOG_FACTOR * log_unit(u));
        std::int32_t t = static_cast<std::int32_t>(ys[i] >> UNIT_SHIFT);
        std::int32_t shifted = t + HALF_QUADRANT;
        std::int32_t quadrant = (shifted >> QUADRANT_SHIFT) & QUADRANT_MASK;
        std::int32_t q = t - ((shifted >> QUADRANT_SHIFT) << QUADRANT_SHIFT);
        float a = static_cast<float>(q) * ANGLE_STEP;
        float z = a * a;
        float s = SIN_P[0] * z + SIN_P[1];
        s = s * z + SIN_P[2];
        s = s * z * a + a;
        float c = COS_P[0] * z + COS_P[1];
        c = c * z + COS_P[2];
        c = c * z * z;
        c = c - TAYLOR_HALF * z;
        c = c + 1.0f;
        // Quadrants 0 to 3: (c, s), (-s, c), (-c, -s), (s, -c).
        bool odd = (quadrant & 1) != 0;
        float x = odd ? s : c;
        float y = odd ? c : s;
        // Bit 1 of quadrant + 1 is set in quadrants 1 and 2, bit 1 of quadrant
        // in 2 and 3: no ||, which GCC leaves as a branch.
        x = ((quadrant + 1) & 2) != 0 ? -x : x;
        y = (quadrant & 2) != 0 ? -y : y;
        re[i] = r * x;
        im[i] = r * y;
    }
}

template <class T>
struct Noise {
    T *field;
    const T *scales;
    std::size_t count, size;
    std::uint64_t seed, draw;
};

// Adds a map's scale * (re + i im) to elements first .. first + n - 1, each
// element its own scale: one loop, not one run per element.
template <class T>
void add_mapped_normals(const Noise<T> &noise, std::size_t first, std::size_t n,
                        const float *re, const float *im) {
    const T *scale = noise.scales + first;
    T *at = noise.field + 2 * first;
    for (std::size_t i = 0; i < n; ++i) {
        at[2 * i] = at[2 * i] + scale[i] * static_cast<T>(re[i]);
        at[2 * i + 1] = at[2 * i + 1] + scale[i] * static_cast<T>(im[i]);
    }
}

// Adds scale * (re + i im) to elements first .. first + n - 1.
template <class T>
void add_normals(const Noise<T> &noise, std::size_t first, std::size_t n,
                 const float *re, const float *im) {
    if (noise.size == 1) {
        add_mapped_normals(noise, first, n, re, im);
        return;
    }
    std::size_t done = 0;
    while (done < n) {
        std::size_t element = first + done;
        std::size_t grid = element / noise.size;
        // The elements up to the end of this grid share its scale.
        std::size_t run = std::min(n - done, (grid + 1) * noise.size - element);
        T scale = noise.scales[grid];
        T *at = noise.field + 2 * element;
        for (std::size_t i = 0; i < run; ++i) {
            at[2 * i] = at[2 * i] + scale * static_cast<T>(re[done + i]);
            at[2 * i + 1] = at[2 * i + 1] + scale * static_cast<T>(im[done + i]);
        }
        done += run;
    }
}

template <class T>
void noise_task(void *context, std::size_t index) {
    const Noise<T> &noise = *static_cast<const Noise<T> *>(context);
    std::size_t start = index * SPAN;
    std::size_t stop = std::min(start + SPAN, (noise.count + 1) / 2);
    std::uint32_t words[4][BLOCK];
    float first_re[BLOCK], first_im[BLOCK], second_re[BLOCK], second_im[BLOCK];
    float re[2 * BLOCK], im[2 * BLOCK];
    for (std::size_t pair = start; pair < stop; pair += BLOCK) {
        std::size_t n = std::min(BLOCK, stop - pair);
        philox(pair, n, noise.draw, noise.seed, words);
        normals(words[0], words[1], n, first_re, first_im);
        normals(words[2], words[3], n, second_re, second_im);
        // Pair p's first normal, from words 0 and 1, is element 2p; its second,
        // from words 2 and 3, element 2p + 1.
        for (std::size_t i = 0; i < n; ++i) {
            re[2 * i] = first_re[i];
            re[2 * i + 1] = second_re[i];
            im[2 * i] = first_im[i];
            im[2 * i + 1] = second_im[i];
        }
        // An odd count: the last pair's second normal has no element.
        std::size_t elements = std::min(2 * n, noise.count - 2 * pair);
        add_normals(noise, 2 * pair, elements, re, im);
    }
}

template <class T>
int add_noise(T *field, const T *scales, std::size_t count, std::size_t size,
              std::uint64_t seed, std::uint64_t draw) {
    if ((field == nullptr || scales == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else if (size == 0 || count % size != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Noise<T> noise{field, scales, count, size, seed, draw};
        std::size_t pairs = (count + 1) / 2;
        std::size_t tasks = pairs / SPAN + (pairs % SPAN != 0);
        int status = nlse::pool::parallel_for(tasks, noise_task<T>, &noise);
        return status == 0 ? NLSE_CPU_OK : NLSE_CPU_NO_THREADS;
    }
}

// The deviations of nlse_cpu_chi_noise_scales_*: one table row, read as
// shared_source/chi_medium.h's chi_noise_scale reads it.
template <class T>
struct NoiseScales {
    const T *field;
    T *scales;
    std::size_t count;
    const T *table;
    std::size_t points;
    T offset, step, below;
};

// sqrt of the table at |a|^2 = sq: linear between nodes, the last node above
// them, the line in I to the zero-intensity value below the first; 0 for a
// read under 0, rounding's.
template <class T>
T noise_scale(const NoiseScales<T> &s, T sq) {
    T inverse = T(1) / s.step;
    T smallest = std::numeric_limits<T>::min();
    T u = std::log(sq > smallest ? sq : smallest) * inverse + s.offset;
    T last = static_cast<T>(s.points - 1);
    T v;
    if (u >= T(0) && u < last) {
        auto node = static_cast<std::size_t>(u);
        T frac = u - static_cast<T>(node);
        v = s.table[node] + frac * (s.table[node + 1] - s.table[node]);
    } else if (u >= last) {
        v = s.table[s.points - 1];
    } else {
        v = s.table[0] + (T(1) - std::exp(u * s.step)) * s.below;
    }
    return std::sqrt(v > T(0) ? v : T(0));
}

template <class T>
void noise_scales_task(void *context, std::size_t index) {
    const NoiseScales<T> &s = *static_cast<const NoiseScales<T> *>(context);
    std::size_t start = index * SPAN;
    std::size_t stop = std::min(start + SPAN, s.count);
    for (std::size_t i = start; i < stop; ++i) {
        T re = s.field[2 * i];
        T im = s.field[2 * i + 1];
        s.scales[i] = noise_scale(s, re * re + im * im);
    }
}

template <class T>
int chi_noise_scales(const T *field, T *scales, std::size_t count, const T *table,
                     std::size_t points, double offset, double step, double below) {
    if (((field == nullptr || scales == nullptr) && count != 0) || table == nullptr ||
        points < 2 || !(step > 0.0)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        NoiseScales<T> s{field,
                         scales,
                         count,
                         table,
                         points,
                         static_cast<T>(offset),
                         static_cast<T>(step),
                         static_cast<T>(below)};
        std::size_t tasks = count / SPAN + (count % SPAN != 0);
        int status = nlse::pool::parallel_for(tasks, noise_scales_task<T>, &s);
        return status == 0 ? NLSE_CPU_OK : NLSE_CPU_NO_THREADS;
    }
}

}  // namespace

extern "C" {

int nlse_cpu_add_noise_c64(float *field, const float *scales, size_t count,
                           size_t size, uint64_t seed, uint64_t draw) {
    return add_noise(field, scales, count, size, seed, draw);
}
int nlse_cpu_add_noise_c128(double *field, const double *scales, size_t count,
                            size_t size, uint64_t seed, uint64_t draw) {
    return add_noise(field, scales, count, size, seed, draw);
}

int nlse_cpu_chi_noise_scales_c64(const float *field, float *scales, size_t count,
                                  const float *table, size_t points, double offset,
                                  double step, double below) {
    return chi_noise_scales(field, scales, count, table, points, offset, step, below);
}
int nlse_cpu_chi_noise_scales_c128(const double *field, double *scales, size_t count,
                                   const double *table, size_t points, double offset,
                                   double step, double below) {
    return chi_noise_scales(field, scales, count, table, points, offset, step, below);
}

}  // extern "C"
