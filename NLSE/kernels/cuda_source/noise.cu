// The noise of native/cpu/noise.cpp, bit for bit: Philox4x32-10 (Salmon et
// al., SC'11) and Box-Muller of + and * only. A multiply-add would round
// differently, so the module is built with --fmad=false
// (NLSE/kernels/cupy_kernels.py, _compile_noise). The constants' sources are
// in noise.cpp.

// Philox4x32's multipliers and Weyl key increments (Random123's philox.h);
// a 64-bit counter or key is two words of WORD_BITS bits.
#define PHILOX_M0 0xD2511F53u
#define PHILOX_M1 0xCD9E8D57u
#define PHILOX_W0 0x9E3779B9u
#define PHILOX_W1 0xBB67AE85u
#define PHILOX_ROUNDS 10
#define WORD_BITS 32
// The unit draw (k + 1) 2^-24 of a word's top 24 bits: in (0, 1], so its log
// is finite.
#define UNIT_SHIFT 8
#define UNIT_STEP 5.9604644775390625e-8f  // 2^-24
// The angle 2 pi t / 2^24 of a word's top 24 bits t, cut into quadrants: t
// plus half a quadrant (2^21), over a quadrant (2^22), picks the nearest one.
#define HALF_QUADRANT 0x200000
#define QUADRANT_SHIFT 22
#define QUADRANT_MASK 3  // four quadrants, two bits
#define ANGLE_STEP 3.7450702e-07f  // rad, 2 pi / 2^24
// float32's layout (IEEE 754 binary32): u = m 2^e, m in [1/2, 1), takes u's
// mantissa bits under the exponent bits of 1/2; e is the biased one less 126.
#define MANTISSA_BITS 23
#define MANTISSA_MASK 0x7FFFFFu
#define HALF_EXPONENT 0x3F000000u  // the bits of 0.5f
#define EXPONENT_OFFSET 126
// Cephes logf (cephes/single/logf.c): the mantissa in [sqrt(1/2), sqrt(2)),
// its polynomial from the highest power down, ln 2 in a high and a low part.
#define SQRT_HALF 0.707106781186547524f
__constant__ float LOG_P[9] = {7.0376836292e-2f,  -1.1514610310e-1f, 1.1676998740e-1f,
                         -1.2420140846e-1f, 1.4249322787e-1f,  -1.6668057665e-1f,
                         2.0000714765e-1f,  -2.4999993993e-1f, 3.3333331174e-1f};
#define LN2_LOW -2.12194440e-4f
#define LN2_HIGH 0.693359375f
// Cephes sinf and cosf (cephes/single/sinf.c) on [-pi/4, pi/4], in a^2.
__constant__ float SIN_P[3] = {-1.9515295891e-4f, 8.3321608736e-3f, -1.6666654611e-1f};
__constant__ float COS_P[3] = {2.443315711809948e-5f, -1.388731625493765e-3f,
                         4.166664568298827e-2f};
// The 1/2 of ln(1 + x) = x - x^2/2 + ... and of cos a = 1 - a^2/2 + ...
#define TAYLOR_HALF 0.5f
// 1/sqrt by Newton's step y (3/2 - (v/2) y^2) from the bit-level guess
// (Lomont, "Fast inverse square root", 2003): three steps suffice.
#define RSQRT_MAGIC 0x5F3759DFu
#define RSQRT_STEPS 3
#define NEWTON_HALF 0.5f
#define NEWTON_THREE_HALVES 1.5f
// Box-Muller's radius sqrt(-2 ln u) (Box and Muller, 1958).
#define RADIUS_LOG_FACTOR (-2.0f)

__device__ uint4 philox(unsigned long long pair, unsigned long long draw,
                       unsigned long long seed) {
    unsigned int c0 = (unsigned int)pair, c1 = (unsigned int)(pair >> WORD_BITS);
    unsigned int c2 = (unsigned int)draw, c3 = (unsigned int)(draw >> WORD_BITS);
    unsigned int k0 = (unsigned int)seed, k1 = (unsigned int)(seed >> WORD_BITS);
    for (int round = 0; round < PHILOX_ROUNDS; ++round) {
        unsigned int n0 = __umulhi(PHILOX_M1, c2) ^ c1 ^ k0;
        unsigned int n2 = __umulhi(PHILOX_M0, c0) ^ c3 ^ k1;
        c1 = PHILOX_M1 * c2;
        c3 = PHILOX_M0 * c0;
        c0 = n0;
        c2 = n2;
        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

// ln u for u in (0, 1], Cephes' logf without its range checks.
__device__ float log_unit(float u) {
    unsigned int bits = __float_as_uint(u);
    int e = (int)(bits >> MANTISSA_BITS) - EXPONENT_OFFSET;
    float m = __uint_as_float((bits & MANTISSA_MASK) | HALF_EXPONENT);
    float x;
    if (m < SQRT_HALF) {
        e -= 1;
        x = m + m - 1.0f;
    } else {
        x = m - 1.0f;
    }
    float z = x * x;
    float y = LOG_P[0] * x + LOG_P[1];
    y = y * x + LOG_P[2];
    y = y * x + LOG_P[3];
    y = y * x + LOG_P[4];
    y = y * x + LOG_P[5];
    y = y * x + LOG_P[6];
    y = y * x + LOG_P[7];
    y = y * x + LOG_P[8];
    y = y * x * z;
    float fe = (float)e;
    y = y + LN2_LOW * fe;
    y = y - TAYLOR_HALF * z;
    x = x + y;
    return x + LN2_HIGH * fe;
}

// sqrt v for v >= 0, v times its reciprocal root by Newton's method.
__device__ float root(float v) {
    float y = __uint_as_float(RSQRT_MAGIC - (__float_as_uint(v) >> 1));
    float h = NEWTON_HALF * v;
    for (int step = 0; step < RSQRT_STEPS; ++step) {
        y = y * (NEWTON_THREE_HALVES - h * y * y);
    }
    return v * y;
}

// One standard complex normal, each quadrature N(0, 1), from two words.
__device__ float2 normal(unsigned int x, unsigned int y) {
    float u = (float)((x >> UNIT_SHIFT) + 1u) * UNIT_STEP;
    float r = root(RADIUS_LOG_FACTOR * log_unit(u));
    int t = (int)(y >> UNIT_SHIFT);
    int shifted = t + HALF_QUADRANT;
    int quadrant = (shifted >> QUADRANT_SHIFT) & QUADRANT_MASK;
    int q = t - ((shifted >> QUADRANT_SHIFT) << QUADRANT_SHIFT);
    float a = (float)q * ANGLE_STEP;
    float z = a * a;
    float s = SIN_P[0] * z + SIN_P[1];
    s = s * z + SIN_P[2];
    s = s * z * a + a;
    float c = COS_P[0] * z + COS_P[1];
    c = c * z + COS_P[2];
    c = c * z * z;
    c = c - TAYLOR_HALF * z;
    c = c + 1.0f;
    if (quadrant == 0) {
        return make_float2(r * c, r * s);
    } else if (quadrant == 1) {
        return make_float2(r * -s, r * c);
    } else if (quadrant == 2) {
        return make_float2(r * -c, r * -s);
    } else {
        return make_float2(r * s, r * -c);
    }
}

// A[i] += scales[i / size] * n_i for the field's count elements, one thread
// per pair of elements: Philox's four words make two normals.
extern "C" __global__ void add_noise(
    {{FP2_TYPE}}* A,
    const {{FP_TYPE}}* scales,
    const unsigned long long count,
    const unsigned long long size,
    const unsigned long long seed,
    const unsigned long long draw
) {
    unsigned long long pair =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long first = 2 * pair;
    if (first >= count) {
        return;  // the last block's spare threads
    }
    uint4 w = philox(pair, draw, seed);
    float2 n = normal(w.x, w.y);
    {{FP_TYPE}} scale = scales[first / size];
    A[first].x = A[first].x + scale * ({{FP_TYPE}})n.x;
    A[first].y = A[first].y + scale * ({{FP_TYPE}})n.y;
    if (first + 1 < count) {
        n = normal(w.z, w.w);
        scale = scales[(first + 1) / size];
        A[first + 1].x = A[first + 1].x + scale * ({{FP_TYPE}})n.x;
        A[first + 1].y = A[first + 1].y + scale * ({{FP_TYPE}})n.y;
    }
}
