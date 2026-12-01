// The noise of native/cpu/noise.cpp, bit for bit: Philox4x32-10 (Salmon et
// al., SC'11) and Box-Muller of + and * only. A multiply-add would round
// differently, so contraction is off and the program is built without
// -cl-mad-enable (NLSE/kernels/cl.py, _compile_noise). The constants' sources
// are in noise.cpp.
#pragma OPENCL FP_CONTRACT OFF

#define PHILOX_M0 0xD2511F53u
#define PHILOX_M1 0xCD9E8D57u
#define PHILOX_W0 0x9E3779B9u
#define PHILOX_W1 0xBB67AE85u
#define PHILOX_ROUNDS 10
#define UNIT_SHIFT 8
#define UNIT_STEP 5.9604644775390625e-8f
#define HALF_QUADRANT 0x200000
#define QUADRANT_SHIFT 22
#define ANGLE_STEP 3.7450702e-07f
#define SQRT_HALF 0.707106781186547524f
#define LN2_LOW -2.12194440e-4f
#define LN2_HIGH 0.693359375f
#define RSQRT_MAGIC 0x5F3759DFu
#define RSQRT_STEPS 3

uint4 philox(ulong pair, ulong draw, ulong seed) {
    uint c0 = (uint)pair, c1 = (uint)(pair >> 32);
    uint c2 = (uint)draw, c3 = (uint)(draw >> 32);
    uint k0 = (uint)seed, k1 = (uint)(seed >> 32);
    for (int round = 0; round < PHILOX_ROUNDS; ++round) {
        uint n0 = mul_hi(PHILOX_M1, c2) ^ c1 ^ k0;
        uint n2 = mul_hi(PHILOX_M0, c0) ^ c3 ^ k1;
        c1 = PHILOX_M1 * c2;
        c3 = PHILOX_M0 * c0;
        c0 = n0;
        c2 = n2;
        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }
    return (uint4)(c0, c1, c2, c3);
}

// ln u for u in (0, 1], Cephes' logf without its range checks.
float log_unit(float u) {
    uint bits = as_uint(u);
    int e = (int)(bits >> 23) - 126;
    float m = as_float((bits & 0x7FFFFFu) | 0x3F000000u);
    float x;
    if (m < SQRT_HALF) {
        e -= 1;
        x = m + m - 1.0f;
    } else {
        x = m - 1.0f;
    }
    float z = x * x;
    float y = 7.0376836292e-2f * x + -1.1514610310e-1f;
    y = y * x + 1.1676998740e-1f;
    y = y * x + -1.2420140846e-1f;
    y = y * x + 1.4249322787e-1f;
    y = y * x + -1.6668057665e-1f;
    y = y * x + 2.0000714765e-1f;
    y = y * x + -2.4999993993e-1f;
    y = y * x + 3.3333331174e-1f;
    y = y * x * z;
    float fe = (float)e;
    y = y + LN2_LOW * fe;
    y = y - 0.5f * z;
    x = x + y;
    return x + LN2_HIGH * fe;
}

// sqrt v for v >= 0, v times its reciprocal root by Newton's method.
float root(float v) {
    float y = as_float(RSQRT_MAGIC - (as_uint(v) >> 1));
    float h = 0.5f * v;
    for (int step = 0; step < RSQRT_STEPS; ++step) {
        y = y * (1.5f - h * y * y);
    }
    return v * y;
}

// One standard complex normal, each quadrature N(0, 1), from two words.
float2 normal(uint x, uint y) {
    float u = (float)((x >> UNIT_SHIFT) + 1u) * UNIT_STEP;
    float r = root(-2.0f * log_unit(u));
    int t = (int)(y >> UNIT_SHIFT);
    int shifted = t + HALF_QUADRANT;
    int quadrant = (shifted >> QUADRANT_SHIFT) & 3;
    int q = t - ((shifted >> QUADRANT_SHIFT) << QUADRANT_SHIFT);
    float a = (float)q * ANGLE_STEP;
    float z = a * a;
    float s = -1.9515295891e-4f * z + 8.3321608736e-3f;
    s = s * z + -1.6666654611e-1f;
    s = s * z * a + a;
    float c = 2.443315711809948e-5f * z + -1.388731625493765e-3f;
    c = c * z + 4.166664568298827e-2f;
    c = c * z * z;
    c = c - 0.5f * z;
    c = c + 1.0f;
    if (quadrant == 0) {
        return (float2)(r * c, r * s);
    } else if (quadrant == 1) {
        return (float2)(r * -s, r * c);
    } else if (quadrant == 2) {
        return (float2)(r * -c, r * -s);
    } else {
        return (float2)(r * s, r * -c);
    }
}

// A[i] += scales[i / size] * n_i for the field's count elements, one work
// item per pair of elements: Philox's four words make two normals.
__kernel void add_noise(
    __global {{FP2_TYPE}}* A,
    __global const {{FP_TYPE}}* scales,
    const ulong count,
    const ulong size,
    const ulong seed,
    const ulong draw
) {
    ulong pair = get_global_id(0);
    uint4 w = philox(pair, draw, seed);
    ulong first = 2 * pair;
    float2 n = normal(w.x, w.y);
    {{FP_TYPE}} scale = scales[first / size];
    A[first] += ({{FP2_TYPE}})(scale * ({{FP_TYPE}})n.x, scale * ({{FP_TYPE}})n.y);
    if (first + 1 < count) {
        n = normal(w.z, w.w);
        scale = scales[(first + 1) / size];
        A[first + 1] += ({{FP2_TYPE}})(scale * ({{FP_TYPE}})n.x, scale * ({{FP_TYPE}})n.y);
    }
}
