// Elementwise parts of the lossless Kerr Lie step, complex64 stored as float2.
// Compiled at run time by step.cpp (MTLDevice newLibraryWithSource).
#include <metal_stdlib>
using namespace metal;

struct NlParams {
    float dz;        // step length (solver units)
    float g;         // interaction strength, the solver's _g
    float inv_isat;  // 1 / the solver's _Isat_conv
    uint size;       // number of grid points
};

// A <- A * exp(i dz (g |A|^2 / (1 + |A|^2 / Isat) + V)): the package's
// _nl_factor_lossless with a real potential V (already V * k / 2).
kernel void nl_lossless_v(device float2* field [[buffer(0)]],
                          device const float* potential [[buffer(1)]],
                          constant NlParams& p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.size) {
        return;
    }
    float2 a = field[i];
    float intensity = a.x * a.x + a.y * a.y;
    float phase = p.dz * (p.g * intensity / (1.0f + intensity * p.inv_isat) + potential[i]);
    float c;
    float s = sincos(phase, c);
    field[i] = float2(a.x * c - a.y * s, a.x * s + a.y * c);
}

// The same without a potential.
kernel void nl_lossless(device float2* field [[buffer(0)]],
                        device const float* potential [[buffer(1)]],
                        constant NlParams& p [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.size) {
        return;
    }
    float2 a = field[i];
    float intensity = a.x * a.x + a.y * a.y;
    float phase = p.dz * (p.g * intensity / (1.0f + intensity * p.inv_isat));
    float c;
    float s = sincos(phase, c);
    field[i] = float2(a.x * c - a.y * s, a.x * s + a.y * c);
}

inline float2 cmul(float2 u, float2 v) {
    return float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
}

// A[y, x] <- A[y, x] * rows[y] * columns[x]: the separable propagator, the rows
// carrying the unnormalized inverse transform's 1/N. shape is (nx, ny).
kernel void propagator_mul(device float2* field [[buffer(0)]],
                           device const float2* rows [[buffer(1)]],
                           device const float2* columns [[buffer(2)]],
                           constant uint2& shape [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.x || gid.y >= shape.y) {
        return;
    }
    uint i = gid.y * shape.x + gid.x;
    field[i] = cmul(cmul(field[i], rows[gid.y]), columns[gid.x]);
}
