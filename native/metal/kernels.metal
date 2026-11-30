// Elementwise parts of the 1D, 2D and 3D split step, complex64 stored as float2.
// Compiled at run time by step.cpp (MTLDevice newLibraryWithSource), nl_step
// once per POTENTIAL; the model is kernels/cl_source/kernels.cl's.
#include <metal_stdlib>
using namespace metal;

// Largest |u| = |2*alpha*dz| the loss iteration is used at; past it the step
// is frozen. A propagation stays under a quarter of it (LOSS_PER_STEP_LIMIT in
// solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1
// NLSE_MAX_APPLICATIONS, applications per pass, comes from step.cpp's compile.

constant int POTENTIAL [[function_constant(0)]];  // 0 none, 1 real, 2 complex
constant bool REAL_V = POTENTIAL == 1;
constant bool COMPLEX_V = POTENTIAL == 2;

struct NlParams {
    float dz[NLSE_MAX_APPLICATIONS];  // lengths, applied in order
    uint count;      // applications, 1 or 2
    uint size;       // grid points of one member
    uint v_stride;  // the potential's points per member: size, or 0 where one grid is shared
};

struct GridParams {
    float scale;  // 1 / N, or 1 where the grid carries it
    uint size;  // grid points of one member
};

// The saturation P the interaction sees over a lossy step, u = 2*alpha*dz:
// kernels.cl's nlse_loss_factor, same bracket order.
inline float nlse_loss_factor(float sat, float u) {
    float P = sat;
    for (int pass = 0; pass < 3; ++pass) {
        float Pu = P * u;
        P = sat * (1.0f - Pu * P * (0.5f + Pu / 3.0f + Pu * Pu * 0.25f));
    }
    return P;
}

// A <- A exp(i dz (g |A|^2 P + Re V)) times the loss's and Im V's decay.
// alpha, g and inv_isat are the member's.
inline float2 apply(float2 a, float dz, float v_re, float v_im, float alpha, float g, float inv_isat) {
    float intensity = a.x * a.x + a.y * a.y;
    float sat = 1.0f / (1.0f + intensity * inv_isat);
    float P = sat;
    float decay = 1.0f;
    if (alpha != 0.0f) {  // uniform over the grid, as u is
        float u = 2.0f * alpha * dz;
        bool solved = u <= (float)NLSE_LOSS_SOLVED_LIMIT && u >= -(float)NLSE_LOSS_SOLVED_LIMIT;
        P = solved ? nlse_loss_factor(sat, u) : sat;
        decay = solved ? sqrt(max(1.0f - P * u, 0.0f)) : exp(-alpha * sat * dz);
    }
    float phase = dz * (g * intensity * P + v_re);
    if (COMPLEX_V) {
        decay *= exp(-dz * v_im);
    }
    float c;
    float s = sincos(phase, c);
    return decay * float2(a.x * c - a.y * s, a.x * s + a.y * c);
}

// gid.y is the member: its parameters, its potential row (v_stride 0 where shared) and its field.
kernel void nl_step(device float2* field [[buffer(0)]],
                    device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                    device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                    constant NlParams& p [[buffer(2)]],
                    device const packed_float3* members [[buffer(4)]],
                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.size) {
        return;
    }
    const uint v = gid.y * p.v_stride + gid.x;
    float v_re = 0.0f;
    float v_im = 0.0f;
    if (REAL_V) {
        v_re = real_v[v];
    } else if (COMPLEX_V) {
        v_re = complex_v[v].x;
        v_im = complex_v[v].y;
    }
    const uint i = gid.y * p.size + gid.x;
    float2 a = field[i];
    const packed_float3 m = members[gid.y];  // alpha, g, inv_isat
    for (uint k = 0; k < p.count; ++k) {
        a = apply(a, p.dz[k], v_re, v_im, m.x, m.y, m.z);
    }
    field[i] = a;
}

inline float2 cmul(float2 u, float2 v) {
    return float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
}

// A[y, x] <- A[y, x] * rows[y] * columns[x]: the separable propagator, the rows
// carrying the unnormalized inverse transform's 1/N. shape is (nx * nz, ny):
// in 3D a column is an (x, z) plane.
// gid.z is the member.
kernel void propagator_mul(device float2* field [[buffer(0)]],
                           device const float2* rows [[buffer(1)]],
                           device const float2* columns [[buffer(2)]],
                           constant uint2& shape [[buffer(3)]],
                           uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.x || gid.y >= shape.y) {
        return;
    }
    uint i = (gid.z * shape.y + gid.y) * shape.x + gid.x;
    field[i] = cmul(cmul(field[i], rows[gid.y]), columns[gid.x]);
}

// A <- A * grid * scale: a propagator with a cross term, or one the solver
// did not build.
kernel void propagator_grid_mul(device float2* field [[buffer(0)]],
                                device const float2* grid [[buffer(1)]],
                                constant GridParams& p [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.size) {
        return;
    }
    const uint i = gid.y * p.size + gid.x;
    field[i] = cmul(field[i], grid[gid.x]) * p.scale;
}
