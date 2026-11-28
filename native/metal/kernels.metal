// Elementwise parts of the 2D split step, complex64 stored as float2.
// Compiled at run time by step.cpp (MTLDevice newLibraryWithSource), nl_step
// once per POTENTIAL; the model is kernels/cl_source/kernels.cl's.
#include <metal_stdlib>
using namespace metal;

// Largest |u| = |2*alpha*dz| the loss iteration is used at; past it the step
// is frozen. A propagation stays under a quarter of it (LOSS_PER_STEP_LIMIT in
// solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1
#define NLSE_MAX_APPLICATIONS 2  // nonlinear applications per pass, as step.cpp

constant int POTENTIAL [[function_constant(0)]];  // 0 none, 1 real, 2 complex
constant bool REAL_V = POTENTIAL == 1;
constant bool COMPLEX_V = POTENTIAL == 2;

struct NlParams {
    float dz[NLSE_MAX_APPLICATIONS];  // lengths, applied in order
    float alpha;     // the solver's _alpha_half: 0 takes the lossless arithmetic
    float g;         // interaction strength, the solver's _g
    float inv_isat;  // 1 / the solver's _Isat_conv
    uint count;      // applications, 1 or 2
    uint size;       // number of grid points
};

struct GridParams {
    float scale;  // 1 / N, or 1 where the grid carries it
    uint size;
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
inline float2 apply(float2 a, float dz, float v_re, float v_im, constant NlParams& p) {
    float intensity = a.x * a.x + a.y * a.y;
    float sat = 1.0f / (1.0f + intensity * p.inv_isat);
    float P = sat;
    float decay = 1.0f;
    if (p.alpha != 0.0f) {  // uniform over the grid, as u is
        float u = 2.0f * p.alpha * dz;
        bool solved = u <= (float)NLSE_LOSS_SOLVED_LIMIT && u >= -(float)NLSE_LOSS_SOLVED_LIMIT;
        P = solved ? nlse_loss_factor(sat, u) : sat;
        decay = solved ? sqrt(max(1.0f - P * u, 0.0f)) : exp(-p.alpha * sat * dz);
    }
    float phase = dz * (p.g * intensity * P + v_re);
    if (COMPLEX_V) {
        decay *= exp(-dz * v_im);
    }
    float c;
    float s = sincos(phase, c);
    return decay * float2(a.x * c - a.y * s, a.x * s + a.y * c);
}

kernel void nl_step(device float2* field [[buffer(0)]],
                    device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                    device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                    constant NlParams& p [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.size) {
        return;
    }
    float v_re = 0.0f;
    float v_im = 0.0f;
    if (REAL_V) {
        v_re = real_v[i];
    } else if (COMPLEX_V) {
        v_re = complex_v[i].x;
        v_im = complex_v[i].y;
    }
    float2 a = field[i];
    for (uint k = 0; k < p.count; ++k) {
        a = apply(a, p.dz[k], v_re, v_im, p);
    }
    field[i] = a;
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

// A <- A * grid * scale: a propagator with a cross term, or one the solver
// did not build.
kernel void propagator_grid_mul(device float2* field [[buffer(0)]],
                                device const float2* grid [[buffer(1)]],
                                constant GridParams& p [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= p.size) {
        return;
    }
    field[i] = cmul(field[i], grid[i]) * p.scale;
}
