// Elementwise parts of the 1D, 2D and 3D split step and RK4 step, complex64
// stored as float2. Compiled at run time by step.cpp (MTLDevice
// newLibraryWithSource), nl_step and rk4_stage once per POTENTIAL and NONLOCAL;
// the model is kernels/cl_source/kernels.cl's.
#include <metal_stdlib>
using namespace metal;

// Largest |u| = |2*alpha*dz| the loss iteration is used at; past it the step
// is frozen. A propagation stays under a quarter of it (LOSS_PER_STEP_LIMIT in
// solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1
// NLSE_MAX_APPLICATIONS, applications per pass, comes from step.cpp's compile.
#define FLOATS_PER_COMPLEX 2u  // a complex64 is two float32

constant int POTENTIAL [[function_constant(0)]];  // 0 none, 1 real, 2 complex
constant bool REAL_V = POTENTIAL == 1;
constant bool COMPLEX_V = POTENTIAL == 2;
// The interaction reads |A|^2 smoothed by the non-local response (smoothed),
// not the field's own.
constant bool NONLOCAL [[function_constant(1)]];

struct NlParams {
    float dz[NLSE_MAX_APPLICATIONS];  // lengths, applied in order
    uint count;      // applications, 1 or 2
    uint size;       // grid points of one member
    uint v_stride;  // the potential's points per member: size, or 0 where one grid is shared
    uint inner;   // points along the contiguous, first transformed axis
    uint padded;  // floats a line of the smoothed buffer holds
};

struct SmoothParams {
    uint inner;   // points along the contiguous axis
    uint padded;  // floats a line of the smoothed buffer holds
    uint rows;    // lines of one member: its points / inner
    uint response_cols;  // response values a line reads: step.cpp's response_cols
};

struct GridParams {
    float scale;  // 1 / N, or 1 where the grid carries it
    uint size;  // grid points of one member
};

struct Rk4Params {
    float h;        // the step, signed
    uint stage;     // 1 to 4
    uint size;      // grid points of one member
    uint v_stride;  // as NlParams'
    uint inner;     // as NlParams'
    uint padded;    // as NlParams'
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

// A <- A exp(i dz (g I P + Re V)), I = |A|^2 or its smoothing, times the loss's and Im V's decay.
// alpha, g and inv_isat are the member's.
inline float2 apply(float2 a, float intensity, float dz, float v_re, float v_im, float alpha, float g,
                    float inv_isat) {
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
                    device const float* smoothed [[buffer(5), function_constant(NONLOCAL)]],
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
    // a non-local pass has one application: its smoothing is of the field it reads
    const uint row = gid.y * (p.size / p.inner) + gid.x / p.inner;
    for (uint k = 0; k < p.count; ++k) {
        const float intensity = NONLOCAL ? smoothed[row * p.padded + gid.x % p.inner] : a.x * a.x + a.y * a.y;
        a = apply(a, intensity, p.dz[k], v_re, v_im, m.x, m.y, m.z);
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

// smoothed[row, x] <- |field[row, x]|^2, rows padded for VkFFT's in-place R2C.
// gid.y runs over every member's rows.
kernel void intensity(device const float2* field [[buffer(0)]],
                      device float* smoothed [[buffer(1)]],
                      constant SmoothParams& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.inner) {
        return;
    }
    const float2 a = field[gid.y * p.inner + gid.x];
    smoothed[gid.y * p.padded + gid.x] = a.x * a.x + a.y * a.y;
}

// The spectrum times the response, real and shared by every member, carrying
// the inverse transform's 1/N: a line's half spectrum, or in a volume one
// value for the line's (y, x) bin. gid.y runs over every member's rows.
kernel void response_mul(device float2* spectrum [[buffer(0)]],
                         device const float* response [[buffer(1)]],
                         constant SmoothParams& p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint values = p.padded / FLOATS_PER_COMPLEX;  // complex values a line holds
    if (gid.x >= values) {
        return;
    }
    spectrum[gid.y * values + gid.x] *= response[(gid.y % p.rows) * p.response_cols + gid.x % p.response_cols];
}

// One RK4 stage, field holding lin = L(a_in): k = lin + (i g I sat - alpha sat + i V) a_in,
// I = |a_in|^2 or its smoothing, sat = 1 / (1 + I inv_isat). Stages 1-3 add k
// (1, 2, 2 times) to sum and write the next argument A + (h/2, h/2, h) k to
// stage_in and field; stage 4 writes A + h/6 (sum + k) to state and field.
// gid.y is the member, as in nl_step.
kernel void rk4_stage(device float2* field [[buffer(0)]],
                      device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                      constant Rk4Params& p [[buffer(2)]],
                      device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                      device const packed_float3* members [[buffer(4)]],
                      device const float* smoothed [[buffer(5), function_constant(NONLOCAL)]],
                      device float2* state [[buffer(6)]],
                      device float2* stage_in [[buffer(7)]],
                      device float2* sum [[buffer(8)]],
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
    const float2 a = state[i];
    const float2 a_in = p.stage == 1 ? a : stage_in[i];
    const packed_float3 m = members[gid.y];  // alpha, g, inv_isat
    const uint row = gid.y * (p.size / p.inner) + gid.x / p.inner;
    const float intensity = NONLOCAL ? smoothed[row * p.padded + gid.x % p.inner] : a_in.x * a_in.x + a_in.y * a_in.y;
    const float sat = 1.0f / (1.0f + intensity * m.z);
    const float2 k = field[i] + cmul(float2(-m.x * sat - v_im, m.y * intensity * sat + v_re), a_in);
    if (p.stage == 4) {
        const float2 out = a + (p.h / 6.0f) * (sum[i] + k);
        state[i] = out;
        field[i] = out;
    } else {
        sum[i] = p.stage == 1 ? k : sum[i] + 2.0f * k;
        const float2 next = a + (p.stage == 3 ? p.h : 0.5f * p.h) * k;
        stage_in[i] = next;
        field[i] = next;
    }
}

// state <- field: the RK4 state at a run's start. gid runs over every member's points.
kernel void rk4_load(device const float2* field [[buffer(0)]],
                     constant uint& points [[buffer(2)]],
                     device float2* state [[buffer(6)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < points) {
        state[gid] = field[gid];
    }
}
