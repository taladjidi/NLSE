// Elementwise parts of the 1D, 2D and 3D split step and RK4 step, complex64
// stored as float2. Compiled at run time by step.cpp (MTLDevice
// newLibraryWithSource), nl_step, rk4_stage and their coupled twins once per
// POTENTIAL and NONLOCAL, with GRID_MEDIUM on a run's first grid medium; the model is
// kernels/cl_source/kernels.cl's.
#include <metal_stdlib>
using namespace metal;
// nlse_turn, nlse_change and nlse_rotate: CMakeLists.txt inlines mlx_source/rotation.metal here.
#include "rotation.metal"
// loss_series.h, the loss of a step, inlined the same way; DEVICE is empty in Metal.
#define DEVICE
#include "loss_series.h"

// Largest |u| = |2*alpha*dz| the loss series is used at; past it the step
// is frozen. A propagation stays under a quarter of it (LOSS_PER_STEP_LIMIT in
// solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1
// NLSE_MAX_APPLICATIONS, applications per pass, comes from step.cpp's compile.
#define FLOATS_PER_COMPLEX 2u  // a complex64 is two float32
// The increment, IFFT(M FFT(A)), a field's size: a split step's first pass after its
// linear step adds it to A where its params' add is 1; an RK4 stage reads L(a_in) in it.
#define INCREMENT_SLOT 11
// A coupled pair's second potential grids, step.cpp's REAL_V2_SLOT and COMPLEX_V2_SLOT.
#define REAL_V2_SLOT 12
#define COMPLEX_V2_SLOT 13
// A grid medium's maps, step.cpp's MEDIUM_FIRST_SLOT on, and its MediumParams: alpha, g and
// inv_isat of a member or of a pair's first component, its second's, then g12 and g21.
#define MEDIUM_FIRST_SLOT 14
#define MEDIUM_SLOT 22
#define MEDIUM_TERMS 8u
#define MEDIUM_SECOND 3u  // a pair's second component's first term
#define MEDIUM_G12 6u
#define MEDIUM_G21 7u

constant int POTENTIAL [[function_constant(0)]];  // 0 none, 1 real, 2 complex
constant bool REAL_V = POTENTIAL == 1;
constant bool COMPLEX_V = POTENTIAL == 2;
// The interaction reads |A|^2 smoothed by the non-local response (smoothed),
// not the field's own.
constant bool NONLOCAL [[function_constant(1)]];
// The interaction reads its medium terms from maps where MediumParams.bound says so.
constant bool GRID_MEDIUM [[function_constant(2)]];
// Set where a pass applies no loss: it takes no lengths, or every alpha is 0 and no
// map holds one. The loss branch, never taken, costs 9% of a line_pass at 1024x1024
// (M3 Max).
constant bool LOSSLESS_SET [[function_constant(LOSSLESS_CONSTANT)]];
constant bool LOSSLESS = is_function_constant_defined(LOSSLESS_SET) ? LOSSLESS_SET : false;

struct NlParams {
    float dz[NLSE_MAX_APPLICATIONS];  // lengths, applied in order
    uint count;      // applications, 1 or 2
    uint size;       // grid points of one member
    uint v_stride;  // the potential's points per member: size, or 0 where one grid is shared
    uint inner;   // points along the contiguous, first transformed axis
    uint padded;  // floats a line of the smoothed buffer holds
    uint add;     // 1: A += increment first
};

struct SmoothParams {
    uint inner;   // points along the contiguous axis
    uint padded;  // floats a line of the smoothed buffer holds
    uint rows;    // lines of one member: its points / inner
    uint response_cols;  // response values a line reads: step.cpp's response_cols
    uint add;     // 1: intensity writes A + increment to the field first
};

struct GridParams {
    float scale;  // 1 / N, or 1 where the grid carries it
    uint size;  // grid points of one member
};

struct Rk4Params {
    float h;        // the step, signed
    uint stage;     // 1 to 4
    uint size;      // grid points of one member
    uint v_stride;  // as NlParams', or CoupledParams' in rk4_stage_coupled
    uint v2_stride; // CoupledParams' in rk4_stage_coupled
    uint inner;     // as NlParams'
    uint padded;    // as NlParams'
};

// What a coupled application does: a non-local one that rotates first is two
// passes, the smoothing between, as its interaction reads the rotated field.
#define NLSE_COUPLED_INTERACT 1u
#define NLSE_COUPLED_ROTATE 2u
// A coupled pair's members, 2q and 2q + 1: its two components.
#define PAIR 2u
// Drive terms a coupled pass adds: NLSE_METAL_DRIVE_TERMS in nlse_metal.h.
#define DRIVE_TERMS 2u

struct CoupledParams {
    float dz[NLSE_MAX_APPLICATIONS];  // lengths, applied in order
    uint count;     // applications, 1 or 2
    uint before;    // bit k: application k rotates first (a before[] length), else last
    uint parts;     // NLSE_COUPLED_INTERACT | NLSE_COUPLED_ROTATE: what each application does
    uint size;      // grid points of one member
    uint v_stride;  // a pair's first potential grid past the last pair's: size, or 0 where shared
    uint v2_stride; // its second's, the same way
    uint inner;     // as NlParams'
    uint padded;    // as NlParams'
    uint drive;     // bit k: add the drive after application k; 0 none
    uint drive_stride;  // a pair's drive grids past the last pair's: DRIVE_TERMS size, or 0 where shared
    uint add;       // 1: A += increment first
    packed_float2 rate[DRIVE_TERMS];  // each drive term's rate, 0 for none
};

struct MediumParams {
    uint bound;                 // bit t: term t is its map's, else the members (coupling) row's
    uint stride[MEDIUM_TERMS];  // term t's values a row (member or pair) past the last's: size, or 0 where shared
};

// Term t at point x of row r: its map's value where bound, else the row's.
inline float medium_term(device const float* map, constant MediumParams& mp, uint t, uint r, uint x, float own) {
    return ((mp.bound >> t) & 1u) != 0u ? map[r * mp.stride[t] + x] : own;
}

// A members row (alpha, g, inv_isat) with the medium's terms first to first + 2 at point x of row r.
inline packed_float3 medium_row(packed_float3 m, device const float* alpha, device const float* g,
                                device const float* inv_isat, constant MediumParams& mp, uint first, uint r,
                                uint x) {
    return packed_float3(medium_term(alpha, mp, first, r, x, m.x), medium_term(g, mp, first + 1u, r, x, m.y),
                         medium_term(inv_isat, mp, first + 2u, r, x, m.z));
}

// a + pending, turned as A <- A exp(i dz (g I P + Re V)), I = |A|^2 or its smoothing, times the
// loss's and Im V's decay: pending, a change A has yet to take (0 for none), the turn's and the
// solved loss's are summed before the one add near |A|.
// alpha, g and inv_isat are the member's, or the point's under GRID_MEDIUM.
inline float2 apply(float2 a, float2 pending, float intensity, float dz, float v_re, float v_im, float alpha,
                    float g, float inv_isat) {
    float sat = 1.0f / (1.0f + intensity * inv_isat);
    float P = sat;
    float decay = 1.0f;
    float d = 0.0f;
    if (!LOSSLESS && alpha != 0.0f) {  // a lossless member, or point, skips the loss model
        float u = 2.0f * alpha * dz;
        const bool solved = u <= (float)NLSE_LOSS_SOLVED_LIMIT && u >= -(float)NLSE_LOSS_SOLVED_LIMIT;
        P = solved ? nlse_loss_saturation(sat, u) : sat;
        // sqrt(1 - x) rounds with a bias near 1: the solved step adds d = sqrt(1 - x) - 1 times the rotated
        // field instead, d small and the one rounding near |A| the final add.
        d = solved ? nlse_loss_root(P * u) : 0.0f;
        decay = solved ? 1.0f : exp(-alpha * sat * dz);
    }
    float phase = dz * (g * intensity * P + v_re);
    if (COMPLEX_V) {
        decay *= exp(-dz * v_im);
    }
    const float2 now = a + pending;
    const float2 turned = nlse_change(now, phase);
    return decay * (a + (pending + (turned + d * (now + turned))));
}

// gid.y is the member: its parameters, its potential row (v_stride 0 where shared) and its field.
kernel void nl_step(device float2* field [[buffer(0)]],
                    device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                    device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                    constant NlParams& p [[buffer(2)]],
                    device const packed_float3* members [[buffer(4)]],
                    device const float* smoothed [[buffer(5), function_constant(NONLOCAL)]],
                    device const float2* increment [[buffer(INCREMENT_SLOT)]],
                    device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                    device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                    device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                    constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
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
    float2 a = p.add != 0u ? field[i] + increment[i] : field[i];
    packed_float3 m = members[gid.y];  // alpha, g, inv_isat
    if (GRID_MEDIUM) {
        m = medium_row(m, alpha_map, g_map, isat_map, mp, 0u, gid.y, gid.x);
    }
    // a non-local pass has one application: its smoothing is of the field it reads
    const uint row = gid.y * (p.size / p.inner) + gid.x / p.inner;
    for (uint k = 0; k < p.count; ++k) {
        const float intensity = NONLOCAL ? smoothed[row * p.padded + gid.x % p.inner] : a.x * a.x + a.y * a.y;
        a = apply(a, float2(0.0f), intensity, p.dz[k], v_re, v_im, m.x, m.y, m.z);
    }
    field[i] = a;
}

// The fma written out: left to the compiler, the products cost a fused column pass 16% more.
inline float2 cmul(float2 u, float2 v) {
    return float2(fma(u.x, v.x, -(u.y * v.y)), fma(u.x, v.y, u.y * v.x));
}

// S[y, x] <- S[y, x] * (rows[y] + offsets[x]) * columns[x]: the separable P - 1 on the
// spectrum S, rows and offsets carrying the unnormalized inverse transform's 1/N.
// shape is (nx * nz, ny): in 3D a column is an (x, z) plane. gid.z is the member, its factors the
// (gid.z mod factors)-th: 1 for every member, PAIR for each of a pair.
kernel void propagator_mul(device float2* spectrum [[buffer(0)]],
                           device const float2* rows [[buffer(1)]],
                           device const float2* columns [[buffer(2)]],
                           constant uint2& shape [[buffer(3)]],
                           device const float2* offsets [[buffer(4)]],
                           constant uint& factors [[buffer(5)]],
                           uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.x || gid.y >= shape.y) {
        return;
    }
    uint i = (gid.z * shape.y + gid.y) * shape.x + gid.x;
    const uint own = gid.z % factors;
    const uint x = own * shape.x + gid.x;
    spectrum[i] = cmul(cmul(spectrum[i], rows[own * shape.y + gid.y] + offsets[x]), columns[x]);
}

// grid[y, x] <- ny (rows[y] + offsets[x]) columns[x]: the separable P - 1 as the full grid VkFFT's
// convolution reads, natural order (every axis one upload). The ny undoes the 1/ny its
// fused inverse along y, the last axis, always applies (vkFFT_RadixShuffle.h,
// convolutionStep), whatever normalize.
kernel void propagator_outer(device float2* grid [[buffer(0)]],
                             device const float2* rows [[buffer(1)]],
                             device const float2* columns [[buffer(2)]],
                             constant uint2& shape [[buffer(3)]],
                             device const float2* offsets [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.x || gid.y >= shape.y) {
        return;
    }
    grid[gid.y * shape.x + gid.x] = float(shape.y) * cmul(rows[gid.y] + offsets[gid.x], columns[gid.x]);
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

// smoothed[row, x] <- |field[row, x]|^2, rows padded for VkFFT's in-place R2C; with
// p.add, field <- field + increment first. gid.y runs over every member's rows.
kernel void intensity(device float2* field [[buffer(0)]],
                      device float* smoothed [[buffer(1)]],
                      constant SmoothParams& p [[buffer(2)]],
                      device const float2* increment [[buffer(INCREMENT_SLOT)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.inner) {
        return;
    }
    const uint i = gid.y * p.inner + gid.x;
    const float2 a = p.add != 0u ? field[i] + increment[i] : field[i];
    if (p.add != 0u) {
        field[i] = a;
    }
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

// Stage p.stage's slope k at point i of state a: its sum and the next argument.
inline void rk4_advance(device float2* field, device float2* state, device float2* stage_in, device float2* sum,
                        uint i, float2 a, float2 k, constant Rk4Params& p) {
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

// The slope N(a) = (i g I sat - alpha sat + i V) a, sat = 1 / (1 + I inv_isat): I is intensity, |a|^2 or
// its smoothing, and medium (alpha, g, inv_isat).
inline float2 kerr_slope(float2 a, float intensity, float v_re, float v_im, packed_float3 medium) {
    const float sat = 1.0f / (1.0f + intensity * medium.z);
    return cmul(float2(-medium.x * sat - v_im, medium.y * intensity * sat + v_re), a);
}

// One RK4 stage, increment holding lin = L(a_in): k = lin + (i g I sat - alpha sat + i V) a_in,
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
                      device const float2* increment [[buffer(INCREMENT_SLOT)]],
                      device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                      device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                      device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                      constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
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
    packed_float3 m = members[gid.y];  // alpha, g, inv_isat
    if (GRID_MEDIUM) {
        m = medium_row(m, alpha_map, g_map, isat_map, mp, 0u, gid.y, gid.x);
    }
    const uint row = gid.y * (p.size / p.inner) + gid.x / p.inner;
    const float intensity = NONLOCAL ? smoothed[row * p.padded + gid.x % p.inner] : a_in.x * a_in.x + a_in.y * a_in.y;
    const float2 k = increment[i] + kerr_slope(a_in, intensity, v_re, v_im, m);
    rk4_advance(field, state, stage_in, sum, i, a, k, p);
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

// A coupled pair's potentials, (Re V, Im V) each: v of the first's grids, v2 of the second's.
inline void pair_potential(device const float* real_v, device const float2* complex_v, device const float* real_v2,
                           device const float2* complex_v2, uint v, uint v2, thread float2& v1_out,
                           thread float2& v2_out) {
    v1_out = float2(0.0f);
    v2_out = float2(0.0f);
    if (REAL_V) {
        v1_out.x = real_v[v];
        v2_out.x = real_v2[v2];
    } else if (COMPLEX_V) {
        v1_out = complex_v[v];
        v2_out = complex_v2[v2];
    }
}

// The intensity member m reads at point x: |a|^2, or its smoothing.
inline float pair_intensity(device const float* smoothed, float2 a, uint m, uint x, uint size, uint inner,
                            uint padded) {
    return NONLOCAL ? smoothed[(m * (size / inner) + x / inner) * padded + x % inner] : a.x * a.x + a.y * a.y;
}

// a * exp(rate), rate = (log of the decay, phase).
inline float2 cexp_mul(float2 a, float2 rate) {
    return exp(rate.x) * nlse_rotate(a, rate.y);
}

// A pair's Rabi rotation, t = nlse_turn of its angle: a_c <- a_c + (t.x a_c - i t.y a_x).
inline void rotate_pair(thread float2& a1, thread float2& a2, float2 t) {
    const float2 b1 = a1;
    a1 += float2(fma(a1.x, t.x, t.y * a2.y), fma(a1.y, t.x, -(t.y * a2.x)));
    a2 += float2(fma(a2.x, t.x, t.y * b1.y), fma(a2.y, t.x, -(t.y * b1.x)));
}

// The pair gid.y at point gid.x: members 2q and 2q + 1, the two components, each
// with its members row (alpha, g, inv_isat) and coupling row (g_x, omega_half).
// Each application interacts and rotates, rotating first where its before bit is set.
kernel void coupled_step(device float2* field [[buffer(0)]],
                         device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                         constant CoupledParams& p [[buffer(2)]],
                         device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                         device const packed_float3* members [[buffer(4)]],
                         device const float* smoothed [[buffer(5), function_constant(NONLOCAL)]],
                         device const float2* coupling [[buffer(9)]],
                         device const float2* drive [[buffer(10)]],
                         device const float2* increment [[buffer(INCREMENT_SLOT)]],
                         device const float* real_v2 [[buffer(REAL_V2_SLOT), function_constant(REAL_V)]],
                         device const float2* complex_v2 [[buffer(COMPLEX_V2_SLOT), function_constant(COMPLEX_V)]],
                         device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                         device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                         device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                         device const float* alpha2_map [[buffer(MEDIUM_FIRST_SLOT + 3), function_constant(GRID_MEDIUM)]],
                         device const float* g2_map [[buffer(MEDIUM_FIRST_SLOT + 4), function_constant(GRID_MEDIUM)]],
                         device const float* isat2_map [[buffer(MEDIUM_FIRST_SLOT + 5), function_constant(GRID_MEDIUM)]],
                         device const float* g12_map [[buffer(MEDIUM_FIRST_SLOT + 6), function_constant(GRID_MEDIUM)]],
                         device const float* g21_map [[buffer(MEDIUM_FIRST_SLOT + 7), function_constant(GRID_MEDIUM)]],
                         constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.size) {
        return;
    }
    const uint m1 = PAIR * gid.y;
    const uint m2 = m1 + 1u;
    const uint i1 = m1 * p.size + gid.x;
    float2 v1;
    float2 v2;
    pair_potential(real_v, complex_v, real_v2, complex_v2, gid.y * p.v_stride + gid.x, gid.y * p.v2_stride + gid.x, v1,
                   v2);
    packed_float3 q1 = members[m1];
    packed_float3 q2 = members[m2];
    float g12 = coupling[m1].x;
    float g21 = coupling[m2].x;
    if (GRID_MEDIUM) {
        q1 = medium_row(q1, alpha_map, g_map, isat_map, mp, 0u, gid.y, gid.x);
        q2 = medium_row(q2, alpha2_map, g2_map, isat2_map, mp, MEDIUM_SECOND, gid.y, gid.x);
        g12 = medium_term(g12_map, mp, MEDIUM_G12, gid.y, gid.x, g12);
        g21 = medium_term(g21_map, mp, MEDIUM_G21, gid.y, gid.x, g21);
    }
    const float omega_half = coupling[m1].y;
    const uint i2 = i1 + p.size;
    float2 a1 = p.add != 0u ? field[i1] + increment[i1] : field[i1];
    float2 a2 = p.add != 0u ? field[i2] + increment[i2] : field[i2];
    // a non-local pass has one application: its smoothing is of the field it reads
    for (uint k = 0; k < p.count; ++k) {
        const float dz = p.dz[k];
        const float2 turn = nlse_turn(omega_half * dz);
        const bool rotate = (p.parts & NLSE_COUPLED_ROTATE) != 0u;
        const bool first = ((p.before >> k) & 1u) != 0u;
        if (rotate && first) {
            rotate_pair(a1, a2, turn);
        }
        if ((p.parts & NLSE_COUPLED_INTERACT) != 0u) {
            float i_1 = pair_intensity(smoothed, a1, m1, gid.x, p.size, p.inner, p.padded);
            float i_2 = pair_intensity(smoothed, a2, m2, gid.x, p.size, p.inner, p.padded);
            float sat = 1.0f / (1.0f + i_1 * q1.z + i_2 * q2.z);
            float2 alpha = float2(q1.x, q2.x);
            const float2 u = 2.0f * dz * alpha;
            // a loss at least and none past the limit; else frozen, exact without loss
            const bool solved = any(u != 0.0f) && all(u <= (float)NLSE_LOSS_SOLVED_LIMIT)
                && all(u >= -(float)NLSE_LOSS_SOLVED_LIMIT);
            if (solved) {
                sat = nlse_pair_saturation(sat, i_1 * q1.z, i_2 * q2.z, u.x, u.y);
                const float2 v = sat * u;
                i_1 *= nlse_mean_decay(v.x);
                i_2 *= nlse_mean_decay(v.y);
                a1 = fma(a1, float2(nlse_half_decay(v.x)), a1);
                a2 = fma(a2, float2(nlse_half_decay(v.y)), a2);
                alpha = float2(0.0f);
            }
            a1 = cexp_mul(a1, dz * float2(-alpha.x * sat - v1.y, (q1.y * i_1 + g12 * i_2) * sat + v1.x));
            a2 = cexp_mul(a2, dz * float2(-alpha.y * sat - v2.y, (q2.y * i_2 + g21 * i_1) * sat + v2.x));
        }
        if (rotate && !first) {
            rotate_pair(a1, a2, turn);
        }
        if (((p.drive >> k) & 1u) != 0u) {
            for (uint t = 0; t < DRIVE_TERMS; ++t) {
                if (any(p.rate[t] != 0.0f)) {
                    a2 += cmul(float2(p.rate[t]), drive[gid.y * p.drive_stride + t * p.size + gid.x]);
                }
            }
        }
    }
    field[i1] = a1;
    field[i2] = a2;
}

// rk4_stage for a coupled pair, as coupled_step reads it: each slope adds the
// pair's interaction and the Rabi term -i omega_half a_x.
kernel void rk4_stage_coupled(device float2* field [[buffer(0)]],
                              device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                              constant Rk4Params& p [[buffer(2)]],
                              device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                              device const packed_float3* members [[buffer(4)]],
                              device const float* smoothed [[buffer(5), function_constant(NONLOCAL)]],
                              device float2* state [[buffer(6)]],
                              device float2* stage_in [[buffer(7)]],
                              device float2* sum [[buffer(8)]],
                              device const float2* coupling [[buffer(9)]],
                              device const float2* increment [[buffer(INCREMENT_SLOT)]],
                              device const float* real_v2 [[buffer(REAL_V2_SLOT), function_constant(REAL_V)]],
                              device const float2* complex_v2 [[buffer(COMPLEX_V2_SLOT), function_constant(COMPLEX_V)]],
                              device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                              device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                              device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                              device const float* alpha2_map [[buffer(MEDIUM_FIRST_SLOT + 3), function_constant(GRID_MEDIUM)]],
                              device const float* g2_map [[buffer(MEDIUM_FIRST_SLOT + 4), function_constant(GRID_MEDIUM)]],
                              device const float* isat2_map [[buffer(MEDIUM_FIRST_SLOT + 5), function_constant(GRID_MEDIUM)]],
                              device const float* g12_map [[buffer(MEDIUM_FIRST_SLOT + 6), function_constant(GRID_MEDIUM)]],
                              device const float* g21_map [[buffer(MEDIUM_FIRST_SLOT + 7), function_constant(GRID_MEDIUM)]],
                              constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.size) {
        return;
    }
    const uint m1 = PAIR * gid.y;
    const uint m2 = m1 + 1u;
    const uint i1 = m1 * p.size + gid.x;
    const uint i2 = i1 + p.size;
    float2 v1;
    float2 v2;
    pair_potential(real_v, complex_v, real_v2, complex_v2, gid.y * p.v_stride + gid.x, gid.y * p.v2_stride + gid.x, v1,
                   v2);
    packed_float3 q1 = members[m1];
    packed_float3 q2 = members[m2];
    float g12 = coupling[m1].x;
    float g21 = coupling[m2].x;
    if (GRID_MEDIUM) {
        q1 = medium_row(q1, alpha_map, g_map, isat_map, mp, 0u, gid.y, gid.x);
        q2 = medium_row(q2, alpha2_map, g2_map, isat2_map, mp, MEDIUM_SECOND, gid.y, gid.x);
        g12 = medium_term(g12_map, mp, MEDIUM_G12, gid.y, gid.x, g12);
        g21 = medium_term(g21_map, mp, MEDIUM_G21, gid.y, gid.x, g21);
    }
    const float omega_half = coupling[m1].y;
    const float2 a1 = state[i1];
    const float2 a2 = state[i2];
    const float2 in1 = p.stage == 1 ? a1 : stage_in[i1];
    const float2 in2 = p.stage == 1 ? a2 : stage_in[i2];
    const float i_1 = pair_intensity(smoothed, in1, m1, gid.x, p.size, p.inner, p.padded);
    const float i_2 = pair_intensity(smoothed, in2, m2, gid.x, p.size, p.inner, p.padded);
    const float sat = 1.0f / (1.0f + i_1 * q1.z + i_2 * q2.z);
    const float2 k1 = increment[i1] + cmul(float2(-q1.x * sat - v1.y, (q1.y * i_1 + g12 * i_2) * sat + v1.x), in1) +
                      omega_half * float2(in2.y, -in2.x);
    const float2 k2 = increment[i2] + cmul(float2(-q2.x * sat - v2.y, (q2.y * i_2 + g21 * i_1) * sat + v2.x), in2) +
                      omega_half * float2(in1.y, -in1.x);
    rk4_advance(field, state, stage_in, sum, i1, a1, k1, p);
    rk4_advance(field, state, stage_in, sum, i2, a2, k2, p);
}

// propagator_grid_mul for a coupled run: a pair's odd member by grid2.
kernel void propagator_grid_pair_mul(device float2* field [[buffer(0)]],
                                     device const float2* grid [[buffer(1)]],
                                     constant GridParams& p [[buffer(2)]],
                                     device const float2* grid2 [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.size) {
        return;
    }
    const uint i = gid.y * p.size + gid.x;
    field[i] = cmul(field[i], gid.y % PAIR != 0u ? grid2[gid.x] : grid[gid.x]) * p.scale;
}

// chi_medium.h's words in Metal, as templating.chi_source(np.complex64, "Metal")
// defines them (tests/backends/test_kernel_templating.py checks); CMakeLists.txt
// inlines the header in place of the #include, its types complex64's.
#define GLOBAL device
#define LOCAL threadgroup
#define PRIVATE thread
#define DEVICE
#define LID int
#define SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define INDEX long
#define PEAK_BITS(v) as_type<uint>(v)
#define CHI_GROUP 256
#define CHI_SMALLEST 1.1754943508222875e-38f
#include "chi_medium.h"

struct ChiParams {
    float dz[NLSE_MAX_APPLICATIONS];  // lengths, applied in order
    uint count;           // applications, 1 or 2
    uint size;            // grid points of one member
    uint potential_size;  // points the potential repeats over: size, or every member's
    uint total;           // every member's points
    int potential;        // chi_medium.h's potential_kind: NLSE_METAL_POTENTIAL_*
    int points;           // nodes of a table
    int batched;          // 1: member m reads table m
    float offset;         // the node coordinate of |A|^2 = 1
    float step;           // ln |A|^2 between nodes
    uint add;             // 1: A += increment first
};

// Every member's points through their chi table, each application in turn, in
// groups of a power of two up to CHI_GROUP: item 0 of each raises *peak by the
// bits of the largest |A|^2 the group read, NaN winning.
kernel void chi_step(device float2* field [[buffer(0)]],
                     device const float* potential [[buffer(1)]],
                     constant ChiParams& p [[buffer(2)]],
                     device const float2* table [[buffer(3)]],
                     device const float2* below [[buffer(4)]],
                     device atomic_uint* peak [[buffer(5)]],
                     device const float2* increment [[buffer(INCREMENT_SLOT)]],
                     uint i [[thread_position_in_grid]],
                     uint lid [[thread_position_in_threadgroup]],
                     uint local_size [[threads_per_threadgroup]]) {
    threadgroup float shared[CHI_GROUP];
    float largest = 0.0f;
    if (p.add != 0u && i < p.total) {  // chi_group's item i reads and writes element i alone
        field[i] = field[i] + increment[i];
    }
    for (uint k = 0; k < p.count; ++k) {
        const float read = chi_group(field, field, potential, table, below, p.dz[k], p.offset, p.step,
                                     p.potential, p.potential_size, p.size, p.points, p.batched, p.total, i,
                                     lid, local_size, shared);
        largest = PEAK_BITS(read) > PEAK_BITS(largest) ? read : largest;
        SYNC();  // every item has read shared[0] before the next application writes it
    }
    if (lid == 0) {
        atomic_fetch_max_explicit(peak, PEAK_BITS(largest), memory_order_relaxed);
    }
}

// field <- field + increment: a linear step's increment no nonlinear pass follows to add.
kernel void increment_add(device float2* field [[buffer(0)]],
                          constant uint& points [[buffer(2)]],
                          device const float2* increment [[buffer(INCREMENT_SLOT)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid < points) {
        field[gid] = field[gid] + increment[gid];
    }
}

// The Hankel transform of a radial grid, out = T in with T the dense symmetric N x N matrix
// (NLSE/solvers/nlse_radial.py hankel_matrix), as a GEMM on simdgroup_float8x8: a group computes
// TM output nodes by TJ real columns, the columns the rows' floats (a complex row two: re, im).
// The columns' tile is staged in threadgroup memory from registers loaded a tile ahead; T's is
// staged too, or read straight from device memory (DIRECT_T, where T fits the cache). SK
// simdgroups each sum a contiguous range of K's tiles and reduce through the staging memory.
// The classes' timings and why each is shaped as it is: docs/optimization-log.md, NLSE_radial.
constant bool HANKEL_REAL [[function_constant(3)]];     // rows of floats (a smoothing's), else complex64
constant bool HANKEL_FORWARD [[function_constant(4)]];  // s on the load, the multiplier on the output; else 1 / s
constant bool HANKEL_ALIGNED [[function_constant(5)]];  // nodes % the class's align (step.cpp): vector loads, no node guards
#define HANKEL_PAD 4  // floats a staged row is padded by, off the banks of the next
#define HANKEL_SIMD 32       // threads a simdgroup
#define HANKEL_FRAG 8        // side of a simdgroup_float8x8
#define HANKEL_UNIT_NODES 2  // nodes of a row hankel_unit loads
#define HANKEL_T_COLUMNS 4   // T's columns hankel_t4 loads

struct HankelParams {  // matches step.cpp
    uint nodes;
    uint rows;        // rows of the input: members, or a smoothing's intensity rows
    uint in_stride;   // floats between the input's rows
    uint out_stride;  // floats between the output's rows
    float factor;     // the forward's multiplier's factor: the GRID propagator's grid_scale
};

// Two nodes from k of row r, s applied on a forward: re, im, re, im (complex) or v, v (real).
inline float4 hankel_unit(device const float* in, device const float* scale, constant HankelParams& p, uint r,
                          uint k) {
    float4 v = float4(0.0f);
    if (r < p.rows) {
        device const float* src = in + (long)r * p.in_stride + (HANKEL_REAL ? k : FLOATS_PER_COMPLEX * k);
        if (HANKEL_ALIGNED) {
            v = HANKEL_REAL ? float4(*(device const float2*)src, 0.0f, 0.0f) : *(device const float4*)src;
        } else if (HANKEL_REAL) {
            v.x = k < p.nodes ? src[0] : 0.0f;
            v.y = k + 1 < p.nodes ? src[1] : 0.0f;
        } else {
            v.xy = k < p.nodes ? float2(src[0], src[1]) : float2(0.0f);
            v.zw = k + 1 < p.nodes ? float2(src[2], src[3]) : float2(0.0f);
        }
        if (HANKEL_FORWARD) {
            const float s0 = k < p.nodes ? scale[k] : 0.0f;
            const float s1 = k + 1 < p.nodes ? scale[k + 1] : 0.0f;
            v = HANKEL_REAL ? float4(v.x * s0, v.y * s1, 0.0f, 0.0f) : float4(v.xy * s0, v.zw * s1);
        }
    }
    return v;
}

// Four of T's columns from k of row n.
inline float4 hankel_t4(device const float* T, constant HankelParams& p, uint n, uint k) {
    device const float* src = T + (long)n * p.nodes + k;
    if (HANKEL_ALIGNED) {
        return *(device const float4*)src;
    } else {
        float4 v = float4(0.0f);
        for (uint c = 0; c < HANKEL_T_COLUMNS; ++c) {
            v[c] = n < p.nodes && k + c < p.nodes ? src[c] : 0.0f;
        }
        return v;
    }
}

// The lane's element of an 8 x 8 fragment, row and first column (MLX steel's BaseMMAFrag,
// mlx/backend/metal/kernels/steel/gemm/mma.h): lanes hold two adjacent elements of a row.
inline short2 hankel_frag(uint lane) {
    const short quad = lane / 4;
    return short2((quad & 4) + (lane / 2) % 4, (quad & 2) * 2 + (lane % 2) * 2);
}

template <int TM, int TJ, int BK, int WM, int WJ, int SK, bool DIRECT_T>
kernel void hankel_gemm(device const float* in [[buffer(0)]],
                        device const float* T [[buffer(1)]],
                        device const float* scale [[buffer(2)]],
                        device const float* multiplier [[buffer(3)]],
                        device float* out [[buffer(4)]],
                        constant HankelParams& p [[buffer(5)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr int SLICE = HANKEL_SIMD * WM * WJ;  // threads of a K slice
    constexpr int FM = TM / (HANKEL_FRAG * WM);   // fragments a simdgroup, along nodes and columns
    constexpr int FJ = TJ / (HANKEL_FRAG * WJ);
    constexpr int TS = BK + HANKEL_PAD;
    constexpr int BS = TJ + HANKEL_PAD;
    constexpr int UNITS_A_ROW = BK / HANKEL_UNIT_NODES;
    constexpr int STAGE = (DIRECT_T ? 0 : TM * TS) + BK * BS;  // a slice's tiles
    constexpr int REDUCE = (SK - 1) * TM * TJ;
    constexpr int PER = (UNITS_A_ROW * TJ + SLICE - 1) / SLICE;  // units a thread loads, real rows the most
    constexpr int TUNITS = TM * BK / HANKEL_T_COLUMNS;
    constexpr int PERT = DIRECT_T ? 1 : (TUNITS + SLICE - 1) / SLICE;
    threadgroup float smem[SK * STAGE > REDUCE ? SK * STAGE : REDUCE];
    const int sk = SK > 1 ? sg / (WM * WJ) : 0;
    const int sm = (sg % (WM * WJ)) / WJ, sj = sg % WJ;
    const int lt = tid - sk * SLICE;  // the thread's index in its slice
    threadgroup float* Ts = smem + sk * STAGE;
    threadgroup float* Bs = Ts + (DIRECT_T ? 0 : TM * TS);
    const int columns_a_row = HANKEL_REAL ? 1 : FLOATS_PER_COMPLEX;
    const int units = UNITS_A_ROW * TJ / columns_a_row;
    const uint n0 = group.x * TM, j0 = group.y * TJ;
    const uint first = j0 / columns_a_row;  // the group's first row
    // Slice sk sums K's tiles [sk tiles_a_slice, (sk + 1) tiles_a_slice), contiguous: slices
    // interleaving K alias with T's oscillation, each summing a large part the others cancel
    // (docs/optimization-log.md, NLSE_radial). Past the nodes, the guarded loads read zeros.
    const uint tiles_a_slice = ((p.nodes + BK - 1) / BK + SK - 1) / SK;
    const uint k_begin = sk * tiles_a_slice * BK;
    const short2 frag = hankel_frag(lane);
    float2 acc[FM][FJ];
    for (int i = 0; i < FM; ++i) {
        for (int j = 0; j < FJ; ++j) {
            acc[i][j] = float2(0.0f);
        }
    }
    float4 pre[PER];
    float4 tpre[PERT];
    for (int q = 0; q < PER; ++q) {
        const int e = lt + q * SLICE;
        pre[q] = e < units
                     ? hankel_unit(in, scale, p, first + e / UNITS_A_ROW, k_begin + HANKEL_UNIT_NODES * (e % UNITS_A_ROW))
                     : float4(0.0f);
    }
    for (int q = 0; q < PERT && !DIRECT_T; ++q) {
        const int e = lt + q * SLICE;
        tpre[q] = e < TUNITS
                      ? hankel_t4(T, p, n0 + e / (BK / HANKEL_T_COLUMNS), k_begin + HANKEL_T_COLUMNS * (e % (BK / HANKEL_T_COLUMNS)))
                      : float4(0.0f);
    }
    for (uint t = 0; t < tiles_a_slice; ++t) {  // as many in every slice: the barriers are the group's
        const uint k0 = k_begin + t * BK;
        for (int q = 0; q < PER; ++q) {
            const int e = lt + q * SLICE;
            if (e < units) {
                const int c = e / UNITS_A_ROW, m = HANKEL_UNIT_NODES * (e % UNITS_A_ROW);
                if (HANKEL_REAL) {
                    Bs[m * BS + c] = pre[q].x;
                    Bs[(m + 1) * BS + c] = pre[q].y;
                } else {
                    *(threadgroup float2*)(Bs + m * BS + FLOATS_PER_COMPLEX * c) = pre[q].xy;
                    *(threadgroup float2*)(Bs + (m + 1) * BS + FLOATS_PER_COMPLEX * c) = pre[q].zw;
                }
            }
        }
        for (int q = 0; q < PERT && !DIRECT_T; ++q) {
            const int e = lt + q * SLICE;
            if (e < TUNITS) {
                *(threadgroup float4*)(Ts + (e / (BK / HANKEL_T_COLUMNS)) * TS +
                                       HANKEL_T_COLUMNS * (e % (BK / HANKEL_T_COLUMNS))) = tpre[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles_a_slice) {  // the next tile, in flight while this one multiplies
            for (int q = 0; q < PER; ++q) {
                const int e = lt + q * SLICE;
                pre[q] = e < units ? hankel_unit(in, scale, p, first + e / UNITS_A_ROW,
                                                 k0 + BK + HANKEL_UNIT_NODES * (e % UNITS_A_ROW))
                                   : float4(0.0f);
            }
            for (int q = 0; q < PERT && !DIRECT_T; ++q) {
                const int e = lt + q * SLICE;
                tpre[q] = e < TUNITS ? hankel_t4(T, p, n0 + e / (BK / HANKEL_T_COLUMNS),
                                                 k0 + BK + HANKEL_T_COLUMNS * (e % (BK / HANKEL_T_COLUMNS)))
                                     : float4(0.0f);
            }
        }
        for (int kk = 0; kk < BK; kk += HANKEL_FRAG) {
            float2 a[FM], b[FJ];
            for (int i = 0; i < FM; ++i) {
                const int row = (sm * FM + i) * HANKEL_FRAG + frag.x;
                if (!DIRECT_T) {
                    a[i] = *(threadgroup const float2*)(Ts + row * TS + kk + frag.y);
                } else if (HANKEL_ALIGNED) {
                    a[i] = *(device const float2*)(T + (long)(n0 + row) * p.nodes + k0 + kk + frag.y);
                } else {
                    const uint n = n0 + row, k = k0 + kk + frag.y;
                    device const float* src = T + (long)n * p.nodes + k;
                    a[i] = float2(n < p.nodes && k < p.nodes ? src[0] : 0.0f,
                                  n < p.nodes && k + 1 < p.nodes ? src[1] : 0.0f);
                }
            }
            for (int j = 0; j < FJ; ++j) {
                b[j] = *(threadgroup const float2*)(Bs + (kk + frag.x) * BS + (sj * FJ + j) * HANKEL_FRAG + frag.y);
            }
            for (int i = 0; i < FM; ++i) {
                for (int j = 0; j < FJ; ++j) {
                    simdgroup_float8x8 am, bm, cm;
                    reinterpret_cast<thread float2&>(am.thread_elements()) = a[i];
                    reinterpret_cast<thread float2&>(bm.thread_elements()) = b[j];
                    reinterpret_cast<thread float2&>(cm.thread_elements()) = acc[i][j];
                    simdgroup_multiply_accumulate(cm, am, bm, cm);
                    acc[i][j] = reinterpret_cast<thread float2&>(cm.thread_elements());
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (SK > 1) {  // the slices' sums into the first's, through the staging memory
        for (int i = 0; i < FM && sk > 0; ++i) {
            for (int j = 0; j < FJ; ++j) {
                *(threadgroup float2*)(smem + (sk - 1) * TM * TJ + ((sm * FM + i) * HANKEL_FRAG + frag.x) * TJ +
                                       (sj * FJ + j) * HANKEL_FRAG + frag.y) = acc[i][j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk > 0) {
            return;
        }
        for (int q = 0; q < SK - 1; ++q) {
            for (int i = 0; i < FM; ++i) {
                for (int j = 0; j < FJ; ++j) {
                    acc[i][j] += *(threadgroup const float2*)(smem + q * TM * TJ +
                                                              ((sm * FM + i) * HANKEL_FRAG + frag.x) * TJ +
                                                              (sj * FJ + j) * HANKEL_FRAG + frag.y);
                }
            }
        }
    }
    for (int i = 0; i < FM; ++i) {
        const uint n = n0 + (sm * FM + i) * HANKEL_FRAG + frag.x;
        for (int j = 0; j < FJ && n < p.nodes; ++j) {
            const uint column = j0 + (sj * FJ + j) * HANKEL_FRAG + frag.y;  // even: a complex row's re, or a real row
            float2 c = acc[i][j];
            if (HANKEL_REAL) {
                c *= HANKEL_FORWARD ? multiplier[n] : 1.0f / scale[n];
                for (uint e = 0; e < HANKEL_UNIT_NODES && column + e < p.rows; ++e) {
                    out[(long)(column + e) * p.out_stride + n] = c[e];
                }
            } else if (column / FLOATS_PER_COMPLEX < p.rows) {
                if (HANKEL_FORWARD) {
                    const float2 w = p.factor * ((device const float2*)multiplier)[n];
                    c = float2(w.x * c.x - w.y * c.y, w.x * c.y + w.y * c.x);
                } else {
                    c /= scale[n];
                }
                *(device float2*)(out + (long)(column / FLOATS_PER_COMPLEX) * p.out_stride + FLOATS_PER_COMPLEX * n) = c;
            }
        }
    }
}

// The tile classes step.cpp picks among by columns and nodes (HANKEL_CLASSES there).
template [[host_name("hankel_gemm_narrow")]] kernel void hankel_gemm<16, 8, 32, 2, 1, 4, true>(
    device const float*, device const float*, device const float*, device const float*, device float*,
    constant HankelParams&, uint2, uint, uint, uint);
template [[host_name("hankel_gemm_mid")]] kernel void hankel_gemm<32, 32, 32, 4, 1, 2, true>(
    device const float*, device const float*, device const float*, device const float*, device float*,
    constant HankelParams&, uint2, uint, uint, uint);
template [[host_name("hankel_gemm_mid_staged")]] kernel void hankel_gemm<64, 32, 32, 4, 1, 2, false>(
    device const float*, device const float*, device const float*, device const float*, device float*,
    constant HankelParams&, uint2, uint, uint, uint);
template [[host_name("hankel_gemm_wide")]] kernel void hankel_gemm<32, 32, 16, 2, 2, 1, false>(
    device const float*, device const float*, device const float*, device const float*, device float*,
    constant HankelParams&, uint2, uint, uint, uint);

// The fused passes of a plane's linear step: CMakeLists.txt inlines fused_axis.metal here.
#include "fused_axis.metal"
