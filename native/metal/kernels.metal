// Elementwise parts of the 1D, 2D and 3D split step and RK4 step, complex64
// stored as float2. Compiled at run time by step.cpp (MTLDevice
// newLibraryWithSource), nl_step, rk4_stage and their coupled twins once per
// POTENTIAL and NONLOCAL, with GRID_MEDIUM on a run's first grid medium; the model is
// kernels/cl_source/kernels.cl's.
#include <metal_stdlib>
using namespace metal;

// Largest |u| = |2*alpha*dz| the loss iteration is used at; past it the step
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
// alpha, g and inv_isat are the member's, or the point's under GRID_MEDIUM.
inline float2 apply(float2 a, float intensity, float dz, float v_re, float v_im, float alpha, float g,
                    float inv_isat) {
    float sat = 1.0f / (1.0f + intensity * inv_isat);
    float P = sat;
    float decay = 1.0f;
    if (alpha != 0.0f) {  // a lossless member, or point, skips the loss model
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
        a = apply(a, intensity, p.dz[k], v_re, v_im, m.x, m.y, m.z);
    }
    field[i] = a;
}

inline float2 cmul(float2 u, float2 v) {
    return float2(u.x * v.x - u.y * v.y, u.x * v.y + u.y * v.x);
}

// S[y, x] <- S[y, x] * (rows[y] + offsets[x]) * columns[x]: the separable P - 1 on the
// spectrum S, rows and offsets carrying the unnormalized inverse transform's 1/N.
// shape is (nx * nz, ny): in 3D a column is an (x, z) plane. gid.z is the member.
kernel void propagator_mul(device float2* spectrum [[buffer(0)]],
                           device const float2* rows [[buffer(1)]],
                           device const float2* columns [[buffer(2)]],
                           constant uint2& shape [[buffer(3)]],
                           device const float2* offsets [[buffer(4)]],
                           uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= shape.x || gid.y >= shape.y) {
        return;
    }
    uint i = (gid.z * shape.y + gid.y) * shape.x + gid.x;
    spectrum[i] = cmul(cmul(spectrum[i], rows[gid.y] + offsets[gid.x]), columns[gid.x]);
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
    } else {
        // the field is A already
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
    const float sat = 1.0f / (1.0f + intensity * m.z);
    const float2 k = increment[i] + cmul(float2(-m.x * sat - v_im, m.y * intensity * sat + v_re), a_in);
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
    float c;
    const float s = sincos(rate.y, c);
    return exp(rate.x) * float2(a.x * c - a.y * s, a.x * s + a.y * c);
}

// A pair's Rabi rotation, (c, s) the cos and sin of its angle: a_c <- c a_c - i s a_x.
inline void rotate_pair(thread float2& a1, thread float2& a2, float c, float s) {
    const float2 b1 = a1;
    a1 = c * a1 + s * float2(a2.y, -a2.x);
    a2 = c * a2 + s * float2(b1.y, -b1.x);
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
        float c;
        const float s = sincos(omega_half * dz, c);
        const bool rotate = (p.parts & NLSE_COUPLED_ROTATE) != 0u;
        const bool first = ((p.before >> k) & 1u) != 0u;
        if (rotate && first) {
            rotate_pair(a1, a2, c, s);
        } else {
            // rotated after the interaction
        }
        if ((p.parts & NLSE_COUPLED_INTERACT) != 0u) {
            const float i_1 = pair_intensity(smoothed, a1, m1, gid.x, p.size, p.inner, p.padded);
            const float i_2 = pair_intensity(smoothed, a2, m2, gid.x, p.size, p.inner, p.padded);
            const float sat = 1.0f / (1.0f + i_1 * q1.z + i_2 * q2.z);
            a1 = cexp_mul(a1, dz * float2(-q1.x * sat - v1.y, (q1.y * i_1 + g12 * i_2) * sat + v1.x));
            a2 = cexp_mul(a2, dz * float2(-q2.x * sat - v2.y, (q2.y * i_2 + g21 * i_1) * sat + v2.x));
        } else {
            // the rotation alone
        }
        if (rotate && !first) {
            rotate_pair(a1, a2, c, s);
        } else {
            // rotated before it
        }
        if (((p.drive >> k) & 1u) != 0u) {
            for (uint t = 0; t < DRIVE_TERMS; ++t) {
                if (any(p.rate[t] != 0.0f)) {
                    a2 += cmul(float2(p.rate[t]), drive[gid.y * p.drive_stride + t * p.size + gid.x]);
                } else {
                    // this term has no rate
                }
            }
        } else {
            // no drive after this application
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
    } else {
        // the field is A already, or i is past the grid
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
