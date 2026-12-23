// The linear step of a plane in two passes, each real space to real space in place: columns
// A += IFFTy((R - 1) FFTy A), then lines A += IFFTx((C - 1) FFTx A), whose last add takes the
// pending nonlinear lengths too. (1 + (R - 1)) (1 + (C - 1)) = R C, the whole propagator.
// RK4 and the non-local steps run in passes of the same transforms (rk4_pass, nonlocal_pass).
// CMakeLists.txt inlines this file at the end of kernels.metal.
//
// A thread holds E points, slot m of thread j point j + m AXIS_POINTS / E: both transforms are
// Stockham's, a first radix of 2 to E then E again to the axis' points, exchanging points through
// threadgroup memory between two stages; the multiply needs no exchange. E is 16, or 8 for a group
// whose columns fill that memory twice (AXIS_SPLIT), which exchanges the two parts in turn.
// The other AXIS_ macros come from step.cpp's compile (SHADER_MACROS).
#define FFT_FORWARD -1
#define FFT_INVERSE 1
#define UNROLL _Pragma("clang loop unroll(full)")

constant uint AXIS_POINTS [[function_constant(AXIS_POINTS_CONSTANT)]];   // the axis' points, a power of two
constant uint AXIS_COLUMNS [[function_constant(AXIS_COLUMNS_CONSTANT)]];  // columns a group transforms, column_pass'
constant uint LINE_LENGTHS [[function_constant(LINE_LENGTHS_CONSTANT)]];  // nonlinear lengths line_pass takes
constant uint RK4_STAGE [[function_constant(RK4_STAGE_CONSTANT)]];  // the stage an RK4 pass ends (rk4_pass)
constant uint PASS_END [[function_constant(PASS_END_CONSTANT)]];  // what else a non-local step's pass does: PASS_END_*
constant bool AXIS_SPLIT = AXIS_POINTS * AXIS_COLUMNS > AXIS_WHOLE_POINTS;

struct AxisParams {
    uint ny;
    uint nx;
    uint factors;  // factor vectors one after the other: 1 for every member, PAIR for each of a pair
    float scale;   // the factors' 1 / (ny nx) to the pass' own 1 / ny or 1 / nx: line_pass' in its factors
};

typedef thread float2* Slots;

template <int DIR> inline float2 turn_i(float2 v) { return DIR > 0 ? float2(-v.y, v.x) : float2(v.y, -v.x); }

template <int DIR> inline void dft4(Slots x, int a, int b, int c, int d) {
    const float2 s0 = x[a] + x[c], s1 = x[a] - x[c], s2 = x[b] + x[d], s3 = turn_i<DIR>(x[b] - x[d]);
    x[a] = s0 + s2;
    x[b] = s1 + s3;
    x[c] = s0 - s2;
    x[d] = s1 - s3;
}

inline void swap_slots(Slots x, int a, int b) {
    const float2 t = x[a];
    x[a] = x[b];
    x[b] = t;
}

// cos(pi / 4) and cos(pi / 8), the floats below in the forward transform and those above in the inverse:
// rounded to the nearest, both below, they take 1.2e-7 to 2.1e-7 more of the norm at every pass.
template <int DIR> constexpr float root_half() { return DIR > 0 ? 0x1.6a09e8p-1f : 0x1.6a09e6p-1f; }
template <int DIR> constexpr float cos_16th() { return DIR > 0 ? 0x1.d906bep-1f : 0x1.d906bcp-1f; }
constant float SIN_16TH = 0.38268343236508977f;  // sin(pi / 8)

// The discrete Fourier transform of R points in place, natural order both ways.
template <int R, int DIR> struct Dft;
template <int DIR> struct Dft<2, DIR> {
    static void run(Slots x) {
        const float2 a = x[0], b = x[1];
        x[0] = a + b;
        x[1] = a - b;
    }
};
template <int DIR> struct Dft<4, DIR> {
    static void run(Slots x) { dft4<DIR>(x, 0, 1, 2, 3); }
};
template <int DIR> struct Dft<8, DIR> {
    static void run(Slots x) {
        dft4<DIR>(x, 0, 2, 4, 6);
        dft4<DIR>(x, 1, 3, 5, 7);
        const float2 i3 = turn_i<DIR>(x[3]), i7 = turn_i<DIR>(x[7]);
        const float2 o0 = x[1], o1 = root_half<DIR>() * (x[3] + i3);
        const float2 o2 = turn_i<DIR>(x[5]), o3 = root_half<DIR>() * (i7 - x[7]);
        const float2 e0 = x[0], e1 = x[2], e2 = x[4], e3 = x[6];
        x[0] = e0 + o0;
        x[1] = e1 + o1;
        x[2] = e2 + o2;
        x[3] = e3 + o3;
        x[4] = e0 - o0;
        x[5] = e1 - o1;
        x[6] = e2 - o2;
        x[7] = e3 - o3;
    }
};
template <int DIR> struct Dft<16, DIR> {
    static void run(Slots x) {
        UNROLL for (int k = 0; k < 4; ++k) { dft4<DIR>(x, k, k + 4, k + 8, k + 12); }
        const float2 first = float2(cos_16th<DIR>(), DIR * SIN_16TH), third = float2(SIN_16TH, DIR * cos_16th<DIR>());
        x[5] = cmul(x[5], first);
        x[6] = root_half<DIR>() * (x[6] + turn_i<DIR>(x[6]));
        x[7] = cmul(x[7], third);
        x[9] = root_half<DIR>() * (x[9] + turn_i<DIR>(x[9]));
        x[10] = turn_i<DIR>(x[10]);
        x[11] = root_half<DIR>() * (turn_i<DIR>(x[11]) - x[11]);
        x[13] = cmul(x[13], third);
        x[14] = root_half<DIR>() * (turn_i<DIR>(x[14]) - x[14]);
        x[15] = cmul(x[15], -first);
        UNROLL for (int k = 0; k < 16; k += 4) { dft4<DIR>(x, k, k + 1, k + 2, k + 3); }
        // output k1 + 4 k2 sits in slot 4 k1 + k2
        swap_slots(x, 1, 4);
        swap_slots(x, 2, 8);
        swap_slots(x, 3, 12);
        swap_slots(x, 6, 9);
        swap_slots(x, 7, 13);
        swap_slots(x, 11, 14);
    }
};

// exp(DIR 2 pi i k / AXIS_POINTS) from step.cpp's table of the forward's.
template <int DIR> inline float2 axis_root(constant float2* table, uint k) {
    const float2 w = table[k];
    return float2(w.x, DIR > 0 ? -w.y : w.y);
}

// v[r] times root^(r step), r < R: from the table's step, 3 step and 8 step, three products deep at most.
// The powers' moduli stray from 1 by the entries' roundings, the same at each pass: 512 to 4096 points at
// E = 16 change the norm by up to 7.5e-8 a pass, where step and 4 step alone take up to 1.4e-7 of it.
template <int R, int DIR> inline void twiddle(Slots v, uint step, constant float2* table) {
    const float2 w1 = axis_root<DIR>(table, step), w3 = axis_root<DIR>(table, 3u * step);
    const float2 w4 = cmul(w3, w1), w8 = R > 8 ? axis_root<DIR>(table, 8u * step) : float2(0.0f);
    const float2 low[4] = {float2(1.0f, 0.0f), w1, cmul(w3, float2(w1.x, -w1.y)), w3};
    const float2 high[4] = {float2(1.0f, 0.0f), w4, w8, cmul(w8, w4)};
    UNROLL for (int r = 1; r < R; ++r) {
        const float2 w = r < 4 ? low[r] : r % 4 == 0 ? high[r / 4] : cmul(high[r / 4], low[r % 4]);
        v[r] = cmul(v[r], w);
    }
}

// Every slot of thread j to position to[m] of line c of width, and back in natural order; the real
// parts then the imaginary ones where the exchange is split.
template <int E>
inline void exchange(Slots x, thread const uint* to, uint j, uint c, uint width, threadgroup float2* shared) {
    const uint stride = AXIS_POINTS / E;
    if (E == AXIS_SPLIT_RADIX) {
        threadgroup float* part = (threadgroup float*)shared;
        UNROLL for (int p = 0; p < 2; ++p) {
            UNROLL for (int m = 0; m < E; ++m) { part[to[m] * width + c] = x[m][p]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (int m = 0; m < E; ++m) { x[m][p] = part[(j + m * stride) * width + c]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        UNROLL for (int m = 0; m < E; ++m) { shared[to[m] * width + c] = x[m]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int m = 0; m < E; ++m) { x[m] = shared[(j + m * stride) * width + c]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The first stage: E / R butterflies of R points, no twiddle, then an exchange.
template <int E, int R, int DIR>
inline void first_stage(Slots x, uint j, uint c, uint width, threadgroup float2* shared) {
    const int count = E / R;
    float2 y[E];
    uint to[E];
    UNROLL for (int b = 0; b < count; ++b) {
        float2 v[R];
        UNROLL for (int r = 0; r < R; ++r) { v[r] = x[b + r * count]; }
        Dft<R, DIR>::run(v);
        UNROLL for (int r = 0; r < R; ++r) {
            y[b * R + r] = v[r];
            to[b * R + r] = (j + b * (AXIS_POINTS / E)) * R + r;
        }
    }
    exchange<E>(y, to, j, c, width, shared);
    UNROLL for (int m = 0; m < E; ++m) { x[m] = y[m]; }
}

// A stage of one E-point butterfly, done points of the line combined before it; where it is the
// last, its outputs are the thread's own slots.
template <int E, int DIR>
inline void later_stage(Slots x, uint done, uint j, uint c, uint width, constant float2* table,
                        threadgroup float2* shared) {
    const uint stride = AXIS_POINTS / E;
    const uint k = j % done;
    twiddle<E, DIR>(x, k * (stride / done), table);
    Dft<E, DIR>::run(x);
    if (done < stride) {
        uint to[E];
        UNROLL for (int r = 0; r < E; ++r) { to[r] = (j - k) * E + k + r * done; }
        exchange<E>(x, to, j, c, width, shared);
    }
}

// The first radix of a line on E points a thread: what whole stages of E leave of it, 2 to E.
template <int E> constexpr uint first_radix(uint points) {
    return points <= E * E ? points / E : points <= E * E * E ? points / (E * E) : points / (E * E * E);
}

// Line c of width lines interleaved in shared, unnormalized, by its AXIS_POINTS / E threads j.
template <int E, int DIR>
inline void axis_fft(Slots x, uint j, uint c, uint width, constant float2* table, threadgroup float2* shared) {
    const uint first = first_radix<E>(AXIS_POINTS);
    if (first == 2u) {
        first_stage<E, 2, DIR>(x, j, c, width, shared);
    } else if (first == 4u) {
        first_stage<E, 4, DIR>(x, j, c, width, shared);
    } else if (first == 8u) {
        first_stage<E, 8, DIR>(x, j, c, width, shared);
    } else {
        first_stage<E, E, DIR>(x, j, c, width, shared);
    }
    later_stage<E, DIR>(x, first, j, c, width, table, shared);
    if (AXIS_POINTS > first * E) {
        later_stage<E, DIR>(x, first * E, j, c, width, table, shared);
    }
    if (AXIS_POINTS > first * E * E) {
        later_stage<E, DIR>(x, first * E * E, j, c, width, table, shared);
    }
}

// Thread j of line c of width lines a group: its slot m of E is the member's point
// first + (j + m AXIS_POINTS / E) step.
struct AxisPlace {
    uint j;
    uint c;
    uint width;
    uint first;
    uint step;
};

template <int E> inline uint slot_point(thread const AxisPlace& at, int m) {
    return at.first + (at.j + m * (AXIS_POINTS / E)) * at.step;
}

// x <- IFFT(scale factors FFT x) of a thread's slots, scale times the factors carrying 1 / AXIS_POINTS.
template <int E>
inline void axis_term(Slots x, thread const AxisPlace& at, constant float2* table, constant float2* factors,
                      float scale, threadgroup float2* shared) {
    axis_fft<E, FFT_FORWARD>(x, at.j, at.c, at.width, table, shared);
    UNROLL for (int m = 0; m < E; ++m) { x[m] = cmul(x[m], scale * factors[at.j + m * (AXIS_POINTS / E)]); }
    axis_fft<E, FFT_INVERSE>(x, at.j, at.c, at.width, table, shared);
}

// The place of a thread of group: AXIS_COLUMNS columns of rows row points apart, or a row where it is 0.
inline AxisPlace axis_place(uint thread_index, uint group, uint row) {
    const uint width = max(AXIS_COLUMNS, 1u), c = thread_index % width, j = thread_index / width;
    return AXIS_COLUMNS > 0u ? AxisPlace{j, c, width, group * width + c, row} : AxisPlace{j, 0u, 1u, group * row, 1u};
}

// column_pass on E points a thread.
template <int E>
inline void transform_column(device float2* field, thread const AxisPlace& at, constant float2* table,
                             constant float2* rows, float scale, threadgroup float2* shared) {
    float2 x[E], a[E];
    UNROLL for (int m = 0; m < E; ++m) {
        a[m] = field[slot_point<E>(at, m)];
        x[m] = a[m];
    }
    axis_term<E>(x, at, table, rows, scale, shared);
    UNROLL for (int m = 0; m < E; ++m) { field[slot_point<E>(at, m)] = a[m] + x[m]; }
}

// A += IFFTy((R - 1) FFTy A) of AXIS_COLUMNS columns a group: group.x counts them, group.y the members.
kernel void column_pass(device float2* field [[buffer(0)]],
                        constant float2* table [[buffer(AXIS_TWIDDLE_SLOT)]],
                        constant float2* rows [[buffer(AXIS_FACTOR_SLOT)]],
                        constant AxisParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                        threadgroup float2* shared [[threadgroup(0)]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        uint2 group [[threadgroup_position_in_grid]]) {
    const AxisPlace at = axis_place(thread_index, group.x, p.nx);
    field += group.y * p.ny * p.nx;
    rows += group.y % p.factors * p.ny;
    if (AXIS_SPLIT) {
        transform_column<AXIS_SPLIT_RADIX>(field, at, table, rows, p.scale, shared);
    } else {
        transform_column<AXIS_RADIX>(field, at, table, rows, p.scale, shared);
    }
}

// lines <- (C - 1) / nx, line_pass' factors, from the separable P - 1's columns and offsets: once a run,
// where the product in line_pass costs it 25% at 1024x1024 (M3 Max).
kernel void line_factors(device float2* lines [[buffer(0)]],
                         device const float2* columns [[buffer(AXIS_FACTOR_SLOT)]],
                         device const float2* offsets [[buffer(AXIS_OFFSETS_SLOT)]],
                         constant AxisParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                         uint k [[thread_position_in_grid]]) {
    lines[k] = p.scale * cmul(offsets[k], columns[k]);
}

// a + pending through nl's LINE_LENGTHS lengths in order, each reading the |A|^2 of the field it is
// given; medium is (alpha, g, inv_isat).
inline float2 interact(float2 a, float2 pending, constant NlParams& nl, float v_re, float v_im, packed_float3 medium) {
    UNROLL for (uint k = 0; k < LINE_LENGTHS; ++k) {
        const float2 now = a + pending;
        a = apply(a, pending, now.x * now.x + now.y * now.y, nl.dz[k], v_re, v_im, medium.x, medium.y, medium.z);
        pending = float2(0.0f);
    }
    return LINE_LENGTHS > 0u ? a : a + pending;
}

// A += IFFTx((C - 1) FFTx A) of one line a group, then LINE_LENGTHS nonlinear lengths as nl_step's,
// the first's change added to the linear one's before A: group.x is the line, group.y the member.
kernel void line_pass(device float2* field [[buffer(0)]],
                      device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                      constant NlParams& nl [[buffer(2)]],
                      device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                      device const packed_float3* members [[buffer(4)]],
                      constant float2* table [[buffer(AXIS_TWIDDLE_SLOT)]],
                      constant float2* factors [[buffer(AXIS_FACTOR_SLOT)]],
                      constant AxisParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                      device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                      device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                      device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                      constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
                      threadgroup float2* shared [[threadgroup(0)]],
                      uint j [[thread_index_in_threadgroup]],
                      uint2 group [[threadgroup_position_in_grid]]) {
    device float2* line = field + (group.y * p.ny + group.x) * p.nx;
    const uint stride = AXIS_POINTS / AXIS_RADIX;
    float2 x[AXIS_RADIX], a[AXIS_RADIX];
    UNROLL for (int m = 0; m < AXIS_RADIX; ++m) {
        a[m] = line[j + m * stride];
        x[m] = a[m];
    }
    axis_fft<AXIS_RADIX, FFT_FORWARD>(x, j, 0u, 1u, table, shared);
    factors += group.y % p.factors * p.nx;
    UNROLL for (int m = 0; m < AXIS_RADIX; ++m) { x[m] = cmul(x[m], factors[j + m * stride]); }
    axis_fft<AXIS_RADIX, FFT_INVERSE>(x, j, 0u, 1u, table, shared);
    const packed_float3 row = members[group.y];  // alpha, g, inv_isat: read once, ahead of the stores
    UNROLL for (int m = 0; m < AXIS_RADIX; ++m) {
        const uint i = j + m * stride;
        const uint point = group.x * p.nx + i;
        const uint v = group.y * nl.v_stride + point;
        float v_re = 0.0f;
        float v_im = 0.0f;
        if (REAL_V) {
            v_re = real_v[v];
        } else if (COMPLEX_V) {
            v_re = complex_v[v].x;
            v_im = complex_v[v].y;
        }
        packed_float3 medium = row;
        if (GRID_MEDIUM) {
            medium = medium_row(medium, alpha_map, g_map, isat_map, mp, 0u, group.y, point);
        }
        line[i] = interact(a[m], x[m], nl, v_re, v_im, medium);
    }
}

// What N reads of a member: nullptr for a map the run does not bind.
struct MemberMedium {
    device const float* real_v;
    device const float2* complex_v;
    packed_float3 row;  // the member's alpha, g and inv_isat, read once, ahead of the stores
    device const float* alpha;
    device const float* g;
    device const float* inv_isat;
    constant MediumParams* params;
    uint member;
    uint v_first;  // the member's first point in the potential
};

// What N reads of a point: V, and alpha, g and inv_isat.
struct PointMedium {
    float v_re;
    float v_im;
    packed_float3 row;
};

inline PointMedium medium_at(thread const MemberMedium& medium, uint point) {
    PointMedium at{0.0f, 0.0f, medium.row};
    if (REAL_V) {
        at.v_re = medium.real_v[medium.v_first + point];
    } else if (COMPLEX_V) {
        at.v_re = medium.complex_v[medium.v_first + point].x;
        at.v_im = medium.complex_v[medium.v_first + point].y;
    }
    if (GRID_MEDIUM) {
        at.row =
            medium_row(at.row, medium.alpha, medium.g, medium.inv_isat, *medium.params, 0u, medium.member, point);
    }
    return at;
}

// Classic RK4 of dA/dz = IFFTy(R FFTy A) + IFFTx(C FFTx A) + N(A) in passes of one axis each, the scheme of
// kernels/shared_source/fused_axis.h's rk4_pass. A pass ends stage RK4_STAGE with its axis' term L,
// k = open + L x, and opens the next with open = N(x) + L x. 0 only opens a run's first stage, RK4_LAST
// only ends its last: lines 0, then a step's columns 1, lines 2, columns 3, and lines 4 or RK4_LAST.

// A member's grids: the step's field, the stage's argument, the slopes' sum and the open slope.
struct Rk4Fields {
    device float2* field;
    device float2* argument;
    device float2* sum;
    device float2* open;
};

// N(x) at a member's point, on x's own intensity.
inline float2 medium_slope(float2 x, thread const MemberMedium& medium, uint point) {
    const PointMedium at = medium_at(medium, point);
    return kerr_slope(x, x.x * x.x + x.y * x.y, at.v_re, at.v_im, at.row);
}

// The argument of the stage the pass ends, or of the first: stage 2's from the sum, the first slope then.
inline float2 stage_argument(thread const Rk4Fields& f, uint i, float h) {
    if (RK4_STAGE < 2u) {
        return f.field[i];
    } else if (RK4_STAGE == 2u) {
        return f.field[i] + (0.5f * h) * f.sum[i];
    } else {
        return f.argument[i];
    }
}

// Takes the ended stage's slope k into the sum or the field: returns the next stage's argument.
inline float2 end_stage(thread const Rk4Fields& f, uint i, float2 k, float h) {
    const float2 a = f.field[i];
    float2 next;
    switch (RK4_STAGE) {
        case 1u:
            f.sum[i] = k;
            next = a + (0.5f * h) * k;
            break;
        case 2u:
            f.sum[i] += 2.0f * k;
            next = a + (0.5f * h) * k;
            f.argument[i] = next;
            break;
        case 3u:  // the field takes three slopes, stage 4 its own
            f.field[i] = a + (h / 6.0f) * (f.sum[i] + 2.0f * k);
            next = a + h * k;
            f.argument[i] = next;
            break;
        default:  // stage 4's, the step's result: the next step's first argument
            next = a + (h / 6.0f) * k;
            f.field[i] = next;
            break;
    }
    return next;
}

// An RK4 pass on E points a thread.
template <int E>
inline void rk4_pass(thread const Rk4Fields& f, thread const MemberMedium& medium, thread const AxisPlace& at, float h,
                     constant float2* table, constant float2* factors, threadgroup float2* shared) {
    float2 x[E], slope[E];
    UNROLL for (int m = 0; m < E; ++m) { x[m] = stage_argument(f, slot_point<E>(at, m), h); }
    if (RK4_STAGE > 0u) {
        axis_term<E>(x, at, table, factors, 1.0f, shared);
        UNROLL for (int m = 0; m < E; ++m) {
            const uint i = slot_point<E>(at, m);
            x[m] = end_stage(f, i, f.open[i] + x[m], h);
        }
    }
    if (RK4_STAGE != RK4_LAST) {
        UNROLL for (int m = 0; m < E; ++m) { slope[m] = medium_slope(x[m], medium, slot_point<E>(at, m)); }
        axis_term<E>(x, at, table, factors, 1.0f, shared);
        UNROLL for (int m = 0; m < E; ++m) { f.open[slot_point<E>(at, m)] = slope[m] + x[m]; }
    }
}

// Stages 1 and 3, of AXIS_COLUMNS columns a group: group.x counts them, group.y the members.
kernel void rk4_column(device float2* field [[buffer(0)]],
                       device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                       constant NlParams& nl [[buffer(2)]],
                       device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                       device const packed_float3* members [[buffer(4)]],
                       constant float2* table [[buffer(AXIS_TWIDDLE_SLOT)]],
                       constant float2* rows [[buffer(AXIS_FACTOR_SLOT)]],
                       constant AxisParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                       device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                       device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                       device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                       constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
                       device float2* argument [[buffer(RK4_PASS_SLOT)]],
                       device float2* sum [[buffer(RK4_PASS_SLOT + 1)]],
                       device float2* open [[buffer(RK4_PASS_SLOT + 2)]],
                       threadgroup float2* shared [[threadgroup(0)]],
                       uint thread_index [[thread_index_in_threadgroup]],
                       uint2 group [[threadgroup_position_in_grid]]) {
    const uint c = thread_index % AXIS_COLUMNS;
    const AxisPlace at{thread_index / AXIS_COLUMNS, c, AXIS_COLUMNS, group.x * AXIS_COLUMNS + c, p.nx};
    const uint size = p.ny * p.nx, start = group.y * size;
    const Rk4Fields f{field + start, argument + start, sum + start, open + start};
    // a map the run does not bind is an argument the pipeline does not have: never read
    const MemberMedium medium{REAL_V ? real_v : nullptr,
                              COMPLEX_V ? complex_v : nullptr,
                              members[group.y],
                              GRID_MEDIUM ? alpha_map : nullptr,
                              GRID_MEDIUM ? g_map : nullptr,
                              GRID_MEDIUM ? isat_map : nullptr,
                              GRID_MEDIUM ? &mp : nullptr,
                              group.y,
                              group.y * nl.v_stride};
    if (AXIS_SPLIT) {
        rk4_pass<AXIS_SPLIT_RADIX>(f, medium, at, nl.dz[0], table, rows, shared);
    } else {
        rk4_pass<AXIS_RADIX>(f, medium, at, nl.dz[0], table, rows, shared);
    }
}

// Stages 0, 2, 4 and RK4_LAST, of one line a group: group.x is the line, group.y the member.
kernel void rk4_line(device float2* field [[buffer(0)]],
                     device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                     constant NlParams& nl [[buffer(2)]],
                     device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                     device const packed_float3* members [[buffer(4)]],
                     constant float2* table [[buffer(AXIS_TWIDDLE_SLOT)]],
                     constant float2* columns [[buffer(AXIS_FACTOR_SLOT)]],
                     constant AxisParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                     device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                     device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                     device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                     constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
                     device float2* argument [[buffer(RK4_PASS_SLOT)]],
                     device float2* sum [[buffer(RK4_PASS_SLOT + 1)]],
                     device float2* open [[buffer(RK4_PASS_SLOT + 2)]],
                     threadgroup float2* shared [[threadgroup(0)]],
                     uint j [[thread_index_in_threadgroup]],
                     uint2 group [[threadgroup_position_in_grid]]) {
    const AxisPlace at{j, 0u, 1u, group.x * p.nx, 1u};
    const uint size = p.ny * p.nx, start = group.y * size;
    const Rk4Fields f{field + start, argument + start, sum + start, open + start};
    // a map the run does not bind is an argument the pipeline does not have: never read
    const MemberMedium medium{REAL_V ? real_v : nullptr,
                              COMPLEX_V ? complex_v : nullptr,
                              members[group.y],
                              GRID_MEDIUM ? alpha_map : nullptr,
                              GRID_MEDIUM ? g_map : nullptr,
                              GRID_MEDIUM ? isat_map : nullptr,
                              GRID_MEDIUM ? &mp : nullptr,
                              group.y,
                              group.y * nl.v_stride};
    rk4_pass<AXIS_RADIX>(f, medium, at, nl.dz[0], table, columns, shared);
}

// The non-local step in passes of one axis, the scheme of kernels/shared_source/fused_axis.h's smooth_pass and
// nonlocal_pass. The lengths between two linear sub-steps take one axis: intensity_pass ends the sub-step
// before them there and writes S, |A|^2 transformed along it; smooth_pass takes S along the other axis, the
// response between its two transforms; nonlocal_pass turns the field by S back in real space, then begins the
// sub-step after them. The next lengths take the other axis: a sub-step's two increments commute.

struct NonlocalParams {
    uint ny;
    uint nx;
    uint row;       // points between two rows of a member's S
    uint spectrum;  // points between two members' S
    float scale;    // the factors', as AxisParams'
};

// S <- the transform of |a|^2 along the pass' axis, points 0 to AXIS_POINTS / 2: the rest are their conjugates.
template <int E>
inline void put_spectrum(thread const float2* a, device float2* spectrum, thread const AxisPlace& at,
                         constant float2* table, threadgroup float2* shared) {
    float2 x[E];
    UNROLL for (int m = 0; m < E; ++m) { x[m] = float2(a[m].x * a[m].x + a[m].y * a[m].y, 0.0f); }
    axis_fft<E, FFT_FORWARD>(x, at.j, at.c, at.width, table, shared);
    UNROLL for (int m = 0; m < E / 2; ++m) { spectrum[slot_point<E>(at, m)] = x[m]; }
    if (at.j == 0u) {
        spectrum[slot_point<E>(at, E / 2)] = x[E / 2];
    }
}

// x's real parts <- the intensity S holds: sum over k <= AXIS_POINTS / 2 of c_k S_k exp(2 pi i k p / AXIS_POINTS),
// c = 1, 2, .., 2, 1.
template <int E>
inline void take_spectrum(Slots x, device const float2* spectrum, thread const AxisPlace& at, constant float2* table,
                          threadgroup float2* shared) {
    UNROLL for (int m = 0; m < E / 2; ++m) {
        x[m] = (m == 0 && at.j == 0u ? 1.0f : 2.0f) * spectrum[slot_point<E>(at, m)];
        x[m + E / 2] = float2(0.0f);
    }
    if (at.j == 0u) {
        x[E / 2] = spectrum[slot_point<E>(at, E / 2)];
    }
    axis_fft<E, FFT_INVERSE>(x, at.j, at.c, at.width, table, shared);
}

// intensity_pass on E points a thread, at its place in the field and in S.
template <int E>
inline void open_intensity(device float2* field, device float2* spectrum, thread const AxisPlace& at,
                           thread const AxisPlace& packed, constant float2* table, constant float2* factors, float scale,
                           threadgroup float2* shared) {
    float2 a[E], x[E];
    UNROLL for (int m = 0; m < E; ++m) {
        a[m] = field[slot_point<E>(at, m)];
        x[m] = a[m];
    }
    if (PASS_END == PASS_END_LINEAR) {
        axis_term<E>(x, at, table, factors, scale, shared);
        UNROLL for (int m = 0; m < E; ++m) {
            a[m] += x[m];
            field[slot_point<E>(at, m)] = a[m];
        }
    }
    put_spectrum<E>(a, spectrum, packed, table, shared);
}

// [A += IFFT((P - 1) FFT A) where PASS_END is LINEAR], then S <- FFT |A|^2, each along the pass' axis:
// group.x counts its groups, group.y the members.
kernel void intensity_pass(device float2* field [[buffer(0)]],
                           constant float2* table [[buffer(AXIS_TWIDDLE_SLOT)]],
                           constant float2* factors [[buffer(AXIS_FACTOR_SLOT)]],
                           constant NonlocalParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                           device float2* spectrum [[buffer(SPECTRUM_SLOT)]],
                           threadgroup float2* shared [[threadgroup(0)]],
                           uint thread_index [[thread_index_in_threadgroup]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    const AxisPlace at = axis_place(thread_index, group.x, p.nx), packed = axis_place(thread_index, group.x, p.row);
    field += group.y * p.ny * p.nx;
    spectrum += group.y * p.spectrum;
    if (AXIS_SPLIT) {
        open_intensity<AXIS_SPLIT_RADIX>(field, spectrum, at, packed, table, factors, p.scale, shared);
    } else {
        open_intensity<AXIS_RADIX>(field, spectrum, at, packed, table, factors, p.scale, shared);
    }
}

// The response at (ky, kx) of the plane's transform from its half spectrum, ny rows of nx / 2 + 1: even, as
// what it smooths stays real.
inline float response_at(device const float* response, uint ky, uint kx, constant NonlocalParams& p) {
    const uint middle = p.nx / 2u;
    return kx <= middle ? response[ky * (middle + 1u) + kx] : response[(p.ny - ky) % p.ny * (middle + 1u) + p.nx - kx];
}

// smooth_pass on E points a thread: line is the wavenumber S holds across the pass' axis.
template <int E>
inline void smooth(device float2* spectrum, device const float* response, uint line, thread const AxisPlace& at,
                   constant float2* table, constant NonlocalParams& p, threadgroup float2* shared) {
    float2 x[E];
    UNROLL for (int m = 0; m < E; ++m) { x[m] = spectrum[slot_point<E>(at, m)]; }
    axis_fft<E, FFT_FORWARD>(x, at.j, at.c, at.width, table, shared);
    UNROLL for (int m = 0; m < E; ++m) {
        const uint k = at.j + m * (AXIS_POINTS / E);
        x[m] *= AXIS_COLUMNS > 0u ? response_at(response, k, line, p) : response_at(response, line, k, p);
    }
    axis_fft<E, FFT_INVERSE>(x, at.j, at.c, at.width, table, shared);
    UNROLL for (int m = 0; m < E; ++m) { spectrum[slot_point<E>(at, m)] = x[m]; }
}

// S <- IFFT(response FFT S) along the axis S is not transformed along, the response carrying 1 / (ny nx).
// S's columns past nx / 2 fill the last group of them: smoothed too, never read.
kernel void smooth_pass(device float2* spectrum [[buffer(SPECTRUM_SLOT)]],
                        device const float* response [[buffer(RESPONSE_SLOT)]],
                        constant float2* table [[buffer(AXIS_TWIDDLE_SLOT)]],
                        constant NonlocalParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                        threadgroup float2* shared [[threadgroup(0)]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        uint2 group [[threadgroup_position_in_grid]]) {
    const AxisPlace at = axis_place(thread_index, group.x, p.row);
    const uint line = group.x * at.width + at.c;
    spectrum += group.y * p.spectrum;
    if (AXIS_SPLIT) {
        smooth<AXIS_SPLIT_RADIX>(spectrum, response, line, at, table, p, shared);
    } else {
        smooth<AXIS_RADIX>(spectrum, response, line, at, table, p, shared);
    }
}

// nonlocal_pass on E points a thread, at its place in the field and in S.
template <int E>
inline void interact_nonlocal(device float2* field, device float2* spectrum, thread const MemberMedium& medium,
                              thread const AxisPlace& at, thread const AxisPlace& packed, float dz,
                              constant float2* table, constant float2* factors, float scale,
                              threadgroup float2* shared) {
    float2 a[E], x[E];
    take_spectrum<E>(x, spectrum, packed, table, shared);
    UNROLL for (int m = 0; m < E; ++m) {
        const uint i = slot_point<E>(at, m);
        const PointMedium n = medium_at(medium, i);
        a[m] = apply(field[i], float2(0.0f), x[m].x, dz, n.v_re, n.v_im, n.row.x, n.row.y, n.row.z);
        x[m] = a[m];
    }
    if (PASS_END == PASS_END_LINEAR) {
        axis_term<E>(x, at, table, factors, scale, shared);
        UNROLL for (int m = 0; m < E; ++m) { a[m] += x[m]; }
    }
    UNROLL for (int m = 0; m < E; ++m) { field[slot_point<E>(at, m)] = a[m]; }
    if (PASS_END == PASS_END_INTENSITY) {
        put_spectrum<E>(a, spectrum, packed, table, shared);
    }
}

// A <- N(dz) A on the |A|^2 smoothed in S, then by PASS_END A += IFFT((P - 1) FFT A) (LINEAR) or S <- FFT |A|^2
// for a second length (INTENSITY), each along the pass' axis.
kernel void nonlocal_pass(device float2* field [[buffer(0)]],
                          device const float* real_v [[buffer(1), function_constant(REAL_V)]],
                          constant NlParams& nl [[buffer(2)]],
                          device const float2* complex_v [[buffer(3), function_constant(COMPLEX_V)]],
                          device const packed_float3* members [[buffer(4)]],
                          constant float2* table [[buffer(AXIS_TWIDDLE_SLOT)]],
                          constant float2* factors [[buffer(AXIS_FACTOR_SLOT)]],
                          constant NonlocalParams& p [[buffer(AXIS_PARAMS_SLOT)]],
                          device const float* alpha_map [[buffer(MEDIUM_FIRST_SLOT), function_constant(GRID_MEDIUM)]],
                          device const float* g_map [[buffer(MEDIUM_FIRST_SLOT + 1), function_constant(GRID_MEDIUM)]],
                          device const float* isat_map [[buffer(MEDIUM_FIRST_SLOT + 2), function_constant(GRID_MEDIUM)]],
                          constant MediumParams& mp [[buffer(MEDIUM_SLOT), function_constant(GRID_MEDIUM)]],
                          device float2* spectrum [[buffer(SPECTRUM_SLOT)]],
                          threadgroup float2* shared [[threadgroup(0)]],
                          uint thread_index [[thread_index_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    const AxisPlace at = axis_place(thread_index, group.x, p.nx), packed = axis_place(thread_index, group.x, p.row);
    // a map the run does not bind is an argument the pipeline does not have: never read
    const MemberMedium medium{REAL_V ? real_v : nullptr,
                              COMPLEX_V ? complex_v : nullptr,
                              members[group.y],
                              GRID_MEDIUM ? alpha_map : nullptr,
                              GRID_MEDIUM ? g_map : nullptr,
                              GRID_MEDIUM ? isat_map : nullptr,
                              GRID_MEDIUM ? &mp : nullptr,
                              group.y,
                              group.y * nl.v_stride};
    field += group.y * p.ny * p.nx;
    spectrum += group.y * p.spectrum;
    if (AXIS_SPLIT) {
        interact_nonlocal<AXIS_SPLIT_RADIX>(field, spectrum, medium, at, packed, nl.dz[0], table, factors, p.scale,
                                            shared);
    } else {
        interact_nonlocal<AXIS_RADIX>(field, spectrum, medium, at, packed, nl.dz[0], table, factors, p.scale, shared);
    }
}
