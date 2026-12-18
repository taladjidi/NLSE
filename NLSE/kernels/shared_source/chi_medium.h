// chi_medium (NLSE/kernels/chi.py) per element, in the field's float type, for
// OpenCL C, CUDA and Metal (templating.chi_source defines their words); the
// CPU's (native/cpu/kernels_isa.cpp chi_at) follows the same rules in SIMD,
// and its LossNoise deviations (chi_noise_scales) in native/cpu/noise.cpp.
// CHI_GROUP is a group's most items; CHI_SMALLEST the smallest normal number.

// The rates (ds/dz, dphi/dz) at node coordinate u, potential (vr, vi) added:
// k/2 chi from `table`, linear between nodes, the last node above them, and
// below the first the line in I to chi(0), I / I_min = exp(u step), `below`
// its rise. NaN takes that branch and stays NaN.
DEVICE {{FP2_TYPE}} chi_rate(GLOBAL const {{FP2_TYPE}} *table, {{FP2_TYPE}} below,
                             int points, {{FP_TYPE}} step, {{FP_TYPE}} u,
                             {{FP_TYPE}} vr, {{FP_TYPE}} vi) {
    {{FP_TYPE}} last = points - 1;
    {{FP2_TYPE}} w;
    if (u >= 0 && u < last) {
        int node = (int)u;
        {{FP_TYPE}} frac = u - node;
        {{FP2_TYPE}} low = table[node];
        {{FP2_TYPE}} high = table[node + 1];
        w.x = low.x + frac * (high.x - low.x);
        w.y = low.y + frac * (high.y - low.y);
    } else if (u >= last) {
        w = table[points - 1];
    } else {
        {{FP_TYPE}} fall = 1 - exp(u * step);
        w.x = table[0].x + fall * below.x;
        w.y = table[0].y + fall * below.y;
    }
    {{FP2_TYPE}} rate;
    rate.x = -2 * (w.y + vi);
    rate.y = w.x + vr;
    return rate;
}

// The potential (vr, vi) at j: kind 0 none, 1 real, 2 complex (re, im).
DEVICE {{FP2_TYPE}} chi_potential_at(GLOBAL const {{FP_TYPE}} *potential,
                                     int potential_kind, INDEX j) {
    {{FP2_TYPE}} v;
    v.x = 0;
    v.y = 0;
    if (potential_kind == 2) {
        v.x = potential[2 * j];
        v.y = potential[2 * j + 1];
    } else if (potential_kind == 1) {
        v.x = potential[j];
    }
    return v;
}

// (ds, dphi) over dz from node coordinate u: RK4 in s = ln |A|^2, exact for a
// constant chi; each stage's u moves by du = dz / step times its ds/dz.
DEVICE {{FP2_TYPE}} chi_rk4(GLOBAL const {{FP2_TYPE}} *row, {{FP2_TYPE}} below,
                            int points, {{FP_TYPE}} step, {{FP_TYPE}} u,
                            {{FP_TYPE}} dz, {{FP_TYPE}} du, {{FP2_TYPE}} v) {
    {{FP2_TYPE}} k1 = chi_rate(row, below, points, step, u, v.x, v.y);
    {{FP2_TYPE}} k2 = chi_rate(row, below, points, step, u + du / 2 * k1.x, v.x, v.y);
    {{FP2_TYPE}} k3 = chi_rate(row, below, points, step, u + du / 2 * k2.x, v.x, v.y);
    {{FP2_TYPE}} k4 = chi_rate(row, below, points, step, u + du * k3.x, v.x, v.y);
    {{FP2_TYPE}} moved;
    moved.x = dz / 6 * (k1.x + 2 * (k2.x + k3.x) + k4.x);
    moved.y = dz / 6 * (k1.y + 2 * (k2.y + k3.y) + k4.y);
    return moved;
}

// a * exp(ds / 2 + i dphi), (ds, dphi) = moved. The turn adds a's change, its
// cos - 1 from the half angle: a cosine rounded near 1 would move |a| at every
// step (nlse_rotate in the kernels of each dialect).
DEVICE {{FP2_TYPE}} chi_advance({{FP2_TYPE}} a, {{FP2_TYPE}} moved) {
    {{FP_TYPE}} gain = exp(moved.x / 2);
    {{FP_TYPE}} half_sin = sin(moved.y / 2);
    {{FP_TYPE}} cm1 = -2 * half_sin * half_sin;
    {{FP_TYPE}} s = 2 * half_sin * cos(moved.y / 2);
    {{FP2_TYPE}} stepped;
    stepped.x = gain * (a.x + fma(a.x, cm1, -(a.y * s)));
    stepped.y = gain * (a.y + fma(a.x, s, a.y * cm1));
    return stepped;
}

// a stepped over dz, sq = |a|^2, through the table row (below its rise) and
// the potential v: what chi_element and CUDA's fused steps (fused_axis.cu)
// take of each element. A zero a reads chi(0), stays zero.
DEVICE {{FP2_TYPE}} chi_step({{FP2_TYPE}} a, {{FP_TYPE}} sq,
                             GLOBAL const {{FP2_TYPE}} *row, {{FP2_TYPE}} below,
                             int points, {{FP_TYPE}} offset, {{FP_TYPE}} step,
                             {{FP_TYPE}} dz, {{FP2_TYPE}} v) {
    {{FP_TYPE}} inverse = 1 / step;
    {{FP_TYPE}} u = log(sq > CHI_SMALLEST ? sq : CHI_SMALLEST) * inverse + offset;
    return chi_advance(a, chi_rk4(row, below, points, step, u, dz, dz * inverse, v));
}

// Step element i of A over dz into out (a new array on Metal only). The table
// is row i / size if table_batched; the potential is read at
// i % potential_size. Returns the |A|^2 read.
DEVICE {{FP_TYPE}} chi_element(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL {{FP2_TYPE}} *out,
    GLOBAL const {{FP_TYPE}} *potential,
    GLOBAL const {{FP2_TYPE}} *table,
    GLOBAL const {{FP2_TYPE}} *below,
    {{FP_TYPE}} dz, {{FP_TYPE}} offset, {{FP_TYPE}} step,
    int potential_kind, INDEX potential_size, INDEX size, int points,
    int table_batched, INDEX i
) {
    INDEX member = table_batched ? i / size : 0;
    {{FP2_TYPE}} a = A[i];
    {{FP_TYPE}} sq = a.x * a.x + a.y * a.y;
    {{FP2_TYPE}} v = chi_potential_at(potential, potential_kind, i % potential_size);
    out[i] = chi_step(a, sq, table + member * points, below[member], points, offset,
                      step, dz, v);
    return sq;
}

// The deviation LossNoise's draw is multiplied by at |a|^2 = sq: the root of
// `row`, a real table of sigma^2 times the noise's variance per quadrature,
// read at sq's node coordinate by chi_rate's rules, `below` its line's rise
// below the first node. A read under 0, rounding's, gives 0.
DEVICE {{FP_TYPE}} chi_noise_scale(GLOBAL const {{FP_TYPE}} *row, {{FP_TYPE}} below,
                                   int points, {{FP_TYPE}} offset, {{FP_TYPE}} step,
                                   {{FP_TYPE}} sq) {
    {{FP_TYPE}} inverse = 1 / step;
    {{FP_TYPE}} u = log(sq > CHI_SMALLEST ? sq : CHI_SMALLEST) * inverse + offset;
    {{FP_TYPE}} last = points - 1;
    {{FP_TYPE}} v;
    if (u >= 0 && u < last) {
        int node = (int)u;
        {{FP_TYPE}} frac = u - node;
        v = row[node] + frac * (row[node + 1] - row[node]);
    } else if (u >= last) {
        v = row[points - 1];
    } else {
        v = row[0] + (1 - exp(u * step)) * below;
    }
    return sqrt(v > 0 ? v : 0);
}

// Element i's deviation into scales[i], from table row i / size if
// table_batched: what chi_noise_scales and MLX's NOISE_SCALES_BODY run.
DEVICE void chi_noise_element(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL {{FP_TYPE}} *scales,
    GLOBAL const {{FP_TYPE}} *table,
    GLOBAL const {{FP_TYPE}} *below,
    {{FP_TYPE}} offset, {{FP_TYPE}} step,
    INDEX size, int points, int table_batched, INDEX i
) {
    INDEX member = table_batched ? i / size : 0;
    {{FP2_TYPE}} a = A[i];
    {{FP_TYPE}} sq = a.x * a.x + a.y * a.y;
    scales[i] = chi_noise_scale(table + member * points, below[member], points,
                                offset, step, sq);
}

// One group's elements: each item steps element i (none past count). Returns,
// to item 0, the group's largest |A|^2 as a float, by PEAK_BITS; NaN wins.
// GPUs only.
#ifdef CHI_GROUP
DEVICE float chi_group(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL {{FP2_TYPE}} *out,
    GLOBAL const {{FP_TYPE}} *potential,
    GLOBAL const {{FP2_TYPE}} *table,
    GLOBAL const {{FP2_TYPE}} *below,
    {{FP_TYPE}} dz, {{FP_TYPE}} offset, {{FP_TYPE}} step,
    int potential_kind, INDEX potential_size, INDEX size, int points,
    int table_batched, INDEX count, INDEX i, LID lid, int local_size,
    LOCAL float *shared
) {
    float largest = 0;
    if (i < count) {
        largest = (float)chi_element(A, out, potential, table, below, dz, offset,
                                     step, potential_kind, potential_size, size,
                                     points, table_batched, i);
    }
    shared[lid] = largest;
    SYNC();
    for (int width = local_size / 2; width > 0; width /= 2) {
        if (lid < (LID)width) {
            float other = shared[lid + width];
            float mine = shared[lid];
            shared[lid] = PEAK_BITS(other) > PEAK_BITS(mine) ? other : mine;
        }
        SYNC();
    }
    return shared[0];
}
#endif

// The kernel, one item per element in groups of a power of two up to
// CHI_GROUP, item 0 of each raising *peak by PEAK_MAX. Only the dialects that
// define KERNEL have it: Metal's are MLX's CHI_BODY and kernels.metal's chi_step.
#ifdef KERNEL
KERNEL chi_medium(
    GLOBAL {{FP2_TYPE}} *A,
    GLOBAL const {{FP_TYPE}} *potential,
    GLOBAL const {{FP2_TYPE}} *table,
    GLOBAL const {{FP2_TYPE}} *below,
    GLOBAL unsigned int *peak,
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} offset,
    const {{FP_TYPE}} step,
    const int potential_kind,
    const INDEX potential_size,
    const INDEX size,
    const int points,
    const int table_batched,
    const INDEX count
) {
    SHARED float shared[CHI_GROUP];
    float largest = chi_group(A, A, potential, table, below, dz, offset, step,
                              potential_kind, potential_size, size, points,
                              table_batched, count, GLOBAL_ID, LOCAL_ID,
                              LOCAL_SIZE, shared);
    if (LOCAL_ID == 0) {
        PEAK_MAX(peak, largest);
    }
}
#endif

// The deviations of LossNoise, one item per element (none past count).
#ifdef KERNEL
KERNEL chi_noise_scales(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL {{FP_TYPE}} *scales,
    GLOBAL const {{FP_TYPE}} *table,
    GLOBAL const {{FP_TYPE}} *below,
    const {{FP_TYPE}} offset,
    const {{FP_TYPE}} step,
    const INDEX size,
    const int points,
    const int table_batched,
    const INDEX count
) {
    INDEX i = GLOBAL_ID;
    if (i < count) {
        chi_noise_element(A, scales, table, below, offset, step, size, points,
                          table_batched, i);
    }
}
#endif
