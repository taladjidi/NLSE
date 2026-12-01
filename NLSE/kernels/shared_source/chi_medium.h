// chi_medium (NLSE/kernels/chi.py) for OpenCL C, CUDA and Metal: the CPU
// kernel's step (native/cpu/kernels.cpp, chi_span) per element, in the
// field's float type. templating.chi_source defines each dialect's words
// (intensity_moments.h's, INDEX, and GLOBAL_ID and PEAK_MAX where there is a
// KERNEL), CHI_GROUP, the most items of a group, and CHI_SMALLEST, the
// width's smallest normal number.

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

// Step element i of A over dz into out (A itself but on Metal, where MLX
// writes a new array): RK4 in s = ln |A|^2, exact for a constant chi, then A
// scaled once by exp(ds / 2 + i dphi). Its member's table is
// table + points (i / size) when table_batched, else table; the potential,
// of potential_kind 0 (none), 1 (real) or 2 (complex), is read at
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
    GLOBAL const {{FP2_TYPE}} *row = table + member * points;
    {{FP2_TYPE}} low = below[member];
    {{FP2_TYPE}} a = A[i];
    {{FP_TYPE}} sq = a.x * a.x + a.y * a.y;
    {{FP_TYPE}} vr = 0;
    {{FP_TYPE}} vi = 0;
    INDEX j = i % potential_size;
    if (potential_kind == 2) {
        vr = potential[2 * j];
        vi = potential[2 * j + 1];
    } else if (potential_kind == 1) {
        vr = potential[j];
    } else {
        // no potential
    }
    {{FP_TYPE}} inverse = 1 / step;
    // A zero pixel reads chi(0) and stays zero.
    {{FP_TYPE}} u = log(sq > CHI_SMALLEST ? sq : CHI_SMALLEST) * inverse + offset;
    // Each stage's u moves by dz ds/dz / step: the stage's s in node units.
    {{FP_TYPE}} du = dz * inverse;
    {{FP2_TYPE}} k1 = chi_rate(row, low, points, step, u, vr, vi);
    {{FP2_TYPE}} k2 = chi_rate(row, low, points, step, u + du / 2 * k1.x, vr, vi);
    {{FP2_TYPE}} k3 = chi_rate(row, low, points, step, u + du / 2 * k2.x, vr, vi);
    {{FP2_TYPE}} k4 = chi_rate(row, low, points, step, u + du * k3.x, vr, vi);
    {{FP_TYPE}} ds = dz / 6 * (k1.x + 2 * (k2.x + k3.x) + k4.x);
    {{FP_TYPE}} phase = dz / 6 * (k1.y + 2 * (k2.y + k3.y) + k4.y);
    {{FP_TYPE}} gain = exp(ds / 2);
    {{FP_TYPE}} c = cos(phase);
    {{FP_TYPE}} s = sin(phase);
    {{FP2_TYPE}} stepped;
    stepped.x = gain * (a.x * c - a.y * s);
    stepped.y = gain * (a.x * s + a.y * c);
    out[i] = stepped;
    return sq;
}

// One group's elements: each item steps element i (none past count). Returns,
// to item 0, the group's largest |A|^2 as a float; NaN wins.
DEVICE float chi_group(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL {{FP2_TYPE}} *out,
    GLOBAL const {{FP_TYPE}} *potential,
    GLOBAL const {{FP2_TYPE}} *table,
    GLOBAL const {{FP2_TYPE}} *below,
    {{FP_TYPE}} dz, {{FP_TYPE}} offset, {{FP_TYPE}} step,
    int potential_kind, INDEX potential_size, INDEX size, int points,
    int table_batched, INDEX count, INDEX i, int lid, int local_size,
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
        if (lid < width) {
            float other = shared[lid + width];
            float mine = shared[lid];
            shared[lid] = other > mine || other != other ? other : mine;
        }
        SYNC();
    }
    return shared[0];
}

// The kernel, one item per element in groups of a power of two up to
// CHI_GROUP, item 0 of each raising *peak by PEAK_MAX: Metal's signature is
// MLX's (mlx_kernels.CHI_BODY), which writes each group's largest instead, so
// only the dialects that define KERNEL have it.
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
