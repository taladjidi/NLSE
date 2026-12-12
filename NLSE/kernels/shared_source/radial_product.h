// radial_product (NLSE_radial's Hankel transform) for OpenCL C, CUDA and Metal:
// templating.radial_source defines each dialect's words, RADIAL_GROUP (items
// of a group) and RADIAL_ROWS (rows a group sums at once).
// One group per output node n, every row b: RADIAL_FORWARD writes
// multiplier[n] sum_m T[n, m] scale[m] in[b, m]; RADIAL_BACK sum_m T[n, m] in[b, m]
// / scale[n], RADIAL_BACK_ADD that plus base[b, n] (base may be out but on Metal).
// A row's sum takes the same items and tree whatever rows sit beside it.

DEVICE {{FP2_TYPE}} radial_times({{FP2_TYPE}} a, {{FP2_TYPE}} b) {
    {{FP2_TYPE}} c;
    c.x = a.x * b.x - a.y * b.y;
    c.y = a.x * b.y + a.y * b.x;
    return c;
}

DEVICE void radial_node(
    GLOBAL {{FP2_TYPE}} *out,
    GLOBAL const {{FP2_TYPE}} *in,
    GLOBAL const {{FP2_TYPE}} *base,
    GLOBAL const {{FP_TYPE}} *matrix,
    GLOBAL const {{FP_TYPE}} *scale,
    GLOBAL const {{FP2_TYPE}} *multiplier,
    int rows, int nodes, int stage,
    LOCAL {{FP2_TYPE}} (*shared)[RADIAL_GROUP],
    LID lid, int local_size, int n
) {
    GLOBAL const {{FP_TYPE}} *entries = matrix + (long)n * nodes;
    const int thread = (int)lid;  // before any barrier: PoCL 6.0 loses later casts
    for (int first = 0; first < rows; first += RADIAL_ROWS) {
        int count = rows - first < RADIAL_ROWS ? rows - first : RADIAL_ROWS;
        {{FP2_TYPE}} sum[RADIAL_ROWS];
        for (int r = 0; r < RADIAL_ROWS; ++r) {
            sum[r].x = 0;
            sum[r].y = 0;
        }
        for (int m = thread; m < nodes; m += local_size) {
            {{FP_TYPE}} t = stage == RADIAL_FORWARD ? entries[m] * scale[m] : entries[m];
            for (int r = 0; r < count; ++r) {
                {{FP2_TYPE}} a = in[(long)(first + r) * nodes + m];
                sum[r].x += t * a.x;
                sum[r].y += t * a.y;
            }
        }
        for (int r = 0; r < RADIAL_ROWS; ++r) shared[r][lid] = sum[r];
        SYNC();
        for (int width = local_size / 2; width > 0; width /= 2) {
            if (lid < (LID)width) {
                for (int r = 0; r < count; ++r) {
                    shared[r][lid].x += shared[r][lid + width].x;
                    shared[r][lid].y += shared[r][lid + width].y;
                }
            }
            SYNC();
        }
        if (thread < count) {
            long at = (long)(first + thread) * nodes + n;
            {{FP2_TYPE}} value = shared[lid][0];
            if (stage == RADIAL_FORWARD) {
                value = radial_times(multiplier[n], value);
            } else {
                value.x /= scale[n];
                value.y /= scale[n];
            }
            if (stage == RADIAL_BACK_ADD) {
                value.x += base[at].x;
                value.y += base[at].y;
            }
            out[at] = value;
        }
        SYNC();
    }
}

// The kernel, one group per output node: Metal's signature is MLX's
// (mlx_kernels.RADIAL_BODY), so only the dialects that define KERNEL have it.
#ifdef KERNEL
KERNEL radial_product(
    GLOBAL {{FP2_TYPE}} *out,
    GLOBAL const {{FP2_TYPE}} *in,
    GLOBAL const {{FP2_TYPE}} *base,
    GLOBAL const {{FP_TYPE}} *matrix,
    GLOBAL const {{FP_TYPE}} *scale,
    GLOBAL const {{FP2_TYPE}} *multiplier,
    const int rows,
    const int nodes,
    const int stage
) {
    SHARED {{FP2_TYPE}} shared[RADIAL_ROWS][RADIAL_GROUP];
    radial_node(out, in, base, matrix, scale, multiplier, rows, nodes, stage, shared,
                LOCAL_ID, LOCAL_SIZE, GROUP_ID);
}
#endif
