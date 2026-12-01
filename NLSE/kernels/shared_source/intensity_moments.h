// intensity_moments (NLSE/kernels/moments.py) for OpenCL C, CUDA and Metal:
// templating.moments_source defines each dialect's words and, from moments.py,
// the columns (MOMENT_SUM ...) and MOMENT_GROUP. Every column but the peak is
// kept over the running peak (SATURATED over its square), so no float32 sum
// overflows; moments.fold_partials puts the peak back, in float64.

// Rescale moments m from their peak to a peak at least as large. A NaN peak
// makes every column NaN, as numpy's sums of a NaN are.
DEVICE void moments_rescale(PRIVATE {{FP_TYPE}} *m, {{FP_TYPE}} peak) {
    {{FP_TYPE}} r = peak == 0 ? 0 : m[MOMENT_PEAK] / peak;
    m[MOMENT_SUM] *= r;
    m[MOMENT_FIRST] *= r;
    m[MOMENT_SECOND] *= r;
    m[MOMENT_SATURATED] *= r * r;
    m[MOMENT_PEAK] = peak;
}

// Add one element, w = |A|^2 with its weights, to moments m. NaN wins the
// peak, as numpy's max lets it.
DEVICE void moments_add(PRIVATE {{FP_TYPE}} *m, {{FP_TYPE}} w, {{FP_TYPE}} first,
                        {{FP_TYPE}} second, {{FP_TYPE}} inverse) {
    if (w > m[MOMENT_PEAK] || w != w) {
        moments_rescale(m, w);
    }
    if (w != 0) {
        {{FP_TYPE}} u = w / m[MOMENT_PEAK];
        m[MOMENT_SUM] += u;
        m[MOMENT_FIRST] += u * first;
        m[MOMENT_SECOND] += u * second;
        m[MOMENT_SATURATED] += u * u / (1 + w * inverse);
    }
}

// Merge moments b into a: both over the larger peak, then summed.
DEVICE void moments_merge(PRIVATE {{FP_TYPE}} *a, PRIVATE {{FP_TYPE}} *b) {
    {{FP_TYPE}} peak = b[MOMENT_PEAK];
    if (b[MOMENT_PEAK] > a[MOMENT_PEAK] || b[MOMENT_PEAK] != b[MOMENT_PEAK]) {
        moments_rescale(a, peak);
    } else {
        moments_rescale(b, a[MOMENT_PEAK]);
    }
    for (int k = 0; k < MOMENTS; ++k) {
        a[k] = k == MOMENT_PEAK ? a[k] : a[k] + b[k];
    }
}

// One group's partial moments of a member's `size` elements of A, written at
// partials + MOMENTS (member groups + group), with saturation 1 / inv. first
// and second are read only where weighted_first and weighted_second are set.
DEVICE void moments_group(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL const {{FP_TYPE}} *first,
    GLOBAL const {{FP_TYPE}} *second,
    {{FP_TYPE}} inv,
    GLOBAL {{FP_TYPE}} *partials,
    int size, int weighted_first, int weighted_second,
    LOCAL {{FP_TYPE}} (*shared)[MOMENT_GROUP],
    int lid, int local_size, int group, int groups, int member
) {
    const long base = (long)member * size;
    {{FP_TYPE}} m[MOMENTS] = {0};
    for (int i = group * local_size + lid; i < size; i += groups * local_size) {
        {{FP2_TYPE}} a = A[base + i];
        moments_add(m, a.x * a.x + a.y * a.y,
                    weighted_first ? first[base + i] : 0,
                    weighted_second ? second[base + i] : 0, inv);
    }
    for (int k = 0; k < MOMENTS; ++k) shared[k][lid] = m[k];
    SYNC();
    for (int width = local_size / 2; width > 0; width /= 2) {
        if (lid < width) {
            {{FP_TYPE}} other[MOMENTS];
            for (int k = 0; k < MOMENTS; ++k) {
                m[k] = shared[k][lid];
                other[k] = shared[k][lid + width];
            }
            moments_merge(m, other);
            for (int k = 0; k < MOMENTS; ++k) shared[k][lid] = m[k];
        }
        SYNC();
    }
    if (lid == 0) {
        long out = MOMENTS * ((long)member * groups + group);
        for (int k = 0; k < MOMENTS; ++k) partials[out + k] = shared[k][0];
    }
}

// The kernel, launched groups x members: Metal's signature is MLX's
// (mlx_kernels.MOMENTS_BODY), so only the dialects that define KERNEL have it.
#ifdef KERNEL
KERNEL intensity_moments(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL const {{FP_TYPE}} *first,
    GLOBAL const {{FP_TYPE}} *second,
    GLOBAL const {{FP_TYPE}} *inverse,
    GLOBAL {{FP_TYPE}} *partials,
    const int size,
    const int weighted_first,
    const int weighted_second
) {
    SHARED {{FP_TYPE}} shared[MOMENTS][MOMENT_GROUP];
    moments_group(A, first, second, inverse[MEMBER], partials, size, weighted_first,
                  weighted_second, shared, LOCAL_ID, LOCAL_SIZE, GROUP_ID,
                  GROUPS, MEMBER);
}
#endif
