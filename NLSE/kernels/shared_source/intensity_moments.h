// intensity_moments (NLSE/kernels/moments.py) for OpenCL C, CUDA and Metal:
// templating.moments_source defines each dialect's words and, from moments.py,
// the columns (MOMENT_SUM ...) and MOMENT_GROUP. The peak column holds the
// largest |A|, and the others are kept over its square (SATURATED over its
// fourth power), so that no float32 |A|^2 or sum under- or overflows;
// moments.fold_partials puts the peak back, in float64.

// |A| from its parts, without squaring them: |A|^2 leaves float32 where |A|
// does not. 0, inf and NaN as re * re + im * im gives them.
DEVICE {{FP_TYPE}} moments_amplitude({{FP_TYPE}} re, {{FP_TYPE}} im) {
    {{FP_TYPE}} x = fabs(re), y = fabs(im);
    {{FP_TYPE}} big = x > y ? x : y, small = x > y ? y : x;
    if (big == 0 || big - big != 0) {
        return x + y;
    }
    {{FP_TYPE}} q = small / big;
    return big * sqrt(1 + q * q);
}

// Rescale moments m from their peak to a peak at least as large. A NaN peak
// makes every column NaN, as numpy's sums of a NaN are; an equal one, inf
// included, leaves them.
DEVICE void moments_rescale(PRIVATE {{FP_TYPE}} *m, {{FP_TYPE}} peak) {
    {{FP_TYPE}} r = m[MOMENT_PEAK] == peak ? 1 : m[MOMENT_PEAK] / peak;
    r *= r;
    m[MOMENT_SUM] *= r;
    m[MOMENT_FIRST] *= r;
    m[MOMENT_SECOND] *= r;
    m[MOMENT_SATURATED] *= r * r;
    m[MOMENT_PEAK] = peak;
}

// Add one element, A = re + i im with its weights, to moments m. scales holds
// 1 / peak and peak^2 / isat, refreshed with the peak, so that an element
// under the peak costs two products; one past it, a NaN, or any while the
// peak is too small to invert takes |A| from its parts. NaN wins the peak, as
// numpy's max lets it.
DEVICE void moments_add(PRIVATE {{FP_TYPE}} *m, PRIVATE {{FP_TYPE}} *scales,
                        {{FP_TYPE}} re, {{FP_TYPE}} im, {{FP_TYPE}} first,
                        {{FP_TYPE}} second, {{FP_TYPE}} inverse) {
    {{FP_TYPE}} x = re * scales[0], y = im * scales[0];
    {{FP_TYPE}} u = x * x + y * y;
    if (!(u <= 1)) {
        {{FP_TYPE}} amplitude = moments_amplitude(re, im);
        if (amplitude > m[MOMENT_PEAK] || amplitude != amplitude) {
            moments_rescale(m, amplitude);
            scales[0] = 1 / amplitude;
            scales[1] = amplitude * inverse * amplitude;
        }
        {{FP_TYPE}} t = amplitude == m[MOMENT_PEAK] ? 1 : amplitude / m[MOMENT_PEAK];
        u = amplitude == 0 ? 0 : t * t;
    }
    if (u != 0) {
        m[MOMENT_SUM] += u;
        m[MOMENT_FIRST] += u * first;
        m[MOMENT_SECOND] += u * second;
        m[MOMENT_SATURATED] += u * u / (1 + u * scales[1]);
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
    LID lid, int local_size, int group, int groups, int member
) {
    const long base = (long)member * size;
    {{FP_TYPE}} m[MOMENTS] = {0};
    // 1 / a peak of 0, inf, sends the first element to take its |A|.
    {{FP_TYPE}} scales[2] = {1 / m[MOMENT_PEAK], 0};
    for (int i = group * local_size + (int)lid; i < size; i += groups * local_size) {
        {{FP2_TYPE}} a = A[base + i];
        moments_add(m, scales, a.x, a.y,
                    weighted_first ? first[base + i] : 0,
                    weighted_second ? second[base + i] : 0, inv);
    }
    for (int k = 0; k < MOMENTS; ++k) shared[k][lid] = m[k];
    SYNC();
    for (int width = local_size / 2; width > 0; width /= 2) {
        if (lid < (LID)width) {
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
