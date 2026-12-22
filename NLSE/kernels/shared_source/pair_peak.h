// pair_peak (NLSE/kernels/pair_peak.py) for OpenCL C, CUDA and Metal:
// templating.pair_peak_source defines each dialect's words (intensity_moments.h's),
// PAIR_TERMS and PAIR_GROUP. The peaks are of the rate's square root, taken from |A|
// and not |A|^2, which leaves float32 where |A| does not.

// sqrt(max(t0 I1 + t1 I2, t2 I1 + t3 I2) / (1 + t4^2 I1 + t5^2 I2)), I = |a|^2 and
// |b|^2: with q = a / big, v = big t and top = max(1, v4, v5), every square is at most
// 2. A NaN makes it NaN, and so does an inf (inf / inf), as numpy's inf * 0.
DEVICE {{FP_TYPE}} pair_rate_root({{FP2_TYPE}} a, {{FP2_TYPE}} b,
                                  PRIVATE const {{FP_TYPE}} *t) {
    {{FP_TYPE}} x1 = fabs(a.x), y1 = fabs(a.y), x2 = fabs(b.x), y2 = fabs(b.y);
    {{FP_TYPE}} big1 = x1 > y1 ? x1 : y1, big2 = x2 > y2 ? x2 : y2;
    {{FP_TYPE}} big = big1 > big2 ? big1 : big2;
    if (big == 0) {
        return x1 + y1 + x2 + y2;  // 0, or the NaN the comparisons let by
    }
    x1 /= big;
    y1 /= big;
    x2 /= big;
    y2 /= big;
    {{FP_TYPE}} u1 = x1 * x1 + y1 * y1, u2 = x2 * x2 + y2 * y2;
    {{FP_TYPE}} first = t[0] * u1 + t[1] * u2, second = t[2] * u1 + t[3] * u2;
    {{FP_TYPE}} v1 = big * t[4], v2 = big * t[5];
    {{FP_TYPE}} top = v1 > v2 ? v1 : v2;
    top = top > 1 ? top : 1;
    {{FP_TYPE}} one = 1 / top;
    v1 *= one;
    v2 *= one;
    return big * one *
           sqrt((second > first ? second : first) /
                (one * one + v1 * v1 * u1 + v2 * v2 * u2));
}

// The larger of two peaks. NaN wins, as numpy's max lets it; fmax drops it.
DEVICE {{FP_TYPE}} pair_larger({{FP_TYPE}} peak, {{FP_TYPE}} seen) {
    return seen > peak || seen != seen ? seen : peak;
}

DEVICE void pair_terms_at(GLOBAL const {{FP_TYPE}} *terms, long index,
                          PRIVATE {{FP_TYPE}} *t) {
    for (int k = 0; k < PAIR_TERMS; ++k) t[k] = terms[PAIR_TERMS * index + k];
}

// One group's peak over a member's `size` points, its first component's at
// A + 2 member size and its second's after them, written at partials +
// member groups + group. Point i reads the terms at member set_step + i point_step.
DEVICE void pair_peak_group(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL const {{FP_TYPE}} *terms,
    GLOBAL {{FP_TYPE}} *partials,
    int size, int set_step, int point_step,
    LOCAL {{FP_TYPE}} *shared,
    LID lid, int local_size, int group, int groups, int member
) {
    const long first = 2 * (long)member * size, set = (long)member * set_step;
    {{FP_TYPE}} t[PAIR_TERMS];
    {{FP_TYPE}} peak = 0;
    pair_terms_at(terms, set, t);
    for (int i = group * local_size + (int)lid; i < size; i += groups * local_size) {
        if (point_step != 0) {
            pair_terms_at(terms, set + i, t);
        }
        peak = pair_larger(peak, pair_rate_root(A[first + i], A[first + size + i], t));
    }
    shared[lid] = peak;
    SYNC();
    for (int width = local_size / 2; width > 0; width /= 2) {
        if (lid < (LID)width) {
            shared[lid] = pair_larger(shared[lid], shared[lid + width]);
        }
        SYNC();
    }
    if (lid == 0) {
        partials[(long)member * groups + group] = shared[0];
    }
}

// The kernel, launched groups x members: Metal's signature is MLX's
// (mlx_kernels.PAIR_PEAK_BODY), so only the dialects that define KERNEL have it.
#ifdef KERNEL
KERNEL pair_peak(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL const {{FP_TYPE}} *terms,
    GLOBAL {{FP_TYPE}} *partials,
    const int size,
    const int set_step,
    const int point_step
) {
    SHARED {{FP_TYPE}} shared[PAIR_GROUP];
    pair_peak_group(A, terms, partials, size, set_step, point_step, shared, LOCAL_ID,
                    LOCAL_SIZE, GROUP_ID, GROUPS, MEMBER);
}
#endif
