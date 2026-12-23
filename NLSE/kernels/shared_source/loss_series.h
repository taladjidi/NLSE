// The loss of one step from its series in u, for every GPU: the CPU's twins are in
// native/cpu/kernels_math.h, the derivation and errors in docs/numerical_methods.md.
// DEVICE is the caller's word for a device function.

// Largest |u| = |2*alpha*dz| these series are used at: past it the
// kernels use the frozen step. A propagation stays under a quarter of it
// (LOSS_PER_STEP_LIMIT in solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1

// Saturation of a field alone, averaged over the step: sat at u = 0, to the bit.
DEVICE inline {{FP_TYPE}} nlse_loss_saturation(const {{FP_TYPE}} sat, const {{FP_TYPE}} u) {
    const {{FP_TYPE}} w = sat * u;
    const {{FP_TYPE}} cubic = fma(
        sat, fma(-sat, ({{FP_TYPE}})5 / 8, ({{FP_TYPE}})5 / 6), ({{FP_TYPE}})-1 / 4);
    const {{FP_TYPE}} square = fma(sat, ({{FP_TYPE}})1 / 2, ({{FP_TYPE}})-1 / 3);
    return fma(sat * (sat * w),
               fma(w, fma(w, cubic, square), ({{FP_TYPE}})-1 / 2), sat);
}

// sqrt(1 - z) - 1 up to z^5: off by 21/1024 z^6.
DEVICE inline {{FP_TYPE}} nlse_loss_root(const {{FP_TYPE}} z) {
    {{FP_TYPE}} series = fma(z, ({{FP_TYPE}})-7 / 256, ({{FP_TYPE}})-5 / 128);
    series = fma(z, series, ({{FP_TYPE}})-1 / 16);
    series = fma(z, series, ({{FP_TYPE}})-1 / 8);
    return z * fma(z, series, ({{FP_TYPE}})-1 / 2);
}

// (1 - exp(-v)) / v, up to v^3.
DEVICE inline {{FP_TYPE}} nlse_mean_decay(const {{FP_TYPE}} v) {
    const {{FP_TYPE}} series = fma(v, ({{FP_TYPE}})-1 / 24, ({{FP_TYPE}})1 / 6);
    return fma(v, fma(v, series, ({{FP_TYPE}})-1 / 2), ({{FP_TYPE}})1);
}

// exp(-v / 2) - 1, up to v^4.
DEVICE inline {{FP_TYPE}} nlse_half_decay(const {{FP_TYPE}} v) {
    const {{FP_TYPE}} series = fma(
        v, fma(v, ({{FP_TYPE}})1 / 384, ({{FP_TYPE}})-1 / 48), ({{FP_TYPE}})1 / 8);
    return v * fma(v, series, ({{FP_TYPE}})-1 / 2);
}

// Saturation two fields share, averaged over the step. x is each one's |A|^2 / Isat.
DEVICE inline {{FP_TYPE}} nlse_pair_saturation(
    const {{FP_TYPE}} sat, const {{FP_TYPE}} x1, const {{FP_TYPE}} x2,
    const {{FP_TYPE}} u1, const {{FP_TYPE}} u2) {
    const {{FP_TYPE}} y1 = x1 * u1;
    const {{FP_TYPE}} y2 = x2 * u2;
    const {{FP_TYPE}} z1 = y1 * u1;
    const {{FP_TYPE}} z2 = y2 * u2;
    const {{FP_TYPE}} t = sat * sat;
    const {{FP_TYPE}} h1 = (y1 + y2) * (({{FP_TYPE}})1 / 2);
    const {{FP_TYPE}} h2 = sat * (z1 + z2) * (({{FP_TYPE}})1 / 6);
    const {{FP_TYPE}} h3 = fma(z1, u1, z2 * u2) * (({{FP_TYPE}})1 / 24);
    const {{FP_TYPE}} a = t * h1;
    const {{FP_TYPE}} lead = fma(a, fma(a, ({{FP_TYPE}})5, ({{FP_TYPE}})2),
                                 fma(-t * h2, ({{FP_TYPE}})5, ({{FP_TYPE}})1));
    return fma(sat * t, fma(h1, lead, fma(t, h3, -h2)), sat);
}
