// The real-space part of a split step for one element: interaction, potential
// and loss. Prepended to kernels.cu and to fft_callbacks.cu, so the kernels
// and the store callback that replaces them on CUPY run one expression, in one
// order, and fold the step into the inverse transform without changing it.

// The saturation P the interaction sees over a lossy step, u = 2*alpha*dz: the
// step applies g*y0*P*dz for the phase and (1 + d) for the amplitude, d = -P*u / (1 + sqrt(1 - P*u)).
// Three passes give fourth order; derivation in docs/numerical_methods.md.
// u == 0 returns early, so a lossless run is unchanged to the bit.
__device__ inline {{FP_TYPE}} nlse_loss_factor(
    const {{FP_TYPE}} sat,
    const {{FP_TYPE}} u
) {
    if (u == ({{FP_TYPE}})0.0) return sat;
    {{FP_TYPE}} P = sat;
    for (int pass = 0; pass < 3; ++pass) {
        {{FP_TYPE}} Pu = P * u;
        P = sat * (({{FP_TYPE}})1.0 - Pu * P * (({{FP_TYPE}})0.5
            + Pu * ({{FP_TYPE}})(1.0 / 3.0) + Pu * Pu * ({{FP_TYPE}})0.25));
    }
    return P;
}

// Largest |u| = |2*alpha*dz| the iteration is used at: past it the iteration
// stops contracting and the kernels use the frozen step. A propagation stays
// under a quarter of it (LOSS_PER_STEP_LIMIT in solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1

// a * exp(i phase) as a + a*(cos phase - 1 + i sin phase): the half angle gives
// cos - 1 to its own precision, so |a| is rounded once, in the final add, and a
// steady phase does not move it by a cosine rounded near 1 at every step.
__device__ inline {{FP2_TYPE}} nlse_rotate(const {{FP2_TYPE}} a, const {{FP_TYPE}} phase) {
    {{FP_TYPE}} sh, ch;
    {{SINCOS_FUNC}}(({{FP_TYPE}})0.5 * phase, &sh, &ch);
    {{FP_TYPE}} cm1 = ({{FP_TYPE}})-2.0 * sh * sh;
    {{FP_TYPE}} s = ({{FP_TYPE}})2.0 * sh * ch;
    return make_{{FP2_TYPE}}(a.x + fma{{FP_SUFFIX}}(a.x, cm1, -(a.y * s)),
                             a.y + fma{{FP_SUFFIX}}(a.x, s, a.y * cm1));
}

// gain * a: a decay or gain applied to a rotated element.
__device__ inline {{FP2_TYPE}} nlse_scale(const {{FP_TYPE}} gain, const {{FP2_TYPE}} a) {
    return make_{{FP2_TYPE}}(gain * a.x, gain * a.y);
}

// One element of the step. A_sq_val is |A_val|^2, or the non-locally smoothed
// intensity nl_prop is given. The three twins are overloads, told apart by V.
// {{VBLOCK}}
__device__ inline {{FP2_TYPE}} nlse_nonlinear_element(
    const {{FP2_TYPE}} A_val,
    const {{FP_TYPE}} A_sq_val,
    V_ARG(V)
    const unsigned long long idx,
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g,
    const {{FP_TYPE}} Isat
) {
    // Where the step is solved, the loss is in d and the final fma, not in
    // arg_real. What remains in arg_real is a complex potential's own
    // absorption, which nlse_loss_factor does not cover.
    {{FP_TYPE}} u = ({{FP_TYPE}})2.0 * alpha * dz;
    {{FP_TYPE}} sat = ({{FP_TYPE}})1.0 / (({{FP_TYPE}})1.0 + A_sq_val / Isat);
    // Solved, or frozen as before where solving it is out of reach. Both
    // branches are uniform across a block where alpha is a number (one value per
    // launch, or per line where line_pass steps a sweep); a grid alpha may
    // split a block.
    bool solved = u <= ({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT
        && u >= -({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT;
    {{FP_TYPE}} P = solved ? nlse_loss_factor(sat, u) : sat;
    {{FP_TYPE}} alpha_left = solved ? ({{FP_TYPE}})0.0 : alpha;
    // sqrt(1 - x) rounds with a bias near 1: the solved step adds d = sqrt(1 - x) - 1
    // times the result instead, d small and the one rounding near |A| the final add.
    {{FP_TYPE}} x = P * u;
    {{FP_TYPE}} d = solved
        ? -x / (({{FP_TYPE}})1.0 + sqrt{{FP_SUFFIX}}(fmax{{FP_SUFFIX}}(({{FP_TYPE}})1.0 - x, ({{FP_TYPE}})0.0)))
        : ({{FP_TYPE}})0.0;
    {{FP_TYPE}} arg_real = -(alpha_left * sat V_LOSS(V, idx)) * dz;
    {{FP_TYPE}} arg_imag = (g * A_sq_val * P V_PHASE(V, idx)) * dz;
    {{FP2_TYPE}} out = nlse_scale(exp{{FP_SUFFIX}}(arg_real), nlse_rotate(A_val, arg_imag));
    return solved
        ? make_{{FP2_TYPE}}(fma{{FP_SUFFIX}}(out.x, d, out.x), fma{{FP_SUFFIX}}(out.y, d, out.y))
        : out;
}
// {{END_VBLOCK}}
