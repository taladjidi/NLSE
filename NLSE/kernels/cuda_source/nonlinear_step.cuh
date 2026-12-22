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

// (1 - exp(-v)) / v, the mean of exp(-v t) over t in [0, 1], to v^3 as
// nlse_loss_factor is.
__device__ inline {{FP_TYPE}} nlse_mean_decay(const {{FP_TYPE}} v) {
    {{FP_TYPE}} series = ({{FP_TYPE}})1.0 - ({{FP_TYPE}})0.25 * v;
    series = ({{FP_TYPE}})1.0 - ({{FP_TYPE}})(1.0 / 3.0) * v * series;
    return ({{FP_TYPE}})1.0 - ({{FP_TYPE}})0.5 * v * series;
}

// nlse_loss_factor for two components, of intensities x Isat and losses u =
// 2*alpha*dz: the mean P of the saturation over the step, and the mean decay q
// of each one's intensity. P solves P (1 + x1 q1 + x2 q2) = 1: one Newton pass, its
// slope's inverse to first order in u, from a guess exact to u, leaves an error
// in u^4. Derivation in docs/numerical_methods.md.
__device__ inline {{FP_TYPE}} nlse_pair_loss(
    const {{FP_TYPE}} sat,
    const {{FP_TYPE}} x1,
    const {{FP_TYPE}} x2,
    const {{FP_TYPE}} u1,
    const {{FP_TYPE}} u2,
    {{FP_TYPE}}* q1,
    {{FP_TYPE}}* q2
) {
    {{FP_TYPE}} lost = x1 * u1 + x2 * u2;
    {{FP_TYPE}} P = sat * (({{FP_TYPE}})1.0 + ({{FP_TYPE}})0.5 * sat * sat * lost);
    {{FP_TYPE}} spent = ({{FP_TYPE}})1.0 + x1 * nlse_mean_decay(P * u1) + x2 * nlse_mean_decay(P * u2);
    P -= fma{{FP_SUFFIX}}(P, spent, ({{FP_TYPE}})-1.0) * sat * (({{FP_TYPE}})1.0 + sat * P * lost);
    *q1 = nlse_mean_decay(P * u1);
    *q2 = nlse_mean_decay(P * u2);
    return P;
}

// Largest |u| = |2*alpha*dz| the iteration is used at: past it the iteration
// stops contracting and the kernels use the frozen step. A propagation stays
// under a quarter of it (LOSS_PER_STEP_LIMIT in solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1

// Whether a coupled step is solved: a loss at least, and none past the limit.
// Without loss the frozen step is exact, and unchanged to the bit.
__device__ inline bool nlse_pair_solved(const {{FP_TYPE}} u1, const {{FP_TYPE}} u2) {
    const {{FP_TYPE}} limit = ({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT;
    return (u1 != ({{FP_TYPE}})0.0 || u2 != ({{FP_TYPE}})0.0)
        && u1 <= limit && u1 >= -limit && u2 <= limit && u2 >= -limit;
}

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

// a * sqrt(1 - lost), as nlse_nonlinear_element's d times a added to a.
__device__ inline {{FP2_TYPE}} nlse_lose(const {{FP2_TYPE}} a, const {{FP_TYPE}} lost) {
    {{FP_TYPE}} d = -lost / (({{FP_TYPE}})1.0 + sqrt{{FP_SUFFIX}}(({{FP_TYPE}})1.0 - lost));
    return make_{{FP2_TYPE}}(fma{{FP_SUFFIX}}(a.x, d, a.x), fma{{FP_SUFFIX}}(a.y, d, a.y));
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

// Rabi rotation of one pair of components over the step whose cosine less 1
// and sine are cosm1_val, sin_val (templating.rabi_rotation_terms):
// (a1, a2) -> (a1 + cosm1 a1 - i s a2, a2 + cosm1 a2 - i s a1).
__device__ inline void rabi_rotate(
    {{FP2_TYPE}}* a1, {{FP2_TYPE}}* a2,
    const {{FP_TYPE}} cosm1_val, const {{FP_TYPE}} sin_val
) {
    {{FP2_TYPE}} b1 = *a1;
    {{FP2_TYPE}} b2 = *a2;
    // -1j * (x + iy) = (y, -x)
    *a1 = make_{{FP2_TYPE}}(b1.x + fma{{FP_SUFFIX}}(cosm1_val, b1.x, sin_val * b2.y),
                            b1.y + fma{{FP_SUFFIX}}(cosm1_val, b1.y, -(sin_val * b2.x)));
    *a2 = make_{{FP2_TYPE}}(b2.x + fma{{FP_SUFFIX}}(cosm1_val, b2.x, sin_val * b1.y),
                            b2.y + fma{{FP_SUFFIX}}(cosm1_val, b2.y, -(sin_val * b1.x)));
}

// One point of a coupled pair's step, in place: each component's interaction,
// potential and loss, the saturation shared; solved where nlse_pair_solved, the
// interaction then seeing both intensities at their mean over the step.
// coupled_nl_prop_c (kernels.cu) and
// the coupled passes (fused_axis.h) both run it. idx indexes both potentials.
// {{VBLOCK}}
__device__ inline void nlse_coupled_element(
    {{FP2_TYPE}}* a1,
    {{FP2_TYPE}}* a2,
    V_ARG(V1)
    V_ARG(V2)
    const unsigned long long idx,
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} alpha1,
    const {{FP_TYPE}} alpha2,
    const {{FP_TYPE}} g11,
    const {{FP_TYPE}} g12,
    const {{FP_TYPE}} g21,
    const {{FP_TYPE}} g22,
    const {{FP_TYPE}} Isat1,
    const {{FP_TYPE}} Isat2
) {
    {{FP_TYPE}} u1 = ({{FP_TYPE}})2.0 * alpha1 * dz;
    {{FP_TYPE}} u2 = ({{FP_TYPE}})2.0 * alpha2 * dz;
    bool solved = nlse_pair_solved(u1, u2);
    {{FP_TYPE}} alpha1_left = solved ? ({{FP_TYPE}})0.0 : alpha1;
    {{FP_TYPE}} alpha2_left = solved ? ({{FP_TYPE}})0.0 : alpha2;
    {{FP_TYPE}} q1 = ({{FP_TYPE}})1.0;
    {{FP_TYPE}} q2 = ({{FP_TYPE}})1.0;
    {{FP_TYPE}} sq1 = a1->x * a1->x + a1->y * a1->y;
    {{FP_TYPE}} sq2 = a2->x * a2->x + a2->y * a2->y;
    {{FP_TYPE}} sat = ({{FP_TYPE}})1.0 / (({{FP_TYPE}})1.0 + sq1 / Isat1 + sq2 / Isat2);
    if (solved) {
        sat = nlse_pair_loss(sat, sq1 / Isat1, sq2 / Isat2, u1, u2, &q1, &q2);
        sq1 *= q1;
        sq2 *= q2;
    }

    // Component 1
    {{FP_TYPE}} arg_real1 = -(alpha1_left * sat V_LOSS(V1, idx)) * dz;
    {{FP_TYPE}} arg_imag1 = (g11 * sq1 * sat + g12 * sq2 * sat V_PHASE(V1, idx)) * dz;
    *a1 = nlse_scale(exp{{FP_SUFFIX}}(arg_real1), nlse_rotate(*a1, arg_imag1));
    if (solved) *a1 = nlse_lose(*a1, sat * u1 * q1);

    // Component 2: the same, with the two components exchanging roles
    {{FP_TYPE}} arg_real2 = -(alpha2_left * sat V_LOSS(V2, idx)) * dz;
    {{FP_TYPE}} arg_imag2 = (g22 * sq2 * sat + g21 * sq1 * sat V_PHASE(V2, idx)) * dz;
    *a2 = nlse_scale(exp{{FP_SUFFIX}}(arg_real2), nlse_rotate(*a2, arg_imag2));
    if (solved) *a2 = nlse_lose(*a2, sat * u2 * q2);
}
// {{END_VBLOCK}}
