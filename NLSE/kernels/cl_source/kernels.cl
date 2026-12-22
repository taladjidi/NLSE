// OpenCL C kernels, precision-agnostic via {{FP_TYPE}}, {{FP2_TYPE}}, {{FP_SUFFIX}}.
// A kernel between the VBLOCK markers, written against V_ARG/V_PHASE/V_LOSS, is
// compiled as <name>, <name>_v and <name>_cv (no, real, complex potential).
// See expand_v_blocks in kernels/templating.py.

// A kernel between the INCREMENT_BLOCK markers is also compiled as
// increment_<name>: INCREMENT_ARG becomes an increment buffer, and INCREMENT_ADD
// adds its element (expand_increment_blocks in kernels/templating.py).

// A kernel between the GRID_BLOCK markers is also compiled as grid_<name>, which
// reads the terms its marker names as grids (expand_grid_blocks, same file).

// The saturation P the interaction sees over a lossy step, u = 2*alpha*dz: the
// step applies g*y0*P*dz for the phase and (1 + d) for the amplitude, d = -P*u / (1 + sqrt(1 - P*u)).
// Derivation in docs/numerical_methods.md. u == 0 returns early, so a lossless
// run is unchanged to the bit.
inline {{FP_TYPE}} nlse_loss_factor(const {{FP_TYPE}} sat, const {{FP_TYPE}} u) {
    if (u == 0.0{{FP_SUFFIX}}) return sat;
    {{FP_TYPE}} P = sat;
    for (int pass = 0; pass < 3; ++pass) {
        {{FP_TYPE}} Pu = P * u;
        P = sat * (1.0{{FP_SUFFIX}} - Pu * P * (0.5{{FP_SUFFIX}}
            + Pu / 3.0{{FP_SUFFIX}} + Pu * Pu * 0.25{{FP_SUFFIX}}));
    }
    return P;
}

// (1 - exp(-v)) / v, the mean of exp(-v t) over t in [0, 1], to v^3 as
// nlse_loss_factor is.
inline {{FP_TYPE}} nlse_mean_decay(const {{FP_TYPE}} v) {
    {{FP_TYPE}} series = 1.0{{FP_SUFFIX}} - 0.25{{FP_SUFFIX}} * v;
    series = 1.0{{FP_SUFFIX}} - v * series / 3.0{{FP_SUFFIX}};
    return 1.0{{FP_SUFFIX}} - 0.5{{FP_SUFFIX}} * v * series;
}

// nlse_loss_factor for two components, of intensities x Isat and losses u =
// 2*alpha*dz: the mean P of the saturation over the step, and the mean decay q
// of each one's intensity. P solves P (1 + x1 q1 + x2 q2) = 1: one Newton pass, its
// slope's inverse to first order in u, from a guess exact to u, leaves an error
// in u^4. Derivation in docs/numerical_methods.md.
inline {{FP_TYPE}} nlse_pair_loss(
    const {{FP_TYPE}} sat,
    const {{FP_TYPE}} x1,
    const {{FP_TYPE}} x2,
    const {{FP_TYPE}} u1,
    const {{FP_TYPE}} u2,
    {{FP_TYPE}}* q1,
    {{FP_TYPE}}* q2
) {
    {{FP_TYPE}} lost = x1 * u1 + x2 * u2;
    {{FP_TYPE}} P = sat * (1.0{{FP_SUFFIX}} + 0.5{{FP_SUFFIX}} * sat * sat * lost);
    {{FP_TYPE}} spent = 1.0{{FP_SUFFIX}} + x1 * nlse_mean_decay(P * u1) + x2 * nlse_mean_decay(P * u2);
    P -= fma(P, spent, -1.0{{FP_SUFFIX}}) * sat * (1.0{{FP_SUFFIX}} + sat * P * lost);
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
inline bool nlse_pair_solved(const {{FP_TYPE}} u1, const {{FP_TYPE}} u2) {
    const {{FP_TYPE}} limit = ({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT;
    return (u1 != 0.0{{FP_SUFFIX}} || u2 != 0.0{{FP_SUFFIX}})
        && u1 <= limit && u1 >= -limit && u2 <= limit && u2 >= -limit;
}

// a * exp(i phase) as a + a*(cos phase - 1 + i sin phase): the half angle gives
// cos - 1 to its own precision, so |a| is rounded once, in the final add, and a
// steady phase does not move it by a cosine rounded near 1 at every step.
inline {{FP2_TYPE}} nlse_rotate(const {{FP2_TYPE}} a, const {{FP_TYPE}} phase) {
    {{FP_TYPE}} ch;
    {{FP_TYPE}} sh = sincos(0.5{{FP_SUFFIX}} * phase, &ch);
    {{FP_TYPE}} cm1 = -2.0{{FP_SUFFIX}} * sh * sh;
    {{FP_TYPE}} s = 2.0{{FP_SUFFIX}} * sh * ch;
    return ({{FP2_TYPE}})(a.x + fma(a.x, cm1, -(a.y * s)), a.y + fma(a.x, s, a.y * cm1));
}

// a * sqrt(1 - lost), as square_mod_nl_prop's d times a added to a.
inline {{FP2_TYPE}} nlse_lose(const {{FP2_TYPE}} a, const {{FP_TYPE}} lost) {
    {{FP_TYPE}} d = -lost / (1.0{{FP_SUFFIX}} + sqrt(1.0{{FP_SUFFIX}} - lost));
    return ({{FP2_TYPE}})(fma(a.x, d, a.x), fma(a.y, d, a.y));
}

// FUSED: square_mod + nl_prop
// Combines square modulus calculation and nonlinear propagation in single kernel
// Eliminates kernel launch overhead and one memory pass. Its increment twin
// steps A + increment: complex64's split step, IFFT((P - 1) FFT(A)) added here.
// {{INCREMENT_BLOCK}}
// {{VBLOCK}}
__kernel void square_mod_nl_prop(
    __global {{FP2_TYPE}}* A,
    INCREMENT_ARG
    V_ARG(V)
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g,
    const {{FP_TYPE}} Isat
) {
    int idx = get_global_id(0);

    // Compute square modulus inline
    {{FP2_TYPE}} A_val = A[idx];
    INCREMENT_ADD(A_val, idx)
    {{FP_TYPE}} A_sq_val = A_val.x * A_val.x + A_val.y * A_val.y;

    // Apply nonlinear propagation immediately. Where the step is solved, the loss
    // is in d and the final fma, not in arg_real; what remains there is a complex
    // potential's own absorption, zero in the other twins.
    {{FP_TYPE}} u = 2.0{{FP_SUFFIX}} * alpha * dz;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq_val / Isat);
    // Solved, or frozen as before where solving it is out of reach. Both
    // branches are uniform across the grid: u is a scalar.
    bool solved = u <= ({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT
        && u >= -({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT;
    {{FP_TYPE}} P = solved ? nlse_loss_factor(sat, u) : sat;
    {{FP_TYPE}} alpha_left = solved ? 0.0{{FP_SUFFIX}} : alpha;
    // sqrt(1 - x) rounds with a bias near 1: the solved step adds d = sqrt(1 - x) - 1
    // times the result instead, d small and the one rounding near |A| the final add.
    {{FP_TYPE}} x = P * u;
    {{FP_TYPE}} d = solved ? -x / (1.0{{FP_SUFFIX}} + sqrt(fmax(1.0{{FP_SUFFIX}} - x, 0.0{{FP_SUFFIX}}))) : 0.0{{FP_SUFFIX}};
    {{FP_TYPE}} arg_real = -(alpha_left * sat V_LOSS(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} arg_imag = (g * A_sq_val * P V_PHASE(V, idx - (int)get_global_offset(0))) * dz;
    {{FP2_TYPE}} out = exp(arg_real) * nlse_rotate(A_val, arg_imag);
    A[idx] = solved ? ({{FP2_TYPE}})(fma(out.x, d, out.x), fma(out.y, d, out.y)) : out;
}
// {{END_VBLOCK}}
// {{END_INCREMENT_BLOCK}}

// Propagator multiplication (replaces slow PyOpenCL array expression)
__kernel void apply_propagator(
    __global {{FP2_TYPE}}* A,
    __global const {{FP2_TYPE}}* propagator
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} A_val = A[idx];
    {{FP2_TYPE}} prop_val = propagator[idx - (int)get_global_offset(0)];

    // Complex multiplication: A *= propagator
    A[idx] = ({{FP2_TYPE}})(
        A_val.x * prop_val.x - A_val.y * prop_val.y,
        A_val.x * prop_val.y + A_val.y * prop_val.x
    );
}

// P - 1 = (rows[y] + offsets[x]) * columns[x] into plane z of the grid, the
// launch's global offset: y runs over the grid's first axis, x over the others,
// raveled. The factors are double where the device has it, so P - 1 rounds once.
__kernel void increment_grid(
    __global {{FP2_TYPE}}* grid,
    __global const {{FACTOR2_TYPE}}* rows,
    __global const {{FACTOR2_TYPE}}* columns,
    __global const {{FACTOR2_TYPE}}* offsets
) {
    int y = get_global_id(1);
    int x = get_global_id(2);
    int row = (int)get_global_id(0) * (int)get_global_size(1) + y;
    {{FACTOR2_TYPE}} sum = rows[y] + offsets[x];
    {{FACTOR2_TYPE}} column = columns[x];
    grid[row * (int)get_global_size(2) + x] = convert_{{FP2_TYPE}}(
        ({{FACTOR2_TYPE}})(
            sum.x * column.x - sum.y * column.y,
            sum.x * column.y + sum.y * column.x
        )
    );
}

// Each grid of A times its own real factor, into out.
__kernel void scaled_field(
    __global {{FP2_TYPE}}* out,
    __global const {{FP2_TYPE}}* A,
    __global const {{FP_TYPE}}* factors
) {
    size_t idx = get_global_id(1) * get_global_size(0) + get_global_id(0);
    out[idx] = A[idx] * factors[get_global_id(1)];
}

// SEPARATE KERNELS (required when nl_length > 0 or for coupled solvers)
// Convolution between square_mod and nl_prop requires separate kernel calls

// Square modulus computation
__kernel void square_mod(
    __global const {{FP2_TYPE}}* A,
    __global {{FP_TYPE}}* A_sq
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} A_val = A[idx];
    A_sq[idx] = A_val.x * A_val.x + A_val.y * A_val.y;
}

// Nonlinear propagation
// {{GRID_BLOCK}} alpha g Isat
// {{VBLOCK}}
__kernel void nl_prop(
    __global {{FP2_TYPE}}* A,
    __global const {{FP_TYPE}}* A_sq,
    V_ARG(V)
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g,
    const {{FP_TYPE}} Isat
) {
    int idx = get_global_id(0);
    // See square_mod_nl_prop above, and nlse_loss_factor for why P and not sat.
    {{FP_TYPE}} u = 2.0{{FP_SUFFIX}} * alpha * dz;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq[idx] / Isat);
    // Solved, or frozen as before where solving it is out of reach. Both
    // branches are uniform across the grid: u is a scalar.
    bool solved = u <= ({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT
        && u >= -({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT;
    {{FP_TYPE}} P = solved ? nlse_loss_factor(sat, u) : sat;
    {{FP_TYPE}} alpha_left = solved ? 0.0{{FP_SUFFIX}} : alpha;
    // sqrt(1 - x) rounds with a bias near 1: the solved step adds d = sqrt(1 - x) - 1
    // times the result instead, d small and the one rounding near |A| the final add.
    {{FP_TYPE}} x = P * u;
    {{FP_TYPE}} d = solved ? -x / (1.0{{FP_SUFFIX}} + sqrt(fmax(1.0{{FP_SUFFIX}} - x, 0.0{{FP_SUFFIX}}))) : 0.0{{FP_SUFFIX}};
    {{FP_TYPE}} arg_real = -(alpha_left * sat V_LOSS(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} arg_imag = (g * A_sq[idx] * P V_PHASE(V, idx - (int)get_global_offset(0))) * dz;
    {{FP2_TYPE}} out = exp(arg_real) * nlse_rotate(A[idx], arg_imag);
    A[idx] = solved ? ({{FP2_TYPE}})(fma(out.x, d, out.x), fma(out.y, d, out.y)) : out;
}
// {{END_VBLOCK}}
// {{END_GRID_BLOCK}}

// Coupled nonlinear propagation (for CNLSE, DDGPE)
// {{GRID_BLOCK}} alpha g11 g12 Isat1 Isat2 alpha2
// {{VBLOCK}}
__kernel void nl_prop_c(
    __global {{FP2_TYPE}}* A1,
    __global const {{FP_TYPE}}* A_sq_1,
    __global const {{FP_TYPE}}* A_sq_2,
    V_ARG(V)
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g11,
    const {{FP_TYPE}} g12,
    const {{FP_TYPE}} Isat1,
    const {{FP_TYPE}} Isat2,
    const {{FP_TYPE}} alpha2
) {
    int idx = get_global_id(0);
    // coupled_nl_prop_c's step, of this component alone
    {{FP_TYPE}} u1 = 2.0{{FP_SUFFIX}} * alpha * dz;
    {{FP_TYPE}} u2 = 2.0{{FP_SUFFIX}} * alpha2 * dz;
    bool solved = nlse_pair_solved(u1, u2);
    {{FP_TYPE}} alpha_left = solved ? 0.0{{FP_SUFFIX}} : alpha;
    {{FP_TYPE}} q1 = 1.0{{FP_SUFFIX}};
    {{FP_TYPE}} q2 = 1.0{{FP_SUFFIX}};
    {{FP_TYPE}} sq1 = A_sq_1[idx];
    {{FP_TYPE}} sq2 = A_sq_2[idx];
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + sq1 / Isat1 + sq2 / Isat2);
    if (solved) {
        sat = nlse_pair_loss(sat, sq1 / Isat1, sq2 / Isat2, u1, u2, &q1, &q2);
        sq1 *= q1;
        sq2 *= q2;
    }
    {{FP_TYPE}} arg_real = -(alpha_left * sat V_LOSS(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} arg_imag = (g11 * sq1 * sat + g12 * sq2 * sat V_PHASE(V, idx - (int)get_global_offset(0))) * dz;
    {{FP2_TYPE}} out = exp(arg_real) * nlse_rotate(A1[idx], arg_imag);
    A1[idx] = solved ? nlse_lose(out, sat * u1 * q1) : out;
}
// {{END_VBLOCK}}
// {{END_GRID_BLOCK}}

// RK4 utility kernels (stage building and accumulation)

// Element helpers the per-pass and the whole-stage RK4 kernels share, so each
// sum is written, and rounded, in one place.

// a + c*k: every RK4 update.
inline {{FP2_TYPE}} rk4_axpy_element(const {{FP2_TYPE}} a, const {{FP_TYPE}} c, const {{FP2_TYPE}} k) {
    return ({{FP2_TYPE}})(a.x + c * k.x, a.y + c * k.y);
}

// (coeff_r + 1j*coeff_i) * a: a component's nonlinear slope. The caller forms
// the coefficients, since the potential's terms belong to its V twin.
inline {{FP2_TYPE}} rk4_nl_slope(const {{FP2_TYPE}} a, const {{FP_TYPE}} coeff_r, const {{FP_TYPE}} coeff_i) {
    return ({{FP2_TYPE}})(coeff_r * a.x - coeff_i * a.y, coeff_r * a.y + coeff_i * a.x);
}

// Spends a stage's slope on acc[i] as mode (an Rk4StageMode, templating.py)
// says: SET stores it, ADD adds w times it, SPEND adds it to acc without
// storing. Returns the slope the stage's output is built from.
inline {{FP2_TYPE}} rk4_stage_carry(
    __global {{FP2_TYPE}}* acc, const int i, const {{FP2_TYPE}} rhs, const {{FP_TYPE}} w, const int mode
) {
    if (mode == RK4_SET) {
        acc[i] = rhs;
        return rhs;
    } else if (mode == RK4_ADD) {
        acc[i] = rk4_axpy_element(acc[i], w, rhs);
        return rhs;
    } else {
        {{FP2_TYPE}} acc_val = acc[i];
        return ({{FP2_TYPE}})(acc_val.x + rhs.x, acc_val.y + rhs.y);
    }
}

// RK4 AXPY: out = A + c * k
__kernel void rk4_axpy(
    __global {{FP2_TYPE}}* out,
    __global const {{FP2_TYPE}}* A,
    const {{FP_TYPE}} c,
    __global const {{FP2_TYPE}}* k
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} A_val = A[idx];
    {{FP2_TYPE}} k_val = k[idx];
    out[idx] = ({{FP2_TYPE}})(A_val.x + c * k_val.x, A_val.y + c * k_val.y);
}

// RK4 Accumulate: acc += w * k
__kernel void rk4_accumulate(
    __global {{FP2_TYPE}}* acc,
    const {{FP_TYPE}} w,
    __global const {{FP2_TYPE}}* k
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} acc_val = acc[idx];
    {{FP2_TYPE}} k_val = k[idx];
    acc[idx] = ({{FP2_TYPE}})(acc_val.x + w * k_val.x, acc_val.y + w * k_val.y);
}

// RK4 nonlinear RHS kernels (additive, no exp)
// These accumulate onto A_prop: A_prop += (nonlinear terms) * A

// RK4 NL RHS
// {{GRID_BLOCK}} alpha g Isat
// {{VBLOCK}}
__kernel void rk4_nl_rhs(
    __global {{FP2_TYPE}}* A_prop,
    __global const {{FP2_TYPE}}* A,
    __global const {{FP_TYPE}}* A_sq,
    V_ARG(V)
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g,
    const {{FP_TYPE}} Isat
) {
    int idx = get_global_id(0);
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq[idx] / Isat);
    // coeff = -alpha*sat + 1j*(g*A_sq*sat + V)
    {{FP_TYPE}} coeff_r = -(alpha * sat V_LOSS(V, idx - (int)get_global_offset(0)));
    {{FP_TYPE}} coeff_i = g * A_sq[idx] * sat V_PHASE(V, idx - (int)get_global_offset(0));
    {{FP2_TYPE}} A_val = A[idx];
    {{FP_TYPE}} contrib_r = coeff_r * A_val.x - coeff_i * A_val.y;
    {{FP_TYPE}} contrib_i = coeff_r * A_val.y + coeff_i * A_val.x;
    {{FP2_TYPE}} A_prop_val = A_prop[idx];
    A_prop[idx] = ({{FP2_TYPE}})(A_prop_val.x + contrib_r, A_prop_val.y + contrib_i);
}
// {{END_VBLOCK}}
// {{END_GRID_BLOCK}}

// FUSED: |A|^2 + RK4 NL RHS
// {{VBLOCK}}
__kernel void square_mod_rk4_nl_rhs(
    __global {{FP2_TYPE}}* A_prop,
    __global const {{FP2_TYPE}}* A,
    V_ARG(V)
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g,
    const {{FP_TYPE}} Isat
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} A_val = A[idx];
    {{FP_TYPE}} A_sq_val = A_val.x * A_val.x + A_val.y * A_val.y;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq_val / Isat);
    {{FP_TYPE}} coeff_r = -(alpha * sat V_LOSS(V, idx - (int)get_global_offset(0)));
    {{FP_TYPE}} coeff_i = g * A_sq_val * sat V_PHASE(V, idx - (int)get_global_offset(0));
    {{FP2_TYPE}} slope = rk4_nl_slope(A_val, coeff_r, coeff_i);
    {{FP2_TYPE}} A_prop_val = A_prop[idx];
    A_prop[idx] = ({{FP2_TYPE}})(A_prop_val.x + slope.x, A_prop_val.y + slope.y);
}
// {{END_VBLOCK}}

// Coupled RK4 NL RHS
// Interaction NOT multiplied by A_orig (matches CNLSE RK4 math)
// {{GRID_BLOCK}} alpha g11 g12 Isat1 Isat2
// {{VBLOCK}}
__kernel void rk4_nl_rhs_c(
    __global {{FP2_TYPE}}* A_prop,
    __global const {{FP2_TYPE}}* A_orig,
    __global const {{FP_TYPE}}* A_sq_1,
    __global const {{FP_TYPE}}* A_sq_2,
    V_ARG(V)
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g11,
    const {{FP_TYPE}} g12,
    const {{FP_TYPE}} Isat1,
    const {{FP_TYPE}} Isat2
) {
    int idx = get_global_id(0);
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq_1[idx] / Isat1 + A_sq_2[idx] / Isat2);
    // NL coefficient: (1j*interact - alpha*sat + 1j*V) * A_orig
    {{FP_TYPE}} interact_i = (g11 * A_sq_1[idx] + g12 * A_sq_2[idx]) * sat;
    {{FP2_TYPE}} A_val = A_orig[idx];
    {{FP_TYPE}} coeff_r = -(alpha * sat V_LOSS(V, idx - (int)get_global_offset(0)));
    {{FP_TYPE}} coeff_i = interact_i V_PHASE(V, idx - (int)get_global_offset(0));
    {{FP_TYPE}} nl_r = coeff_r * A_val.x - coeff_i * A_val.y;
    {{FP_TYPE}} nl_i = coeff_r * A_val.y + coeff_i * A_val.x;
    {{FP2_TYPE}} A_prop_val = A_prop[idx];
    A_prop[idx] = ({{FP2_TYPE}})(
        A_prop_val.x + nl_r,
        A_prop_val.y + nl_i
    );
}
// {{END_VBLOCK}}
// {{END_GRID_BLOCK}}

// FUSED RK4 stage update: acc = k, out = A + c * k  (used for stage 1)
// Combines the copy-to-acc and axpy-to-A_tmp into a single kernel launch.
__kernel void rk4_set_and_axpy(
    __global {{FP2_TYPE}}* acc,
    __global {{FP2_TYPE}}* out,
    __global const {{FP2_TYPE}}* A,
    __global const {{FP2_TYPE}}* k,
    const {{FP_TYPE}} c
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} k_val = k[idx];
    acc[idx] = k_val;
    out[idx] = rk4_axpy_element(A[idx], c, k_val);
}

// FUSED RK4 stage update: acc += w * k, out = A + c * k  (used for stages 2-3)
// Combines accumulate-to-acc and axpy-to-A_tmp into a single kernel launch.
__kernel void rk4_acc_and_axpy(
    __global {{FP2_TYPE}}* acc,
    __global {{FP2_TYPE}}* out,
    __global const {{FP2_TYPE}}* A,
    __global const {{FP2_TYPE}}* k,
    const {{FP_TYPE}} w,
    const {{FP_TYPE}} c
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} k_val = k[idx];
    acc[idx] = rk4_axpy_element(acc[idx], w, k_val);
    out[idx] = rk4_axpy_element(A[idx], c, k_val);
}

// Whole-stage RK4 kernels. The CUDA twins in cuda_source/kernels.cu carry the
// reasoning: the slope is finished in registers and spent on the accumulator
// and the next argument without reaching memory. mode is an Rk4StageMode
// (templating.py). out may alias A_orig and A.
// {{GRID_BLOCK}} alpha g Isat
// {{VBLOCK}}
__kernel void square_mod_rk4_stage(
    __global const {{FP2_TYPE}}* lin,
    __global const {{FP2_TYPE}}* A_orig,
    V_ARG(V)
    __global {{FP2_TYPE}}* acc,
    __global {{FP2_TYPE}}* out,
    __global const {{FP2_TYPE}}* A,
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g,
    const {{FP_TYPE}} Isat,
    const {{FP_TYPE}} w,
    const {{FP_TYPE}} c,
    const int mode
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} A_val = A_orig[idx];
    {{FP_TYPE}} A_sq_val = A_val.x * A_val.x + A_val.y * A_val.y;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq_val / Isat);
    {{FP_TYPE}} coeff_r = -(alpha * sat V_LOSS(V, idx - (int)get_global_offset(0)));
    {{FP_TYPE}} coeff_i = g * A_sq_val * sat V_PHASE(V, idx - (int)get_global_offset(0));
    {{FP2_TYPE}} slope = rk4_nl_slope(A_val, coeff_r, coeff_i);
    {{FP2_TYPE}} lin_val = lin[idx];
    {{FP2_TYPE}} rhs = ({{FP2_TYPE}})(lin_val.x + slope.x, lin_val.y + slope.y);
    {{FP2_TYPE}} carried = rk4_stage_carry(acc, idx, rhs, w, mode);
    out[idx] = rk4_axpy_element(A[idx], c, carried);
}
// {{END_VBLOCK}}
// {{END_GRID_BLOCK}}

// The same, for an interleaved (2, N_sq) coupled field. half_omega adds the
// Rabi slope, -1j*half_omega*(other component); it is 0 without a coupling.
// A batch launches once per member at its pair's offset, V1 and V2 being that
// member's blocks, read from their start.
// {{VBLOCK}}
__kernel void coupled_rk4_stage_c(
    __global const {{FP2_TYPE}}* lin,
    __global const {{FP2_TYPE}}* A_orig,
    __global {{FP2_TYPE}}* acc,
    __global {{FP2_TYPE}}* out,
    __global const {{FP2_TYPE}}* A,
    V_ARG(V1)
    V_ARG(V2)
    const int N_sq,
    const {{FP_TYPE}} alpha1,
    const {{FP_TYPE}} alpha2,
    const {{FP_TYPE}} g11,
    const {{FP_TYPE}} g12,
    const {{FP_TYPE}} g21,
    const {{FP_TYPE}} g22,
    const {{FP_TYPE}} Isat1,
    const {{FP_TYPE}} Isat2,
    const {{FP_TYPE}} half_omega,
    const {{FP_TYPE}} w,
    const {{FP_TYPE}} c,
    const int mode
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} a1 = A_orig[idx];
    {{FP2_TYPE}} a2 = A_orig[idx + N_sq];
    {{FP_TYPE}} sq1 = a1.x * a1.x + a1.y * a1.y;
    {{FP_TYPE}} sq2 = a2.x * a2.x + a2.y * a2.y;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + sq1 / Isat1 + sq2 / Isat2);

    {{FP_TYPE}} interact1_i = (g11 * sq1 + g12 * sq2) * sat;
    {{FP_TYPE}} coeff1_r = -(alpha1 * sat V_LOSS(V1, idx - (int)get_global_offset(0)));
    {{FP_TYPE}} coeff1_i = interact1_i V_PHASE(V1, idx - (int)get_global_offset(0));
    {{FP2_TYPE}} nl1 = rk4_nl_slope(a1, coeff1_r, coeff1_i);

    {{FP_TYPE}} interact2_i = (g22 * sq2 + g21 * sq1) * sat;
    {{FP_TYPE}} coeff2_r = -(alpha2 * sat V_LOSS(V2, idx - (int)get_global_offset(0)));
    {{FP_TYPE}} coeff2_i = interact2_i V_PHASE(V2, idx - (int)get_global_offset(0));
    {{FP2_TYPE}} nl2 = rk4_nl_slope(a2, coeff2_r, coeff2_i);

    {{FP2_TYPE}} lin1 = lin[idx];
    {{FP2_TYPE}} lin2 = lin[idx + N_sq];
    {{FP2_TYPE}} rhs1 = ({{FP2_TYPE}})(lin1.x + nl1.x, lin1.y + nl1.y);
    {{FP2_TYPE}} rhs2 = ({{FP2_TYPE}})(lin2.x + nl2.x, lin2.y + nl2.y);
    // -1j * half_omega * (x + iy) = half_omega * (y, -x)
    rhs1 = ({{FP2_TYPE}})(rhs1.x + half_omega * a2.y, rhs1.y - half_omega * a2.x);
    rhs2 = ({{FP2_TYPE}})(rhs2.x + half_omega * a1.y, rhs2.y - half_omega * a1.x);

    {{FP2_TYPE}} carried1 = rk4_stage_carry(acc, idx, rhs1, w, mode);
    {{FP2_TYPE}} carried2 = rk4_stage_carry(acc, idx + N_sq, rhs2, w, mode);
    out[idx] = rk4_axpy_element(A[idx], c, carried1);
    out[idx + N_sq] = rk4_axpy_element(A[idx + N_sq], c, carried2);
}
// {{END_VBLOCK}}

// Rotates the pair (a1, a2) by the Rabi angle whose cosine less 1 and sine are
// cosm1, s (templating.rabi_rotation_terms): a1 + (cosm1 a1 - i s a2), and a2 alike.
inline void rabi_rotate({{FP2_TYPE}}* a1, {{FP2_TYPE}}* a2, const {{FP_TYPE}} cosm1,
                        const {{FP_TYPE}} s) {
    {{FP2_TYPE}} b1 = *a1;
    {{FP2_TYPE}} b2 = *a2;
    // -1j * (x + iy) = (y, -x)
    *a1 = ({{FP2_TYPE}})(b1.x + fma(cosm1, b1.x, s * b2.y), b1.y + fma(cosm1, b1.y, -(s * b2.x)));
    *a2 = ({{FP2_TYPE}})(b2.x + fma(cosm1, b2.x, s * b1.y), b2.y + fma(cosm1, b2.y, -(s * b1.x)));
}

// Rabi coupling: 2x2 rotation of (A1, A2) pair
__kernel void rabi_coupling(
    __global {{FP2_TYPE}}* A1,
    __global {{FP2_TYPE}}* A2,
    const {{FP_TYPE}} cosm1_val,
    const {{FP_TYPE}} sin_val
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} a1 = A1[idx];
    {{FP2_TYPE}} a2 = A2[idx];
    rabi_rotate(&a1, &a2, cosm1_val, sin_val);
    A1[idx] = a1;
    A2[idx] = a2;
}

// DDGPE reservoir: the exact sub-flow of (A1, A2, n) over a step
__kernel void reservoir_step(
    __global {{FP2_TYPE}}* A1,
    __global {{FP2_TYPE}}* A2,
    __global {{FP_TYPE}}* n,
    const {{FP_TYPE}} amplitude,
    const {{FP_TYPE}} decay,
    const {{FP_TYPE}} gain,
    const {{FP_TYPE}} phase_n,
    const {{FP_TYPE}} phase_i
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} a1 = A1[idx];
    {{FP2_TYPE}} a2 = A2[idx];
    {{FP_TYPE}} n0 = n[idx];
    {{FP_TYPE}} I0 = a1.x * a1.x + a1.y * a1.y + a2.x * a2.x + a2.y * a2.y;
    {{FP_TYPE}} theta = phase_n * n0 + phase_i * I0;
    A1[idx] = amplitude * nlse_rotate(a1, theta);
    A2[idx] = ({{FP2_TYPE}})(amplitude * a2.x, amplitude * a2.y);
    n[idx] = decay * n0 + gain * I0;
}

// RK4 slope of the Rabi coupling: k1 += -1j * omega * A2, k2 += -1j * omega * A1.
__kernel void rabi_slope(
    __global {{FP2_TYPE}}* k1,
    __global {{FP2_TYPE}}* k2,
    __global const {{FP2_TYPE}}* A1,
    __global const {{FP2_TYPE}}* A2,
    const {{FP_TYPE}} omega
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} a1 = A1[idx];
    {{FP2_TYPE}} a2 = A2[idx];
    // -1j * omega * (x + iy) = omega * (y, -x)
    k1[idx] += ({{FP2_TYPE}})(omega * a2.y, -omega * a2.x);
    k2[idx] += ({{FP2_TYPE}})(omega * a1.y, -omega * a1.x);
}

// One component of a coupled field (members, 2, size) += scale * profile, scales
// [member] (per_member != 0) or (scale_r, scale_i). The profile broadcasts as
// numpy's: block_stride 0 where every member shares it, row_stride and col_stride
// 0 where that axis holds one value, blocks where batch axes broadcast partly.
__kernel void add_to_component(
    __global {{FP2_TYPE}}* A,
    __global const {{FP2_TYPE}}* profile,
    __global const {{FP2_TYPE}}* scales,
    __global const int* blocks,
    const {{FP_TYPE}} scale_r,
    const {{FP_TYPE}} scale_i,
    const int size,
    const int component,
    const int nx,
    const int block_stride,
    const int row_stride,
    const int col_stride,
    const int indexed,
    const int per_member
) {
    int idx = get_global_id(0);
    int member = idx / size;
    int point = idx - member * size;
    int block = indexed ? blocks[member] : member;
    int at = point;  // a whole grid
    if (row_stride != nx || col_stride != 1) {
        int row = point / nx;
        at = row * row_stride + (point - row * nx) * col_stride;
    }
    {{FP2_TYPE}} s = per_member ? scales[member] : ({{FP2_TYPE}})(scale_r, scale_i);
    {{FP2_TYPE}} p = profile[block * block_stride + at];
    A[(2 * member + component) * size + point] +=
        ({{FP2_TYPE}})(s.x * p.x - s.y * p.y, s.x * p.y + s.y * p.x);
}

// ── Interleaved coupled kernels ─────────────────────────────────────────────
// These process both components from a (2, N_sq) layout in a single kernel.
// Each thread at idx processes A[idx] (comp 1) and A[idx + N_sq] (comp 2).
// The saturation factor 1/(1 + |A1|^2/Isat1 + |A2|^2/Isat2) is computed once,
// and where nlse_pair_solved, its mean over the step with the intensities'.

// Coupled NL propagation on interleaved (2, N_sq) array. placement (a
// RabiPlacement, templating.py) puts the Rabi rotation in the same pass.
// A batch launches once per member, as for coupled_rk4_stage_c. Its increment
// twin steps A + increment, as square_mod_nl_prop's does.
// {{INCREMENT_BLOCK}}
// {{VBLOCK}}
__kernel void coupled_nl_prop_c(
    __global {{FP2_TYPE}}* A,
    INCREMENT_ARG
    V_ARG(V1)
    V_ARG(V2)
    const int N_sq,
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} alpha1,
    const {{FP_TYPE}} alpha2,
    const {{FP_TYPE}} g11,
    const {{FP_TYPE}} g12,
    const {{FP_TYPE}} g21,
    const {{FP_TYPE}} g22,
    const {{FP_TYPE}} Isat1,
    const {{FP_TYPE}} Isat2,
    const {{FP_TYPE}} cosm1_val,
    const {{FP_TYPE}} sin_val,
    const int placement
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} a1 = A[idx];
    {{FP2_TYPE}} a2 = A[idx + N_sq];
    INCREMENT_ADD(a1, idx)
    INCREMENT_ADD(a2, idx + N_sq)
    if (placement == RABI_BEFORE) rabi_rotate(&a1, &a2, cosm1_val, sin_val);
    {{FP_TYPE}} u1 = 2.0{{FP_SUFFIX}} * alpha1 * dz;
    {{FP_TYPE}} u2 = 2.0{{FP_SUFFIX}} * alpha2 * dz;
    bool solved = nlse_pair_solved(u1, u2);
    {{FP_TYPE}} alpha1_left = solved ? 0.0{{FP_SUFFIX}} : alpha1;
    {{FP_TYPE}} alpha2_left = solved ? 0.0{{FP_SUFFIX}} : alpha2;
    {{FP_TYPE}} q1 = 1.0{{FP_SUFFIX}};
    {{FP_TYPE}} q2 = 1.0{{FP_SUFFIX}};
    {{FP_TYPE}} sq1 = a1.x * a1.x + a1.y * a1.y;
    {{FP_TYPE}} sq2 = a2.x * a2.x + a2.y * a2.y;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + sq1 / Isat1 + sq2 / Isat2);
    if (solved) {
        sat = nlse_pair_loss(sat, sq1 / Isat1, sq2 / Isat2, u1, u2, &q1, &q2);
        sq1 *= q1;
        sq2 *= q2;
    }

    // Component 1
    {{FP_TYPE}} r1 = -(alpha1_left * sat V_LOSS(V1, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} i1 = (g11 * sq1 * sat + g12 * sq2 * sat V_PHASE(V1, idx - (int)get_global_offset(0))) * dz;
    {{FP2_TYPE}} out1 = exp(r1) * nlse_rotate(a1, i1);
    if (solved) out1 = nlse_lose(out1, sat * u1 * q1);

    // Component 2
    {{FP_TYPE}} r2 = -(alpha2_left * sat V_LOSS(V2, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} i2 = (g22 * sq2 * sat + g21 * sq1 * sat V_PHASE(V2, idx - (int)get_global_offset(0))) * dz;
    {{FP2_TYPE}} out2 = exp(r2) * nlse_rotate(a2, i2);
    if (solved) out2 = nlse_lose(out2, sat * u2 * q2);
    if (placement == RABI_AFTER) rabi_rotate(&out1, &out2, cosm1_val, sin_val);
    A[idx] = out1;
    A[idx + N_sq] = out2;
}
// {{END_VBLOCK}}
// {{END_INCREMENT_BLOCK}}
