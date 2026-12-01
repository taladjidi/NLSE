// OpenCL C kernels, precision-agnostic via {{FP_TYPE}}, {{FP2_TYPE}}, {{FP_SUFFIX}}.
// A kernel between the VBLOCK markers, written against V_ARG/V_PHASE/V_LOSS, is
// compiled as <name>, <name>_v and <name>_cv (no, real, complex potential).
// See expand_v_blocks in kernels/templating.py.

// The saturation P the interaction sees over a lossy step, u = 2*alpha*dz: the
// step applies g*y0*P*dz for the phase and sqrt(1 - P*u) for the amplitude.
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

// Largest |u| = |2*alpha*dz| the iteration is used at: past it the iteration
// stops contracting and the kernels use the frozen step. A propagation stays
// under a quarter of it (LOSS_PER_STEP_LIMIT in solvers/step_size.py).
#define NLSE_LOSS_SOLVED_LIMIT 0.1

// FUSED: square_mod + nl_prop
// Combines square modulus calculation and nonlinear propagation in single kernel
// Eliminates kernel launch overhead and one memory pass
// {{VBLOCK}}
__kernel void square_mod_nl_prop(
    __global {{FP2_TYPE}}* A,
    V_ARG(V)
    const {{FP_TYPE}} dz,
    const {{FP_TYPE}} alpha,
    const {{FP_TYPE}} g,
    const {{FP_TYPE}} Isat
) {
    int idx = get_global_id(0);

    // Compute square modulus inline
    {{FP2_TYPE}} A_val = A[idx];
    {{FP_TYPE}} A_sq_val = A_val.x * A_val.x + A_val.y * A_val.y;

    // Apply nonlinear propagation immediately. The loss has left arg_real for
    // exp_real_part, where the step is solved rather than frozen; what remains
    // there is a complex potential's own absorption, zero in the other twins.
    {{FP_TYPE}} u = 2.0{{FP_SUFFIX}} * alpha * dz;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq_val / Isat);
    // Solved, or frozen as before where solving it is out of reach. Both
    // branches are uniform across the grid: u is a scalar.
    bool solved = u <= ({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT
        && u >= -({{FP_TYPE}})NLSE_LOSS_SOLVED_LIMIT;
    {{FP_TYPE}} P = solved ? nlse_loss_factor(sat, u) : sat;
    {{FP_TYPE}} alpha_left = solved ? 0.0{{FP_SUFFIX}} : alpha;
    {{FP_TYPE}} amp = solved ? sqrt(1.0{{FP_SUFFIX}} - P * u) : 1.0{{FP_SUFFIX}};
    {{FP_TYPE}} arg_real = -(alpha_left * sat V_LOSS(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} arg_imag = (g * A_sq_val * P V_PHASE(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} exp_real_part = amp * exp(arg_real);
    {{FP_TYPE}} cos_imag, sin_imag;
    sin_imag = sincos(arg_imag, &cos_imag);
    {{FP2_TYPE}} exp_arg = ({{FP2_TYPE}})(exp_real_part * cos_imag, exp_real_part * sin_imag);

    A[idx] = ({{FP2_TYPE}})(
        A_val.x * exp_arg.x - A_val.y * exp_arg.y,
        A_val.x * exp_arg.y + A_val.y * exp_arg.x
    );
}
// {{END_VBLOCK}}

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

// Work items of an intensity_moments group, and its groups per member
// (MOMENT_GROUP and MOMENT_GROUPS in kernels/cl.py hold the same): fixed, so
// a member's partials do not depend on the device or on the batch.
#define MOMENT_GROUP 256
#define MOMENT_COLUMNS 5

// One group's partial moments of member get_global_id(1)'s w = |A|^2, the
// `size` elements from member * size: sum w, max w, sum w first,
// sum w second, sum w^2 / (1 + w inverse), at partials + 5 (member groups +
// group). first and second are read only where weighted_first and
// weighted_second are set.
__kernel void intensity_moments(
    __global const {{FP2_TYPE}}* A,
    __global const {{FP_TYPE}}* first,
    __global const {{FP_TYPE}}* second,
    __global const {{FP_TYPE}}* inverse,
    __global {{FP_TYPE}}* partials,
    const int size,
    const int weighted_first,
    const int weighted_second
) {
    const int member = get_global_id(1);
    const int lid = get_local_id(0);
    const long base = (long)member * size;
    const {{FP_TYPE}} inv = inverse[member];
    {{FP_TYPE}} acc[MOMENT_COLUMNS] = {0};
    for (int i = get_global_id(0); i < size; i += get_global_size(0)) {
        {{FP2_TYPE}} a = A[base + i];
        {{FP_TYPE}} w = a.x * a.x + a.y * a.y;
        acc[0] += w;
        acc[1] = (w > acc[1] || isnan(w)) ? w : acc[1];
        acc[2] += weighted_first ? w * first[base + i] : 0;
        acc[3] += weighted_second ? w * second[base + i] : 0;
        acc[4] += w * w / (1 + w * inv);
    }
    __local {{FP_TYPE}} shared[MOMENT_COLUMNS][MOMENT_GROUP];
    for (int k = 0; k < MOMENT_COLUMNS; ++k) shared[k][lid] = acc[k];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int width = MOMENT_GROUP / 2; width > 0; width /= 2) {
        if (lid < width) {
            for (int k = 0; k < MOMENT_COLUMNS; ++k) {
                {{FP_TYPE}} x = shared[k][lid], y = shared[k][lid + width];
                shared[k][lid] = k == 1 ? ((y > x || isnan(y)) ? y : x) : x + y;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        long out = MOMENT_COLUMNS * ((long)member * get_num_groups(0) + get_group_id(0));
        for (int k = 0; k < MOMENT_COLUMNS; ++k) partials[out + k] = shared[k][0];
    }
}

// Nonlinear propagation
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
    {{FP_TYPE}} amp = solved ? sqrt(1.0{{FP_SUFFIX}} - P * u) : 1.0{{FP_SUFFIX}};
    {{FP_TYPE}} arg_real = -(alpha_left * sat V_LOSS(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} arg_imag = (g * A_sq[idx] * P V_PHASE(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} exp_real_part = amp * exp(arg_real);
    {{FP_TYPE}} cos_imag, sin_imag;
    sin_imag = sincos(arg_imag, &cos_imag);
    {{FP2_TYPE}} exp_arg = ({{FP2_TYPE}})(exp_real_part * cos_imag, exp_real_part * sin_imag);
    {{FP2_TYPE}} A_val = A[idx];
    A[idx] = ({{FP2_TYPE}})(
        A_val.x * exp_arg.x - A_val.y * exp_arg.y,
        A_val.x * exp_arg.y + A_val.y * exp_arg.x
    );
}
// {{END_VBLOCK}}

// Coupled nonlinear propagation (for CNLSE, DDGPE)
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
    const {{FP_TYPE}} Isat2
) {
    int idx = get_global_id(0);
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + A_sq_1[idx] / Isat1 + A_sq_2[idx] / Isat2);
    {{FP_TYPE}} arg_real = -(alpha * sat V_LOSS(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} arg_imag = (g11 * A_sq_1[idx] * sat + g12 * A_sq_2[idx] * sat V_PHASE(V, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} exp_real_part = exp(arg_real);
    {{FP_TYPE}} cos_imag, sin_imag;
    sin_imag = sincos(arg_imag, &cos_imag);
    {{FP2_TYPE}} exp_arg = ({{FP2_TYPE}})(exp_real_part * cos_imag, exp_real_part * sin_imag);
    {{FP2_TYPE}} A1_val = A1[idx];
    A1[idx] = ({{FP2_TYPE}})(
        A1_val.x * exp_arg.x - A1_val.y * exp_arg.y,
        A1_val.x * exp_arg.y + A1_val.y * exp_arg.x
    );
}
// {{END_VBLOCK}}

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
    {{FP_TYPE}} coeff_r = -(alpha * sat V_LOSS(V, idx));
    {{FP_TYPE}} coeff_i = g * A_sq_val * sat V_PHASE(V, idx);
    {{FP2_TYPE}} slope = rk4_nl_slope(A_val, coeff_r, coeff_i);
    {{FP2_TYPE}} lin_val = lin[idx];
    {{FP2_TYPE}} rhs = ({{FP2_TYPE}})(lin_val.x + slope.x, lin_val.y + slope.y);
    {{FP2_TYPE}} carried = rk4_stage_carry(acc, idx, rhs, w, mode);
    out[idx] = rk4_axpy_element(A[idx], c, carried);
}
// {{END_VBLOCK}}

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

// Rotates the pair (a1, a2) by the Rabi angle whose cosine and sine are c, s.
inline void rabi_rotate({{FP2_TYPE}}* a1, {{FP2_TYPE}}* a2, const {{FP_TYPE}} c,
                        const {{FP_TYPE}} s) {
    {{FP2_TYPE}} b1 = *a1;
    {{FP2_TYPE}} b2 = *a2;
    // -1j * (x + iy) = (y, -x)
    *a1 = ({{FP2_TYPE}})(c * b1.x + s * b2.y, c * b1.y - s * b2.x);
    *a2 = ({{FP2_TYPE}})(c * b2.x + s * b1.y, c * b2.y - s * b1.x);
}

// Rabi coupling: 2x2 rotation of (A1, A2) pair
__kernel void rabi_coupling(
    __global {{FP2_TYPE}}* A1,
    __global {{FP2_TYPE}}* A2,
    const {{FP_TYPE}} cos_val,
    const {{FP_TYPE}} sin_val
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} a1 = A1[idx];
    {{FP2_TYPE}} a2 = A2[idx];
    rabi_rotate(&a1, &a2, cos_val, sin_val);
    A1[idx] = a1;
    A2[idx] = a2;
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

// One component of a coupled field (members, 2, size) += delta, read as one
// grid of size points shared by every member (shared != 0) or one per member.
__kernel void add_to_component(
    __global {{FP2_TYPE}}* A,
    __global const {{FP2_TYPE}}* delta,
    const int size,
    const int component,
    const int shared
) {
    int idx = get_global_id(0);
    int member = idx / size;
    int point = idx - member * size;
    A[(2 * member + component) * size + point] += delta[shared ? point : idx];
}

// ── Interleaved coupled kernels ─────────────────────────────────────────────
// These process both components from a (2, N_sq) layout in a single kernel.
// Each thread at idx processes A[idx] (comp 1) and A[idx + N_sq] (comp 2).
// The saturation factor 1/(1 + |A1|^2/Isat1 + |A2|^2/Isat2) is computed once.

// Coupled NL propagation on interleaved (2, N_sq) array. placement (a
// RabiPlacement, templating.py) puts the Rabi rotation in the same pass.
// A batch launches once per member, as for coupled_rk4_stage_c.
// {{VBLOCK}}
__kernel void coupled_nl_prop_c(
    __global {{FP2_TYPE}}* A,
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
    const {{FP_TYPE}} cos_val,
    const {{FP_TYPE}} sin_val,
    const int placement
) {
    int idx = get_global_id(0);
    {{FP2_TYPE}} a1 = A[idx];
    {{FP2_TYPE}} a2 = A[idx + N_sq];
    if (placement == RABI_BEFORE) rabi_rotate(&a1, &a2, cos_val, sin_val);
    {{FP_TYPE}} sq1 = a1.x * a1.x + a1.y * a1.y;
    {{FP_TYPE}} sq2 = a2.x * a2.x + a2.y * a2.y;
    {{FP_TYPE}} sat = 1.0{{FP_SUFFIX}} / (1.0{{FP_SUFFIX}} + sq1 / Isat1 + sq2 / Isat2);

    // Component 1
    {{FP_TYPE}} r1 = -(alpha1 * sat V_LOSS(V1, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} i1 = (g11 * sq1 * sat + g12 * sq2 * sat V_PHASE(V1, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} e1r = exp(r1);
    {{FP_TYPE}} c1, s1;
    s1 = sincos(i1, &c1);
    {{FP2_TYPE}} out1 = ({{FP2_TYPE}})(
        a1.x * e1r * c1 - a1.y * e1r * s1,
        a1.x * e1r * s1 + a1.y * e1r * c1
    );

    // Component 2
    {{FP_TYPE}} r2 = -(alpha2 * sat V_LOSS(V2, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} i2 = (g22 * sq2 * sat + g21 * sq1 * sat V_PHASE(V2, idx - (int)get_global_offset(0))) * dz;
    {{FP_TYPE}} e2r = exp(r2);
    {{FP_TYPE}} c2, s2;
    s2 = sincos(i2, &c2);
    {{FP2_TYPE}} out2 = ({{FP2_TYPE}})(
        a2.x * e2r * c2 - a2.y * e2r * s2,
        a2.x * e2r * s2 + a2.y * e2r * c2
    );
    if (placement == RABI_AFTER) rabi_rotate(&out1, &out2, cos_val, sin_val);
    A[idx] = out1;
    A[idx + N_sq] = out2;
}
// {{END_VBLOCK}}
