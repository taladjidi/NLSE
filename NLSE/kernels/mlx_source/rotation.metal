// A field turned by a phase, as itself plus its change a (cos - 1 + i sin): cos - 1 =
// -2 sin^2(phase / 2) keeps its own relative error where the cosine, rounded near 1
// to 2^-24, has a bias (Apple's sincos, 0.2 to 0.4 ulp high), so |a| keeps its mean.
// native/metal/CMakeLists.txt inlines it into kernels.metal; mlx_kernels passes it as a header.
// Then the coupled lossy step's solution, which the two share as well.

// (cos(phase) - 1, sin(phase)), from the half angle.
inline float2 nlse_turn(float phase) {
    float half_cos;
    const float half_sin = sincos(0.5f * phase, half_cos);
    return float2(-2.0f * half_sin * half_sin, 2.0f * half_sin * half_cos);
}

// a exp(i phase) - a.
inline float2 nlse_change(float2 a, float phase) {
    const float2 t = nlse_turn(phase);
    return float2(fma(a.x, t.x, -(a.y * t.y)), fma(a.x, t.y, a.y * t.x));
}

// a exp(i phase), its change added last.
inline float2 nlse_rotate(float2 a, float phase) { return a + nlse_change(a, phase); }

// (1 - exp(-v)) / v, the mean of exp(-v t) over t in [0, 1], to v^3.
inline float nlse_mean_decay(float v) {
    return 1.0f - 0.5f * v * (1.0f - v / 3.0f * (1.0f - 0.25f * v));
}

// A coupled lossy step's (P, q1, q2) for components of intensities x Isat and losses u =
// 2*alpha*dz: the saturation's mean over the step and each intensity's mean decay. P solves
// P (1 + x1 q1 + x2 q2) = 1, by the Newton pass of kernels.cl's nlse_pair_loss.
inline float3 nlse_pair_loss(float sat, float x1, float x2, float u1, float u2) {
    const float lost = x1 * u1 + x2 * u2;
    float P = sat * (1.0f + 0.5f * sat * sat * lost);
    const float spent = 1.0f + x1 * nlse_mean_decay(P * u1) + x2 * nlse_mean_decay(P * u2);
    P -= fma(P, spent, -1.0f) * sat * (1.0f + sat * P * lost);
    return float3(P, nlse_mean_decay(P * u1), nlse_mean_decay(P * u2));
}

// a sqrt(1 - lost): a's change is added, as sqrt rounds with a bias near 1.
inline float2 nlse_lose(float2 a, float lost) {
    const float d = -lost / (1.0f + sqrt(1.0f - lost));
    return fma(a, d, a);
}
