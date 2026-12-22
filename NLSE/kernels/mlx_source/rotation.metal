// A field turned by a phase, as itself plus its change a (cos - 1 + i sin): cos - 1 =
// -2 sin^2(phase / 2) keeps its own relative error where the cosine, rounded near 1
// to 2^-24, has a bias (Apple's sincos, 0.2 to 0.4 ulp high), so |a| keeps its mean.
// native/metal/CMakeLists.txt inlines it into kernels.metal; mlx_kernels passes it as a header.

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
