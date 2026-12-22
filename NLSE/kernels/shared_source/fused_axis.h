// The fused-axis split step, complex64, for CUDA and OpenCL C: a 2D step is two
// passes (col_pass, then line_pass) and a 1D step one, each from real space to
// real space, each adding the increment IFFT((P - 1)/N FFT(A)) to the field
// (NLSE._steps_by_increment). Stockham FFTs, E_ points per thread in registers,
// natural order in and out. templating.fused_axis_source prepends the dialect's
// words, nonlinear_step.cuh and chi_medium.h's device functions, and defines
// COLUMN_ (1: col_pass, 0: line_pass) and N_, E_, C_ (columns a group), STAGES_
// (a STAGE per radix, each at most E_), EACH_SLOT_ (SLOT(0) to SLOT(E_ - 1)),
// PAD_SHIFT_ (a float of padding every 2**PAD_SHIFT_ of a line's plane, 0 for none),
// SPAD_ (floats of a padded plane), PLANES_ (2: re and im exchanged at once, 1: in
// turn through one plane), MIN_GROUPS_ (CUDA's launch bound), and for
// line_pass PART_ (1: a grid's lines), MEDIUM_ and KERR_CONSTANTS_.
// The inlined functions take the stage's shape as constant arguments, which fold.

#define T_ (N_ / E_)

INLINE float2 cmul(float2 a, float2 b) { return make_float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
INLINE float2 cadd(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
INLINE float2 csub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }

// cos(2 pi k / 16); sin(2 pi k / 16) = cos16(k - 4)
INLINE float cos16(int k) {
  switch (k & 15) {
    case 0: return 1.f; case 1: return 0.92387953251128674f; case 2: return 0.70710678118654752f;
    case 3: return 0.38268343236508977f; case 4: return 0.f; case 5: return -0.38268343236508977f;
    case 6: return -0.70710678118654752f; case 7: return -0.92387953251128674f; case 8: return -1.f;
    case 9: return -0.92387953251128674f; case 10: return -0.70710678118654752f;
    case 11: return -0.38268343236508977f; case 12: return 0.f; case 13: return 0.38268343236508977f;
    case 14: return 0.70710678118654752f; default: return 0.92387953251128674f;
  }
}

// Bit reversal of i < R (R = 2, 4, 8 or 16): an expression, so it folds once the loops unroll.
#define BITS(R) ((R) == 16 ? 4 : (R) == 8 ? 3 : (R) == 4 ? 2 : 1)
#define BITREV(R, i) \
  (((((i) & 1) << 3) | (((i) & 2) << 1) | (((i) & 4) >> 1) | (((i) & 8) >> 3)) >> (4 - BITS(R)))

// Butterflies of width LEN on the slots x[b + BITREV(R, i)*B], in place, over a flat
// counter, as nvcc leaves a shifting one rolled. Output i ends in slot b + BITREV(R, i)*B.
INLINE void dft_pass(float2 *x, const int b, const int R, const int B, const int LEN, const int DIR) {
#pragma unroll
  for (int n = 0; n < R / 2; ++n) {
    const int k = n % (LEN / 2), i = (n / (LEN / 2)) * LEN, q = k * (16 / LEN);
    const int lo = b + BITREV(R, i + k) * B, hi = b + BITREV(R, i + k + LEN / 2) * B;
    const float2 a = x[lo];
    const float2 c = (k == 0) ? x[hi] : cmul(x[hi], make_float2(cos16(q), DIR * cos16(q - 4)));
    x[lo] = cadd(a, c); x[hi] = csub(a, c);
  }
}

// Point p of the group's line off of mul, in a plane of local memory.
#if PAD_SHIFT_
#define SIDX(p) (((p) + ((p) >> PAD_SHIFT_)) * mul + off)
#else
#define SIDX(p) ((p) * mul + off)
#endif
// Where output r of butterfly b lands, k its place among the NS points combined.
#define OUT_AT(b, r) SIDX((j + (b) * T_ - ((j + (b) * T_) & (NS - 1))) * R + ((j + (b) * T_) & (NS - 1)) + (r) * NS)

// One Stockham stage: radix R, NS points already combined; slot m of a thread holds
// position j + m*T_ of its line, in and out. Outputs go to local memory and come back
// in the canonical slots: re and im in the planes s and s + imo, or each in turn in s.
INLINE void stage(float2 *x, const int j, GLOBAL const float2 *RESTRICT tw, LOCAL float *s, const int mul, const int off, const int imo, const int R, const int NS, const int DIR, const int LAST) {
  const int B = E_ / R;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int jb = j + b * T_;
    const int k = jb & (NS - 1);
    if (NS > 1) {
      // w^r = (w^4)^a w^c, r = 4a + c, from two loads: at most 3 products deep
      const int step = k * (N_ / (NS * R));
      float2 w1 = CONSTANT_AT(tw, step);
      float2 w4 = CONSTANT_AT(tw, (R > 4 ? 4 : 0) * step);
      if (DIR > 0) { w1.y = -w1.y; w4.y = -w4.y; }
      const float2 w2 = cmul(w1, w1), w3 = cmul(w2, w1);
      const float2 w8 = cmul(w4, w4), w12 = cmul(w8, w4);
#pragma unroll
      for (int r = 1; r < R; ++r) {
        const int c = r & 3, a = r >> 2;
        const float2 wc = c == 1 ? w1 : c == 2 ? w2 : w3;
        const float2 wa = a == 1 ? w4 : a == 2 ? w8 : w12;
        const float2 w = a == 0 ? wc : (c == 0 ? wa : cmul(wa, wc));
        x[b + r * B] = cmul(x[b + r * B], w);
      }
    }
    dft_pass(x, b, R, B, 2, DIR);
    if (R >= 4) dft_pass(x, b, R, B, 4, DIR);
    if (R >= 8) dft_pass(x, b, R, B, 8, DIR);
    if (R >= 16) dft_pass(x, b, R, B, 16, DIR);
    if (LAST) {
      float2 y[E_];
#pragma unroll
      for (int r = 0; r < R; ++r) y[r] = x[b + BITREV(R, r) * B];
#pragma unroll
      for (int r = 0; r < R; ++r) x[b + r * B] = y[r];
    }
#if PLANES_ == 2
    else {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float2 v = x[b + BITREV(R, r) * B];
        s[OUT_AT(b, r)] = v.x;
        s[OUT_AT(b, r) + imo] = v.y;
      }
    }
#endif
  }
  if (LAST) return;
#if PLANES_ == 1
#pragma unroll
  for (int n = 0; n < E_; ++n) s[OUT_AT(n % B, n / B)] = x[n % B + BITREV(R, n / B) * B].x;
  SYNC();
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m].x = s[SIDX(j + m * T_)];
  SYNC();
#pragma unroll
  for (int n = 0; n < E_; ++n) s[OUT_AT(n % B, n / B)] = x[n % B + BITREV(R, n / B) * B].y;
  SYNC();
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m].y = s[SIDX(j + m * T_)];
#else
  SYNC();
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = make_float2(s[SIDX(j + m * T_)], s[SIDX(j + m * T_) + imo]);
#endif
  SYNC();
}

// Unnormalized transform of the thread's slots: DIR -1 forward, +1 inverse.
#define STAGE(R, NS, LAST) stage(x, j, tw, s, mul, off, imo, R, NS, DIR, LAST);
INLINE void fft(float2 *x, const int j, GLOBAL const float2 *RESTRICT tw, LOCAL float *s, const int mul, const int off, const int imo, const int DIR) {
  STAGES_
}

#if COLUMN_
// C_ columns of an (N_, nx) grid per group, MEMBER the grid of the batch: FFT down
// the column, x rows[ky] (the increment's row factor, 1/N in it), IFFT, into out.
PASS(C_ * T_) col_pass(
    GLOBAL const float2 *RESTRICT A, GLOBAL float2 *RESTRICT out, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT rows, const int nx) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int c = LOCAL_ID % C_, j = LOCAL_ID / C_;
  // The column in 32 bits: in 64 the pass is 7% slower at 1024 (RTX 3050, CUDA).
  const size_t first = (size_t)MEMBER * N_ * nx + GROUP_ID * C_ + c;
  GLOBAL const float2 *a = A + first;
  GLOBAL float2 *o = out + first;
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = a[(size_t)(j + m * T_) * nx];
  fft(x, j, tw, smem, C_, c, SPAD_ * C_, -1);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], CONSTANT_AT(rows, j + m * T_));
  fft(x, j, tw, smem, C_, c, SPAD_ * C_, 1);
#pragma unroll
  for (int m = 0; m < E_; ++m) o[(size_t)(j + m * T_) * nx] = x[m];
}
#else

// The real-space step of one point, idx its potential's, by medium: Kerr
// (nonlinear_step.cuh; alpha, g and Isat arguments, a sweep's rows of
// KERR_CONSTANTS_, or maps on the grid) or a chi(I) table (chi_medium.h). V is null
// for no potential, or a real one.
#if MEDIUM_ == MEDIUM_CHI
// row and below are the line's table's. largest holds the bits of the largest
// |A|^2 read, which order as the floats do for floats >= 0, NaN above inf.
struct Medium {
  GLOBAL const float *V;
  GLOBAL const float2 *row;
  float2 below;
  float offset, step;
  int points;
  unsigned int largest;
};
INLINE float2 medium_step(struct Medium *medium, float2 a, float dz, UINDEX idx) {
  const float sq = a.x * a.x + a.y * a.y;
  medium->largest = max(medium->largest, PEAK_BITS(sq));
  const float2 v = make_float2(medium->V == 0 ? 0.f : medium->V[idx], 0.f);
  return chi_step(a, sq, medium->row, medium->below, medium->points, medium->offset, medium->step, dz, v);
}
#else
struct Medium {
  GLOBAL const float *V;
#if MEDIUM_ == MEDIUM_GRID
  // each at its map's line; first: the index of that line's first point in V
  GLOBAL const float *alpha, *g, *Isat;
  UINDEX first;
#else
  float alpha, g, Isat;
#endif
};
#if MEDIUM_ == MEDIUM_GRID
#define KERR(name) medium->name[idx - medium->first]
#else
#define KERR(name) medium->name
#endif
INLINE float2 medium_step(struct Medium *medium, float2 a, float dz, UINDEX idx) {
  const float a_sq = a.x * a.x + a.y * a.y;
  return medium->V == 0
      ? nlse_nonlinear_element(a, a_sq, idx, dz, KERR(alpha), KERR(g), KERR(Isat))
      : nlse_nonlinear_element_v(a, a_sq, medium->V, idx, dz, KERR(alpha), KERR(g), KERR(Isat));
}
#endif

// A line of N_ points per group of T_ threads: [N(pre_dz)] [FFT] [+ FFT(part)] [x P]
// [IFFT] [+ line read] [N(dz)]; a zero dz, null P/part or zero flag skips its part.
// P an increment: its IFFT adds to the line read. PART_: col_pass's output x W joins.
// V line l % v_lines. src may be dst: a group reads its line before it writes.
// Line l takes the sweep's row l / lines_per_member, each map's line l % its lines,
// or table l / lines_per_table of points nodes (kernels/chi.py), and then raises
// *peak to the largest |A|^2 it read. One build per medium and PART_: a kernel
// holding two cost 1-6% at 1024^2 and 2048 (RTX 3050, CUDA).
PASS(T_) line_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P, GLOBAL const float2 *RESTRICT part, GLOBAL const float2 *RESTRICT W,
    GLOBAL const float *RESTRICT V, const INDEX v_lines, const float pre_dz, const int fwd_first,
    const int inv, const float dz,
#if MEDIUM_ == MEDIUM_CHI
    GLOBAL const float2 *RESTRICT table, GLOBAL const float2 *RESTRICT below, const float offset,
    const float step, const int points, const INDEX lines_per_table, GLOBAL unsigned int *peak
#elif MEDIUM_ == MEDIUM_SWEEP
    GLOBAL const float *RESTRICT constants, const unsigned int lines_per_member
#elif MEDIUM_ == MEDIUM_GRID
    GLOBAL const float *RESTRICT alpha, GLOBAL const float *RESTRICT g, GLOBAL const float *RESTRICT Isat,
    const INDEX alpha_lines, const INDEX g_lines, const INDEX Isat_lines
#else
    const float alpha, const float g, const float Isat
#endif
) {
  GROUP_ARRAY(smem, SPAD_ * PLANES_);
  const int j = LOCAL_ID;
  const size_t line = GROUP_ID;
  const UINDEX v0 = (line % v_lines) * N_ + j;
#if MEDIUM_ == MEDIUM_CHI
  const INDEX member = GROUP_ID / lines_per_table;
  struct Medium medium = {V, table + member * points, below[member], offset, step, points, 0u};
#elif MEDIUM_ == MEDIUM_SWEEP
  GLOBAL const float *own = constants + KERR_CONSTANTS_ * ((unsigned int)GROUP_ID / lines_per_member);
  struct Medium medium = {V, own[0], own[1], own[2]};
#elif MEDIUM_ == MEDIUM_GRID
  struct Medium medium = {V, alpha + (line % alpha_lines) * N_, g + (line % g_lines) * N_,
                          Isat + (line % Isat_lines) * N_, (line % v_lines) * N_};
#else
  struct Medium medium = {V, alpha, g, Isat};
#endif
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = src[line * N_ + j + m * T_];
  // The line read, kept for "+ A": 8-12% faster than reading src again (RTX 3050).
  float2 a0[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) a0[m] = x[m];
  // Written out, not looped: nvcc leaves the loop rolled and x[] in local memory.
#define SLOT(m) x[m] = medium_step(&medium, x[m], pre_dz, v0 + (m) * T_);
  if (pre_dz != 0.f) { EACH_SLOT_ }
#undef SLOT
  if (fwd_first) fft(x, j, tw, smem, 1, 0, SPAD_, -1);
#if PART_
  // Tested at run time still: unconditional, nvcc loads part before the line's FFT,
  // 126 registers against 76 and 13% slower (2048, 8 slots, RTX 3050).
  if (part != 0) {
    float2 y[E_];
#pragma unroll
    for (int m = 0; m < E_; ++m) y[m] = part[line * N_ + j + m * T_];
    fft(y, j, tw, smem, 1, 0, SPAD_, -1);
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cadd(cmul(x[m], CONSTANT_AT(W, j + m * T_)), y[m]);
  }
#endif
  if (P != 0) {
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], CONSTANT_AT(P, j + m * T_));
  }
  if (inv) fft(x, j, tw, smem, 1, 0, SPAD_, 1);
  if (P != 0) {
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cadd(a0[m], x[m]);
  }
#define SLOT(m) x[m] = medium_step(&medium, x[m], dz, v0 + (m) * T_);
  if (dz != 0.f) { EACH_SLOT_ }
#undef SLOT
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[line * N_ + j + m * T_] = x[m];
#if MEDIUM_ == MEDIUM_CHI
  PEAK_RAISE(peak, PEAK_FLOAT(medium.largest));
#endif
}
#endif
