// The fused-axis split step, complex64, for CUDA and OpenCL C, in passes from real
// space to real space, each adding an increment IFFT((P - 1)/N FFT(A)) to the field
// (NLSE._steps_by_increment). A 1D step is one line_pass, whose launch takes many, the
// line kept on the chip. A 2D one is two passes (col_pass, then line_pass or a coupled
// pair's pair_pass; or polariton_col, then polariton_pass), or n of them are n + 1
// passes of one axis each (axis_line and axis_col in turn). Stockham FFTs, E_ points
// per thread in registers,
// natural order in and out. templating.fused_axis_source prepends the dialect's
// words, nonlinear_step.cuh and chi_medium.h's device functions, and defines
// the kernel to build, COLUMN_ (1: a column pass, 0: a line's), PAIR_ (1:
// pair_pass) and POLARITON_ (1: polariton_col or polariton_pass), and
// N_, E_, C_ (columns a group), STAGES_ (a STAGE per radix, each at most E_),
// EACH_SLOT_ (SLOT(0) to SLOT(E_ - 1)), EACH_HALF_ (to SLOT(E_ / 2 - 1)),
// PAD_SHIFT_ (a float of padding every 2**PAD_SHIFT_ of a line's plane, 0 for none),
// SPAD_ (floats of a padded plane), PLANES_ (2: re and im exchanged at once, 1: in
// turn through one plane), MIN_GROUPS_ (CUDA's launch bound), and for
// line_pass and pair_pass PART_ (1: a grid's lines), for line_pass MEDIUM_ and
// KERR_CONSTANTS_, for every pass with a medium, pairs too, HAS_V_ (1: its launch has
// a potential, 0: none, and V's pointers are null), HAS_LOSS_ (0: alpha is 0 for every
// member) and HAS_SAT_ (0: Isat is infinite for every one), for the pairs' PAIR_CONSTANTS_
// (floats a pair's row holds), and for polariton_pass OPENS_ (1: the one that opens a
// run). AXIS_ picks a pass of one axis (templating.AxisPass), _col where COLUMN_, else
// _line, of a MEDIUM_: AXIS_STEP is axis_pass; a non-local step is AXIS_INTENSITY,
// AXIS_SMOOTH on the other axis, then AXIS_NONLOCAL, a coupled pair's own where PAIR_.
// Their parts are in or out by IN_, NL_, OUT_ and AGAIN_.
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

// x = IFFT(P FFT(x)) of the thread's slots, P with the 1/N in it.
INLINE void round_trip(float2 *x, const int j, GLOBAL const float2 *RESTRICT tw, LOCAL float *s, const int mul, const int off, const int imo, GLOBAL const float2 *RESTRICT P) {
  fft(x, j, tw, s, mul, off, imo, -1);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], CONSTANT_AT(P, j + m * T_));
  fft(x, j, tw, s, mul, off, imo, 1);
}

#if COLUMN_ && !AXIS_
// A thread's column of an (N_, nx) grid, from a to o: FFT down it, x the increment's
// factor (1/N in it), IFFT. Row ky takes factor[ky * stride]: stride 1 for a row
// factor, nx for a column of a factor on the grid.
INLINE void column_steps(
    GLOBAL const float2 *a, GLOBAL float2 *o, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT factor, LOCAL float *s, const int nx, const int stride) {
  const int c = LOCAL_ID % C_, j = LOCAL_ID / C_;
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = a[(size_t)(j + m * T_) * nx];
  fft(x, j, tw, s, C_, c, SPAD_ * C_, -1);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], CONSTANT_AT(factor, (j + m * T_) * stride));
  fft(x, j, tw, s, C_, c, SPAD_ * C_, 1);
#pragma unroll
  for (int m = 0; m < E_; ++m) o[(size_t)(j + m * T_) * nx] = x[m];
}

#if !POLARITON_
// C_ columns of an (N_, nx) grid per group, MEMBER the grid of the batch, by
// rows[ky], the increment's row factor, into out. Grid g takes factor
// g % row_factors: 1, or a coupled pair's component's.
PASS(C_ * T_) col_pass(
    GLOBAL const float2 *RESTRICT A, GLOBAL float2 *RESTRICT out, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT rows, const int nx, const int row_factors) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  // The column in 32 bits: in 64 the pass is 7% slower at 1024 (RTX 3050, CUDA).
  const size_t first = (size_t)MEMBER * N_ * nx + GROUP_ID * C_ + LOCAL_ID % C_;
  column_steps(A + first, out + first, tw, rows + (MEMBER % row_factors) * N_, smem, nx, 1);
}
#else
// col_pass in place on part, by the cavity's increment on the whole grid, member g's
// plane g % planes of the cavities' in P: every other one, an exciton's ahead of each.
PASS(C_ * T_) polariton_col(
    GLOBAL float2 *part, GLOBAL const float2 *RESTRICT tw, GLOBAL const float2 *RESTRICT P,
    const int nx, const unsigned int planes) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const size_t size = (size_t)N_ * nx, column = GROUP_ID * C_ + LOCAL_ID % C_;
  GLOBAL float2 *grid = part + MEMBER * size + column;
  column_steps(grid, grid, tw, P + ((MEMBER % planes) * 2 + 1) * size + column, smem, nx, nx);
}
#endif

#else
#if !PART_ && !POLARITON_
// The row of a table of joins sub-step nth of a launch of `steps` takes, `subs` a whole
// step: first the sub-steps' rows, then the closing one, then a pair's opening (nth = -1).
INLINE int join_row(const int nth, const int subs, const int steps, const int closes) {
  return nth < 0 ? subs + 1 : (closes && nth + 1 == steps) ? subs : nth % subs;
}
#endif

#if PAIR_ || POLARITON_
// A coupled pair's medium at a line: V1 and V2 its components' potentials there
// (both or neither null), then its member's constants, in nlse_coupled_element's
// order.
struct Pair {
  GLOBAL const float *V1, *V2;
  float alpha1, alpha2, g11, g12, g21, g22, Isat1, Isat2;
};

// The Pair of a member, its potentials read from their points v1_first and v2_first on.
INLINE struct Pair pair_at(
    const size_t member, GLOBAL const float *V1, GLOBAL const float *V2,
    const size_t v1_first, const size_t v2_first, GLOBAL const float *RESTRICT constants) {
  GLOBAL const float *own = constants + PAIR_CONSTANTS_ * member;
  struct Pair pair = {V1, V2, own[0], own[1], own[2], own[3], own[4], own[5], own[6], own[7]};
#if HAS_V_
  pair.V1 = V1 + v1_first;
  pair.V2 = V2 + v2_first;
#endif
  return pair;
}

// N(h) of the pair at the line's point p, its index and saturation read at s1 and s2.
INLINE void pair_medium_at(const struct Pair *pair, float2 *a1, float2 *a2, const float s1, const float s2, const float h, const UINDEX p) {
#if !HAS_LOSS_
#if HAS_SAT_
  const float sat = 1.f / (1.f + s1 / pair->Isat1 + s2 / pair->Isat2);
#else
  const float sat = 1.f;
#endif
  float phase1 = (pair->g11 * s1 + pair->g12 * s2) * sat;
  float phase2 = (pair->g22 * s2 + pair->g21 * s1) * sat;
#if HAS_V_
  phase1 += pair->V1[p];
  phase2 += pair->V2[p];
#endif
  *a1 = nlse_rotate(*a1, phase1 * h);
  *a2 = nlse_rotate(*a2, phase2 * h);
#elif HAS_V_
  nlse_coupled_element_v(a1, a2, s1, s2, pair->V1, pair->V2, p, h, pair->alpha1, pair->alpha2, pair->g11,
                         pair->g12, pair->g21, pair->g22, pair->Isat1, pair->Isat2);
#else
  nlse_coupled_element(a1, a2, s1, s2, p, h, pair->alpha1, pair->alpha2, pair->g11, pair->g12,
                       pair->g21, pair->g22, pair->Isat1, pair->Isat2);
#endif
}
INLINE void pair_medium(const struct Pair *pair, float2 *a1, float2 *a2, const float h, const int p) {
  pair_medium_at(pair, a1, a2, a1->x * a1->x + a1->y * a1->y, a2->x * a2->x + a2->y * a2->y, h, p);
}

// A member's Rabi rotation, its cos - 1 and sin (rabi_rotate); zeros where rotation is
// null, which pair_turn skips.
INLINE float2 turn_of(GLOBAL const float *RESTRICT rotation, const size_t member) {
  return rotation == 0 ? make_float2(0.f, 0.f) : make_float2(rotation[2 * member], rotation[2 * member + 1]);
}
INLINE void pair_turn(float2 *a1, float2 *a2, const float2 turn) {
  if (turn.x != 0.f || turn.y != 0.f) rabi_rotate(a1, a2, turn.x, turn.y);
}
#endif

#if PAIR_ && !AXIS_
#define HALF_ (E_ / 2)

// N(dz), the Rabi rotation, N(dz2) at the line's point p.
INLINE void pair_join(const struct Pair *pair, float2 *a1, float2 *a2, const float dz, const float2 turn, const float dz2, const int p) {
  pair_medium(pair, a1, a2, dz, p);
  pair_turn(a1, a2, turn);
  if (dz2 != 0.f) pair_medium(pair, a1, a2, dz2, p);
}

// Line l of each component of a coupled pair, a member's `rows` lines of the first ahead
// of the second's, per group of 2 T_ threads: each half of the group transforms one, as
// line_pass with an increment P, then the halves trade half their points and step both
// components there. P and W hold a component's N_ values after the other's. A line of its
// own (PART_ 0) takes `steps` sub-steps, the halves trading back after each: joins holds
// (dz, dz2) a join_row, rotations `members` rotations a join_row, or null; opens takes the
// opening join first.
PASS(2 * T_) pair_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P, GLOBAL const float2 *RESTRICT part, GLOBAL const float2 *RESTRICT W,
    const int rows, GLOBAL const float *RESTRICT V1, GLOBAL const float *RESTRICT V2,
    const INDEX v1_lines, const INDEX v2_lines, GLOBAL const float *RESTRICT constants,
#if PART_
    const float dz, GLOBAL const float *RESTRICT rotation, const float dz2
#else
    GLOBAL const float *RESTRICT joins, GLOBAL const float *RESTRICT rotations, const int members,
    const int subs, const int steps, const int opens, const int closes
#endif
) {
  GROUP_ARRAY(smem, 2 * PLANES_ * SPAD_);
  const int c = LOCAL_ID / T_, j = LOCAL_ID % T_;
  const size_t l = GROUP_ID, member = l / rows;
  const size_t first = (member * rows + l) * N_, second = first + (size_t)rows * N_;
  const size_t line = c ? second : first;
  LOCAL float *s = smem + c * PLANES_ * SPAD_;
  float2 x[E_], a0[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = src[line + j + m * T_];
#if PART_
  const int sub = 0;
#else
  for (int nth = opens ? -1 : 0; nth < steps; ++nth) {
  const int row = join_row(nth, subs, steps, closes), sub = nth < 0 ? 0 : nth % subs;
  const float dz = joins[2 * row], dz2 = joins[2 * row + 1];
  GLOBAL const float *rotation = rotations == 0 ? rotations : rotations + 2 * (size_t)row * members;
  if (nth >= 0) {
#endif
#pragma unroll
  for (int m = 0; m < E_; ++m) a0[m] = x[m];
  fft(x, j, tw, s, 1, 0, SPAD_, -1);
#if PART_
  if (part != 0) {  // tested at run time, as line_pass does
    float2 y[E_];
#pragma unroll
    for (int m = 0; m < E_; ++m) y[m] = part[line + j + m * T_];
    fft(y, j, tw, s, 1, 0, SPAD_, -1);
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cadd(cmul(x[m], CONSTANT_AT(W, c * N_ + j + m * T_)), y[m]);
  }
#endif
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], CONSTANT_AT(P, (2 * sub + c) * N_ + j + m * T_));
  fft(x, j, tw, s, 1, 0, SPAD_, 1);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cadd(a0[m], x[m]);
#if !PART_
  }
#endif
  // The first component steps the line's first half, the second its second: the other
  // half goes through one plane, re in its first half and im in its second.
  const int mul = 1, off = 0;  // SIDX's
#pragma unroll
  for (int m = 0; m < HALF_; ++m) {
    const float2 v = c ? x[m] : x[m + HALF_];
    s[SIDX(j + m * T_)] = v.x;
    s[SIDX(j + (m + HALF_) * T_)] = v.y;
  }
  SYNC();
  LOCAL float *got = smem + (1 - c) * PLANES_ * SPAD_;
  const struct Pair pair = pair_at(member, V1, V2, (l % v1_lines) * N_, (l % v2_lines) * N_, constants);
  const float2 turn = turn_of(rotation, member);
#if PART_
#define KEEP(m) dst[first + p] = a1; dst[second + p] = a2;
#else
// its own component's point back in x, the other's back where it was read
#define KEEP(m) \
    if (c) x[(m) + HALF_] = a2; else x[m] = a1; \
    got[SIDX(j + (m) * T_)] = c ? a1.x : a2.x; \
    got[SIDX(j + ((m) + HALF_) * T_)] = c ? a1.y : a2.y;
#endif
#define SLOT(m) { \
    const int p = j + ((m) + c * HALF_) * T_; \
    const float2 mine = c ? x[(m) + HALF_] : x[m]; \
    const float2 other = make_float2(got[SIDX(j + (m) * T_)], got[SIDX(j + ((m) + HALF_) * T_)]); \
    float2 a1 = c ? other : mine, a2 = c ? mine : other; \
    pair_join(&pair, &a1, &a2, dz, turn, dz2, p); \
    KEEP(m) \
  }
  EACH_HALF_
#undef SLOT
#if !PART_
  SYNC();
#pragma unroll
  for (int m = 0; m < HALF_; ++m) {
    const float2 v = make_float2(s[SIDX(j + m * T_)], s[SIDX(j + (m + HALF_) * T_)]);
    if (c) x[m] = v; else x[m + HALF_] = v;
  }
  SYNC();
  }
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[line + j + m * T_] = x[m];
#endif
}

#elif POLARITON_
// A driven pair's additive drive at a line: pump and probe its two profiles there, each
// null for none, each times its rate.
struct Kick {
  GLOBAL const float2 *pump, *probe;
  float2 pump_rate, probe_rate;
};
INLINE float2 kicked(const struct Kick *kick, float2 a, const int p) {
  if (kick->pump != 0) a = cadd(a, cmul(kick->pump[p], kick->pump_rate));
  if (kick->probe != 0) a = cadd(a, cmul(kick->probe[p], kick->probe_rate));
  return a;
}

// Line l of each component of an exciton-photon pair: each adds its increment, then N(dz) R K R2
// N(dz2) steps the two (zero dz, null rotation: skipped). The exciton's increment, a number,
// turns[member % planes], takes no transform. part holds the cavity's lines, `rows` a member:
// IFFT(part), after polariton_col, is its increment; its stepped FFT goes back. OPENS_ adds none.
PASS(T_) polariton_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL float2 *part, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT turns, const unsigned int planes, const int rows,
    GLOBAL const float *RESTRICT V1, GLOBAL const float *RESTRICT V2, const INDEX v1_lines,
    const INDEX v2_lines, GLOBAL const float *RESTRICT constants, const float dz,
    GLOBAL const float *RESTRICT rotation, GLOBAL const float2 *RESTRICT pump,
    GLOBAL const float2 *RESTRICT probe, const INDEX pump_lines, const INDEX probe_lines,
    const float2 pump_rate, const float2 probe_rate, GLOBAL const float *RESTRICT rotation2,
    const float dz2) {
  GROUP_ARRAY(smem, SPAD_ * PLANES_);
  const int j = LOCAL_ID;
  const size_t l = GROUP_ID, member = l / rows;
  const size_t first = (member * rows + l) * N_, second = first + (size_t)rows * N_;
  float2 x[E_];
#if !OPENS_
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = part[l * N_ + j + m * T_];
  fft(x, j, tw, smem, 1, 0, SPAD_, 1);
#endif
  const struct Pair pair = pair_at(member, V1, V2, (l % v1_lines) * N_, (l % v2_lines) * N_, constants);
  const float2 turn = turn_of(rotation, member), turn2 = turn_of(rotation2, member);
  const float2 exciton = turns[member % planes];
  const struct Kick kick = {pump == 0 ? pump : pump + (l % pump_lines) * N_,
                            probe == 0 ? probe : probe + (l % probe_lines) * N_, pump_rate, probe_rate};
#if OPENS_
#define INCREMENT(m)
#else
#define INCREMENT(m) a1 = cadd(a1, cmul(a1, exciton)); a2 = cadd(a2, x[m]);
#endif
#define SLOT(m) { \
    const int p = j + (m) * T_; \
    float2 a1 = src[first + p], a2 = src[second + p]; \
    INCREMENT(m) \
    if (dz != 0.f) pair_medium(&pair, &a1, &a2, dz, p); \
    pair_turn(&a1, &a2, turn); \
    a2 = kicked(&kick, a2, p); \
    pair_turn(&a1, &a2, turn2); \
    if (dz2 != 0.f) pair_medium(&pair, &a1, &a2, dz2, p); \
    dst[first + p] = a1; \
    dst[second + p] = a2; \
    x[m] = a2; \
  }
  EACH_SLOT_
#undef SLOT
  fft(x, j, tw, smem, 1, 0, SPAD_, -1);
#pragma unroll
  for (int m = 0; m < E_; ++m) part[l * N_ + j + m * T_] = x[m];
}

#else
#if !PAIR_
// The real-space step of one point, idx its potential's, by medium: Kerr
// (nonlinear_step.cuh; alpha, g and Isat arguments, a sweep's rows of
// KERR_CONSTANTS_, or maps on the grid) or a chi(I) table (chi_medium.h). V is real,
// read where HAS_V_; the launch passes null otherwise. MEDIUM_PARAMS are its arguments, of
// which medium_at makes the medium along a transform: transform `lane` of unit `unit`,
// a unit a line of `size` = N_ points (lane 0), or a grid. v0 is V's index at its first
// point. Unit u takes the sweep's row u / units_per_member, each map's unit u % its
// units, or table u / units_per_table of points nodes (kernels/chi.py).
#if HAS_V_
#define V_AT(idx) medium->V[idx]
#else
#define V_AT(idx) 0.f
#endif
#if MEDIUM_ == MEDIUM_CHI
#define MEDIUM_PARAMS \
    GLOBAL const float2 *RESTRICT table, GLOBAL const float2 *RESTRICT below, const float offset, \
    const float step, const int points, const INDEX units_per_table, GLOBAL unsigned int *peak
#define MEDIUM_ARGS table, below, offset, step, points, units_per_table, peak
// row and below are the unit's table's. largest holds the bits of the largest
// |A|^2 read, which order as the floats do for floats >= 0, NaN above inf.
struct Medium {
  GLOBAL const float *V;
  GLOBAL const float2 *row;
  float2 below;
  float offset, step;
  int points;
  unsigned int largest;
};
INLINE struct Medium medium_at(GLOBAL const float *V, const UINDEX v0, const size_t unit, const size_t size, const size_t lane, MEDIUM_PARAMS) {
  const size_t member = unit / units_per_table;
  struct Medium medium = {V, table + member * points, below[member], offset, step, points, 0u};
  return medium;
}
INLINE float2 medium_step(struct Medium *medium, float2 a, float dz, UINDEX idx) {
  const float sq = a.x * a.x + a.y * a.y;
  medium->largest = max(medium->largest, PEAK_BITS(sq));
  const float2 v = make_float2(V_AT(idx), 0.f);
  return chi_step(a, sq, medium->row, medium->below, medium->points, medium->offset, medium->step, dz, v);
}
#else
struct Medium {
  GLOBAL const float *V;
#if MEDIUM_ == MEDIUM_GRID
  // each at its map's first point of the transform; first: V's index there
  GLOBAL const float *alpha, *g, *Isat;
  UINDEX first;
#else
  float alpha, g, Isat;
#endif
};
#if MEDIUM_ == MEDIUM_GRID
#define KERR(name) medium->name[idx - medium->first]
#define MEDIUM_PARAMS \
    GLOBAL const float *RESTRICT alpha, GLOBAL const float *RESTRICT g, GLOBAL const float *RESTRICT Isat, \
    const INDEX alpha_units, const INDEX g_units, const INDEX Isat_units
#define MEDIUM_ARGS alpha, g, Isat, alpha_units, g_units, Isat_units
#elif MEDIUM_ == MEDIUM_SWEEP
#define KERR(name) medium->name
#define MEDIUM_PARAMS GLOBAL const float *RESTRICT constants, const unsigned int units_per_member
#define MEDIUM_ARGS constants, units_per_member
#else
#define KERR(name) medium->name
#define MEDIUM_PARAMS const float alpha, const float g, const float Isat
#define MEDIUM_ARGS alpha, g, Isat
#endif
INLINE struct Medium medium_at(GLOBAL const float *V, const UINDEX v0, const size_t unit, const size_t size, const size_t lane, MEDIUM_PARAMS) {
#if MEDIUM_ == MEDIUM_GRID
  struct Medium medium = {V, alpha + (unit % alpha_units) * size + lane, g + (unit % g_units) * size + lane,
                          Isat + (unit % Isat_units) * size + lane, v0};
#elif MEDIUM_ == MEDIUM_SWEEP
  GLOBAL const float *own = constants + KERR_CONSTANTS_ * ((unsigned int)unit / units_per_member);
  struct Medium medium = {V, own[0], own[1], own[2]};
#else
  struct Medium medium = {V, alpha, g, Isat};
#endif
  return medium;
}
// The step of a, its index and its saturation read at a_sq.
INLINE float2 medium_step_at(struct Medium *medium, float2 a, const float a_sq, float dz, UINDEX idx) {
#if !HAS_LOSS_
#if HAS_SAT_
  const float sat = 1.f / (1.f + a_sq / KERR(Isat));
#else
  const float sat = 1.f;
#endif
  return nlse_rotate(a, (KERR(g) * a_sq * sat + V_AT(idx)) * dz);
#elif HAS_V_
  return nlse_nonlinear_element_v(a, a_sq, medium->V, idx, dz, KERR(alpha), KERR(g), KERR(Isat));
#else
  return nlse_nonlinear_element(a, a_sq, idx, dz, KERR(alpha), KERR(g), KERR(Isat));
#endif
}
INLINE float2 medium_step(struct Medium *medium, float2 a, float dz, UINDEX idx) {
  return medium_step_at(medium, a, a.x * a.x + a.y * a.y, dz, idx);
}
#if AXIS_ == AXIS_RK4
// dA/dz of the medium's step, as the backends' square_mod_rk4_stage.
INLINE float2 medium_slope(struct Medium *medium, float2 a, UINDEX idx) {
  const float sq = a.x * a.x + a.y * a.y;
#if HAS_SAT_
  const float sat = 1.f / (1.f + sq / KERR(Isat));
#else
  const float sat = 1.f;
#endif
  const float i = KERR(g) * sq * sat + V_AT(idx);
#if HAS_LOSS_
  const float r = -(KERR(alpha) * sat);
  return make_float2(r * a.x - i * a.y, r * a.y + i * a.x);
#else
  return make_float2(-i * a.y, i * a.x);
#endif
}
#endif
#endif
#endif

#if AXIS_
// The groups' transforms: C_ columns of a grid, or a line, the unit V and the medium
// count by a grid or a line; `across` is a grid's nx for the first, its ny for the second.
#if COLUMN_
#define axis_pass axis_col
#define intensity_pass intensity_col
#define smooth_pass smooth_col
#define nonlocal_pass nonlocal_col
#define pair_intensity_pass pair_intensity_col
#define pair_nonlocal_pass pair_nonlocal_col
#define rk4_pass rk4_col
#define UNIT_ ((size_t)MEMBER)
#define SIZE_ ((size_t)N_ * across)
#define LANE_ (GROUP_ID * C_ + LOCAL_ID % C_)  // 32 bits, as col_pass's
#define STRIDE_ across
#define GRID_ MEMBER
#define HALF_FIRST_ ((size_t)MEMBER * (N_ / 2 + 1) * across + LANE_)
#else
#define axis_pass axis_line
#define intensity_pass intensity_line
#define smooth_pass smooth_line
#define nonlocal_pass nonlocal_line
#define pair_intensity_pass pair_intensity_line
#define pair_nonlocal_pass pair_nonlocal_line
#define rk4_pass rk4_line
#define UNIT_ ((size_t)GROUP_ID)
#define SIZE_ N_
#define LANE_ 0
#define STRIDE_ 1
#define GRID_ (GROUP_ID / across)
#define HALF_FIRST_ ((size_t)GROUP_ID * s_line)
#endif

// a += IFFT(P FFT(a)) of a thread's slots, a 1D step of increment P.
INLINE void axis_increment(float2 *a, const int j, GLOBAL const float2 *RESTRICT tw, LOCAL float *s, GLOBAL const float2 *RESTRICT P) {
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = a[m];
  round_trip(x, j, tw, s, C_, LOCAL_ID % C_, SPAD_ * C_, P);
#pragma unroll
  for (int m = 0; m < E_; ++m) a[m] = cadd(a[m], x[m]);
}

#if AXIS_ == AXIS_STEP
// [+ IFFT(P1 FFT)] [N(dz)] [+ IFFT(P2 FFT)] along one axis of the (*, ny, nx) grids, src
// into dst (src may be dst). A linear step is exp(f(ky)) exp(g(kx)), an increment an
// axis, in either order: so a pass ends one step's, takes N, and begins the next's.
// Grid g takes row g % planes of P1 and P2. V has v_units units.
PASS(C_ * T_) axis_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P1, GLOBAL const float2 *RESTRICT P2, const int planes,
    const int across, GLOBAL const float *RESTRICT V, const INDEX v_units, const float dz, MEDIUM_PARAMS) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int j = LOCAL_ID / C_, plane = (GRID_ % planes) * N_;
  const size_t first = UNIT_ * SIZE_ + LANE_;
  float2 a[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) a[m] = src[first + (size_t)(j + m * T_) * STRIDE_];
#if IN_
  axis_increment(a, j, tw, smem, P1 + plane);
#endif
#if NL_
  const UINDEX v0 = (UNIT_ % v_units) * SIZE_ + LANE_;
  struct Medium medium = medium_at(V, v0, UNIT_, SIZE_, LANE_, MEDIUM_ARGS);
#define SLOT(m) a[m] = medium_step(&medium, a[m], dz, v0 + (UINDEX)(j + (m) * T_) * STRIDE_);
  EACH_SLOT_
#undef SLOT
#endif
#if OUT_
  axis_increment(a, j, tw, smem, P2 + plane);
#endif
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[first + (size_t)(j + m * T_) * STRIDE_] = a[m];
#if NL_ && MEDIUM_ == MEDIUM_CHI
  PEAK_RAISE(peak, PEAK_FLOAT(medium.largest));
#endif
}

#elif AXIS_ == AXIS_RK4
// a + w b.
INLINE float2 axpy(const float2 a, const float w, const float2 b) {
  return make_float2(a.x + w * b.x, a.y + w * b.y);
}

// An RK4 step in four passes of alternating axes, D this axis's term of the linear
// operator. A pass ends stage STAGE_ with its term, k = p + D x, and, but for a run's
// LAST_, opens the next with p = N(x) + D x. STAGE_ 0 only opens, a run's first. u is
// the step's field, y the stage's, s the sum of slopes, p the open slope.
PASS(C_ * T_) rk4_pass(
    GLOBAL float2 *RESTRICT u, GLOBAL float2 *RESTRICT y, GLOBAL float2 *RESTRICT s, GLOBAL float2 *RESTRICT p,
    GLOBAL const float2 *RESTRICT tw, GLOBAL const float2 *RESTRICT D, const int planes, const int across,
    GLOBAL const float *RESTRICT V, const INDEX v_units, const float dz, MEDIUM_PARAMS) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int j = LOCAL_ID / C_, plane = (GRID_ % planes) * N_;
  const size_t first = UNIT_ * SIZE_ + LANE_;
  float2 x[E_];
#if !LAST_
  float2 b[E_];
#endif
#pragma unroll
  for (int m = 0; m < E_; ++m) {
    const size_t i = first + (size_t)(j + m * T_) * STRIDE_;
#if STAGE_ <= 1
    b[m] = x[m] = u[i];
#elif STAGE_ == 2
    x[m] = axpy(u[i], 0.5f * dz, s[i]);
#else
    x[m] = y[i];
#endif
  }
#if STAGE_
  round_trip(x, j, tw, smem, C_, LOCAL_ID % C_, SPAD_ * C_, D + plane);
#pragma unroll
  for (int m = 0; m < E_; ++m) {
    const size_t i = first + (size_t)(j + m * T_) * STRIDE_;
    const float2 k = cadd(p[i], x[m]);
#if STAGE_ == 1
    s[i] = k;
    x[m] = axpy(b[m], 0.5f * dz, k);
#elif STAGE_ == 2
    s[i] = axpy(s[i], 2.f, k);
    y[i] = x[m] = axpy(u[i], 0.5f * dz, k);
#elif STAGE_ == 3
    // u takes the sum of slopes but the last, so stage 4 reads no s
    const float2 a = u[i];
    u[i] = axpy(a, dz / 6.f, axpy(s[i], 2.f, k));
    y[i] = x[m] = axpy(a, dz, k);
#else
    u[i] = x[m] = axpy(u[i], dz / 6.f, k);
#endif
  }
#endif
#if !LAST_
  const UINDEX v0 = (UNIT_ % v_units) * SIZE_ + LANE_;
  struct Medium medium = medium_at(V, v0, UNIT_, SIZE_, LANE_, MEDIUM_ARGS);
#define SLOT(m) b[m] = medium_slope(&medium, x[m], v0 + (UINDEX)(j + (m) * T_) * STRIDE_);
  EACH_SLOT_
#undef SLOT
  round_trip(x, j, tw, smem, C_, LOCAL_ID % C_, SPAD_ * C_, D + plane);
#pragma unroll
  for (int m = 0; m < E_; ++m) p[first + (size_t)(j + m * T_) * STRIDE_] = cadd(b[m], x[m]);
#endif
}

#elif AXIS_ == AXIS_SMOOTH
// The other axis of S: forward, x scale / (1 + own[k] + other[lane]), back, in place.
// S's transforms are `across` apart down its columns, `across` a grid along its lines.
PASS(C_ * T_) smooth_pass(
    GLOBAL float2 *RESTRICT S, GLOBAL const float2 *RESTRICT tw, GLOBAL const float *RESTRICT own,
    GLOBAL const float *RESTRICT other, const int across, const float scale) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int j = LOCAL_ID / C_;
  const size_t first = UNIT_ * SIZE_ + LANE_;
#if COLUMN_
  const float q = 1.f + CONSTANT_AT(other, LANE_);
#else
  const float q = 1.f + CONSTANT_AT(other, GROUP_ID % across);
#endif
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = S[first + (size_t)(j + m * T_) * STRIDE_];
  fft(x, j, tw, smem, C_, LOCAL_ID % C_, SPAD_ * C_, -1);
#pragma unroll
  for (int m = 0; m < E_; ++m) {
    const float r = scale / (q + CONSTANT_AT(own, j + m * T_));
    x[m] = make_float2(r * x[m].x, r * x[m].y);
  }
  fft(x, j, tw, smem, C_, LOCAL_ID % C_, SPAD_ * C_, 1);
#pragma unroll
  for (int m = 0; m < E_; ++m) S[first + (size_t)(j + m * T_) * STRIDE_] = x[m];
}

#elif PAIR_
// A pair's two intensities are one complex S = FFT(|a1|^2 + i |a2|^2), on the whole grid:
// the response is real and even, so the parts of its inverse are the two smoothed ones,
// each with a rounding error of the larger one's scale.

// The first point of component c's transform: the grids are two a pair, S's and V's one.
INLINE size_t component_at(const int c, const int across) {
  return UNIT_ * SIZE_ + LANE_ + (size_t)(GRID_ + c) * N_ * across;
}
// S = the transform of the two components' intensities along this axis.
INLINE void intensities_out(float2 *x, GLOBAL float2 *S, const int across, const int j, GLOBAL const float2 *RESTRICT tw, LOCAL float *s) {
  fft(x, j, tw, s, C_, LOCAL_ID % C_, SPAD_ * C_, -1);
#pragma unroll
  for (int m = 0; m < E_; ++m) S[UNIT_ * SIZE_ + LANE_ + (size_t)(j + m * T_) * STRIDE_] = x[m];
}
INLINE float square(const float2 a) { return a.x * a.x + a.y * a.y; }

#if AXIS_ == AXIS_INTENSITY
// Component c of src into a, [+ IFFT(P FFT)] along one axis, then into dst.
INLINE void component_in(
    const int c, float2 *a, GLOBAL const float2 *src, GLOBAL float2 *dst, const int j,
    GLOBAL const float2 *RESTRICT tw, LOCAL float *s, GLOBAL const float2 *RESTRICT P,
    const int planes, const int across) {
  const size_t first = component_at(c, across);
#pragma unroll
  for (int m = 0; m < E_; ++m) a[m] = src[first + (size_t)(j + m * T_) * STRIDE_];
#if IN_
  axis_increment(a, j, tw, s, P + ((2 * GRID_ + c) % planes) * N_);
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[first + (size_t)(j + m * T_) * STRIDE_] = a[m];
#endif
}

// intensity_pass of a coupled pair: its two components, then their S.
PASS(C_ * T_) pair_intensity_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL float2 *RESTRICT S, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P, const int planes, const int across) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int j = LOCAL_ID / C_;
  float2 x[E_], a[E_];
  component_in(0, a, src, dst, j, tw, smem, P, planes, across);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m].x = square(a[m]);
  component_in(1, a, src, dst, j, tw, smem, P, planes, across);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m].y = square(a[m]);
  intensities_out(x, S, across, j, tw, smem);
}

#else
// Component c's [+ IFFT(P FFT)] along one axis, then into dst.
INLINE void component_out(
    const int c, float2 *a, GLOBAL float2 *dst, const int j, GLOBAL const float2 *RESTRICT tw,
    LOCAL float *s, GLOBAL const float2 *RESTRICT P, const int planes, const int across) {
  const size_t first = component_at(c, across);
#if OUT_
  axis_increment(a, j, tw, s, P + ((2 * GRID_ + c) % planes) * N_);
#endif
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[first + (size_t)(j + m * T_) * STRIDE_] = a[m];
}

// nonlocal_pass of a coupled pair: N(dz) of both components by both smoothed
// intensities, then the member's Rabi rotation (null for none), then as nonlocal_pass.
PASS(C_ * T_) pair_nonlocal_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL float2 *RESTRICT S, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P, const int planes, const int across,
    GLOBAL const float *RESTRICT V1, GLOBAL const float *RESTRICT V2, const INDEX v1_units,
    const INDEX v2_units, GLOBAL const float *RESTRICT constants, const float dz,
    GLOBAL const float *RESTRICT rotation) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int j = LOCAL_ID / C_;
  const size_t first = component_at(0, across), second = component_at(1, across);
  float2 x[E_], a1[E_], a2[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = S[UNIT_ * SIZE_ + LANE_ + (size_t)(j + m * T_) * STRIDE_];
  fft(x, j, tw, smem, C_, LOCAL_ID % C_, SPAD_ * C_, 1);
#pragma unroll
  for (int m = 0; m < E_; ++m) {
    a1[m] = src[first + (size_t)(j + m * T_) * STRIDE_];
    a2[m] = src[second + (size_t)(j + m * T_) * STRIDE_];
  }
  const struct Pair pair = pair_at(GRID_, V1, V2, (UNIT_ % v1_units) * SIZE_ + LANE_,
                                   (UNIT_ % v2_units) * SIZE_ + LANE_, constants);
  const float2 turn = turn_of(rotation, GRID_);
#define SLOT(m) \
  pair_medium_at(&pair, &a1[m], &a2[m], x[m].x, x[m].y, dz, (UINDEX)(j + (m) * T_) * STRIDE_); \
  pair_turn(&a1[m], &a2[m], turn);
  EACH_SLOT_
#undef SLOT
#if AGAIN_
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = make_float2(square(a1[m]), square(a2[m]));
#endif
  component_out(0, a1, dst, j, tw, smem, P, planes, across);
  component_out(1, a2, dst, j, tw, smem, P, planes, across);
#if AGAIN_
  intensities_out(x, S, across, j, tw, smem);
#endif
}
#endif

#else
// S = the transform of |a|^2 along this axis, 0 to N_/2: the rest is its conjugate.
INLINE void intensity_out(const float2 *a, GLOBAL float2 *S, const int stride, const int j, GLOBAL const float2 *RESTRICT tw, LOCAL float *s) {
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = make_float2(a[m].x * a[m].x + a[m].y * a[m].y, 0.f);
  fft(x, j, tw, s, C_, LOCAL_ID % C_, SPAD_ * C_, -1);
#pragma unroll
  for (int m = 0; m < E_ / 2; ++m) S[(size_t)(j + m * T_) * stride] = x[m];
  if (j == 0) S[(size_t)(N_ / 2) * stride] = x[E_ / 2];
}

#if AXIS_ == AXIS_INTENSITY
// [+ IFFT(P FFT)] along one axis, src into dst (src may be dst; without the increment
// dst is not written), then S. A line of S is `s_line` points.
PASS(C_ * T_) intensity_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL float2 *RESTRICT S, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P, const int planes, const int across, const int s_line) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int j = LOCAL_ID / C_;
  const size_t first = UNIT_ * SIZE_ + LANE_;
  float2 a[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) a[m] = src[first + (size_t)(j + m * T_) * STRIDE_];
#if IN_
  axis_increment(a, j, tw, smem, P + (GRID_ % planes) * N_);
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[first + (size_t)(j + m * T_) * STRIDE_] = a[m];
#endif
  intensity_out(a, S + HALF_FIRST_, STRIDE_, j, tw, smem);
}

#else
// The smoothed |A|^2 back from S, N(dz) of src by it into dst (src may be dst), then
// [+ IFFT(P FFT)], or S again of the stepped field, for a second N.
PASS(C_ * T_) nonlocal_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL float2 *RESTRICT S, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P, const int planes, const int across, const int s_line,
    GLOBAL const float *RESTRICT V, const INDEX v_units, const float dz, MEDIUM_PARAMS) {
  GROUP_ARRAY(smem, SPAD_ * C_ * PLANES_);
  const int j = LOCAL_ID / C_;
  const size_t first = UNIT_ * SIZE_ + LANE_, sfirst = HALF_FIRST_;
  float2 x[E_], a[E_];
  // Re sum over k <= N_/2 of c_k S_k exp(2i pi k p / N_), c = 1, 2, .., 2, 1.
#pragma unroll
  for (int m = 0; m < E_ / 2; ++m) {
    const float2 v = S[sfirst + (size_t)(j + m * T_) * STRIDE_];
    const float c = j + m * T_ == 0 ? 1.f : 2.f;
    x[m] = make_float2(c * v.x, c * v.y);
    x[m + E_ / 2] = make_float2(0.f, 0.f);
  }
  if (j == 0) x[E_ / 2] = S[sfirst + (size_t)(N_ / 2) * STRIDE_];
  fft(x, j, tw, smem, C_, LOCAL_ID % C_, SPAD_ * C_, 1);
#pragma unroll
  for (int m = 0; m < E_; ++m) a[m] = src[first + (size_t)(j + m * T_) * STRIDE_];
  const UINDEX v0 = (UNIT_ % v_units) * SIZE_ + LANE_;
  struct Medium medium = medium_at(V, v0, UNIT_, SIZE_, LANE_, MEDIUM_ARGS);
#define SLOT(m) a[m] = medium_step_at(&medium, a[m], x[m].x, dz, v0 + (UINDEX)(j + (m) * T_) * STRIDE_);
  EACH_SLOT_
#undef SLOT
#if OUT_
  axis_increment(a, j, tw, smem, P + (GRID_ % planes) * N_);
#endif
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[first + (size_t)(j + m * T_) * STRIDE_] = a[m];
#if AGAIN_
  intensity_out(a, S + sfirst, STRIDE_, j, tw, smem);
#endif
}
#endif
#endif

#else
// A line of N_ points per group of T_ threads: [N(pre_dz)] [FFT] [+ FFT(part)] [x P]
// [IFFT] [+ line read] [N(dz)]; a zero dz or null part skips its part, a null P both
// transforms. P an increment: its IFFT adds to the line read. PART_: col_pass's output
// x W joins. V line l % v_lines. src may be dst: a group reads its line before it writes.
// A chi(I) medium raises *peak to the largest |A|^2 it read. One build per medium and
// PART_: a kernel holding two cost 1-6% at 1024^2 and 2048 (RTX 3050, CUDA).
// A line of its own (PART_ 0) takes `steps` sub-steps after N(pre_dz): P holds each of the
// `subs` increments after the other, dzs a join_row's length, null for none.
PASS(T_) line_pass(
    GLOBAL const float2 *src, GLOBAL float2 *dst, GLOBAL const float2 *RESTRICT tw,
    GLOBAL const float2 *RESTRICT P, GLOBAL const float2 *RESTRICT part, GLOBAL const float2 *RESTRICT W,
    GLOBAL const float *RESTRICT V, const INDEX v_lines, const float pre_dz,
#if PART_
    const float dz,
#else
    GLOBAL const float *RESTRICT dzs, const int subs, const int steps, const int closes,
#endif
    MEDIUM_PARAMS) {
  GROUP_ARRAY(smem, SPAD_ * PLANES_);
  const int j = LOCAL_ID;
  const size_t line = GROUP_ID;
  const UINDEX v0 = (line % v_lines) * N_ + j;
  struct Medium medium = medium_at(V, v0 - j, line, N_, 0, MEDIUM_ARGS);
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
#if PART_
  const int sub = 0;
#else
  for (int nth = 0; nth < steps; ++nth) {
  const int sub = nth % subs;
  const float dz = dzs == 0 ? 0.f : dzs[join_row(nth, subs, steps, closes)];
#pragma unroll
  for (int m = 0; m < E_; ++m) a0[m] = x[m];
#endif
  if (P != 0) fft(x, j, tw, smem, 1, 0, SPAD_, -1);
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
    for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], CONSTANT_AT(P, sub * N_ + j + m * T_));
    fft(x, j, tw, smem, 1, 0, SPAD_, 1);
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cadd(a0[m], x[m]);
  }
#define SLOT(m) x[m] = medium_step(&medium, x[m], dz, v0 + (m) * T_);
  if (dz != 0.f) { EACH_SLOT_ }
#undef SLOT
#if !PART_
  }
#endif
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[line * N_ + j + m * T_] = x[m];
#if MEDIUM_ == MEDIUM_CHI
  PEAK_RAISE(peak, PEAK_FLOAT(medium.largest));
#endif
}
#endif
#endif
#endif
