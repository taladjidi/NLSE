// The fused-axis split step, complex64: a 2D step is two passes (col_pass, then
// line_pass, line_pass_chi or pair_pass; or polariton_col, then polariton_pass) and a 1D
// step one, each from real space to real space, each adding the increment
// IFFT((P - 1)/N FFT(A)) to the field (NLSE._steps_by_increment). Stockham FFTs, E_ points per thread in
// registers, natural order in and out. nonlinear_step.cuh and chi_medium.h's
// device functions (templating.chi_source) are prepended; N_, E_, C_,
// COL_MINB_, RADICES_ (the stage radices, each at most E_), SPAD_ (floats of a
// padded line), PAD_SHIFT_ (a float of padding every 2**PAD_SHIFT_),
// KERR_CONSTANTS_ (alpha, g and Isat: floats a member's row holds), SWEEP_
// (1: line_pass reads them per member), GRID_ (1: line_pass reads alpha, g and
// Isat at the point, from maps), PAIR_ (1: builds pair_pass), POLARITON_ (1: builds
// polariton_pass and polariton_col) and PAIR_CONSTANTS_ (floats a pair's row holds)
// come from cupy_fused_axis.py as -D options.

#define T_ (N_ / E_)

__device__ __forceinline__ float2 cmul(float2 a, float2 b) { return make_float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
__device__ __forceinline__ float2 cadd(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 csub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }

// cos(2 pi k / 16); sin(2 pi k / 16) = cos16(k - 4)
__device__ __forceinline__ float cos16(int k) {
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
template <int R> __device__ __forceinline__ int bitrev(int i) {
  constexpr int bits = R == 16 ? 4 : R == 8 ? 3 : R == 4 ? 2 : 1;
  return (((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3)) >> (4 - bits);
}

// Butterflies of width LEN on the slots x[b + bitrev(i)*B], in place: recursion, as nvcc
// leaves a shifting loop counter rolled. Output i ends in slot b + bitrev(i)*B.
template <int R, int B, int LEN, int DIR> __device__ __forceinline__ void dft_pass(float2 (&x)[E_], int b) {
  if constexpr (LEN <= R) {
#pragma unroll
    for (int i = 0; i < R; i += LEN) {
#pragma unroll
      for (int k = 0; k < LEN / 2; ++k) {
        const int q = k * (16 / LEN);
        const float2 w = make_float2(cos16(q), DIR * cos16(q - 4));
        float2& lo = x[b + bitrev<R>(i + k) * B];
        float2& hi = x[b + bitrev<R>(i + k + LEN / 2) * B];
        const float2 a = lo, c = (k == 0) ? hi : cmul(hi, w);
        lo = cadd(a, c); hi = csub(a, c);
      }
    }
    dft_pass<R, B, LEN * 2, DIR>(x, b);
  }
}

// Slot m of a thread holds position j + m*T_ of its line, in and out of every transform.
__device__ __forceinline__ int sidx(int p, int mul, int off) { return (p + (p >> PAD_SHIFT_)) * mul + off; }

// One Stockham stage: radix R, NS points already combined. Outputs go to shared memory
// (re at s, im at s + imo); the canonical slots are read back after one barrier.
template <int R, int NS, int DIR, bool LAST>
__device__ __forceinline__ void stage(float2 (&x)[E_], int j, const float2* __restrict__ tw, float* s, int mul, int off, int imo) {
  constexpr int B = E_ / R;
  float* sre = s;
  float* sim = s + imo;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int jb = j + b * T_;
    const int k = jb & (NS - 1);
    if (NS > 1) {
      // w^r = (w^4)^a w^c, r = 4a + c, from two loads: at most 3 products deep
      const int step = k * (N_ / (NS * R));
      float2 w1 = __ldg(&tw[step]);
      float2 w4 = __ldg(&tw[(R > 4 ? 4 : 0) * step]);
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
    dft_pass<R, B, 2, DIR>(x, b);
    const int base = (jb - k) * R + k;
    if (!LAST) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float2 v = x[b + bitrev<R>(r) * B];
        sre[sidx(base + r * NS, mul, off)] = v.x;
        sim[sidx(base + r * NS, mul, off)] = v.y;
      }
    } else {
      float2 y[R];
#pragma unroll
      for (int r = 0; r < R; ++r) y[r] = x[b + bitrev<R>(r) * B];
#pragma unroll
      for (int r = 0; r < R; ++r) x[b + r * B] = y[r];
    }
  }
  if (LAST) return;
  __syncthreads();
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = make_float2(sre[sidx(j + m * T_, mul, off)], sim[sidx(j + m * T_, mul, off)]);
  __syncthreads();
}

// The stages of one transform, NS points combined so far: one per radix, the last
// landing in the canonical slots.
template <int DIR, int NS, int R, int... REST>
__device__ __forceinline__ void stages(float2 (&x)[E_], int j, const float2* __restrict__ tw, float* s, int mul, int off, int imo) {
  stage<R, NS, DIR, sizeof...(REST) == 0>(x, j, tw, s, mul, off, imo);
  if constexpr (sizeof...(REST) > 0) stages<DIR, NS * R, REST...>(x, j, tw, s, mul, off, imo);
}

// Unnormalized transform of the thread's slots: DIR -1 forward, +1 inverse.
template <int DIR> __device__ __forceinline__ void fft(float2 (&x)[E_], int j, const float2* __restrict__ tw, float* s, int mul, int off, int imo) {
  stages<DIR, 1, RADICES_>(x, j, tw, s, mul, off, imo);
}

// The real-space step of one point, idx its potential's, by medium: Kerr
// (nonlinear_step.cuh) or a chi(I) table (chi_medium.h, prepended for
// line_pass_chi). V is null for no potential, or a real one.
struct Kerr {
  const float* V;
  float alpha, g, Isat;
  __device__ __forceinline__ float2 operator()(float2 a, float dz, unsigned long long idx) {
    const float a_sq = a.x * a.x + a.y * a.y;
    return V == nullptr ? nlse_nonlinear_element(a, a_sq, idx, dz, alpha, g, Isat)
                        : nlse_nonlinear_element(a, a_sq, V, idx, dz, alpha, g, Isat);
  }
};

// A Kerr medium on the grid: alpha, g and Isat at the point. Each pointer is at its
// map's line, first the index of that line's first point in V.
struct GridKerr {
  const float* V;
  const float* alpha;
  const float* g;
  const float* Isat;
  unsigned long long first;
  __device__ __forceinline__ float2 operator()(float2 a, float dz, unsigned long long idx) {
    const float a_sq = a.x * a.x + a.y * a.y;
    const unsigned long long p = idx - first;
    return V == nullptr ? nlse_nonlinear_element(a, a_sq, idx, dz, alpha[p], g[p], Isat[p])
                        : nlse_nonlinear_element(a, a_sq, V, idx, dz, alpha[p], g[p], Isat[p]);
  }
};

// row and below are the line's table's. largest holds the bits of the largest
// |A|^2 read, which order as the floats do for floats >= 0, NaN above inf.
struct Chi {
  const float* V;
  const float2* row;
  float2 below;
  float offset, step;
  int points;
  unsigned int largest;
  __device__ __forceinline__ float2 operator()(float2 a, float dz, unsigned long long idx) {
    const float sq = a.x * a.x + a.y * a.y;
    largest = max(largest, __float_as_uint(sq));
    const float2 v = make_float2(V == nullptr ? 0.f : V[idx], 0.f);
    return chi_step(a, sq, row, below, points, offset, step, dz, v);
  }
};

// Slot M on: recursion, as a loop over x[] here is left rolled and sends x[] to local memory.
template <int M, class Medium>
__device__ __forceinline__ void nonlinear(float2 (&x)[E_], float dz, Medium& medium, unsigned long long v0) {
  if constexpr (M < E_) {
    x[M] = medium(x[M], dz, v0 + M * T_);
    nonlinear<M + 1>(x, dz, medium, v0);
  }
}

// A line of N_ points per block of T_ threads: [N(pre_dz)] [FFT] [+ FFT(part)] [x P]
// [IFFT] [+ line read] [N(dz)]; a zero dz, null P/part or zero flag skips its part.
// P an increment: its IFFT adds to the line read. PART: col_pass's output x W joins.
// V line l % v_lines. src may be dst: a block reads its line before it writes.
template <bool PART, class Medium>
__device__ __forceinline__ void line_steps(
    const float2* src, float2* dst, const float2* __restrict__ tw, const float2* __restrict__ P,
    const float2* __restrict__ part, const float2* __restrict__ W,
    long long v_lines, float pre_dz, int fwd_first, int inv, float dz, Medium& medium) {
  extern __shared__ float smem[];
  const int j = threadIdx.x;
  const size_t line = blockIdx.x;
  const unsigned long long v0 = (line % v_lines) * N_ + j;
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = src[line * N_ + j + m * T_];
  // The line read, kept for "+ A": 8-12% faster than reading src again (RTX 3050).
  float2 a0[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) a0[m] = x[m];
  if (pre_dz != 0.f) nonlinear<0>(x, pre_dz, medium, v0);
  if (fwd_first) fft<-1>(x, j, tw, smem, 1, 0, SPAD_);
  // Tested at run time still: unconditional, nvcc loads part before the line's FFT,
  // 126 registers against 76 and 13% slower (2048, 8 slots, RTX 3050).
  if (PART && part != nullptr) {
    float2 y[E_];
#pragma unroll
    for (int m = 0; m < E_; ++m) y[m] = part[line * N_ + j + m * T_];
    fft<-1>(y, j, tw, smem, 1, 0, SPAD_);
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cadd(cmul(x[m], __ldg(&W[j + m * T_])), y[m]);
  }
  if (P != nullptr) {
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], __ldg(&P[j + m * T_]));
  }
  if (inv) fft<1>(x, j, tw, smem, 1, 0, SPAD_);
  if (P != nullptr) {
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cadd(a0[m], x[m]);
  }
  if (dz != 0.f) nonlinear<0>(x, dz, medium, v0);
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[line * N_ + j + m * T_] = x[m];
}

// A line's steps in a Kerr medium (alpha, g, Isat as nonlinear_step.cuh takes them):
// arguments, with SWEEP_ the constants' row l / lines_per_member, with GRID_ maps of
// whole lines, line l reading its map's line l % its lines, as V's. One build per
// form and per PART: a kernel holding both cost 1-2% at 1024^2, one holding a grid's
// y[] 6% at 2048 (chi), RTX 3050.
template <bool PART> __global__ void __launch_bounds__(T_) line_pass(
    const float2* src, float2* dst, const float2* __restrict__ tw, const float2* __restrict__ P,
    const float2* __restrict__ part, const float2* __restrict__ W,
    const float* __restrict__ V, long long v_lines, float pre_dz, int fwd_first, int inv,
#if SWEEP_
    float dz, const float* __restrict__ constants, unsigned int lines_per_member) {
  const float* own = constants + KERR_CONSTANTS_ * (blockIdx.x / lines_per_member);
  Kerr medium{V, own[0], own[1], own[2]};
#elif GRID_
    float dz, const float* __restrict__ alpha, const float* __restrict__ g,
    const float* __restrict__ Isat, long long alpha_lines, long long g_lines,
    long long Isat_lines) {
  const unsigned long long l = blockIdx.x;
  GridKerr medium{V, alpha + (l % alpha_lines) * N_, g + (l % g_lines) * N_,
                  Isat + (l % Isat_lines) * N_, (l % v_lines) * N_};
#else
    float dz, float alpha, float g, float Isat) {
  Kerr medium{V, alpha, g, Isat};
#endif
  line_steps<PART>(src, dst, tw, P, part, W, v_lines, pre_dz, fwd_first, inv, dz, medium);
}

// The steps of a line in a chi(I) medium: line l reads table row l / lines_per_table
// of points nodes (kernels/chi.py), and raises *peak to the largest |A|^2 it read.
template <bool PART> __global__ void __launch_bounds__(T_) line_pass_chi(
    const float2* src, float2* dst, const float2* __restrict__ tw, const float2* __restrict__ P,
    const float2* __restrict__ part, const float2* __restrict__ W,
    const float* __restrict__ V, long long v_lines, float pre_dz, int fwd_first, int inv,
    float dz, const float2* __restrict__ table, const float2* __restrict__ below,
    float offset, float step, int points, long long lines_per_table, unsigned int* peak) {
  const long long member = blockIdx.x / lines_per_table;
  Chi medium{V, table + member * points, below[member], offset, step, points, 0u};
  line_steps<PART>(src, dst, tw, P, part, W, v_lines, pre_dz, fwd_first, inv, dz, medium);
  PEAK_RAISE(peak, __uint_as_float(medium.largest));
}

constexpr int FORWARD = -1, INVERSE = 1;

// C_ columns of an (N_, nx) grid per block, from a to o: FFT down the column, x the
// increment's factor (1/N in it), IFFT. Row ky of column kx takes factor[ky], or its own
// where the factor is on the GRID.
template <bool GRID> __device__ __forceinline__ void column_steps(
    const float2* a, float2* o, const float2* __restrict__ tw, const float2* __restrict__ factor, int nx) {
  extern __shared__ float smem[];
  const int c = threadIdx.x % C_, j = threadIdx.x / C_;
  const size_t kx = blockIdx.x * C_ + c;
  a += kx;
  o += kx;
  factor += GRID ? kx : 0;
  const size_t stride = GRID ? nx : 1;
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = a[(size_t)(j + m * T_) * nx];
  fft<FORWARD>(x, j, tw, smem, C_, c, SPAD_ * C_);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], __ldg(&factor[(j + m * T_) * stride]));
  fft<INVERSE>(x, j, tw, smem, C_, c, SPAD_ * C_);
#pragma unroll
  for (int m = 0; m < E_; ++m) o[(size_t)(j + m * T_) * nx] = x[m];
}

// The columns by rows[ky], the increment's row factor, blockIdx.y the grid of the batch.
// Grid g takes factor g % row_factors: 1, or a coupled pair's component's.
extern "C" __global__ void __launch_bounds__(C_ * T_, COL_MINB_) col_pass(
    const float2* __restrict__ A, float2* __restrict__ out, const float2* __restrict__ tw,
    const float2* __restrict__ rows, int nx, int row_factors) {
  const size_t grid = (size_t)blockIdx.y * N_ * nx;
  column_steps<false>(A + grid, out + grid, tw, rows + (blockIdx.y % row_factors) * N_, nx);
}

#if PAIR_ || POLARITON_
// A coupled pair's medium at a line: V1 and V2 its components' potentials there
// (both or neither null), own its member's constants, in nlse_coupled_element's
// order, rotation its cos - 1 and sin (rabi_rotate), null for no Rabi coupling.
struct Pair {
  const float* V1;
  const float* V2;
  const float* own;
  const float* rotation;
  float dz, dz2;
  __device__ __forceinline__ void medium(float2* a1, float2* a2, float h, unsigned long long p) const {
    if (V1 == nullptr)
      nlse_coupled_element(a1, a2, p, h, own[0], own[1], own[2], own[3], own[4], own[5], own[6], own[7]);
    else
      nlse_coupled_element(a1, a2, V1, V2, p, h, own[0], own[1], own[2], own[3], own[4], own[5], own[6], own[7]);
  }
  // N(dz), the Rabi rotation, N(dz2)
  __device__ __forceinline__ void operator()(float2* a1, float2* a2, unsigned long long p) const {
    medium(a1, a2, dz, p);
    if (rotation != nullptr) rabi_rotate(a1, a2, rotation[0], rotation[1]);
    if (dz2 != 0.f) medium(a1, a2, dz2, p);
  }
};

// The Pair of line l of a component of a member, its potentials' lines l % their count.
__device__ __forceinline__ Pair pair_at(
    size_t l, size_t member, const float* V1, const float* V2, long long v1_lines, long long v2_lines,
    const float* constants, const float* rotation, float dz, float dz2) {
  return Pair{V1 == nullptr ? V1 : V1 + (l % v1_lines) * N_, V1 == nullptr ? V2 : V2 + (l % v2_lines) * N_,
              constants + PAIR_CONSTANTS_ * member, rotation == nullptr ? rotation : rotation + 2 * member, dz, dz2};
}
#endif

#if PAIR_
#define HALF_ (E_ / 2)

// Slot M of a thread's half of the points: its own component's from x, the other's from
// got, where the other half of the block left it. Both components step and are written.
template <int M> __device__ __forceinline__ void pair_points(
    const float2 (&x)[E_], int c, int j, const float* got, float2* first, float2* second, const Pair& pair) {
  if constexpr (M < HALF_) {
    const int p = j + (M + c * HALF_) * T_;
    const float2 mine = c ? x[M + HALF_] : x[M];
    const int at = sidx(j + M * T_, 1, 0);
    const float2 other = make_float2(got[at], got[at + SPAD_]);
    float2 a1 = c ? other : mine, a2 = c ? mine : other;
    pair(&a1, &a2, p);
    first[p] = a1;
    second[p] = a2;
    pair_points<M + 1>(x, c, j, got, first, second, pair);
  }
}

// Line l of each component of a coupled pair, a member's `rows` lines of the first ahead
// of the second's, per block of 2 T_ threads: each half of the block transforms one, as
// line_steps with an increment P, then the halves trade half their points and step both
// components there. P and W hold a component's N_ values after the other's.
// One component after the other in T_ threads was 9 to 12% slower at its fastest E_
// (RTX 3050, docs/optimization-log.md).
template <bool PART> __global__ void __launch_bounds__(2 * T_) pair_pass(
    const float2* src, float2* dst, const float2* __restrict__ tw, const float2* __restrict__ P,
    const float2* __restrict__ part, const float2* __restrict__ W, int rows,
    const float* __restrict__ V1, const float* __restrict__ V2, long long v1_lines, long long v2_lines,
    const float* __restrict__ constants, float dz, const float* __restrict__ rotation, float dz2) {
  extern __shared__ float smem[];
  const int c = threadIdx.x / T_, j = threadIdx.x % T_;
  const size_t l = blockIdx.x, member = l / rows;
  const size_t first = (member * rows + l) * N_, second = first + (size_t)rows * N_;
  const size_t line = c ? second : first;
  float* s = smem + c * 2 * SPAD_;
  P += c * N_;
  float2 x[E_], a0[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = src[line + j + m * T_];
#pragma unroll
  for (int m = 0; m < E_; ++m) a0[m] = x[m];
  fft<FORWARD>(x, j, tw, s, 1, 0, SPAD_);
  if (PART && part != nullptr) {  // tested at run time, as line_steps does
    W += c * N_;
    float2 y[E_];
#pragma unroll
    for (int m = 0; m < E_; ++m) y[m] = part[line + j + m * T_];
    fft<FORWARD>(y, j, tw, s, 1, 0, SPAD_);
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cadd(cmul(x[m], __ldg(&W[j + m * T_])), y[m]);
  }
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], __ldg(&P[j + m * T_]));
  fft<INVERSE>(x, j, tw, s, 1, 0, SPAD_);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cadd(a0[m], x[m]);
  // the first component steps the line's first half, the second its second
#pragma unroll
  for (int m = 0; m < HALF_; ++m) {
    const float2 v = c ? x[m] : x[m + HALF_];
    const int to = sidx(j + m * T_, 1, 0);
    s[to] = v.x;
    s[to + SPAD_] = v.y;
  }
  __syncthreads();
  const Pair pair = pair_at(l, member, V1, V2, v1_lines, v2_lines, constants, rotation, dz, dz2);
  pair_points<0>(x, c, j, smem + (1 - c) * 2 * SPAD_, dst + first, dst + second, pair);
}
#endif

#if POLARITON_
// A driven pair's additive drive at a line: pump and probe its two profiles there, each
// null for none, each times its rate.
struct Kick {
  const float2* pump;
  const float2* probe;
  float2 pump_rate, probe_rate;
  __device__ __forceinline__ void operator()(float2* a, int p) const {
    if (pump != nullptr) *a = cadd(*a, cmul(pump[p], pump_rate));
    if (probe != nullptr) *a = cadd(*a, cmul(probe[p], probe_rate));
  }
};

// Slot M on of an exciton's and a cavity's points. Each adds its increment, the exciton
// flat x itself and the cavity x, but where the pass OPENS a run; then N(dz) R K R2 N(dz2),
// a zero dz or a null rotation skipped. x is left the cavity.
template <bool OPENS, int M> __device__ __forceinline__ void polariton_points(
    float2 (&x)[E_], int j, const float2* exciton, const float2* cavity, float2* out_exciton,
    float2* out_cavity, float2 flat, const Pair& pair, const float* rotation2, const Kick& kick) {
  if constexpr (M < E_) {
    const int p = j + M * T_;
    float2 a1 = exciton[p], a2 = cavity[p];
    if (!OPENS) {
      a1 = cadd(a1, cmul(a1, flat));
      a2 = cadd(a2, x[M]);
    }
    if (pair.dz != 0.f) pair.medium(&a1, &a2, pair.dz, p);
    if (pair.rotation != nullptr) rabi_rotate(&a1, &a2, pair.rotation[0], pair.rotation[1]);
    kick(&a2, p);
    if (rotation2 != nullptr) rabi_rotate(&a1, &a2, rotation2[0], rotation2[1]);
    if (pair.dz2 != 0.f) pair.medium(&a1, &a2, pair.dz2, p);
    out_exciton[p] = a1;
    out_cavity[p] = a2;
    x[M] = a2;
    polariton_points<OPENS, M + 1>(x, j, exciton, cavity, out_exciton, out_cavity, flat, pair, rotation2, kick);
  }
}

// Line l of each component of an exciton-photon pair, laid out as pair_pass's, per block of
// T_ threads. The exciton's increment is a number, flat[member % flats], so it takes no
// transform. part holds the cavity's lines alone, `rows` a member, transformed along the
// line: IFFT(part), after polariton_col, is the cavity's increment, and the transform of the
// stepped cavity goes back into part. A pass that OPENS a run adds no increment.
template <bool OPENS> __global__ void __launch_bounds__(T_) polariton_pass(
    const float2* src, float2* dst, float2* part, const float2* __restrict__ tw,
    const float2* __restrict__ flat, unsigned int flats, int rows,
    const float* __restrict__ V1, const float* __restrict__ V2, long long v1_lines, long long v2_lines,
    const float* __restrict__ constants, float dz, const float* __restrict__ rotation,
    const float2* __restrict__ pump, const float2* __restrict__ probe, long long pump_lines, long long probe_lines,
    float2 pump_rate, float2 probe_rate, const float* __restrict__ rotation2, float dz2) {
  extern __shared__ float smem[];
  const int j = threadIdx.x;
  const size_t l = blockIdx.x, member = l / rows;
  const size_t first = (member * rows + l) * N_, second = first + (size_t)rows * N_;
  part += l * N_;
  float2 x[E_];
  if (!OPENS) {
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = part[j + m * T_];
    fft<INVERSE>(x, j, tw, smem, 1, 0, SPAD_);
  }
  const Pair pair = pair_at(l, member, V1, V2, v1_lines, v2_lines, constants, rotation, dz, dz2);
  const Kick kick{pump == nullptr ? pump : pump + (l % pump_lines) * N_,
                  probe == nullptr ? probe : probe + (l % probe_lines) * N_, pump_rate, probe_rate};
  polariton_points<OPENS, 0>(x, j, src + first, src + second, dst + first, dst + second, flat[member % flats],
                             pair, rotation2 == nullptr ? rotation2 : rotation2 + 2 * member, kick);
  fft<FORWARD>(x, j, tw, smem, 1, 0, SPAD_);
#pragma unroll
  for (int m = 0; m < E_; ++m) part[j + m * T_] = x[m];
}

// col_pass in place on part, by the cavity's increment on the whole grid, member g's plane
// g % planes of P: every other one, an exciton's between two.
extern "C" __global__ void __launch_bounds__(C_ * T_, COL_MINB_) polariton_col(
    float2* part, const float2* __restrict__ tw, const float2* __restrict__ P, int nx, unsigned int planes) {
  const size_t size = (size_t)N_ * nx;
  float2* grid = part + blockIdx.y * size;
  column_steps<true>(grid, grid, tw, P + (blockIdx.y % planes) * 2 * size, nx);
}
#endif
