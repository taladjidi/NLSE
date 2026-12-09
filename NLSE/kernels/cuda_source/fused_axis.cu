// The fused-axis split step, complex64: a 2D step is two passes (col_pass,
// then line_pass or line_pass_chi) and a 1D step one, each from real space to
// real space, each adding the increment IFFT((P - 1)/N FFT(A)) to the field
// (NLSE._steps_by_increment). Stockham FFTs, E_ points per thread in
// registers, natural order in and out. nonlinear_step.cuh and chi_medium.h's
// device functions (templating.chi_source) are prepended; N_, E_, C_,
// COL_MINB_, RADICES_ (the stage radices, each at most E_), SPAD_ (floats of a
// padded line), PAD_SHIFT_ (a float of padding every 2**PAD_SHIFT_),
// KERR_CONSTANTS_ (alpha, g and Isat: floats a member's row holds), SWEEP_
// (1: line_pass reads them per member) and GRID_ (1: line_pass reads alpha, g and
// Isat at the point, from maps) come from cupy_fused_axis.py as -D options.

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
// arguments, or with SWEEP_ the constants' row l / lines_per_member. One build per
// form and per PART (with GRID_, maps of whole lines, line l reading line
// l % its map's lines, as V's): a kernel holding both cost 1-2% at 1024^2, one holding a grid's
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

// C_ columns of an (N_, nx) grid per block, blockIdx.y the grid of the batch: FFT down
// the column, x rows[ky] (the increment's row factor, 1/N in it), IFFT, into out.
extern "C" __global__ void __launch_bounds__(C_ * T_, COL_MINB_) col_pass(
    const float2* __restrict__ A, float2* __restrict__ out, const float2* __restrict__ tw,
    const float2* __restrict__ rows, int nx) {
  extern __shared__ float smem[];
  const int c = threadIdx.x % C_, j = threadIdx.x / C_;
  const int x0 = blockIdx.x * C_;
  const size_t first = (size_t)blockIdx.y * N_ * nx + x0 + c;
  const float2* a = A + first;
  float2* o = out + first;
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = a[(size_t)(j + m * T_) * nx];
  fft<-1>(x, j, tw, smem, C_, c, SPAD_ * C_);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], __ldg(&rows[j + m * T_]));
  fft<1>(x, j, tw, smem, C_, c, SPAD_ * C_);
#pragma unroll
  for (int m = 0; m < E_; ++m) o[(size_t)(j + m * T_) * nx] = x[m];
}
