// The fused-axis split step, complex64: the field lives transformed along its
// last axis, so a 2D step is two passes (col_pass, then line_pass) and a 1D
// step one. Stockham FFTs, E_ points per thread in registers, natural order in
// and out. nonlinear_step.cuh is prepended; N_, E_, C_, COL_MINB_, RADICES_
// (the stage radices, each at most E_), SPAD_ (floats of a padded line) and
// PAD_SHIFT_ (a float of padding every 2**PAD_SHIFT_) come from
// cupy_fused_axis.py as -D options.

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

// The real-space step of one point, idx its potential's: no V, or a real one.
__device__ __forceinline__ float2 nonlinear_one(float2 a, float dz, float alpha, float g, float Isat, const float* V, unsigned long long idx) {
  const float a_sq = a.x * a.x + a.y * a.y;
  return V == nullptr ? nlse_nonlinear_element(a, a_sq, idx, dz, alpha, g, Isat)
                      : nlse_nonlinear_element(a, a_sq, V, idx, dz, alpha, g, Isat);
}

// Slot M on: recursion, as a loop over x[] here is left rolled and sends x[] to local memory.
template <int M>
__device__ __forceinline__ void nonlinear(float2 (&x)[E_], float dz, float alpha, float g, float Isat, const float* V, unsigned long long v0) {
  if constexpr (M < E_) {
    x[M] = nonlinear_one(x[M], dz, alpha, g, Isat, V, v0 + M * T_);
    nonlinear<M + 1>(x, dz, alpha, g, Isat, V, v0);
  }
}

// One line of N_ points per block of T_ threads: [N(pre_dz)] [FFT] [x P] [IFFT] [N(dz)] [FFT].
// A zero dz, a null P or a zero flag skips its part. V, null for none, holds v_lines
// lines: line l reads its line l % v_lines. src may be dst: a block reads its whole
// line before it writes.
extern "C" __global__ void __launch_bounds__(T_) line_pass(
    const float2* src, float2* dst, const float2* __restrict__ tw, const float2* __restrict__ P,
    const float* __restrict__ V, long long v_lines, float pre_dz, int fwd_first, int inv,
    float dz, int fwd_last, float alpha, float g, float Isat) {
  extern __shared__ float smem[];
  const int j = threadIdx.x;
  const size_t line = blockIdx.x;
  const unsigned long long v0 = (line % v_lines) * N_ + j;
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = src[line * N_ + j + m * T_];
  if (pre_dz != 0.f) nonlinear<0>(x, pre_dz, alpha, g, Isat, V, v0);
  if (fwd_first) fft<-1>(x, j, tw, smem, 1, 0, SPAD_);
  if (P != nullptr) {
#pragma unroll
    for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], __ldg(&P[j + m * T_]));
  }
  if (inv) fft<1>(x, j, tw, smem, 1, 0, SPAD_);
  if (dz != 0.f) nonlinear<0>(x, dz, alpha, g, Isat, V, v0);
  if (fwd_last) fft<-1>(x, j, tw, smem, 1, 0, SPAD_);
#pragma unroll
  for (int m = 0; m < E_; ++m) dst[line * N_ + j + m * T_] = x[m];
}

// C_ columns of an (N_, nx) grid per block, blockIdx.y the grid of the batch: FFT down
// the column, x rows[ky] cols[kx] (the propagator's factors, 1/N in them), IFFT. In place.
extern "C" __global__ void __launch_bounds__(C_ * T_, COL_MINB_) col_pass(
    float2* A, const float2* __restrict__ tw, const float2* __restrict__ rows,
    const float2* __restrict__ cols, int nx) {
  extern __shared__ float smem[];
  const int c = threadIdx.x % C_, j = threadIdx.x / C_;
  const int x0 = blockIdx.x * C_;
  float2* a = A + (size_t)blockIdx.y * N_ * nx + x0 + c;
  float2 x[E_];
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = a[(size_t)(j + m * T_) * nx];
  fft<-1>(x, j, tw, smem, C_, c, SPAD_ * C_);
  const float2 cc = __ldg(&cols[x0 + c]);
#pragma unroll
  for (int m = 0; m < E_; ++m) x[m] = cmul(x[m], cmul(__ldg(&rows[j + m * T_]), cc));
  fft<1>(x, j, tw, smem, C_, c, SPAD_ * C_);
#pragma unroll
  for (int m = 0; m < E_; ++m) a[(size_t)(j + m * T_) * nx] = x[m];
}
