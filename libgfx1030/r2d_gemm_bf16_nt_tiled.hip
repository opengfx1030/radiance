/* Derived from libr4d/r4d_gemm_bf16_nt_tiled.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_bf16_nt_tiled.hip - r2d_gemm_bf16_nt_tiled: the bf16 GEMM at prefill row counts, gfx1151.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate: gemm_bf16_nt_m64's arithmetic in a
// block shape that reuses what it loads.
//
// The skinny kernel reads every fragment from global memory and re-reads the whole activation per
// N tile: right at decode, where the weight is the cost, but at a 2048-row prefill chunk the
// activation is read N/16 times and no configuration reaches 50 TF/s.
//
// Here a block of eight waves stages a BM x 64 activation tile and a BN x 64 weight tile through
// LDS, and each wave computes a (BM/2) x (BN/4) patch, so each staged fragment feeds TM or TN WMMA.
// The next K tile is loaded into registers while the current one is computed.
//
// Contract: byte-identical to gemm_bf16_nt_m64. Both accumulate each of SK slices from zero with
// one WMMA per 16 K in ascending order, using the same fragment layout, and sum the slices in
// ascending order from 0.f. SK comes from the same rule (cfg_for), so an op moving between the two
// rows changes no output bit.
//
// Fragment rows are clamped as in the skinny kernel: rows past M or N re-read the last valid row
// and their results are never stored.
#include "r2d.h"
#include "r2d_gemm_args.h"
#include "r2d_common.h"
#include "r2d_gdn_wmma.h"
#include "r2d_bf16_gemm_rows.h"
#include "r2d_router_topk.h"
#include <hip/hip_bf16.h>
#include <climits>
#include <cstdint>

#define BT_BK 32                // K per staged tile: two 16-K units (matches K % 64)
#define BT_BK_MIN 64            // public ABI/shape minimum & alignment (matches K % 64)

typedef unsigned int bf_v4u __attribute__((ext_vector_type(4)));
typedef unsigned int bf_v2u __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) const r2d_u32x4* bf_g4u;
typedef __attribute__((address_space(1))) bf_v2u*        bf_g2uw;
typedef _Float16 bf_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ unsigned int bf2_to_f16x2(unsigned int w) {
  return __builtin_bit_cast(unsigned int,
      (bf_f16x2)__builtin_amdgcn_cvt_pkrtz(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)));
}
__device__ __forceinline__ float bf_fdot2(unsigned int a, unsigned int b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(bf_f16x2, a),
                                __builtin_bit_cast(bf_f16x2, b), c, false);
}

// 64x128x32 non-DPP full-rate v_fmac_f32 prefill kernel (2x4 waves, 4x8 thread tile, 8 waves/SIMD).
// Stages packed bf16 pairs along K in double-buffered 24 KB LDS: 1 barrier/32K, ds_read_b128 covers 2 K-steps.
template <bool SPLIT>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_64x128_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][64];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][128];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 2, wn = wave & 3;
  const int lm = lane >> 2, ln = lane & 3;

  constexpr unsigned kGroupM = 16;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * 64, n0 = (int)(r / gm) * 128;

  const int ar = tid >> 2, ak = tid & 3;
  const int agr = m0 + ar < M ? m0 + ar : M - 1;
  const unsigned short* ap = A + (size_t)agr * LDA + ak * 8;
  const int acol = ar ^ (ak << 3);

  const int wr0 = tid >> 2, wr1 = wr0 + 64, wk = tid & 3;
  const int wgr0 = n0 + wr0 < N ? n0 + wr0 : N - 1;
  const int wgr1 = n0 + wr1 < N ? n0 + wr1 : N - 1;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + wk * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + wk * 8;
  const int wcol0 = wr0 ^ (wk << 3), wcol1 = wr1 ^ (wk << 3);

  const int a_col0 = wm * 32 + lm * 4;
  const int w_col0 = wn * 32 + ln * 4;
  const int w_col1 = w_col0 + 16;

  float acc[4][8], tot[SPLIT ? 4 : 1][SPLIT ? 8 : 1];
#pragma unroll
  for (int im = 0; im < 4; ++im) {
#pragma unroll
    for (int in = 0; in < 8; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const r2d_u32x4& ta, const r2d_u32x4& tw0, const r2d_u32x4& tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][ak * 4 + d][acol]  = bf2_to_f16x2(ta[d]);
      sW[buf][wk * 4 + d][wcol0] = bf2_to_f16x2(tw0[d]);
      sW[buf][wk * 4 + d][wcol1] = bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra{}, rw0{}, rw1{};
  {
    const r2d_u32x4 ta  = *(bf_g4u)ap;
    const r2d_u32x4 tw0 = *(bf_g4u)wp0;
    const r2d_u32x4 tw1 = *(bf_g4u)wp1;
    store_lds(0, ta, tw0, tw1);
  }
  lds_barrier();

  const int nk = K / BT_BK;
  if (1 < nk) {
    ap += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
    ra  = *(bf_g4u)ap;
    rw0 = *(bf_g4u)wp0;
    rw1 = *(bf_g4u)wp1;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa  = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw0 = &sW[buf][kg * 4][w_col0 ^ sw];
      const unsigned int* pw1 = &sW[buf][kg * 4][w_col1 ^ sw];
      bf_v4u av_c  = *(const bf_v4u*)pa;
      bf_v4u wv0_c = *(const bf_v4u*)pw0;
      bf_v4u wv1_c = *(const bf_v4u*)pw1;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[8] = {
          wv0_c[0], wv0_c[1], wv0_c[2], wv0_c[3],
          wv1_c[0], wv1_c[1], wv1_c[2], wv1_c[3]
        };
        if (kh + 1 < 4) {
          av_c  = *(const bf_v4u*)(pa  + (kh + 1) * 64);
          wv0_c = *(const bf_v4u*)(pw0 + (kh + 1) * 128);
          wv1_c = *(const bf_v4u*)(pw1 + (kh + 1) * 128);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 8; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) {
        ap += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra  = *(bf_g4u)ap;
        rw0 = *(bf_g4u)wp0;
        rw1 = *(bf_g4u)wp1;
      }
    }
  }

  const int mbase = m0 + wm * 32 + lm * 4;
  const int ncol0 = n0 + w_col0;
  const int ncol1 = n0 + w_col1;
  if (m0 + wm * 32 + 32 <= M && n0 + 128 <= N && (((uintptr_t)C & 7u) == 0u) && ((LDC & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      __hip_bfloat16* rp = C + (size_t)(mbase + im) * LDC;
      float v[8];
#pragma unroll
      for (int in = 0; in < 8; ++in) {
        float x = 0.f;
        if constexpr (SPLIT) x = tot[im][in];
        else x += acc[im][in];
        v[in] = x;
      }
      *(bf_g2uw)(rp + ncol0) = bf_v2u{ bf16x2_rne_nan(v[0], v[1]), bf16x2_rne_nan(v[2], v[3]) };
      *(bf_g2uw)(rp + ncol1) = bf_v2u{ bf16x2_rne_nan(v[4], v[5]), bf16x2_rne_nan(v[6], v[7]) };
    }
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        __hip_bfloat16* rp = C + (size_t)m * LDC;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          float v0 = 0.f, v1 = 0.f;
          if constexpr (SPLIT) { v0 = tot[im][in]; v1 = tot[im][in + 4]; }
          else                 { v0 += acc[im][in]; v1 += acc[im][in + 4]; }
          if (ncol0 + in < N) rp[ncol0 + in] = (__hip_bfloat16)v0;
          if (ncol1 + in < N) rp[ncol1 + in] = (__hip_bfloat16)v1;
        }
      }
    }
  }
}

// 64x64x32 non-DPP full-rate v_fmac_f32 prefill kernel (128 threads, 2x2 waves, 4x8 thread tile, 8 waves/SIMD).
// Stages packed bf16 pairs along K in double-buffered 16 KB LDS: 1 barrier/32K.
template <bool SPLIT>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_64x64_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][64];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][64];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 1, wn = wave & 1;
  const int lm = lane >> 2, ln = lane & 3;

  constexpr unsigned kGroupM = 16;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * 64, n0 = (int)(r / gm) * 64;

  const int r0 = tid >> 2, r1 = r0 + 32, kg_ld = tid & 3;
  const int agr0 = m0 + r0 < M ? m0 + r0 : M - 1;
  const int agr1 = m0 + r1 < M ? m0 + r1 : M - 1;
  const int wgr0 = n0 + r0 < N ? n0 + r0 : N - 1;
  const int wgr1 = n0 + r1 < N ? n0 + r1 : N - 1;
  const unsigned short* ap0 = A + (size_t)agr0 * LDA + kg_ld * 8;
  const unsigned short* ap1 = A + (size_t)agr1 * LDA + kg_ld * 8;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + kg_ld * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + kg_ld * 8;
  const int col0 = r0 ^ (kg_ld << 3), col1 = r1 ^ (kg_ld << 3);

  const int a_col0 = wm * 32 + lm * 4;
  const int w_col0 = wn * 32 + ln * 4;
  const int w_col1 = w_col0 + 16;

  float acc[4][8], tot[SPLIT ? 4 : 1][SPLIT ? 8 : 1];
#pragma unroll
  for (int im = 0; im < 4; ++im) {
#pragma unroll
    for (int in = 0; in < 8; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const r2d_u32x4& ta0, const r2d_u32x4& ta1,
                       const r2d_u32x4& tw0, const r2d_u32x4& tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(ta0[d]);
      sA[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(ta1[d]);
      sW[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(tw0[d]);
      sW[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra0{}, ra1{}, rw0{}, rw1{};
  {
    const r2d_u32x4 ta0 = *(bf_g4u)ap0;
    const r2d_u32x4 ta1 = *(bf_g4u)ap1;
    const r2d_u32x4 tw0 = *(bf_g4u)wp0;
    const r2d_u32x4 tw1 = *(bf_g4u)wp1;
    store_lds(0, ta0, ta1, tw0, tw1);
  }
  lds_barrier();

  const int nk = K / BT_BK;
  if (1 < nk) {
    ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
    ra0 = *(bf_g4u)ap0;
    ra1 = *(bf_g4u)ap1;
    rw0 = *(bf_g4u)wp0;
    rw1 = *(bf_g4u)wp1;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa  = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw0 = &sW[buf][kg * 4][w_col0 ^ sw];
      const unsigned int* pw1 = &sW[buf][kg * 4][w_col1 ^ sw];
      bf_v4u av_c  = *(const bf_v4u*)pa;
      bf_v4u wv0_c = *(const bf_v4u*)pw0;
      bf_v4u wv1_c = *(const bf_v4u*)pw1;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[8] = {
          wv0_c[0], wv0_c[1], wv0_c[2], wv0_c[3],
          wv1_c[0], wv1_c[1], wv1_c[2], wv1_c[3]
        };
        if (kh + 1 < 4) {
          av_c  = *(const bf_v4u*)(pa  + (kh + 1) * 64);
          wv0_c = *(const bf_v4u*)(pw0 + (kh + 1) * 64);
          wv1_c = *(const bf_v4u*)(pw1 + (kh + 1) * 64);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 8; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 8; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra0, ra1, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) {
        ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra0 = *(bf_g4u)ap0;
        ra1 = *(bf_g4u)ap1;
        rw0 = *(bf_g4u)wp0;
        rw1 = *(bf_g4u)wp1;
      }
    }
  }

  const int mbase = m0 + a_col0;
  const int ncol0 = n0 + w_col0;
  const int ncol1 = n0 + w_col1;
  if (m0 + wm * 32 + 32 <= M && n0 + 64 <= N && (((uintptr_t)C & 7u) == 0u) && ((LDC & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      __hip_bfloat16* rp = C + (size_t)(mbase + im) * LDC;
      float v[8];
#pragma unroll
      for (int in = 0; in < 8; ++in) {
        float x = 0.f;
        if constexpr (SPLIT) x = tot[im][in];
        else x += acc[im][in];
        v[in] = x;
      }
      *(bf_g2uw)(rp + ncol0) = bf_v2u{ bf16x2_rne_nan(v[0], v[1]), bf16x2_rne_nan(v[2], v[3]) };
      *(bf_g2uw)(rp + ncol1) = bf_v2u{ bf16x2_rne_nan(v[4], v[5]), bf16x2_rne_nan(v[6], v[7]) };
    }
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        __hip_bfloat16* rp = C + (size_t)m * LDC;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          float v0 = 0.f, v1 = 0.f;
          if constexpr (SPLIT) { v0 = tot[im][in]; v1 = tot[im][in + 4]; }
          else                 { v0 += acc[im][in]; v1 += acc[im][in + 4]; }
          if (ncol0 + in < N) rp[ncol0 + in] = (__hip_bfloat16)v0;
          if (ncol1 + in < N) rp[ncol1 + in] = (__hip_bfloat16)v1;
        }
      }
    }
  }
}

// 32x32x32 non-DPP full-rate v_fmac_f32 prefill kernel (64 threads, 2 waves, 4x4 thread tile, 8 waves/SIMD).
// Stages packed bf16 pairs along K in double-buffered 8 KB LDS: 1 barrier/32K.
template <bool SPLIT>
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_32x32_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][32];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][32];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave;
  const int lm = lane >> 3, ln = lane & 7;

  constexpr unsigned kGroupM = 16;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * 32, n0 = (int)(r / gm) * 32;

  const int r0 = tid >> 2, r1 = r0 + 16, kg_ld = tid & 3;
  const int agr0 = m0 + r0 < M ? m0 + r0 : M - 1;
  const int agr1 = m0 + r1 < M ? m0 + r1 : M - 1;
  const int wgr0 = n0 + r0 < N ? n0 + r0 : N - 1;
  const int wgr1 = n0 + r1 < N ? n0 + r1 : N - 1;
  const unsigned short* ap0 = A + (size_t)agr0 * LDA + kg_ld * 8;
  const unsigned short* ap1 = A + (size_t)agr1 * LDA + kg_ld * 8;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + kg_ld * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + kg_ld * 8;
  const int col0 = r0 ^ (kg_ld << 3), col1 = r1 ^ (kg_ld << 3);

  const int a_col0 = wm * 16 + lm * 4;
  const int w_col0 = ln * 4;

  float acc[4][4], tot[SPLIT ? 4 : 1][SPLIT ? 4 : 1];
#pragma unroll
  for (int im = 0; im < 4; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const r2d_u32x4& ta0, const r2d_u32x4& ta1,
                       const r2d_u32x4& tw0, const r2d_u32x4& tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(ta0[d]);
      sA[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(ta1[d]);
      sW[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(tw0[d]);
      sW[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra0{}, ra1{}, rw0{}, rw1{};
  {
    const r2d_u32x4 ta0 = *(bf_g4u)ap0;
    const r2d_u32x4 ta1 = *(bf_g4u)ap1;
    const r2d_u32x4 tw0 = *(bf_g4u)wp0;
    const r2d_u32x4 tw1 = *(bf_g4u)wp1;
    store_lds(0, ta0, ta1, tw0, tw1);
  }
  lds_barrier();

  const int nk = K / BT_BK;
  if (1 < nk) {
    ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
    ra0 = *(bf_g4u)ap0;
    ra1 = *(bf_g4u)ap1;
    rw0 = *(bf_g4u)wp0;
    rw1 = *(bf_g4u)wp1;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw = &sW[buf][kg * 4][w_col0 ^ sw];
      bf_v4u av_c = *(const bf_v4u*)pa;
      bf_v4u wv_c = *(const bf_v4u*)pw;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[4] = { wv_c[0], wv_c[1], wv_c[2], wv_c[3] };
        if (kh + 1 < 4) {
          av_c = *(const bf_v4u*)(pa + (kh + 1) * 32);
          wv_c = *(const bf_v4u*)(pw + (kh + 1) * 32);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 4; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra0, ra1, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) {
        ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra0 = *(bf_g4u)ap0;
        ra1 = *(bf_g4u)ap1;
        rw0 = *(bf_g4u)wp0;
        rw1 = *(bf_g4u)wp1;
      }
    }
  }

  const int mbase = m0 + a_col0;
  const int ncol0 = n0 + w_col0;
  if (m0 + wm * 16 + 16 <= M && n0 + 32 <= N && (((uintptr_t)C & 7u) == 0u) && ((LDC & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      __hip_bfloat16* rp = C + (size_t)(mbase + im) * LDC;
      float v[4];
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        float x = 0.f;
        if constexpr (SPLIT) x = tot[im][in];
        else x += acc[im][in];
        v[in] = x;
      }
      *(bf_g2uw)(rp + ncol0) = bf_v2u{ bf16x2_rne_nan(v[0], v[1]), bf16x2_rne_nan(v[2], v[3]) };
    }
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        __hip_bfloat16* rp = C + (size_t)m * LDC;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          float v = 0.f;
          if constexpr (SPLIT) v = tot[im][in];
          else                 v += acc[im][in];
          if (ncol0 + in < N) rp[ncol0 + in] = (__hip_bfloat16)v;
        }
      }
    }
  }
}

// 16x32x32 non-DPP full-rate v_fmac_f32 prefill kernel (128 threads, 4 waves, 2x2 thread tile, 8 waves/SIMD).
// Maximizes grid occupancy for narrow N (e.g. N=96) with double-buffered 6.4 KB LDS.
typedef __attribute__((address_space(1))) const bf_v2u* bf_g2u;
template <bool SPLIT>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_pf_16x32_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int LDA, int LDC) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][18];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][32];

  const int tid = threadIdx.x;
  const int m0 = (int)blockIdx.y * 16;
  const int n0 = (int)blockIdx.x * 32;

  const int ar = tid >> 3, ak = tid & 7;
  const int agr = m0 + ar < M ? m0 + ar : M - 1;
  const unsigned short* ap = A + (size_t)agr * LDA + ak * 4;

  const int wr = tid >> 2, wk = tid & 3;
  const int wgr = n0 + wr < N ? n0 + wr : N - 1;
  const unsigned short* wp = W + (size_t)wgr * K + wk * 8;
  const int wcol = wr ^ (wk << 3);

  const int m_loc = (tid >> 4) * 2;
  const int n_loc = (tid & 15) * 2;

  float acc[2][2], tot[SPLIT ? 2 : 1][SPLIT ? 2 : 1];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 2; ++in) {
      acc[im][in] = 0.f;
      if constexpr (SPLIT) tot[im][in] = 0.f;
    }
  }

  auto store_lds = [&](int buf, const bf_v2u& ta, const r2d_u32x4& tw) {
#pragma unroll
    for (int d = 0; d < 2; ++d)
      sA[buf][ak * 2 + d][ar] = bf2_to_f16x2(ta[d]);
#pragma unroll
    for (int d = 0; d < 4; ++d)
      sW[buf][wk * 4 + d][wcol] = bf2_to_f16x2(tw[d]);
  };

  {
    const bf_v2u ta = *(bf_g2u)ap;
    const r2d_u32x4 tw = *(bf_g4u)wp;
    store_lds(0, ta, tw);
  }
  lds_barrier();

  bf_v2u ra{};
  r2d_u32x4 rw{};
  const int nk = K / BT_BK;
  if (1 < nk) {
    ap += BT_BK; wp += BT_BK;
    ra = *(bf_g2u)ap;
    rw = *(bf_g4u)wp;
  }

  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int wsw = kg << 3;
      const unsigned int* pa = &sA[buf][kg * 4][m_loc];
      const unsigned int* pw = &sW[buf][kg * 4][n_loc ^ wsw];
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const bf_v2u a2 = *(const bf_v2u*)(pa + kh * 18);
        const bf_v2u w2 = *(const bf_v2u*)(pw + kh * 32);
        acc[0][0] = bf_fdot2(a2[0], w2[0], acc[0][0]);
        acc[0][1] = bf_fdot2(a2[0], w2[1], acc[0][1]);
        acc[1][0] = bf_fdot2(a2[1], w2[0], acc[1][0]);
        acc[1][1] = bf_fdot2(a2[1], w2[1], acc[1][1]);
      }
      if constexpr (SPLIT) {
        if ((kg & 1) && --left == 0) {
          left = spk;
#pragma unroll
          for (int im = 0; im < 2; ++im)
#pragma unroll
            for (int in = 0; in < 2; ++in) {
              tot[im][in] += acc[im][in];
              acc[im][in] = 0.f;
            }
        }
      }
    }

    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra, rw);
      lds_barrier();
      if (kt + 2 < nk) {
        ap += BT_BK; wp += BT_BK;
        ra = *(bf_g2u)ap;
        rw = *(bf_g4u)wp;
      }
    }
  }

  const int mbase = m0 + m_loc;
  const int nbase = n0 + n_loc;
#pragma unroll
  for (int im = 0; im < 2; ++im) {
    const int m = mbase + im;
    if (m < M) {
#pragma unroll
      for (int in = 0; in < 2; ++in) {
        const int n = nbase + in;
        if (n < N) {
          float v = 0.f;
          if constexpr (SPLIT) v = tot[im][in];
          else v += acc[im][in];
          C[(size_t)m * LDC + n] = (__hip_bfloat16)v;
        }
      }
    }
  }
}

enum { kBtLargeGrid = 128 };
static constexpr int64_t kBf16ParSkMaxBytes = 32ll * 1024 * 1024;

static inline bool bf16_par_sk_ok(int64_t M, int64_t N, int64_t K, int SK) {
  return SK > 1 && (K % ((int64_t)SK * BT_BK)) == 0 && M >= 1 && M <= 1024 && N >= 1 &&
         N <= 1024 && (int64_t)SK * M * N * 4 <= kBf16ParSkMaxBytes &&
         N * K < (1ll << 32);
}

// Parallel split-K 64x128x32 producer: writes [SK, M, N] f32 partials with zero internal split
// barrier, halving accumulator VGPRs. With PIGGY_SGATE, blockIdx.x == gridDim.x - 1 executes the
// exact r2d_gemm_bf16_pf_n1_kernel accumulation over rows [0, M) into G.
template <int NB, bool PIGGY_SGATE = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_sk_64x128_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    float* __restrict__ P, int M, int K, int N, int ks, int LDA,
    const unsigned short* __restrict__ Wg = nullptr, __hip_bfloat16* __restrict__ G = nullptr) {
  if constexpr (PIGGY_SGATE) {
    if ((int)blockIdx.x == (int)gridDim.x - 1) {
      const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
      const int slice = (int)blockIdx.z * (int)gridDim.y + (int)blockIdx.y;
      const int nslice = (int)gridDim.z * (int)gridDim.y;
      const int m0_b = (M * slice) / nslice, m1_b = (M * (slice + 1)) / nslice;
      for (int m0 = m0_b + wave; m0 < m1_b; m0 += 8) {
        const unsigned short* ap = A + (size_t)m0 * LDA + lane * 8;
        const unsigned short* wp = Wg + lane * 8;
        float acc = 0.f;
        int k = lane * 8;
        if (k < K) {
          r2d_u32x4 ra = *(bf_g4u)ap, rw = *(bf_g4u)wp;
          for (;;) {
            const int kn = k + 256;
            r2d_u32x4 ran{}, rwn{};
            if (kn < K) {
              ran = *(bf_g4u)(ap + 256);
              rwn = *(bf_g4u)(wp + 256);
            }
            acc = bf_fdot2(bf2_to_f16x2(ra[0]), bf2_to_f16x2(rw[0]), acc);
            acc = bf_fdot2(bf2_to_f16x2(ra[1]), bf2_to_f16x2(rw[1]), acc);
            acc = bf_fdot2(bf2_to_f16x2(ra[2]), bf2_to_f16x2(rw[2]), acc);
            acc = bf_fdot2(bf2_to_f16x2(ra[3]), bf2_to_f16x2(rw[3]), acc);
            if (kn >= K) break;
            k = kn; ap += 256; wp += 256; ra = ran; rw = rwn;
          }
        }
        const float s = r2d_wave_sum(acc);
        if (lane == 0) G[m0] = (__hip_bfloat16)s;
      }
      return;
    }
  }
  __shared__ __attribute__((aligned(16))) unsigned int sA[NB][16][64];
  __shared__ __attribute__((aligned(16))) unsigned int sW[NB][16][128];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave >> 2, wn = wave & 3, lm = lane >> 2, ln = lane & 3;
  const int m0 = (int)blockIdx.y * 64, n0 = (int)blockIdx.x * 128, s = (int)blockIdx.z;
  const int kbase = s * ks, nk = ks / BT_BK;

  const int ar = tid >> 2, ak = tid & 3;
  const int agr = m0 + ar < M ? m0 + ar : M - 1;
  const unsigned short* ap = A + (size_t)agr * LDA + kbase + ak * 8;
  const int acol = ar ^ (ak << 3);

  const int wr0 = tid >> 2, wr1 = wr0 + 64, wk = tid & 3;
  const int wgr0 = n0 + wr0 < N ? n0 + wr0 : N - 1;
  const int wgr1 = n0 + wr1 < N ? n0 + wr1 : N - 1;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + kbase + wk * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + kbase + wk * 8;
  const int wcol0 = wr0 ^ (wk << 3), wcol1 = wr1 ^ (wk << 3);

  const int a_col0 = wm * 32 + lm * 4;
  const int w_col0 = wn * 32 + ln * 4, w_col1 = w_col0 + 16;

  float acc[4][8];
#pragma unroll
  for (int im = 0; im < 4; ++im)
#pragma unroll
    for (int in = 0; in < 8; ++in) acc[im][in] = 0.f;

  auto store_lds = [&](int buf, r2d_u32x4 ta, r2d_u32x4 tw0, r2d_u32x4 tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][ak * 4 + d][acol]  = bf2_to_f16x2(ta[d]);
      sW[buf][wk * 4 + d][wcol0] = bf2_to_f16x2(tw0[d]);
      sW[buf][wk * 4 + d][wcol1] = bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra = *(bf_g4u)ap, rw0 = *(bf_g4u)wp0, rw1 = *(bf_g4u)wp1;
  if constexpr (NB == 2) {
    store_lds(0, ra, rw0, rw1);
    lds_barrier();
    if (1 < nk) {
      ap += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
      ra = *(bf_g4u)ap; rw0 = *(bf_g4u)wp0; rw1 = *(bf_g4u)wp1;
    }
  }
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = (NB == 2) ? (kt & 1) : 0;
    if constexpr (NB == 1) {
      if (kt) lds_barrier();
      store_lds(0, ra, rw0, rw1);
      lds_barrier();
      if (kt + 1 < nk) {
        ap += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra = *(bf_g4u)ap; rw0 = *(bf_g4u)wp0; rw1 = *(bf_g4u)wp1;
      }
    }
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa  = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw0 = &sW[buf][kg * 4][w_col0 ^ sw];
      const unsigned int* pw1 = &sW[buf][kg * 4][w_col1 ^ sw];
      bf_v4u av_c  = *(const bf_v4u*)pa;
      bf_v4u wv0_c = *(const bf_v4u*)pw0;
      bf_v4u wv1_c = *(const bf_v4u*)pw1;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[8] = {
          wv0_c[0], wv0_c[1], wv0_c[2], wv0_c[3],
          wv1_c[0], wv1_c[1], wv1_c[2], wv1_c[3]
        };
        if (kh + 1 < 4) {
          av_c  = *(const bf_v4u*)(pa  + (kh + 1) * 64);
          wv0_c = *(const bf_v4u*)(pw0 + (kh + 1) * 128);
          wv1_c = *(const bf_v4u*)(pw1 + (kh + 1) * 128);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 8; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
    }
    if constexpr (NB == 2) {
      if (kt + 1 < nk) {
        store_lds(buf ^ 1, ra, rw0, rw1);
        lds_barrier();
        if (kt + 2 < nk) {
          ap += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
          ra = *(bf_g4u)ap; rw0 = *(bf_g4u)wp0; rw1 = *(bf_g4u)wp1;
        }
      }
    }
  }

  float* Ps = P + (size_t)s * M * N;
  const int mbase = m0 + a_col0, ncol0 = n0 + w_col0, ncol1 = n0 + w_col1;
  if (m0 + wm * 32 + 32 <= M && n0 + 128 <= N && ((N & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      float* rp = Ps + (size_t)(mbase + im) * N;
      *(float4*)(rp + ncol0) = make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
      *(float4*)(rp + ncol1) = make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
    }
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        float* rp = Ps + (size_t)m * N;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          if (ncol0 + in < N) rp[ncol0 + in] = acc[im][in];
          if (ncol1 + in < N) rp[ncol1 + in] = acc[im][in + 4];
        }
      }
    }
  }
}

// Parallel split-K 32x32x32 producer (64 threads, 2 waves, 4x4 thread tile) for narrow N <= 128.
__global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_bf16_sk_32x32_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    float* __restrict__ P, int M, int K, int N, int ks, int LDA) {
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][32];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][32];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int lm = lane >> 3, ln = lane & 7;
  const int m0 = (int)blockIdx.y * 32, n0 = (int)blockIdx.x * 32, s = (int)blockIdx.z;
  const int kbase = s * ks, nk = ks / BT_BK;

  const int r0 = tid >> 2, r1 = r0 + 16, kg_ld = tid & 3;
  const int agr0 = m0 + r0 < M ? m0 + r0 : M - 1;
  const int agr1 = m0 + r1 < M ? m0 + r1 : M - 1;
  const int wgr0 = n0 + r0 < N ? n0 + r0 : N - 1;
  const int wgr1 = n0 + r1 < N ? n0 + r1 : N - 1;
  const unsigned short* ap0 = A + (size_t)agr0 * LDA + kbase + kg_ld * 8;
  const unsigned short* ap1 = A + (size_t)agr1 * LDA + kbase + kg_ld * 8;
  const unsigned short* wp0 = W + (size_t)wgr0 * K + kbase + kg_ld * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * K + kbase + kg_ld * 8;
  const int col0 = r0 ^ (kg_ld << 3), col1 = r1 ^ (kg_ld << 3);
  const int a_col0 = wave * 16 + lm * 4, w_col0 = ln * 4;

  float acc[4][4];
#pragma unroll
  for (int im = 0; im < 4; ++im)
#pragma unroll
    for (int in = 0; in < 4; ++in) acc[im][in] = 0.f;

  auto store_lds = [&](int buf, r2d_u32x4 ta0, r2d_u32x4 ta1, r2d_u32x4 tw0, r2d_u32x4 tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      sA[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(ta0[d]);
      sA[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(ta1[d]);
      sW[buf][kg_ld * 4 + d][col0] = bf2_to_f16x2(tw0[d]);
      sW[buf][kg_ld * 4 + d][col1] = bf2_to_f16x2(tw1[d]);
    }
  };

  store_lds(0, *(bf_g4u)ap0, *(bf_g4u)ap1, *(bf_g4u)wp0, *(bf_g4u)wp1);
  lds_barrier();
  r2d_u32x4 ra0{}, ra1{}, rw0{}, rw1{};
  if (1 < nk) {
    ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
    ra0 = *(bf_g4u)ap0; ra1 = *(bf_g4u)ap1; rw0 = *(bf_g4u)wp0; rw1 = *(bf_g4u)wp1;
  }
  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw = &sW[buf][kg * 4][w_col0 ^ sw];
      bf_v4u av_c = *(const bf_v4u*)pa;
      bf_v4u wv_c = *(const bf_v4u*)pw;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[4] = { wv_c[0], wv_c[1], wv_c[2], wv_c[3] };
        if (kh + 1 < 4) {
          av_c = *(const bf_v4u*)(pa + (kh + 1) * 32);
          wv_c = *(const bf_v4u*)(pw + (kh + 1) * 32);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 4; ++in)
            acc[im][in] = bf_fdot2(au[im], wu[in], acc[im][in]);
      }
    }
    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra0, ra1, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) {
        ap0 += BT_BK; ap1 += BT_BK; wp0 += BT_BK; wp1 += BT_BK;
        ra0 = *(bf_g4u)ap0; ra1 = *(bf_g4u)ap1; rw0 = *(bf_g4u)wp0; rw1 = *(bf_g4u)wp1;
      }
    }
  }

  float* Ps = P + (size_t)s * M * N;
  const int mbase = m0 + a_col0, ncol0 = n0 + w_col0;
  if (m0 + wave * 16 + 16 <= M && n0 + 32 <= N && ((N & 3) == 0)) {
#pragma unroll
    for (int im = 0; im < 4; ++im)
      *(float4*)(Ps + (size_t)(mbase + im) * N + ncol0) =
          make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
  } else {
#pragma unroll
    for (int im = 0; im < 4; ++im) {
      const int m = mbase + im;
      if (m < M) {
        float* rp = Ps + (size_t)m * N;
#pragma unroll
        for (int in = 0; in < 4; ++in)
          if (ncol0 + in < N) rp[ncol0 + in] = acc[im][in];
      }
    }
  }
}

template <int SK_C>
__global__ __launch_bounds__(256)
void r2d_gemm_bf16_splitk_reduce_vec4_kernel(
    const float* __restrict__ P, __hip_bfloat16* __restrict__ C, int MN, int SK) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 >= MN) return;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  if constexpr (SK_C > 0) {
#pragma unroll
    for (int s = 0; s < SK_C; ++s) {
      const float4 v = *(const float4*)(P + (size_t)s * MN + i);
      s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
  } else {
    for (int s = 0; s < SK; ++s) {
      const float4 v = *(const float4*)(P + (size_t)s * MN + i);
      s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
  }
  *(bf_g2uw)(C + i) = bf_v2u{ bf16x2_rne_nan(s0, s1), bf16x2_rne_nan(s2, s3) };
}

__global__ __launch_bounds__(256)
void r2d_gemm_bf16_splitk_reduce_gen_kernel(
    const float* __restrict__ P, __hip_bfloat16* __restrict__ C,
    int M, int N, int LDC, int SK) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int MN = M * N;
  if (idx >= MN) return;
  float sum = 0.f;
  for (int s = 0; s < SK; ++s) sum += P[(size_t)s * MN + idx];
  const int m = idx / N, n = idx % N;
  C[(size_t)m * LDC + n] = (__hip_bfloat16)sum;
}

template <int SK_C, uint32_t MAXOWN>
__global__ __launch_bounds__(128)
void r2d_router_splitk_reduce_topk_kernel(
    const float* __restrict__ P, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    uint32_t M, uint32_t n_expert, uint32_t top_k, int norm, int SK) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t m = blockIdx.x * 4u + wave;
  if (m >= M) return;
  const size_t MN = (size_t)M * n_expert;
  const size_t row_off = (size_t)m * n_expert;
  uint16_t raw[MAXOWN];
#pragma unroll
  for (uint32_t i = 0; i < MAXOWN; ++i) {
    const uint32_t e = lane + i * 32u;
    const uint32_t col = e < n_expert ? e : 0u;
    float acc = 0.f;
    if constexpr (SK_C > 0) {
#pragma unroll
      for (int s = 0; s < SK_C; ++s) acc += P[(size_t)s * MN + row_off + col];
    } else {
      for (int s = 0; s < SK; ++s) acc += P[(size_t)s * MN + row_off + col];
    }
    raw[i] = (uint16_t)(bf16_hi_rne_nan(acc) >> 16);
  }
  r2d_routertopk::router_topk_from_raw<MAXOWN>(
      raw, ids, w, m, n_expert, top_k, norm, lane,
      r2d_routertopk::SlotSink{ nullptr, 0, 0, r2d_routertopk::Protect{} });
}

int r2d_gemm_bf16_nt_tiled_arm(int M, int N) {
  if (N <= 128) {
    if (M >= 3072 && N >= 96) return 1;
    const long long g32 = (long long)((N + 31) / 32) * ((M + 31) / 32);
    return g32 < 96 ? 4 : 3;
  }
  if ((N & 127) != 0) return 2;
  const long long g = (long long)((N + 127) / 128) * ((M + 63) / 64);
  return g >= kBtLargeGrid ? 1 : 2;
}

// `tile`: 1 = 64 x 128, 2 = 64 x 64, 3 = 32 x 32, 4 = 16 x 32 (M x N).
static int gemm_bf16_tiled_launch(long a, long w, long c, int M, int K, int N, int SK, int tile,
                                  long stream, int lda, int ldc) {
  if (M < 1 || N < 1 || K < BT_BK_MIN || K % BT_BK_MIN) return -1;
  if (SK < 1 || K % (SK * 16)) return -1;
  if (tile < 1 || tile > 4) return -1;
  if (!lda) lda = K;
  if (!ldc) ldc = N;
  // 32-bit element offsets: W whole, and A from each launch's base (a chunk of rows).
  if ((long long)N * K >= (1ll << 32)) return -1;
  const int spk = K / SK / 16;
  const int bm = tile == 4 ? 16 : (tile == 3 ? 32 : 64);
  const int bn = tile == 1 ? 128 : (tile == 2 ? 64 : 32);
  const int chunk = r2d_bf16_gemm_chunk_rows_lda(M, N, K, lda, bm, bn);
  if (!chunk) return -1;
  dim3 block(tile == 1 ? 256 : (tile == 3 ? 64 : 128));
  auto Wp = (const unsigned short*)w;
  hipStream_t st = (hipStream_t)stream;
  const bool split = SK > 1;
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int mm = (int)std::min<int64_t>(chunk, M - m0);
    dim3 grid((N + bn - 1) / bn, (mm + bm - 1) / bm);
    auto Ap = (const unsigned short*)a + m0 * (int64_t)lda;
    auto Cp = (__hip_bfloat16*)c + m0 * (int64_t)ldc;
    if (tile == 1) {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x128_kernel<true>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x128_kernel<false>), grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    } else if (tile == 2) {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x64_kernel<true>),   grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_64x64_kernel<false>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    } else if (tile == 3) {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_32x32_kernel<true>),   grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_32x32_kernel<false>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    } else {
      if (split) hipLaunchKernelGGL((r2d_gemm_bf16_pf_16x32_kernel<true>),   grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
      else       hipLaunchKernelGGL((r2d_gemm_bf16_pf_16x32_kernel<false>),  grid, block, 0, st, Ap, Wp, Cp, mm, K, N, spk, lda, ldc);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) return (int)e;
  }
  return 0;
}

int r2d_gemm_bf16_nt_tiled(long a, long w, long c, int M, int K, int N, int SK, int tile,
                           long stream) {
  return gemm_bf16_tiled_launch(a, w, c, M, K, N, SK, tile, stream, 0, 0);
}

// ============================================================== the plugin ABI entry point
extern "C" int64_t r2d_rad_gemm_bf16_tiled_scratch(const RadArgs* a) {
  if (!a) return 0;
  const int64_t M = r2d_geti_or(a, "M", 0);
  const int64_t N = r2d_geti_or(a, "N", 0);
  const int64_t K = r2d_geti_or(a, "K", 0);
  if (M <= 64 || N < 64 || K < BT_BK_MIN || (K % BT_BK_MIN) != 0) return 0;
  if (r2d_geti_or(a, "tile", 0) != 0) return 0;
  Cfg c;
  if (cfg_for(a, K, M, 16, BR_FLAT, &c, (N + 15) / 16) != RAD_OK) return 0;
  if (!bf16_par_sk_ok(M, N, K, c.sk)) return 0;
  return (int64_t)c.sk * M * N * 4;
}

extern "C" int r2d_rad_gemm_bf16_tiled(const RadArgs* a, RadStream s) {
  GemmOps g;
  int rc = gemm_ops(a, &g, 0, 0, /*pitched=*/1);
  if (rc != RAD_OK) return rc;
  if (g.lda % 8 || g.lda > INT_MAX || g.ldc > INT_MAX) return R2D_NO(RAD_E_STRIDE);
  if (!r2d_bf16_gemm_chunk_rows_lda(g.M, g.N, g.K, g.lda, 64, 64)) return R2D_NO(RAD_E_SHAPE);
  // The skinny row's split rule with the same arguments keeps the two rows' outputs identical.
  Cfg c;
  rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);
  if (rc != RAD_OK) return rc;
  const int tile_arg = (int)r2d_geti_or(a, "tile", 0);
  const int64_t need = (int64_t)c.sk * g.M * g.N * 4;
  if (tile_arg == 0 && bf16_par_sk_ok(g.M, g.N, g.K, c.sk) && a->scratch &&
      a->scratch_bytes >= need) {
    const int M = (int)g.M, N = (int)g.N, K = (int)g.K, ks = K / c.sk;
    const int lda = (int)g.lda, ldc = (int)g.ldc;
    const int MN = M * N;
    auto Ap = (const unsigned short*)r2d_addr(g.a);
    auto Wp = (const unsigned short*)r2d_addr(g.b);
    auto Cp = (__hip_bfloat16*)r2d_addr(g.y);
    auto Pp = (float*)a->scratch;
    hipStream_t st = (hipStream_t)s;
    if (N <= 192) {
      dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), (unsigned)c.sk);
      hipLaunchKernelGGL(r2d_gemm_bf16_sk_32x32_kernel, grid, 64, 0, st,
                         Ap, Wp, Pp, M, K, N, ks, lda);
    } else {
      dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64), (unsigned)c.sk);
      hipLaunchKernelGGL((r2d_gemm_bf16_sk_64x128_kernel<2, false>), grid, 256, 0, st,
                         Ap, Wp, Pp, M, K, N, ks, lda);
    }
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
    if (ldc == N && ((MN & 3) == 0) && ((N & 3) == 0) && (((uintptr_t)Cp & 7u) == 0u)) {
      const unsigned rb = (unsigned)((MN / 4 + 255) / 256);
      if (c.sk == 4)
        hipLaunchKernelGGL((r2d_gemm_bf16_splitk_reduce_vec4_kernel<4>), rb, 256, 0, st, Pp, Cp, MN, 4);
      else if (c.sk == 20)
        hipLaunchKernelGGL((r2d_gemm_bf16_splitk_reduce_vec4_kernel<20>), rb, 256, 0, st, Pp, Cp, MN, 20);
      else
        hipLaunchKernelGGL((r2d_gemm_bf16_splitk_reduce_vec4_kernel<0>), rb, 256, 0, st, Pp, Cp, MN, c.sk);
    } else {
      const unsigned rb = (unsigned)((MN + 255) / 256);
      hipLaunchKernelGGL(r2d_gemm_bf16_splitk_reduce_gen_kernel, rb, 256, 0, st,
                         Pp, Cp, M, N, ldc, c.sk);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
  }
  int tile = tile_arg;
  if (tile == 0) tile = r2d_gemm_bf16_nt_tiled_arm((int)g.M, (int)g.N);
  const int e = gemm_bf16_tiled_launch(r2d_addr(g.a), r2d_addr(g.b), r2d_addr(g.y), (int)g.M,
                                       (int)g.K, (int)g.N, c.sk, tile, (long)(uintptr_t)s,
                                       (int)g.lda, (int)g.ldc);
  return e == 0 ? RAD_OK : R2D_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
}

extern "C" int64_t r2d_rad_router_gemm_topk_scratch(const RadArgs* a) {
  if (!a) return 0;
  const int64_t M  = r2d_geti_or(a, "M", 0);
  const int64_t K  = r2d_geti_or(a, "K", 0);
  const int64_t ne = r2d_geti_or(a, "n_expert", 0);
  if (M <= 0 || K < BT_BK_MIN || (K % BT_BK_MIN) != 0 || ne <= 0 || ne > 512) return 0;
  Cfg c;
  if (cfg_for(a, K, M, 16, BR_FLAT, &c, (ne + 15) / 16) != RAD_OK) return 0;
  return (int64_t)c.sk * M * ne * 4;
}

extern "C" int r2d_rad_router_gemm_topk(const RadArgs* a, RadStream s) {
  if (!a) return R2D_NO(RAD_E_INVAL);
  const RadTensor* A    = r2d_opt(a, 0);
  const RadTensor* B    = r2d_opt(a, 1);
  const RadTensor* GB   = r2d_opt(a, 2);
  const RadTensor* ids  = r2d_opt(a, 3);
  const RadTensor* w    = r2d_opt(a, 4);
  const RadTensor* gate = r2d_opt(a, 5);
  if (!A || !B || !ids || !w || !A->data || !B->data || !ids->data || !w->data)
    return R2D_NO(RAD_E_INVAL);
  const bool has_gb = (GB && GB->data);
  const bool has_g  = (gate && gate->data);
  if (has_gb != has_g) return R2D_NO(RAD_E_INVAL);
  const int64_t K    = r2d_geti_or(a, "K", 0);
  const int64_t ne   = r2d_geti_or(a, "n_expert", 0);
  const int64_t k    = r2d_geti_or(a, "top_k", 0);
  const int64_t norm = r2d_geti_or(a, "norm", 0);
  if (K < BT_BK_MIN || (K % BT_BK_MIN) != 0 ||
      ne <= 0 || ne > 512 || k <= 0 || k > ne || k > 32)
    return R2D_NO(RAD_E_SHAPE);
  if (A->dtype != RAD_BF16 || B->dtype != RAD_BF16 || ids->dtype != RAD_I32 || w->dtype != RAD_BF16)
    return R2D_NO(RAD_E_DTYPE);
  if (has_gb && (GB->dtype != RAD_BF16 || gate->dtype != RAD_BF16))
    return R2D_NO(RAD_E_DTYPE);
  if (!r2d_contig(B) || !r2d_contig(ids) || !r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);
  if (has_gb && (!r2d_contig(GB) || !r2d_contig(gate))) return R2D_NO(RAD_E_STRIDE);
  long long M_ll = 0;
  const long long lda = r2d_rows_pitch(A, K, &M_ll);
  if (lda < 0 || (lda % 8) != 0 || lda > INT_MAX) return R2D_NO(RAD_E_STRIDE);
  const int64_t M = (int64_t)M_ll;
  if (M <= 0 || M > 2048) return R2D_NO(RAD_E_SHAPE);
  if (r2d_numel(ids) < M * k || r2d_numel(w) < M * k || (has_g && r2d_numel(gate) < M))
    return R2D_NO(RAD_E_SHAPE);

  Cfg c;
  const int rc = cfg_for(a, K, M, 16, BR_FLAT, &c, (ne + 15) / 16);
  if (rc != RAD_OK) return rc;
  if ((K % ((int64_t)c.sk * BT_BK)) != 0) return R2D_NO(RAD_E_SHAPE);
  const int64_t need = (int64_t)c.sk * M * ne * 4;
  if (!a->scratch || a->scratch_bytes < need) return R2D_NO(RAD_E_SCRATCH);

  const int ks = (int)K / c.sk;
  const unsigned gx = (unsigned)((ne + 127) / 128);
  const unsigned gy = (unsigned)((M + 63) / 64);
  auto Ap = (const unsigned short*)A->data;
  auto Bp = (const unsigned short*)B->data;
  auto Pp = (float*)a->scratch;
  hipStream_t st = (hipStream_t)s;

  if (has_gb) {
    dim3 grid(gx + 1u, gy, (unsigned)c.sk);
    hipLaunchKernelGGL((r2d_gemm_bf16_sk_64x128_kernel<2, true>), grid, 256, 0, st,
                       Ap, Bp, Pp, (int)M, (int)K, (int)ne, ks, (int)lda,
                       (const unsigned short*)GB->data, (__hip_bfloat16*)gate->data);
  } else {
    dim3 grid(gx, gy, (unsigned)c.sk);
    hipLaunchKernelGGL((r2d_gemm_bf16_sk_64x128_kernel<2, false>), grid, 256, 0, st,
                       Ap, Bp, Pp, (int)M, (int)K, (int)ne, ks, (int)lda);
  }
  if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

  const dim3 rgrid((unsigned)((M + 3) / 4));
  if (ne <= 256) {
    if (c.sk == 4)
      hipLaunchKernelGGL((r2d_router_splitk_reduce_topk_kernel<4, 8>), rgrid, 128, 0, st,
                         Pp, (int32_t*)ids->data, (uint16_t*)w->data,
                         (uint32_t)M, (uint32_t)ne, (uint32_t)k, (int)norm, 4);
    else
      hipLaunchKernelGGL((r2d_router_splitk_reduce_topk_kernel<0, 8>), rgrid, 128, 0, st,
                         Pp, (int32_t*)ids->data, (uint16_t*)w->data,
                         (uint32_t)M, (uint32_t)ne, (uint32_t)k, (int)norm, c.sk);
  } else {
    if (c.sk == 4)
      hipLaunchKernelGGL((r2d_router_splitk_reduce_topk_kernel<4, 16>), rgrid, 128, 0, st,
                         Pp, (int32_t*)ids->data, (uint16_t*)w->data,
                         (uint32_t)M, (uint32_t)ne, (uint32_t)k, (int)norm, 4);
    else
      hipLaunchKernelGGL((r2d_router_splitk_reduce_topk_kernel<0, 16>), rgrid, 128, 0, st,
                         Pp, (int32_t*)ids->data, (uint16_t*)w->data,
                         (uint32_t)M, (uint32_t)ne, (uint32_t)k, (int)norm, c.sk);
  }
  return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
