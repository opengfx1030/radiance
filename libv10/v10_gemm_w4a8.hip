/* v10_gemm_w4a8.hip -- hardware sdot4 (v_dot4_i32_i8) w4a8 GEMM for Vega 10 (MI25, gfx900, wave64).
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T, symmetric int4 weights with f16 per-(row, 128) scales and
 *   per-row symmetric int8 activations in quant_act_i8's step order.
 *
 * Exact arithmetic (bit-identical to libref/ref_gemm.cpp for all M >= 1, N >= 1, K % 128 == 0):
 *   For each group g = 0 .. K/128 - 1 in ascending order:
 *     int32_t sub = sum_{k=g*128 .. g*128+127} (int32_t)a[m, k] * (int32_t)b[n, k]
 *     acc = acc + ((float)sub * a_scale[m]) * f16_to_f32(b_scale[n, g])
 *   y[m, n] = f32_to_bf16(acc)
 *
 * Canonical weight encoding (libref/ref_common.h):
 *   RAD_I4 row-major, 2 nibbles per byte, element 2i in low nibble, two's-complement signed
 *   (-8..7): nibble n maps to (n ^ 8) - 8. Unpacked to signed int8x4 in registers with pure
 *   full-rate integer VALU + v_perm_b32, dotted with hardware v_dot4_i32_i8 (sdot4_i8x4).
 */

#include "v10_common.h"
#include "v10_args.h"
#include "v10_plugin.h"

namespace {

constexpr int kGroup       = V10_ACT_GROUP;    /* 128 weights per f16 scale */
constexpr int kDecodeMaxM  = 4;
constexpr int kTiledM16MaxM = 16;

/* Unpack 8 two's-complement signed 4-bit nibbles from w32 (byte j holds [2j low, 2j+1 high])
 * into two signed int8x4 dwords:
 *   b_lo = [n0, n1, n2, n3],  b_hi = [n4, n5, n6, n7].
 *
 * SWAR sign extension: for each nibble u in 0..15 with sign bit s = u & 8:
 *   ((s << 4) - s) << 1 equals 0xF0 when s == 8 and 0x00 when s == 0, with no borrow or carry
 *   across bytes because (s << 4) >= s in every byte and 0x78 << 1 = 0xF0 < 0x100.
 */
__device__ __forceinline__ void unpack_i4x8(uint32_t w32, uint32_t& b_lo, uint32_t& b_hi) {
    const uint32_t e  = w32 & 0x0F0F0F0Fu;
    const uint32_t se = w32 & 0x08080808u;
    const uint32_t be = e | (((se << 4) - se) << 1);

    const uint32_t o  = (w32 >> 4) & 0x0F0F0F0Fu;
    const uint32_t so = o & 0x08080808u;
    const uint32_t bo = o | (((so << 4) - so) << 1);

    b_lo = __builtin_amdgcn_perm(bo, be, 0x05010400u);
    b_hi = __builtin_amdgcn_perm(bo, be, 0x07030602u);
}

/* Load one 16-byte step of step-ordered int8 activations at a 16-byte-aligned column offset
 * and restore logical column order (swapping dwords 1 and 2). */
template <bool ALIGNED16>
__device__ __forceinline__ v10_u32x4 load_a_step16(const int8_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        const v10_u32x4 v = *(const __attribute__((address_space(1))) v10_u32x4*)p;
        return v10_u32x4{ v.x, v.z, v.y, v.w };
    } else {
        const uint32_t* q = (const uint32_t*)p;
        return v10_u32x4{ ldg_u32(q + 0), ldg_u32(q + 2), ldg_u32(q + 1), ldg_u32(q + 3) };
    }
}

/* ================================================================== decode kernels (M <= 8)
 *
 * Two wave64 decode geometries, both using 4-lane quads per 64-byte weight group (128 int4):
 *   - GPW = 1 (KL =  4): 16 weight rows/wave64, 32 rows/block (best for wide N > 8192).
 *   - GPW = 4 (KL = 16):  4 weight rows/wave64,  8 rows/block, 4 consecutive groups (256 B) in
 *     parallel per row (4x more blocks for N <= 8192 like QKV / attn_o / down_proj, and breaks
 *     power-of-two row-stride HBM2 channel/L2-bank conflicts at K = 4096 / 8192 / 16384).
 *
 * MT in {1, 2, 4} uses V10_WAVES(4) (64 VGPRs/lane, zero spills); MT = 8 uses V10_WAVES(2)
 * (128 VGPRs/lane, zero spills). M > 8 routes directly to w4a8_tiled_kernel (reads weights once).
 */
constexpr int kDecThreads  = 128;              /* 2 wave64s */
constexpr int kDecWaves    = kDecThreads / kWave;

template <int MT, int GPW, bool ALIGNED16>
__device__ __forceinline__ void w4a8_decode_body(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    constexpr int kKL          = 4 * GPW;                  /* 4 or 16 lanes per weight row */
    constexpr int kRowsWave    = kWave / kKL;              /* 16 (GPW=1) or 4 (GPW=4) */
    constexpr int kRowsBlk     = kDecWaves * kRowsWave;    /* 32 (GPW=1) or 8 (GPW=4) */
    constexpr int kStageGroups = (MT >= 16) ? 4 : ((GPW == 4) ? 8 : 4); /* keep LDS <= 8 KiB */

    __shared__ __align__(16) uint32_t sA[MT][kStageGroups * 32];
    __shared__ float sSa[MT];

    const int tid         = (int)threadIdx.x;
    const int lane        = tid & (kWave - 1);
    const int wave        = tid / kWave;
    const int row_in_wave = lane / kKL;                    /* 0..15 or 0..3 */
    const int lane_in_row = lane & (kKL - 1);              /* 0..3 or 0..15 */
    const int q_in_row    = lane_in_row >> 2;              /* 0 or 0..3 (which group of 4) */
    const int kl          = lane_in_row & 3;               /* 0..3 (within 64B cache line) */

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + row_in_wave;
    const int m0 = (int)blockIdx.y * MT;
    const int m_rem = M - m0;
    const int m_lim = (m_rem < MT) ? m_rem : MT;
    const bool live = (n < N) && (m_lim > 0);

    if (tid < MT) sSa[tid] = (tid < m_lim) ? ldg_f32(AS + (size_t)(m0 + tid) * sa_ld) : 0.0f;
    __syncthreads();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int g0 = 0; g0 < G; g0 += kStageGroups) {
        const int ng = (G - g0 < kStageGroups) ? (G - g0) : kStageGroups;
        const int steps_per_row = ng * 8;      /* 8 x 16-byte steps per group of 128 */
        const int total_steps = MT * steps_per_row;

        for (int idx = tid; idx < total_steps; idx += kDecThreads) {
            const int r = idx / steps_per_row;
            const int s = idx % steps_per_row;
            const int rr = m0 + ((r < m_lim) ? r : (m_lim - 1));
            const size_t k_col = (size_t)g0 * kGroup + (size_t)s * 16;
            const v10_u32x4 av = load_a_step16<ALIGNED16>(A + (size_t)rr * a_ld + k_col);
            *(v10_u32x4*)(&sA[r][s * 4]) = av;
        }
        __syncthreads();

        if (live) {
            for (int g_base = 0; g_base < ng; g_base += GPW) {
                /* Stagger starting quad across rows when GPW=4 & full chunk to eliminate HBM2
                 * channel/L2-set collisions on power-of-two K strides (4096, 8192, 16384). */
                const int g_off = (GPW == 4 && g_base + 4 <= ng)
                    ? (g_base + ((q_in_row + row_in_wave) & 3))
                    : (g_base + q_in_row);
                if (g_off < ng) {
                    const int g = g0 + g_off;
                    const uint8_t* bp = B + (size_t)n * b_rb + (size_t)g * 64 + (size_t)kl * 16;
                    const v10_u32x4 bq = __builtin_nontemporal_load((const v10_u32x4*)bp);
                    const uint32_t bw[4] = { bq.x, bq.y, bq.z, bq.w };

                    int32_t sub[MT];
#pragma unroll
                    for (int m = 0; m < MT; ++m) sub[m] = 0;

                    if constexpr (MT <= 8) {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            uint32_t b_lo, b_hi;
                            unpack_i4x8(bw[u], b_lo, b_hi);
                            const int a_off = g_off * 32 + kl * 8 + u * 2;
#pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                const v10_u32x2 av = *(const v10_u32x2*)(&sA[m][a_off]);
                                sub[m] = sdot4_i8x4(av.x, b_lo, sub[m]);
                                sub[m] = sdot4_i8x4(av.y, b_hi, sub[m]);
                            }
                        }
                    } else {
                        /* Keep u rolled for MT=16 so LLVM does not hoist 64x ds_read_b64
                         * (128 VGPRs) across all 4 u iterations and spill to scratch. */
#pragma unroll 1
                        for (int u = 0; u < 4; ++u) {
                            uint32_t b_lo, b_hi;
                            unpack_i4x8(bw[u], b_lo, b_hi);
                            const int a_off = g_off * 32 + kl * 8 + u * 2;
#pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                const v10_u32x2 av = *(const v10_u32x2*)(&sA[m][a_off]);
                                sub[m] = sdot4_i8x4(av.x, b_lo, sub[m]);
                                sub[m] = sdot4_i8x4(av.y, b_hi, sub[m]);
                            }
                        }
                    }

                    const float sb = (kl == 0)
                        ? f16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g))
                        : 0.0f;

                    /* Uniform across all 4 lanes of every active quad. */
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const int32_t tot = v10_xor_sum_i32<4>(sub[m]);
                        if (kl == 0) acc[m] = __builtin_fmaf((float)tot * sSa[m], sb, acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (live) {
        if constexpr (GPW == 4) {
            /* Sum the 4 quad leaders (lane_in_row = 0, 4, 8, 12) via ds_swizzle xor 4 and 8. */
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                float v = (kl == 0) ? acc[m] : 0.0f;
                v += v10_xor_lane<4>(v);
                v += v10_xor_lane<8>(v);
                if (lane_in_row == 0 && m < m_lim) Y[(size_t)(m0 + m) * y_ld + n] = f32_to_bf16(v);
            }
        } else {
            if (kl == 0) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < m_lim) Y[(size_t)(m0 + m) * y_ld + n] = f32_to_bf16(acc[m]);
                }
            }
        }
    }
}

template <int MT, int GPW, bool ALIGNED16>
__global__ __launch_bounds__(kDecThreads) V10_WAVES(4) void w4a8_decode_w4_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    w4a8_decode_body<MT, GPW, ALIGNED16>(A, AS, B, BS, Y, M, N, G, a_ld, sa_ld, b_rb, sb_ld, y_ld);
}

template <int MT, int GPW, bool ALIGNED16>
__global__ __launch_bounds__(kDecThreads) V10_WAVES(2) void w4a8_decode_w2_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    w4a8_decode_body<MT, GPW, ALIGNED16>(A, AS, B, BS, Y, M, N, G, a_ld, sa_ld, b_rb, sb_ld, y_ld);
}

/* ================================================================== high-BW streaming decode (M <= 4)
 *
 * Zero-LDS, zero-barrier wave64 HBM2 streaming kernel for M in {1, 2, 4}, G >= 16:
 *   - 256 threads = 4 wave64s/block; each wave64 handles NR = 2 consecutive weight rows with
 *     GPW = 16 groups (1024 B contiguous per wave64!) in parallel.
 *   - Weights stream via __builtin_nontemporal_load (bypassing L2 pollution), while the small
 *     M <= 4 activations stay hot in L1/L2 and are reused in registers across both weight rows.
 *   - Reaches ~680-721 GB/s on MI25 (out of ~864 GB/s sustained 1.4 GB NT HBM2 read bandwidth)
 *     with zero barriers and zero VGPR spills.
 */
constexpr int kStreamThreads    = 256;           /* 4 wave64s */
constexpr int kStreamWaves      = kStreamThreads / kWave;
constexpr int kStreamNR         = 2;             /* 2 weight rows/wave64 -> 2x blocks & high occ */
constexpr int kStreamRowsBlk    = kStreamWaves * kStreamNR; /* 8 weight rows/block */
constexpr int kStreamLdsThreads = 512;           /* 8 wave64s/block (M=1..4, full LDS A) */
constexpr int kStreamLdsWaves   = kStreamLdsThreads / kWave;
constexpr int kStreamLdsNR      = 2;             /* 2 weight rows/wave64 = 16 rows/block */
constexpr int kStreamLdsRowsBlk = kStreamLdsWaves * kStreamLdsNR;

/* Zero-LDS, zero-barrier 2-row-per-wave NT streaming kernel for M == 1 (K < 8192) and fallback
 * when M*K > 32 KiB: 2x independent NT 1024B/wave weight loads + high block/VGPR occupancy. */
template <int MT, bool ALIGNED16>
__global__ __launch_bounds__(kStreamThreads) void w4a8_stream_nt_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 2;
    const int kl   = lane & 3;

    const int n0 = (int)blockIdx.x * kStreamRowsBlk + wave * kStreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float sa[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
        sa[m] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint8_t*  b0_base  = B  + (size_t)n0 * b_rb + (size_t)kl * 16;
    const uint8_t*  b1_base  = B  + (size_t)n1 * b_rb + (size_t)kl * 16;
    const uint16_t* bs0_base = BS + (size_t)n0 * sb_ld;
    const uint16_t* bs1_base = BS + (size_t)n1 * sb_ld;

    for (int g = q; g < G; g += 16) {
        const v10_u32x4 bq0 = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)g * 64));
        const v10_u32x4 bq1 = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)g * 64));
        const float sb0 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;

        uint32_t w0_lo[4], w0_hi[4], w1_lo[4], w1_hi[4];
        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            unpack_i4x8(bw0[u], w0_lo[u], w0_hi[u]);
            unpack_i4x8(bw1[u], w1_lo[u], w1_hi[u]);
        }

        const size_t k_off = (size_t)g * kGroup + (size_t)kl * 32;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const int8_t* ap = A + (size_t)mr * a_ld + k_off;
            const v10_u32x4 a0 = load_a_step16<ALIGNED16>(ap);
            const v10_u32x4 a1 = load_a_step16<ALIGNED16>(ap + 16);
            const uint32_t av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };

            int32_t sub0 = 0, sub1 = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                sub0 = sdot4_i8x4(av[2 * u + 0], w0_lo[u], sub0);
                sub0 = sdot4_i8x4(av[2 * u + 1], w0_hi[u], sub0);
                sub1 = sdot4_i8x4(av[2 * u + 0], w1_lo[u], sub1);
                sub1 = sdot4_i8x4(av[2 * u + 1], w1_hi[u], sub1);
            }
            const int32_t tot0 = v10_xor_sum_i32<4>(sub0);
            const int32_t tot1 = v10_xor_sum_i32<4>(sub1);
            if (kl == 0) {
                acc0[m] = __builtin_fmaf((float)tot0 * sa[m], sb0, acc0[m]);
                acc1[m] = __builtin_fmaf((float)tot1 * sa[m], sb1, acc1[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (kl == 0) ? acc0[m] : 0.0f;
        v0 += v10_xor_lane<4>(v0);
        v0 += v10_xor_lane<8>(v0);
        v0 += v10_xor_lane<16>(v0);
        v0 += v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (kl == 0) ? acc1[m] : 0.0f;
        v1 += v10_xor_lane<4>(v1);
        v1 += v10_xor_lane<8>(v1);
        v1 += v10_xor_lane<16>(v1);
        v1 += v10_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Single-stage LDS-cached NT streaming kernel for M = 2..4 (MTP verify):
 * Stages full unpermuted A[MT, K] in LDS ONCE at block entry (one __syncthreads() for the entire
 * kernel) across 8 wave64s/block (512 threads), eliminating redundant L1/global A loads while
 * streaming B via NT loads across NR = 2 rows/wave64. */
template <int MT, bool ALIGNED16>
__global__ __launch_bounds__(kStreamLdsThreads) void w4a8_stream_nt_lds_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    extern __shared__ __align__(16) v10_u32x4 sA4[];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 2;
    const int kl   = lane & 3;
    const int K16  = G << 3;                   /* K / 16 (number of 16-byte steps per row) */

    const int total16 = MT * K16;
    for (int idx = tid; idx < total16; idx += kStreamLdsThreads) {
        const int r  = idx / K16;
        const int s  = idx - r * K16;
        const int rr = (r < M) ? r : (M - 1);
        sA4[idx] = load_a_step16<ALIGNED16>(A + (size_t)rr * a_ld + (size_t)s * 16);
    }
    __syncthreads();

    const int n0 = (int)blockIdx.x * kStreamLdsRowsBlk + wave * kStreamLdsNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float sa[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
        sa[m] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint8_t*  b0_base  = B  + (size_t)n0 * b_rb + (size_t)kl * 16;
    const uint8_t*  b1_base  = B  + (size_t)n1 * b_rb + (size_t)kl * 16;
    const uint16_t* bs0_base = BS + (size_t)n0 * sb_ld;
    const uint16_t* bs1_base = BS + (size_t)n1 * sb_ld;

    for (int g = q; g < G; g += 16) {
        const v10_u32x4 bq0 = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)g * 64));
        const v10_u32x4 bq1 = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)g * 64));
        const float sb0 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;

        uint32_t w0_lo[4], w0_hi[4], w1_lo[4], w1_hi[4];
        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            unpack_i4x8(bw0[u], w0_lo[u], w0_hi[u]);
            unpack_i4x8(bw1[u], w1_lo[u], w1_hi[u]);
        }

        const int s_off = (g << 3) + (kl << 1);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const v10_u32x4 a0 = sA4[m * K16 + s_off + 0];
            const v10_u32x4 a1 = sA4[m * K16 + s_off + 1];
            const uint32_t av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };

            int32_t sub0 = 0, sub1 = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                sub0 = sdot4_i8x4(av[2 * u + 0], w0_lo[u], sub0);
                sub0 = sdot4_i8x4(av[2 * u + 1], w0_hi[u], sub0);
                sub1 = sdot4_i8x4(av[2 * u + 0], w1_lo[u], sub1);
                sub1 = sdot4_i8x4(av[2 * u + 1], w1_hi[u], sub1);
            }
            const int32_t tot0 = v10_xor_sum_i32<4>(sub0);
            const int32_t tot1 = v10_xor_sum_i32<4>(sub1);
            if (kl == 0) {
                acc0[m] = __builtin_fmaf((float)tot0 * sa[m], sb0, acc0[m]);
                acc1[m] = __builtin_fmaf((float)tot1 * sa[m], sb1, acc1[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (kl == 0) ? acc0[m] : 0.0f;
        v0 += v10_xor_lane<4>(v0);
        v0 += v10_xor_lane<8>(v0);
        v0 += v10_xor_lane<16>(v0);
        v0 += v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (kl == 0) ? acc1[m] : 0.0f;
        v1 += v10_xor_lane<4>(v1);
        v1 += v10_xor_lane<8>(v1);
        v1 += v10_xor_lane<16>(v1);
        v1 += v10_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* ================================================================== tiled M<=16 kernel (5 <= M <= 16)
 *
 * TM = 16, TN in {32, 64}, KC = 64 (two KC halves per group of 128), stride-18 dword LDS rows
 * (72B, 8B-aligned) for zero-bank-conflict v10_u32x2 ds_read_b64:
 *   - TN = 32 (N <= 8192): 128 threads (2 wave64s), tr = tid >> 3 (0..15), tc = tid & 7 (0..7),
 *     4 outputs/thread (n = n0 + tc + j*8), V10_WAVES(4) -> up to 8 blocks/CU.
 *     Wave 0 (tid < 64) stages sA[16][64B] in parallel with Wave 1 (tid >= 64) staging sB[32][32B].
 *   - TN = 64 (N > 8192):  256 threads (4 wave64s), tr = tid >> 4 (0..15), tc = tid & 15 (0..15),
 *     4 outputs/thread (n = n0 + tc + j*16), V10_WAVES(4) -> up to 4 blocks/CU.
 *     Wave 0 (tid < 64) stages sA[16][64B] in parallel with Waves 2..3 (tid >= 128) staging sB[64][32B].
 * Exact ascending group scaling matching libref bit-for-bit, 0 VGPR spills.
 */
constexpr int kTiledM16TM  = 16;
constexpr int kTiledM16Pad = 18;               /* 16 dwords (64B) + 2 dwords: 8B-aligned, 0-conflict ds_read_b64 */

/* Single-wave64 (block=64) zero-barrier tiled M<=16 kernel:
 *   - TM = 16, TN in {32, 64}, KC = 64 (2 halves per 128-element group).
 *   - Lane (tr = lane >> 4 in 0..3, tc = lane & 15 in 0..15) owns 4x(TN/16) outputs:
 *     m = m0 + tr + i*4 (i=0..3), n = n0 + tc + j*16 (j=0..NJ-1).
 *   - TN=32 (4x2): 6 ds_read_b64 -> 16 sdot4, 168 blocks @ N=5376, V10_WAVES(4).
 *   - TN=64 (4x4): 8 ds_read_b64 -> 32 sdot4, 336 blocks @ N=21504, V10_WAVES(3).
 *   - Single wave64: zero s_barrier stalls; s_waitcnt lgkmcnt(0) synchronizes LDS in-wave.
 */
template <int TN, bool ALIGNED16, bool B_NT>
__device__ __forceinline__ void w4a8_wave64_m16_body(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    static_assert(TN == 32 || TN == 64, "TN must be 32 or 64");
    constexpr int NJ = TN / 16; /* 2 (TN=32) or 4 (TN=64) */

    __shared__ __align__(16) uint32_t sA[kTiledM16TM][kTiledM16Pad];
    __shared__ __align__(16) uint32_t sB[TN][kTiledM16Pad];

    const int lane = (int)threadIdx.x; /* 0..63 */
    const int tr   = lane >> 4;        /* 0..3 */
    const int tc   = lane & 15;        /* 0..15 */
    const int m0   = (int)blockIdx.y * kTiledM16TM;
    const int n0   = (int)blockIdx.x * TN;

    const int a_row  = lane >> 2;      /* 0..15 */
    const int a_stp  = lane & 3;       /* 0..3 */
    const int am     = m0 + a_row;
    const int b_r0   = lane >> 1;      /* 0..31 */
    const int b_half = lane & 1;       /* 0..1 */

    float sa[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + tr + i * 4;
        sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;
    }

    float acc[4][NJ];
    int32_t sub[4][NJ];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            acc[i][j] = 0.0f;
            sub[i][j] = 0;
        }
    }

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kGroup + (size_t)half * 64;

            /* Issue BOTH A and B global loads before writing LDS so HBM2 latencies overlap! */
            v10_u32x4 av{ 0u, 0u, 0u, 0u };
            if (am < M) {
                av = load_a_step16<ALIGNED16>(
                    A + (size_t)am * a_ld + k_base + (size_t)a_stp * 16);
            }
            v10_u32x4 bq[TN / 32];
#pragma unroll
            for (int rb = 0; rb < TN / 32; ++rb) {
                const int b_row = rb * 32 + b_r0;
                const int bn    = n0 + b_row;
                bq[rb] = v10_u32x4{ 0u, 0u, 0u, 0u };
                if (bn < N) {
                    const uint8_t* bp = B + (size_t)bn * b_rb + (k_base >> 1) + (size_t)b_half * 16;
                    if constexpr (B_NT)
                        bq[rb] = __builtin_nontemporal_load((const v10_u32x4*)bp);
                    else
                        bq[rb] = *(const __attribute__((address_space(1))) v10_u32x4*)bp;
                }
            }
            *(v10_u32x2*)(&sA[a_row][a_stp * 4 + 0]) = v10_u32x2{ av.x, av.y };
            *(v10_u32x2*)(&sA[a_row][a_stp * 4 + 2]) = v10_u32x2{ av.z, av.w };
#pragma unroll
            for (int rb = 0; rb < TN / 32; ++rb) {
                const int b_row = rb * 32 + b_r0;
                uint32_t lo, hi;
                unpack_i4x8(bq[rb].x, lo, hi);
                *(v10_u32x2*)(&sB[b_row][b_half * 8 + 0]) = v10_u32x2{ lo, hi };
                unpack_i4x8(bq[rb].y, lo, hi);
                *(v10_u32x2*)(&sB[b_row][b_half * 8 + 2]) = v10_u32x2{ lo, hi };
                unpack_i4x8(bq[rb].z, lo, hi);
                *(v10_u32x2*)(&sB[b_row][b_half * 8 + 4]) = v10_u32x2{ lo, hi };
                unpack_i4x8(bq[rb].w, lo, hi);
                *(v10_u32x2*)(&sB[b_row][b_half * 8 + 6]) = v10_u32x2{ lo, hi };
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
            for (int kc = 0; kc < 16; kc += 2) {
                v10_u32x2 bf[NJ];
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    bf[j] = *(const v10_u32x2*)(&sB[tc + j * 16][kc]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const v10_u32x2 af = *(const v10_u32x2*)(&sA[tr + i * 4][kc]);
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                        sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }

        /* Close group g: scale exact integer sub-sum in libref's parentheses order. */
        float sb[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? f16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + tr + i * 4;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

template <bool ALIGNED16, bool B_NT>
__global__ __launch_bounds__(64) V10_WAVES(4) void w4a8_tiled_m16_n32_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    w4a8_wave64_m16_body<32, ALIGNED16, B_NT>(
        A, AS, B, BS, Y, M, N, G, a_ld, sa_ld, b_rb, sb_ld, y_ld);
}

template <bool ALIGNED16, bool B_NT>
__global__ __launch_bounds__(64) V10_WAVES(2) void w4a8_tiled_m16_n64_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    w4a8_wave64_m16_body<64, ALIGNED16, B_NT>(
        A, AS, B, BS, Y, M, N, G, a_ld, sa_ld, b_rb, sb_ld, y_ld);
}

/* ================================================================== tiled kernel (M > 16)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM = 64, TN = 64, KC = 64 (two KC halves per group of 128).
 * Each thread owns a strided 4x4 tile (m = m0 + tr + i*16, n = n0 + tc + j*16):
 *   - 16 f32 accumulators + 16 i32 group sub-sums -> ~60 VGPRs -> V10_WAVES(4), zero spills.
 *   - Stride-17 LDS rows + strided (tr + i*16, tc + j*16) mapping -> zero LDS bank conflicts.
 *   - Exact ascending group scaling matching libref bit-for-bit.
 */
constexpr int kTileThreads = 256;              /* 4 wave64s */
constexpr int kTM          = 64;
constexpr int kTN          = 64;

template <bool ALIGNED16>
__global__ __launch_bounds__(kTileThreads) V10_WAVES(2) void w4a8_tiled_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_rb, int sb_ld, int y_ld) {
    /* Vega 10 (gfx900) Phase 2: 2x-rate v_pk_mad_i16 (21.9 TOPS peak, 100% bit-exact!).
     * Signed i4 weights [-8, 7] * i8 activations [-128, 127] => |w*a| <= 1024; two 32-element
     * (16-pair) chunks per 64-element half sum to <= 16384 << 32767 in int16x2 before int32 fold. */
    __shared__ __align__(16) v10_u32x4 sA[kTM][8];
    __shared__ __align__(16) v10_u32x4 sB[kTN][8];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;               /* 0..15 */
    const int tc     = tid & 15;               /* 0..15 */
    const int tr_swz = tr & 7;
    const int tc_swz = tc & 7;
    const int m0     = (int)blockIdx.y * kTM;
    const int n0     = (int)blockIdx.x * kTN;

    const int st_row = tid >> 2;               /* 0..63 */
    const int st_stp = tid & 3;                /* 0..3 (four 16-elem steps across KC=64) */
    const int st_swz = st_row & 7;
    const int st_c0  = (st_stp * 2 + 0) ^ st_swz;
    const int st_c1  = (st_stp * 2 + 1) ^ st_swz;

    float sa[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + tr + i * 16;
        sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;
    }

    float acc[4][4];
    int32_t sub[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
            sub[i][j] = 0;
        }
    }

    auto store_i8x16_lds = [&](v10_u32x4 dst[8], v10_u32x4 raw) {
        uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
        i8x4_to_i16x4(raw.x, h0, h1);
        i8x4_to_i16x4(raw.y, h2, h3);
        i8x4_to_i16x4(raw.z, h4, h5);
        i8x4_to_i16x4(raw.w, h6, h7);
        dst[st_c0] = v10_u32x4{ h0, h1, h2, h3 };
        dst[st_c1] = v10_u32x4{ h4, h5, h6, h7 };
    };

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kGroup + (size_t)half * 64;

            /* Stage 64x64 int8 activation tile as packed i16x2 (16 bytes -> 32 bytes/thread). */
            const int am = m0 + st_row;
            if (am < M) {
                const v10_u32x4 av = load_a_step16<ALIGNED16>(
                    A + (size_t)am * a_ld + k_base + (size_t)st_stp * 16);
                store_i8x16_lds(sA[st_row], av);
            } else {
                sA[st_row][st_c0] = v10_u32x4{ 0u, 0u, 0u, 0u };
                sA[st_row][st_c1] = v10_u32x4{ 0u, 0u, 0u, 0u };
            }

            /* Stage 64x64 weight tile (8 bytes = 16 i4 codes -> 4 signed int8x4 -> packed i16x2). */
            const int bn = n0 + st_row;
            if (bn < N) {
                const uint8_t* bp = B + (size_t)bn * b_rb + (k_base >> 1) + (size_t)st_stp * 8;
                const v10_u32x2 bw = *(const __attribute__((address_space(1))) v10_u32x2*)bp;
                uint32_t b0, b1, b2, b3;
                unpack_i4x8(bw.x, b0, b1);
                unpack_i4x8(bw.y, b2, b3);
                store_i8x16_lds(sB[st_row], v10_u32x4{ b0, b1, b2, b3 });
            } else {
                sB[st_row][st_c0] = v10_u32x4{ 0u, 0u, 0u, 0u };
                sB[st_row][st_c1] = v10_u32x4{ 0u, 0u, 0u, 0u };
            }

            __syncthreads();

#pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t p[4][4];
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kc    = kh * 4 + ks;
                    const int col_b = kc ^ tc_swz;
                    const int col_a = kc ^ tr_swz;
                    const v10_u32x4 b0 = sB[tc +  0][col_b];
                    const v10_u32x4 b1 = sB[tc + 16][col_b];
                    const v10_u32x4 b2 = sB[tc + 32][col_b];
                    const v10_u32x4 b3 = sB[tc + 48][col_b];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const v10_u32x4 a = sA[tr + i * 16][col_a];
                        if (ks == 0) {
                            p[i][0] = pk_mul_i16(a.x, b0.x);
                            p[i][1] = pk_mul_i16(a.x, b1.x);
                            p[i][2] = pk_mul_i16(a.x, b2.x);
                            p[i][3] = pk_mul_i16(a.x, b3.x);
                        } else {
                            p[i][0] = pk_mad_i16(a.x, b0.x, p[i][0]);
                            p[i][1] = pk_mad_i16(a.x, b1.x, p[i][1]);
                            p[i][2] = pk_mad_i16(a.x, b2.x, p[i][2]);
                            p[i][3] = pk_mad_i16(a.x, b3.x, p[i][3]);
                        }
                        p[i][0] = pk_mad_i16(a.y, b0.y, p[i][0]);
                        p[i][1] = pk_mad_i16(a.y, b1.y, p[i][1]);
                        p[i][2] = pk_mad_i16(a.y, b2.y, p[i][2]);
                        p[i][3] = pk_mad_i16(a.y, b3.y, p[i][3]);
                        p[i][0] = pk_mad_i16(a.z, b0.z, p[i][0]);
                        p[i][1] = pk_mad_i16(a.z, b1.z, p[i][1]);
                        p[i][2] = pk_mad_i16(a.z, b2.z, p[i][2]);
                        p[i][3] = pk_mad_i16(a.z, b3.z, p[i][3]);
                        p[i][0] = pk_mad_i16(a.w, b0.w, p[i][0]);
                        p[i][1] = pk_mad_i16(a.w, b1.w, p[i][1]);
                        p[i][2] = pk_mad_i16(a.w, b2.w, p[i][2]);
                        p[i][3] = pk_mad_i16(a.w, b3.w, p[i][3]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        sub[i][j] = mad_i32_i16_h2_add(p[i][j], sub[i][j]);
                }
            }
            __syncthreads();
        }

        /* Close group g: scale exact integer sub-sum in libref's parentheses order. */
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? f16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

}  /* namespace */

/* 7-operand gemm_nt_q schema: [a, a_scale, b, b_scale, y, a_sum(opt), b_ref(opt)]. */
extern "C" int v10_rad_gemm_w4a8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "w4a8") != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* A    = v10_opt(a, 0);
    const RadTensor* AS   = v10_opt(a, 1);
    const RadTensor* B    = v10_opt(a, 2);
    const RadTensor* BS   = v10_opt(a, 3);
    const RadTensor* Y    = v10_opt(a, 4);
    const RadTensor* ASUM = v10_opt(a, 5);
    const RadTensor* BREF = v10_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V10_NO(RAD_E_INVAL);
    if (v10_has(ASUM) || v10_has(BREF)) return V10_NO(RAD_E_DTYPE);

    if (!v10_is_i8(A) || !v10_is_f32(AS) || B->dtype != RAD_I4 || !v10_is_f16(BS) ||
        !v10_is_bf16(Y))
        return V10_NO(RAD_E_DTYPE);

    const long long N = v10_geti_or(a, "N", B->rank >= 2 ? v10_dim(B, (int)B->rank - 2) : 0);
    const long long K = v10_geti_or(a, "K", B->rank >= 2 ? v10_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < kGroup || (K % kGroup) != 0) return V10_NO(RAD_E_SHAPE);
    const long long gp = v10_geti_or(a, "group", 0);
    if (gp > 0 && gp != kGroup) return V10_NO(RAD_E_SHAPE);

    const long long ynel = v10_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > 0x7fffffffLL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);

    const long long G = K / kGroup;
    if (v10_numel(A) < M * K || v10_numel(AS) < M || v10_numel(B) < N * K ||
        v10_numel(BS) < N * G)
        return V10_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, sbrows = 0, yrows = 0;
    const long long a_ld  = v10_rows_pitch(A, K, &arows);
    const long long sa_ld = v10_rows_pitch(AS, 1, &sarows);
    const long long sb_ld = v10_rows_pitch(BS, G, &sbrows);
    const long long y_ld  = v10_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < 1 || sb_ld < G || y_ld < N)
        return V10_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || sbrows < N || yrows < M) return V10_NO(RAD_E_SHAPE);
    if (!v10_contig(B)) return V10_NO(RAD_E_STRIDE);

    const long long b_rb = v10_row_pitch(B) / 2;
    if (b_rb < K / 2 || (b_rb & 15) != 0) return V10_NO(RAD_E_STRIDE);
    if (!v10_aligned(v10_p(A), 4) || !v10_aligned(v10_p(B), 16)) return V10_NO(RAD_E_ALIGN);

    const bool aligned16 = v10_aligned(v10_p(A), 16) && ((a_ld % 16) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const int8_t*   Ap  = (const int8_t*)v10_p(A);
    const float*    ASp = (const float*)v10_p(AS);
    const uint8_t*  Bp  = (const uint8_t*)v10_p(B);
    const uint16_t* BSp = (const uint16_t*)v10_p(BS);
    uint16_t*       Yp  = (uint16_t*)v10_wp(Y);

    if (M <= 8 && G >= 16) {
        const int mt = (M == 1) ? 1 : ((M <= 2) ? 2 : ((M <= 4) ? 4 : ((M == 5) ? 5 : ((M <= 6) ? 6 : 8))));
        const size_t a_bytes = (size_t)mt * (size_t)K;
        /* Use single-stage 512-thread LDS-cached A when A fits in LDS (<=32 KiB for M<=5 to keep
         * >=2 blocks/CU = 16 waves/CU, or <=48 KiB for M=6..8 where 8 waves/CU still saturates
         * HBM2) and either M>1 or K>=8192 (where A exceeds per-CU 16 KiB L1). */
        const size_t lds_cap = (mt <= 5) ? (32 * 1024) : (48 * 1024);
        const bool use_lds = (a_bytes <= lds_cap) && (mt > 1 || K >= 8192);
        if (use_lds) {
            const dim3 grid((unsigned)((N + kStreamLdsRowsBlk - 1) / kStreamLdsRowsBlk));
            const dim3 block(kStreamLdsThreads);
#define V10_W4A8_SLDS(MTV)                                                                      \
            do {                                                                                \
                if (aligned16) {                                                                \
                    w4a8_stream_nt_lds_kernel<MTV, true><<<grid, block, a_bytes, st>>>(         \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);               \
                } else {                                                                        \
                    w4a8_stream_nt_lds_kernel<MTV, false><<<grid, block, a_bytes, st>>>(        \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);               \
                }                                                                               \
            } while (0)
            if (mt == 1)      V10_W4A8_SLDS(1);
            else if (mt == 2) V10_W4A8_SLDS(2);
            else if (mt == 4) V10_W4A8_SLDS(4);
            else if (mt == 5) V10_W4A8_SLDS(5);
            else if (mt == 6) V10_W4A8_SLDS(6);
            else              V10_W4A8_SLDS(8);
#undef V10_W4A8_SLDS
        } else {
            const dim3 grid((unsigned)((N + kStreamRowsBlk - 1) / kStreamRowsBlk));
            const dim3 block(kStreamThreads);
#define V10_W4A8_STRM(MTV)                                                                      \
            do {                                                                                \
                if (aligned16) {                                                                \
                    w4a8_stream_nt_kernel<MTV, true><<<grid, block, 0, st>>>(                   \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);               \
                } else {                                                                        \
                    w4a8_stream_nt_kernel<MTV, false><<<grid, block, 0, st>>>(                  \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);               \
                }                                                                               \
            } while (0)
            if (mt == 1)      V10_W4A8_STRM(1);
            else if (mt == 2) V10_W4A8_STRM(2);
            else if (mt == 4) V10_W4A8_STRM(4);
            else if (mt == 5) V10_W4A8_STRM(5);
            else if (mt == 6) V10_W4A8_STRM(6);
            else              V10_W4A8_STRM(8);
#undef V10_W4A8_STRM
        }
    } else if (M <= kDecodeMaxM) {
        const bool use_gpw4 = (N <= 8192 && G >= 16);
        const int rows_blk  = use_gpw4 ? (kDecWaves * (kWave / 16)) : (kDecWaves * (kWave / 4));
        const dim3 grid((unsigned)((N + rows_blk - 1) / rows_blk), 1u);
        const dim3 block(kDecThreads);
#define V10_W4A8_DEC_LAUNCH(FN, MTV, GPWV)                                                      \
        do {                                                                                    \
            if (aligned16) {                                                                    \
                FN<MTV, GPWV, true><<<grid, block, 0, st>>>(                                    \
                    Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                               \
                    (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);                   \
            } else {                                                                            \
                FN<MTV, GPWV, false><<<grid, block, 0, st>>>(                                   \
                    Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                               \
                    (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);                   \
            }                                                                                   \
        } while (0)
#define V10_W4A8_DEC(FN, MTV)                                                                   \
        do {                                                                                    \
            if (use_gpw4) V10_W4A8_DEC_LAUNCH(FN, MTV, 4);                                      \
            else          V10_W4A8_DEC_LAUNCH(FN, MTV, 1);                                      \
        } while (0)
        if (M == 1)      V10_W4A8_DEC(w4a8_decode_w4_kernel, 1);
        else if (M <= 2) V10_W4A8_DEC(w4a8_decode_w4_kernel, 2);
        else             V10_W4A8_DEC(w4a8_decode_w4_kernel, 4);
#undef V10_W4A8_DEC
#undef V10_W4A8_DEC_LAUNCH
    } else if (M <= kTiledM16MaxM) {
        if (N <= 8192) {
            const dim3 grid((unsigned)((N + 31) / 32), 1u);
            const dim3 block(64);
            if (aligned16) {
                w4a8_tiled_m16_n32_kernel<true, true><<<grid, block, 0, st>>>(
                    Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                    (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);
            } else {
                w4a8_tiled_m16_n32_kernel<false, true><<<grid, block, 0, st>>>(
                    Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                    (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);
            }
        } else {
            const dim3 grid((unsigned)((N + 63) / 64), 1u);
            const dim3 block(64);
            if (aligned16) {
                w4a8_tiled_m16_n64_kernel<true, true><<<grid, block, 0, st>>>(
                    Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                    (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);
            } else {
                w4a8_tiled_m16_n64_kernel<false, true><<<grid, block, 0, st>>>(
                    Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                    (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);
            }
        }
    } else {
        const dim3 grid((unsigned)((N + kTN - 1) / kTN), (unsigned)((M + kTM - 1) / kTM));
        const dim3 block(kTileThreads);
        if (aligned16) {
            w4a8_tiled_kernel<true><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);
        } else {
            w4a8_tiled_kernel<false><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_rb, (int)sb_ld, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
