/* v10_gemm_w2a8.hip -- hardware sdot4 (v_dot4_i32_i8) asymmetric w2a8 GEMM for Vega 10
 * (MI25, gfx900, strictly wave64, 0 VGPR spills, -ffp-contract=off).
 *
 *   y[M, N] = a[M, K] @ dequant(b)[N, K]^T
 *
 * Serves MTP U2 `mtp.draft_head.weight` ([248320, 5120], ~320 MB):
 *   - a       [M, K]               i8 in quant_act_i8's step order (bits 2 & 3 swapped)
 *   - a_scale [M]                  f32 per-row activation scale
 *   - a_sum   [K/128, ceil(M/16)*16] f32 group-major activation code sums (from quant_act_i8)
 *   - b       [N, K]               V10_DT_W2_PACK (row-major u2, each u32 4x4 2-bit transposed)
 *   - b_scale [N, K/128]           V10_DT_W2_SZ (row-major u32: low16 = f16 scale, bits 16..23 = u8 zero)
 *   - y       [M, N]               bf16 output
 *
 * Exact arithmetic (matches libref/ref_gemm.cpp:gemm_zp ZP_I8_ROW):
 *   For each group g = 0 .. K/128 - 1:
 *     int32_t dot = sum_{k=g*128 .. g*128+127} (int32_t)a[m, k] * (int32_t)q[n, k]
 *     float sub   = (float)dot - (float)zero[n, g] * a_sum[g, m]
 *     acc        += (sub * a_scale[m]) * f16_to_f32(b_scale[n, g])
 *   y[m, n] = f32_to_bf16(acc)
 */

#include "v10_common.h"
#include "v10_args.h"
#include "v10_iqr.h"

namespace {

using namespace v10_iqr;

constexpr int kGroup = V10_ACT_GROUP; /* 128 weights per (f16 scale, u8 zero) */

/* Load 16 step-ordered int8 activations and restore logical column order (swap dwords 1 and 2). */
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

/* Unpack 16 w2_transpose4x4-packed u2 codes in one uint32_t into four signed/unsigned int8x4
 * dwords in logical column order (all bytes in [0, 3], exact signed int8 for sdot4_i8x4). */
__device__ __forceinline__ void unpack_u2x16(uint32_t w, uint32_t& d0, uint32_t& d1,
                                             uint32_t& d2, uint32_t& d3) {
    constexpr uint32_t kM2 = 0x03030303u;
    d0 =  w        & kM2;
    d1 = (w >> 2u) & kM2;
    d2 = (w >> 4u) & kM2;
    d3 = (w >> 6u) & kM2;
}

/* ================================================================== streaming decode (M <= 4)
 *
 * Zero-LDS, zero-barrier wave64 NT HBM2 streaming kernel:
 *   - 256 threads = 4 wave64s/block; each wave64 handles NR = 2 consecutive weight rows (8/block).
 *   - Each group of 128 u2 weights is 32 bytes = 2 x 16B: 2 lanes per group x 32 groups = 1024B
 *     contiguous per wave64 via __builtin_nontemporal_load!
 *   - Each pair of lanes (hl = 0, 1) reduces via 1 DPP xor_sum<2>; even lanes apply zero-point
 *     subtraction with a_sum and accumulate; wave reduction over the 32 even lanes at the end.
 */
constexpr int kStreamThreads = 256;
constexpr int kStreamWaves   = kStreamThreads / kWave;
constexpr int kStreamNR      = 2;
constexpr int kStreamRowsBlk = kStreamWaves * kStreamNR; /* 8 weight rows/block */

template <int MT, bool ALIGNED16>
__global__ __launch_bounds__(kStreamThreads) void w2a8_stream_nt_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const float* __restrict__ ASUM,
    const uint8_t* __restrict__ B, const uint32_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int mpad, int b_rb, int y_ld) {
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & (kWave - 1);
    const int wave   = tid >> 6;
    const int g_lane = lane >> 1; /* 0..31: 32 groups in parallel per wave64 */
    const int hl     = lane & 1;  /* 0..1 : first or second 16B (64 weights) of group */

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

    const uint8_t*  b0_base  = B  + (size_t)n0 * b_rb + (size_t)hl * 16;
    const uint8_t*  b1_base  = B  + (size_t)n1 * b_rb + (size_t)hl * 16;
    const uint32_t* bs0_base = BS + (size_t)n0 * G;
    const uint32_t* bs1_base = BS + (size_t)n1 * G;

    v10_u32x4 bq0_nxt{ 0u, 0u, 0u, 0u }, bq1_nxt{ 0u, 0u, 0u, 0u };
    if (g_lane < G) {
        bq0_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)g_lane * 32));
        bq1_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)g_lane * 32));
    }

    for (int g = g_lane; g < G; g += 32) {
        const v10_u32x4 bq0 = bq0_nxt;
        const v10_u32x4 bq1 = bq1_nxt;
        const int gn = g + 32;
        if (gn < G) {
            bq0_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)gn * 32));
            bq1_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)gn * 32));
        }
        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };

        const uint32_t sz0 = (hl == 0) ? ldg_u32(bs0_base + g) : 0u;
        const uint32_t sz1 = (hl == 0) ? ldg_u32(bs1_base + g) : 0u;
        const float sb0    = (hl == 0) ? f16_to_f32((uint16_t)(sz0 & 0xFFFFu)) : 0.0f;
        const float sb1    = (hl == 0) ? f16_to_f32((uint16_t)(sz1 & 0xFFFFu)) : 0.0f;
        const float z0     = (hl == 0) ? (float)((sz0 >> 16u) & 0xFFu) : 0.0f;
        const float z1     = (hl == 0) ? (float)((sz1 >> 16u) & 0xFFu) : 0.0f;

        const size_t k_off = (size_t)g * kGroup + (size_t)hl * 64;
        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_u2x16(bw0[u], w00, w01, w02, w03);
            unpack_u2x16(bw1[u], w10, w11, w12, w13);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const v10_u32x4 av = load_a_step16<ALIGNED16>(A + (size_t)mr * a_ld + k_off + u * 16);
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const int32_t tot0 = v10_xor_sum_i32<2>(sub0[m]);
            const int32_t tot1 = v10_xor_sum_i32<2>(sub1[m]);
            if (hl == 0) {
                const float am = ldg_f32(ASUM + (size_t)g * mpad + mr);
                acc0[m] = acc0[m] + (((float)tot0 - z0 * am) * sa[m]) * sb0;
                acc1[m] = acc1[m] + (((float)tot1 - z1 * am) * sa[m]) * sb1;
            }
        }
    }

    /* Reduce the 32 even lanes (hl == 0) across the wave64. */
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (hl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v10_xor_lane<2>(v0);
        v0 = v0 + v10_xor_lane<4>(v0);
        v0 = v0 + v10_xor_lane<8>(v0);
        v0 = v0 + v10_xor_lane<16>(v0);
        v0 = v0 + v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (hl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v10_xor_lane<2>(v1);
        v1 = v1 + v10_xor_lane<4>(v1);
        v1 = v1 + v10_xor_lane<8>(v1);
        v1 = v1 + v10_xor_lane<16>(v1);
        v1 = v1 + v10_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n0 + 1] = f32_to_bf16(v1);
    }
}

/* ================================================================== tiled kernel (M > 4)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM in {16, 64}, TN = 64, KC = 64 (two KC halves per group of 128).
 * Each thread stages 16 u2 weights (one packed u32 -> 4 i8x4 dwords) into sB[64][17].
 * Peak VGPRs: ~56 (TM=64) / ~36 (TM=16) -> V10_WAVES(2), 0 spills.
 */
/* Multi-wave K-strided zero-loop-barrier prefetched kernel for w2a8 (5 <= M <= 16):
 * KW=4 wave64s/block stride g = wave; g < G; g += 4 with private per-wave sA/sB (zero
 * __syncthreads inside the K loop, 1-step NT prefetch, vectorized ds_read_b64).
 * Cuts M=16 N=248320 K=5120 MTP draft head from 6.59 ms -> <1 ms. */
constexpr int kW2M16Pad = 20; /* 16 dwords + 4 pad: 16B-aligned ds_read_b128 */

template <int TM, int TN, int KW, bool ALIGNED16>
__global__ __launch_bounds__(KW * kWave) V10_WAVES(4) void w2a8_m16_kw_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const float* __restrict__ ASUM,
    const uint8_t* __restrict__ B, const uint32_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int mpad, int b_rb, int y_ld) {
    static_assert((TM == 4 || TM == 8 || TM == 16) && TN == 32 && KW == 4, "w2a8_m16_kw_kernel TM in {4,8,16} TN=32 KW=4");
    constexpr int MI = TM / 4;
    constexpr int NJ = TN / 16;

    union Shared {
        struct {
            uint32_t sA[KW][TM][kW2M16Pad];
            uint32_t sB[KW][TN][kW2M16Pad];
        } k;
        float sRed[KW][TM][TN];
    };
    __shared__ __align__(16) Shared smem;

    const int tid    = (int)threadIdx.x;
    const int wave   = tid >> 6;
    const int lane   = tid & (kWave - 1);
    const int tr     = lane >> 4;        /* 0..3 */
    const int tc     = lane & 15;        /* 0..15 */
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * TN;
    const int a_row  = lane >> 2;        /* 0..15 */
    const int a_stp  = lane & 3;         /* 0..3 */
    const int b_r0   = lane >> 1;        /* 0..31 */
    const int b_part = lane & 1;         /* 0..1 (8B = 32 u2 weights -> 8 dwords) */
    const int bn     = n0 + b_r0;
    const bool bn_ok = (bn < N);
    const bool a_ok  = (a_row < TM && (m0 + a_row) < M);
    const int8_t*  a_row_p = A + (size_t)(a_ok ? (m0 + a_row) : 0) * a_ld + (size_t)a_stp * 16;
    const uint8_t* b_row_p = B + (size_t)bn * b_rb + (size_t)b_part * 8;

    float sa[MI];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 4;
        sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;
    }

    float acc[MI][NJ];
    int32_t sub[MI][NJ];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    auto load_a = [&](int g, int half) -> v10_u32x4 {
        if (!a_ok) return v10_u32x4{ 0u, 0u, 0u, 0u };
        return load_a_step16<ALIGNED16>(a_row_p + (size_t)g * kGroup + (size_t)half * 64);
    };
    auto load_b = [&](int g, int half) -> v10_u32x2 {
        if (!bn_ok) return v10_u32x2{ 0u, 0u };
        return __builtin_nontemporal_load((const v10_u32x2*)(b_row_p + (size_t)g * 32 + (size_t)half * 16));
    };

    v10_u32x4 av_cur{ 0u, 0u, 0u, 0u };
    v10_u32x2 bv_cur{ 0u, 0u };
    if (wave < G) {
        av_cur = load_a(wave, 0);
        bv_cur = load_b(wave, 0);
    }

    for (int g = wave; g < G; g += KW) {
        const int gn = g + KW;
        /* --- half 0 --- */
        if (a_row < TM) {
            *(v10_u32x4*)(&smem.k.sA[wave][a_row][a_stp * 4]) = av_cur;
        }
        {
            uint32_t b0, b1, b2, b3;
            unpack_u2x16(bv_cur.x, b0, b1, b2, b3);
            *(v10_u32x4*)(&smem.k.sB[wave][b_r0][b_part * 8 + 0]) = v10_u32x4{ b0, b1, b2, b3 };
            unpack_u2x16(bv_cur.y, b0, b1, b2, b3);
            *(v10_u32x4*)(&smem.k.sB[wave][b_r0][b_part * 8 + 4]) = v10_u32x4{ b0, b1, b2, b3 };
        }
        av_cur = load_a(g, 1);
        bv_cur = load_b(g, 1);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 4) {
            v10_u32x4 bf[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                bf[j] = *(const v10_u32x4*)(&smem.k.sB[wave][tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const v10_u32x4 af = *(const v10_u32x4*)(&smem.k.sA[wave][tr + i * 4][kc]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.z, bf[j].z, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.w, bf[j].w, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        /* --- half 1 --- */
        if (a_row < TM) {
            *(v10_u32x4*)(&smem.k.sA[wave][a_row][a_stp * 4]) = av_cur;
        }
        {
            uint32_t b0, b1, b2, b3;
            unpack_u2x16(bv_cur.x, b0, b1, b2, b3);
            *(v10_u32x4*)(&smem.k.sB[wave][b_r0][b_part * 8 + 0]) = v10_u32x4{ b0, b1, b2, b3 };
            unpack_u2x16(bv_cur.y, b0, b1, b2, b3);
            *(v10_u32x4*)(&smem.k.sB[wave][b_r0][b_part * 8 + 4]) = v10_u32x4{ b0, b1, b2, b3 };
        }
        if (gn < G) {
            av_cur = load_a(gn, 0);
            bv_cur = load_b(gn, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 4) {
            v10_u32x4 bf[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                bf[j] = *(const v10_u32x4*)(&smem.k.sB[wave][tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const v10_u32x4 af = *(const v10_u32x4*)(&smem.k.sA[wave][tr + i * 4][kc]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.z, bf[j].z, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.w, bf[j].w, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        float sb[NJ], zb[NJ], am[MI];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) {
                const uint32_t sz = ldg_u32(BS + (size_t)n * G + g);
                sb[j] = f16_to_f32((uint16_t)(sz & 0xFFFFu));
                zb[j] = (float)((sz >> 16u) & 0xFFu);
            } else {
                sb[j] = 0.0f;
                zb[j] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 4;
            am[i] = (m < M) ? ldg_f32(ASUM + (size_t)g * mpad + m) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] = acc[i][j] + (((float)sub[i][j] - zb[j] * am[i]) * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            smem.sRed[wave][tr + i * 4][tc + j * 16] = acc[i][j];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < TM * TN; idx += KW * kWave) {
        const int ml = idx / TN;
        const int nl = idx - ml * TN;
        const int m  = m0 + ml;
        const int n  = n0 + nl;
        if (m < M && n < N) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < KW; ++w) v = v + smem.sRed[w][ml][nl];
            Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
        }
    }
}

constexpr int kTileThreads = 256;
constexpr int kTN          = 64;
constexpr int kTilePad     = 17; /* 16 dwords (64B) + 1 dword bank pad */

template <int TM, bool ALIGNED16>
__global__ __launch_bounds__(kTileThreads) V10_WAVES(2) void w2a8_tiled_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const float* __restrict__ ASUM,
    const uint8_t* __restrict__ B, const uint32_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int mpad, int b_rb, int y_ld) {
    static_assert(TM == 16 || TM == 64, "TM must be 16 or 64");
    constexpr int MI = TM / 16;

    __shared__ uint32_t sA[TM][kTilePad];
    __shared__ uint32_t sB[kTN][kTilePad];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kTN;
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 (four 16-elem steps across KC=64) */

    float sa[MI];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 16;
        sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;
    }

    float acc[MI][4];
    int32_t sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kGroup + (size_t)half * 64;

            if (st_row < TM) {
                const int am = m0 + st_row;
                if (am < M) {
                    const v10_u32x4 av = load_a_step16<ALIGNED16>(
                        A + (size_t)am * a_ld + k_base + (size_t)st_stp * 16);
                    sA[st_row][st_stp * 4 + 0] = av.x;
                    sA[st_row][st_stp * 4 + 1] = av.y;
                    sA[st_row][st_stp * 4 + 2] = av.z;
                    sA[st_row][st_stp * 4 + 3] = av.w;
                } else {
                    sA[st_row][st_stp * 4 + 0] = 0u;
                    sA[st_row][st_stp * 4 + 1] = 0u;
                    sA[st_row][st_stp * 4 + 2] = 0u;
                    sA[st_row][st_stp * 4 + 3] = 0u;
                }
            }

            const int bn = n0 + st_row;
            if (bn < N) {
                const uint32_t w = ldg_u32(
                    (const uint32_t*)(B + (size_t)bn * b_rb + (k_base >> 2) + (size_t)st_stp * 4));
                uint32_t b0, b1, b2, b3;
                unpack_u2x16(w, b0, b1, b2, b3);
                sB[st_row][st_stp * 4 + 0] = b0;
                sB[st_row][st_stp * 4 + 1] = b1;
                sB[st_row][st_stp * 4 + 2] = b2;
                sB[st_row][st_stp * 4 + 3] = b3;
            } else {
                sB[st_row][st_stp * 4 + 0] = 0u;
                sB[st_row][st_stp * 4 + 1] = 0u;
                sB[st_row][st_stp * 4 + 2] = 0u;
                sB[st_row][st_stp * 4 + 3] = 0u;
            }
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 16; ++kc) {
                uint32_t af[MI], bf[4];
#pragma unroll
                for (int i = 0; i < MI; ++i) af[i] = sA[tr + i * 16][kc];
#pragma unroll
                for (int j = 0; j < 4; ++j) bf[j] = sB[tc + j * 16][kc];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sub[i][j] = sdot4_i8x4(af[i], bf[j], sub[i][j]);
                }
            }
            __syncthreads();
        }

        float sb[4], zb[4], am[MI];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) {
                const uint32_t sz = ldg_u32(BS + (size_t)n * G + g);
                sb[j] = f16_to_f32((uint16_t)(sz & 0xFFFFu));
                zb[j] = (float)((sz >> 16u) & 0xFFu);
            } else {
                sb[j] = 0.0f;
                zb[j] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 16;
            am[i] = (m < M) ? ldg_f32(ASUM + (size_t)g * mpad + m) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = acc[i][j] + (((float)sub[i][j] - zb[j] * am[i]) * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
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

/* 7-operand gemm_nt_q schema: [a, a_scale, b, b_scale, y, a_sum, b_ref(opt)]. */
extern "C" int v10_rad_gemm_w2a8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "w2a8") != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* A    = v10_opt(a, 0);
    const RadTensor* AS   = v10_opt(a, 1);
    const RadTensor* B    = v10_opt(a, 2);
    const RadTensor* BS   = v10_opt(a, 3);
    const RadTensor* Y    = v10_opt(a, 4);
    const RadTensor* ASUM = v10_opt(a, 5);
    const RadTensor* BREF = v10_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y || !ASUM) return V10_NO(RAD_E_INVAL);
    if (v10_has(BREF)) return V10_NO(RAD_E_DTYPE);

    if (!v10_is_i8(A) || !v10_is_f32(AS) || !v10_is_f32(ASUM) || !v10_is_bf16(Y) ||
        B->dtype != V10_DT_W2_PACK || BS->dtype != V10_DT_W2_SZ)
        return V10_NO(RAD_E_DTYPE);

    const long long N = v10_geti_or(a, "N", B->rank >= 2 ? v10_dim(B, (int)B->rank - 2) : 0);
    const long long K = v10_geti_or(a, "K", B->rank >= 2 ? v10_dim(B, (int)B->rank - 1) : 0);
    if (N < 16 || (N % 16) != 0 || K < kGroup || (K % kGroup) != 0) return V10_NO(RAD_E_SHAPE);
    const long long gp = v10_geti_or(a, "group", 0);
    if (gp > 0 && gp != kGroup) return V10_NO(RAD_E_SHAPE);

    const long long ynel = v10_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M    = ynel / N;
    const long long G    = K / kGroup;
    const long long mpad = ((M + 15) / 16) * 16;
    if (M < 1 || M > 0x7fffffffLL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);
    if (v10_numel(A) < M * K || v10_numel(AS) < M || v10_numel(ASUM) < G * mpad ||
        B->shape[0] != N || B->shape[1] != K || BS->shape[0] != N ||
        (BS->shape[1] != G && BS->shape[1] != K))
        return V10_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, yrows = 0;
    const long long a_ld  = v10_rows_pitch(A, K, &arows);
    const long long sa_ld = v10_rows_pitch(AS, 1, &sarows);
    const long long y_ld  = v10_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < 1 || y_ld < N || !v10_contig(ASUM))
        return V10_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || yrows < M) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(A), 4) || !v10_aligned(v10_p(B), 16) || !v10_aligned(v10_p(BS), 4))
        return V10_NO(RAD_E_ALIGN);

    const long long b_rb  = K / 4;
    const bool aligned16  = v10_aligned(v10_p(A), 16) && ((a_ld % 16) == 0);
    const hipStream_t st  = (hipStream_t)stream;

    const int8_t*   Ap    = (const int8_t*)v10_p(A);
    const float*    ASp   = (const float*)v10_p(AS);
    const float*    ASUMp = (const float*)v10_p(ASUM);
    const uint8_t*  Bp    = (const uint8_t*)v10_p(B);
    const uint32_t* BSp   = (const uint32_t*)v10_p(BS);
    uint16_t*       Yp    = (uint16_t*)v10_wp(Y);

    if (M == 1) {
        const dim3 grid((unsigned)((N + kStreamRowsBlk - 1) / kStreamRowsBlk));
        const dim3 block(kStreamThreads);
        if (aligned16) {
            w2a8_stream_nt_kernel<1, true><<<grid, block, 0, st>>>(
                Ap, ASp, ASUMp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)mpad, (int)b_rb, (int)y_ld);
        } else {
            w2a8_stream_nt_kernel<1, false><<<grid, block, 0, st>>>(
                Ap, ASp, ASUMp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)mpad, (int)b_rb, (int)y_ld);
        }
    } else if (M <= 32) {
        const unsigned gy = (M <= 16) ? 1u : (unsigned)((M + 15) / 16);
        const dim3 grid((unsigned)((N + 31) / 32), gy);
        const dim3 block(4u * kWave);
#define V10_W2_KW(TMV)                                                                            \
        do {                                                                                      \
            if (aligned16) {                                                                      \
                w2a8_m16_kw_kernel<TMV, 32, 4, true><<<grid, block, 0, st>>>(                     \
                    Ap, ASp, ASUMp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                          \
                    (int)a_ld, (int)sa_ld, (int)mpad, (int)b_rb, (int)y_ld);                      \
            } else {                                                                              \
                w2a8_m16_kw_kernel<TMV, 32, 4, false><<<grid, block, 0, st>>>(                    \
                    Ap, ASp, ASUMp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                          \
                    (int)a_ld, (int)sa_ld, (int)mpad, (int)b_rb, (int)y_ld);                      \
            }                                                                                     \
        } while (0)
        if (M <= 4)      V10_W2_KW(4);
        else if (M <= 8) V10_W2_KW(8);
        else             V10_W2_KW(16);
#undef V10_W2_KW
    } else {
        const dim3 grid((unsigned)((N + kTN - 1) / kTN), (unsigned)((M + 63) / 64));
        const dim3 block(kTileThreads);
        if (aligned16) {
            w2a8_tiled_kernel<64, true><<<grid, block, 0, st>>>(
                Ap, ASp, ASUMp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)mpad, (int)b_rb, (int)y_ld);
        } else {
            w2a8_tiled_kernel<64, false><<<grid, block, 0, st>>>(
                Ap, ASp, ASUMp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)mpad, (int)b_rb, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
