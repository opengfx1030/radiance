/* v10_gemm_mxfp4.hip -- gfx900 (MI25, wave64) OCP-MXFP4 (mxfp4a8) GEMM.
 *
 * Implements `gemm_nt_q` for `dtype = "mxfp4a8"`, `group in {32, 128}`, `K % 32 == 0`:
 *   Y[M, N] (bf16) = A[M, K] (fp8_e4m3, a_scale f32 [M, K/a_group]) *
 *                    B[N, K]^T (fp4_e2m1 packed 2/byte, b_scale e8m0 [N, K/32])
 *
 * Also supports optional `b_ref` (accepted without relying on lossy exponent folding) and
 * ParoQuant multi-part fused projections (`pb1`, `pb2`).
 *
 * Architecture:
 *   - Hardware v_dot2_f32_f16 (__builtin_amdgcn_fdot2, 26.8 TFLOP/s peak on MI25, FP32 acc).
 *   - Branchless 6-instruction v_perm_b32 unpack of 8 FP4 E2M1 codes -> 4 exact IEEE FP16 half2s
 *     (all 16 E2M1 values have exact FP16 representations with low byte 0x00; zero LUT traffic!).
 *   - Exact FP32 E8M0 scale folding per 32-element MX block (zero d>=9 precision loss, exact
 *     e8m0=0 subnormal 2^-127 and e8m0=255 NaN matching libref).
 *   - M <= 4 : 4-lane-per-MX-block NT streaming (4B NT load of FP4 B -> 256B/wave64 coalesced
 *              burst, 16 MX blocks/wave64, NR=2 at M=1, zero K-loop barriers).
 *   - M >  4 : BK=64 (2 MX blocks/step) unpacked-half2 ds_read_b128 LDS tiled GEMM (TM in
 *              {16, 32, 64}, TN=64, 16B-aligned kMxPad16=36, 19.7 KiB LDS -> V10_WAVES(3) at
 *              TM=64, controlled unroll for 0 VGPR spills, 8-wide L2 tile swizzle, odd-nblk tail
 *              support for K%64==32).
 */
#include "v10_common.h"
#include "v10_args.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kMxBlk   = 32u;   /* OCP-MXFP4 block size */
constexpr uint32_t kMxTN    = 64u;
constexpr uint32_t kMxBK    = 64u;   /* 2 MX blocks per tiled step */
constexpr uint32_t kMxPad16 = 36u;   /* 32 half2 dwords + 4 pad = 144B, 16B-aligned for ds_read_b128 */
constexpr uint32_t kMxThr   = 256u;

__device__ __forceinline__ float wave64_sum_mx(float v) {
    v += v10_xor_lane<1>(v);
    v += v10_xor_lane<2>(v);
    v += v10_xor_lane<4>(v);
    v += v10_xor_lane<8>(v);
    v += v10_xor_lane<16>(v);
    v += v10_xor_lane<32>(v);
    return v;
}

__device__ __forceinline__ void init_e4m3_lut_mx(uint16_t sLut[128], uint32_t tid) {
    if (tid < 128u) sLut[tid] = e4m3_to_f16((uint8_t)tid);
}

__device__ __forceinline__ uint32_t e4m3x2_lut_mx(const uint16_t sLut[128], uint32_t b0, uint32_t b1) {
    const uint32_t f0 = (uint32_t)sLut[b0 & 0x7fu] | ((b0 & 0x80u) << 8);
    const uint32_t f1 = (uint32_t)sLut[b1 & 0x7fu] | ((b1 & 0x80u) << 8);
    return f0 | (f1 << 16);
}

__device__ __forceinline__ v10_u32x4 e4m3x8_lut_mx(const uint16_t sLut[128], uint32_t w0, uint32_t w1) {
    return v10_u32x4{
        e4m3x2_lut_mx(sLut, w0 & 0xffu, (w0 >> 8) & 0xffu),
        e4m3x2_lut_mx(sLut, (w0 >> 16) & 0xffu, w0 >> 24),
        e4m3x2_lut_mx(sLut, w1 & 0xffu, (w1 >> 8) & 0xffu),
        e4m3x2_lut_mx(sLut, (w1 >> 16) & 0xffu, w1 >> 24)
    };
}

template <bool ALIGN16>
__device__ __forceinline__ v10_u32x4 load_u8x16_mx(const uint8_t* p) {
    if constexpr (ALIGN16) {
        return *(const __attribute__((address_space(1))) v10_u32x4*)p;
    } else {
        v10_u32x4 r;
        r.x = (uint32_t)p[0]  | ((uint32_t)p[1]  << 8) | ((uint32_t)p[2]  << 16) | ((uint32_t)p[3]  << 24);
        r.y = (uint32_t)p[4]  | ((uint32_t)p[5]  << 8) | ((uint32_t)p[6]  << 16) | ((uint32_t)p[7]  << 24);
        r.z = (uint32_t)p[8]  | ((uint32_t)p[9]  << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[11] << 24);
        r.w = (uint32_t)p[12] | ((uint32_t)p[13] << 8) | ((uint32_t)p[14] << 16) | ((uint32_t)p[15] << 24);
        return r;
    }
}

__device__ __forceinline__ v10_u32x2 load_u8x8_b_mx(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) v10_u32x2*)p;
}

__device__ __forceinline__ uint8_t ldg_u8_mx(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) uint8_t*)p;
}

/* ================================================================== 1. Decode NT streaming (M <= 4) */

/* 4 wave64s/block (256 threads). Each wave owns NR output rows.
 * 16 sub-groups of 4 lanes/wave: each 4-lane sub-group owns one 32-element MX block
 * (4B NT load of FP4 B -> 256B/wave64 coalesced burst; 8B load of FP8 A per lane). */
template <uint32_t MT, uint32_t AS_SHIFT, uint32_t NR, bool A_AL16>
__global__ __launch_bounds__(kMxThr) void v10_gemm_mxfp4_decode_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS,
    uint16_t* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t nblk,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    __shared__ uint16_t sLut[128];
    init_e4m3_lut_mx(sLut, threadIdx.x);
    __syncthreads();

    const uint32_t wave = threadIdx.x / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1u);

    const uint32_t n_base = (blockIdx.x * 4u + wave) * NR;
    if (n_base >= N) return;

    const size_t b_row_bytes = (size_t)(K >> 1);
    float acc[NR][MT];
#pragma unroll
    for (uint32_t r = 0; r < NR; ++r) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[r][m] = 0.0f;
    }

    /* 16 sub-groups of 4 lanes/wave: each 4-lane sub-group owns one 32-element MX block
     * (4B NT FP4 B + 8B E4M3 A per lane -> 256B coalesced NT burst, ~42 VGPRs, 6 waves/SIMD!). */
    const uint32_t sg = lane >> 2;
    const uint32_t sl = lane & 3u;
    for (uint32_t blk = sg; blk < nblk; blk += 16u) {
        const size_t a_off = (size_t)blk * kMxBlk + (size_t)sl * 8u;
        const size_t b_off = (size_t)blk * (kMxBlk >> 1) + (size_t)sl * 4u;
        const uint32_t as_col = blk >> AS_SHIFT;

        v10_u32x4 ah[MT];
        float sa[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            if (m < M) {
                const uint8_t* ap = A + (size_t)m * a_ld + a_off;
                uint32_t a0, a1;
                if constexpr (A_AL16) {
                    const v10_u32x2 aw = *(const __attribute__((address_space(1))) v10_u32x2*)ap;
                    a0 = aw.x; a1 = aw.y;
                } else {
                    a0 = (uint32_t)ap[0] | ((uint32_t)ap[1] << 8) | ((uint32_t)ap[2] << 16) | ((uint32_t)ap[3] << 24);
                    a1 = (uint32_t)ap[4] | ((uint32_t)ap[5] << 8) | ((uint32_t)ap[6] << 16) | ((uint32_t)ap[7] << 24);
                }
                ah[m] = e4m3x8_lut_mx(sLut, a0, a1);
                sa[m] = ldg_f32(AS + (size_t)m * sa_ld + as_col);
            } else {
                ah[m] = v10_u32x4{ 0u, 0u, 0u, 0u };
                sa[m] = 0.0f;
            }
        }

#pragma unroll
        for (uint32_t r = 0; r < NR; ++r) {
            const uint32_t n = n_base + r;
            if (n < N) {
                const uint32_t bw = __builtin_nontemporal_load(
                    reinterpret_cast<const uint32_t*>(B + (size_t)n * b_row_bytes + b_off));
                const float sb = e8m0_to_f32(ldg_u8_mx(BS + (size_t)n * nblk + blk));
                uint32_t b0, b1, b2, b3;
                fp4_e2m1x8_to_f16x8(bw, b0, b1, b2, b3);
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    float d = dot4_f16x4(ah[m].x, ah[m].y, b0, b1, 0.0f);
                    d       = dot4_f16x4(ah[m].z, ah[m].w, b2, b3, d);
                    acc[r][m] = acc[r][m] + (d * sa[m]) * sb;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0; r < NR; ++r) {
        const uint32_t n = n_base + r;
        if (n < N) {
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                const float tot = wave64_sum_mx(acc[r][m]);
                if (lane == 0u && m < M) {
                    Y[(size_t)m * y_ld + n] = f32_to_bf16(tot);
                }
            }
        }
    }
}

/* ================================================================== 2. BK=64 ds_read_b128 Tiled (M > 4) */

/* Single-buffered BK=64 (2 MX blocks/step) unpacked-half2 LDS tiled OCP-MXFP4 GEMM:
 *   - TM in {16, 32, 64}, TN = 64, BK = 64 (supports odd nblk tails cleanly).
 *   - sA[TM][36], sB[64][36], sSA[2][TM], sSB[2][64], sLut[128] -> 19.7 KiB LDS at TM=64
 *     -> V10_WAVES(3) (12 waves/CU, 0 VGPR spills!).
 *   - Branchless v_perm_b32 FP4->half2 unpack uses ZERO LDS LUT bandwidth for weights.
 *   - Controlled unroll (#pragma unroll 1 on k) prevents ds_read_b128 hoisting spills.
 *   - 8-wide L2 tile swizzle for TM >= 32. */
template <uint32_t TM, uint32_t AS_SHIFT, bool A_AL16>
__global__ __launch_bounds__(kMxThr) V10_WAVES((TM == 16u) ? 4 : 3)
void v10_gemm_mxfp4_tiled_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const uint8_t* __restrict__ BS,
    uint16_t* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t nblk,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    static_assert(TM == 16u || TM == 32u || TM == 64u, "TM must be 16, 32, or 64");
    constexpr uint32_t kRM = TM / 16u;
    constexpr uint32_t kRN = 4u;

    __shared__ __align__(16) uint32_t sA[TM][kMxPad16];
    __shared__ __align__(16) uint32_t sB[kMxTN][kMxPad16];
    __shared__ float sSA[2][TM];
    __shared__ float sSB[2][kMxTN];
    __shared__ uint16_t sLut[128];

    const uint32_t tid = threadIdx.x;
    init_e4m3_lut_mx(sLut, tid);

    const uint32_t tr = tid >> 4;
    const uint32_t tc = tid & 15u;

    /* 8-wide L2 swizzle across gridDim.y tile rows. */
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if constexpr (TM >= 32u) {
        const uint32_t gx  = gridDim.x;
        const uint32_t gy  = gridDim.y;
        const uint32_t grp = by >> 3;
        const uint32_t g0  = grp << 3;
        const uint32_t gm  = (g0 + 8u <= gy) ? 8u : (gy - g0);
        const uint32_t lin = (by - g0) * gx + bx;
        bx = lin / gm;
        by = g0 + (lin - bx * gm);
    }

    const uint32_t m0 = by * TM;
    const uint32_t n0 = bx * kMxTN;

    /* 256 threads = 64 rows x 4 chunks of 16 elements (16B of E4M3 A, 8B of packed FP4 B). */
    const uint32_t ld_row  = tid >> 2;        /* 0..63 */
    const uint32_t ld_c4   = tid & 3u;        /* 0,1 -> blk0; 2,3 -> blk1 */
    const uint32_t ld_acol = ld_c4 * 16u;     /* 0, 16, 32, 48 */
    const uint32_t ld_bcol = ld_c4 * 8u;      /* 0, 8, 16, 24 */
    const uint32_t ld_h2   = ld_c4 * 8u;      /* 0, 8, 16, 24 in half2 dwords */
    const bool     in_b1   = (ld_c4 >= 2u);

    const size_t b_row_bytes = (size_t)(K >> 1);
    const bool a_row_ok = (ld_row < TM) && (m0 + ld_row < M);
    const bool b_row_ok = (n0 + ld_row < N);
    const uint8_t* a_row_ptr = A + (size_t)(a_row_ok ? (m0 + ld_row) : 0u) * a_ld;
    const uint8_t* b_row_ptr = B + (size_t)(b_row_ok ? (n0 + ld_row) : 0u) * b_row_bytes;

    const bool is_sa0 = (tid < TM);
    const bool is_sb0 = (tid >= TM) && (tid < TM + kMxTN);
    const bool is_sa1 = (tid >= TM + kMxTN) && (tid < 2u * TM + kMxTN);
    const bool is_sb1 = (tid >= 2u * TM + kMxTN) && (tid < 2u * (TM + kMxTN));

    const uint32_t sa_i = is_sa0 ? tid : (is_sa1 ? (tid - (TM + kMxTN)) : 0u);
    const uint32_t sb_i = is_sb0 ? (tid - TM) : (is_sb1 ? (tid - (2u * TM + kMxTN)) : 0u);
    const bool sa_ok = (is_sa0 || is_sa1) && (m0 + sa_i < M);
    const bool sb_ok = (is_sb0 || is_sb1) && (n0 + sb_i < N);
    const float*   as_row_ptr = AS + (size_t)(sa_ok ? (m0 + sa_i) : 0u) * sa_ld;
    const uint8_t* bs_row_ptr = BS + (size_t)(sb_ok ? (n0 + sb_i) : 0u) * nblk;

    float acc[kRM][kRN];
#pragma unroll
    for (uint32_t i = 0; i < kRM; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < kRN; ++j) acc[i][j] = 0.0f;
    }

    __syncthreads(); /* ensure sLut[128] is visible before step 0 */

    const uint32_t nsteps = (nblk + 1u) >> 1;
    v10_u32x4 ar{ 0u, 0u, 0u, 0u };
    v10_u32x2 br{ 0u, 0u };
    if (nsteps > 0u) {
        const bool chunk_live = (!in_b1) || (1u < nblk);
        if (a_row_ok && chunk_live) ar = load_u8x16_mx<A_AL16>(a_row_ptr + ld_acol);
        if (b_row_ok && chunk_live) br = load_u8x8_b_mx(b_row_ptr + ld_bcol);
    }

    for (uint32_t t = 0; t < nsteps; ++t) {
        const uint32_t blk0   = t * 2u;
        const uint32_t blk1   = blk0 + 1u;
        const bool     has_b1 = (blk1 < nblk);

        /* 1. Unpack prefetched 16 E4M3 A + 16 FP4 B -> 8 half2 each into LDS. */
        if (ld_row < TM) {
            *(v10_u32x4*)(&sA[ld_row][ld_h2 + 0u]) = e4m3x8_lut_mx(sLut, ar.x, ar.y);
            *(v10_u32x4*)(&sA[ld_row][ld_h2 + 4u]) = e4m3x8_lut_mx(sLut, ar.z, ar.w);
        }
        {
            uint32_t h0, h1, h2, h3;
            fp4_e2m1x8_to_f16x8(br.x, h0, h1, h2, h3);
            *(v10_u32x4*)(&sB[ld_row][ld_h2 + 0u]) = v10_u32x4{ h0, h1, h2, h3 };
            fp4_e2m1x8_to_f16x8(br.y, h0, h1, h2, h3);
            *(v10_u32x4*)(&sB[ld_row][ld_h2 + 4u]) = v10_u32x4{ h0, h1, h2, h3 };
        }
        if (is_sa0)      sSA[0][sa_i] = sa_ok ? ldg_f32(as_row_ptr + (blk0 >> AS_SHIFT)) : 0.0f;
        else if (is_sb0) sSB[0][sb_i] = sb_ok ? e8m0_to_f32(ldg_u8_mx(bs_row_ptr + blk0)) : 0.0f;
        else if (is_sa1) sSA[1][sa_i] = (sa_ok && has_b1) ? ldg_f32(as_row_ptr + (blk1 >> AS_SHIFT)) : 0.0f;
        else if (is_sb1) sSB[1][sb_i] = (sb_ok && has_b1) ? e8m0_to_f32(ldg_u8_mx(bs_row_ptr + blk1)) : 0.0f;
        __syncthreads();

        /* 2. Prefetch next BK=64 step into registers (overlapped with LDS MMA below). */
        if (t + 1u < nsteps) {
            const uint32_t next_b1 = (t + 1u) * 2u + 1u;
            const bool chunk_live = (!in_b1) || (next_b1 < nblk);
            const size_t a_off = (size_t)(t + 1u) * kMxBK + ld_acol;
            const size_t b_off = (size_t)(t + 1u) * (kMxBK >> 1) + ld_bcol;
            ar = (a_row_ok && chunk_live) ? load_u8x16_mx<A_AL16>(a_row_ptr + a_off) : v10_u32x4{ 0u, 0u, 0u, 0u };
            br = (b_row_ok && chunk_live) ? load_u8x8_b_mx(b_row_ptr + b_off) : v10_u32x2{ 0u, 0u };
        }

        /* 3. Half 0: MX block blk0 (k = 0..15, 4 ds_read_b128 steps) + scale fold. */
        {
            float sub[kRM][kRN];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i)
#pragma unroll
                for (uint32_t j = 0; j < kRN; ++j) sub[i][j] = 0.0f;

#pragma unroll 1
            for (uint32_t k = 0; k < 16u; k += 4u) {
                v10_u32x4 bv[kRN];
#pragma unroll
                for (uint32_t j = 0; j < kRN; ++j)
                    bv[j] = *(const v10_u32x4*)(&sB[tc + j * 16u][k]);
#pragma unroll
                for (uint32_t i = 0; i < kRM; ++i) {
                    const v10_u32x4 av = *(const v10_u32x4*)(&sA[tr + i * 16u][k]);
#pragma unroll
                    for (uint32_t j = 0; j < kRN; ++j) {
                        sub[i][j] = dot2_f16x2(av.x, bv[j].x, sub[i][j]);
                        sub[i][j] = dot2_f16x2(av.y, bv[j].y, sub[i][j]);
                        sub[i][j] = dot2_f16x2(av.z, bv[j].z, sub[i][j]);
                        sub[i][j] = dot2_f16x2(av.w, bv[j].w, sub[i][j]);
                    }
                }
            }
            float sa_v[kRM], sb_v[kRN];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i) sa_v[i] = sSA[0][tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < kRN; ++j) sb_v[j] = sSB[0][tc + j * 16u];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i)
#pragma unroll
                for (uint32_t j = 0; j < kRN; ++j)
                    acc[i][j] = acc[i][j] + (sub[i][j] * sa_v[i]) * sb_v[j];
        }

        /* 4. Half 1: MX block blk1 (k = 16..31, 4 ds_read_b128 steps) + scale fold. */
        if (has_b1) {
            float sub[kRM][kRN];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i)
#pragma unroll
                for (uint32_t j = 0; j < kRN; ++j) sub[i][j] = 0.0f;

#pragma unroll 1
            for (uint32_t k = 16u; k < 32u; k += 4u) {
                v10_u32x4 bv[kRN];
#pragma unroll
                for (uint32_t j = 0; j < kRN; ++j)
                    bv[j] = *(const v10_u32x4*)(&sB[tc + j * 16u][k]);
#pragma unroll
                for (uint32_t i = 0; i < kRM; ++i) {
                    const v10_u32x4 av = *(const v10_u32x4*)(&sA[tr + i * 16u][k]);
#pragma unroll
                    for (uint32_t j = 0; j < kRN; ++j) {
                        sub[i][j] = dot2_f16x2(av.x, bv[j].x, sub[i][j]);
                        sub[i][j] = dot2_f16x2(av.y, bv[j].y, sub[i][j]);
                        sub[i][j] = dot2_f16x2(av.z, bv[j].z, sub[i][j]);
                        sub[i][j] = dot2_f16x2(av.w, bv[j].w, sub[i][j]);
                    }
                }
            }
            float sa_v[kRM], sb_v[kRN];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i) sa_v[i] = sSA[1][tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < kRN; ++j) sb_v[j] = sSB[1][tc + j * 16u];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i)
#pragma unroll
                for (uint32_t j = 0; j < kRN; ++j)
                    acc[i][j] = acc[i][j] + (sub[i][j] * sa_v[i]) * sb_v[j];
        }

        if (t + 1u < nsteps) __syncthreads();
    }

    /* Epilogue: write BF16 results. */
#pragma unroll
    for (uint32_t i = 0; i < kRM; ++i) {
        const uint32_t m = m0 + tr + i * 16u;
        if (m < M) {
#pragma unroll
            for (uint32_t j = 0; j < kRN; ++j) {
                const uint32_t n = n0 + tc + j * 16u;
                if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
            }
        }
    }
}

/* ================================================================== dispatch */

template <uint32_t AS_SHIFT>
int dispatch_mxfp4_part(const uint8_t* A, const float* AS, const uint8_t* B, const uint8_t* BS,
                        uint16_t* Y, uint32_t M, uint32_t N, uint32_t K, uint32_t nblk,
                        uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld, hipStream_t st) {
    const bool a_al16 = v10_aligned(A, 16u) && ((a_ld & 15u) == 0u);
    if (M <= 4u) {
#define V10_MX_DEC(MT_, NR_) \
        do { \
            const uint32_t rows_per_blk = 4u * (NR_); \
            const dim3 grid((N + rows_per_blk - 1u) / rows_per_blk); \
            if (a_al16) \
                v10_gemm_mxfp4_decode_kernel<MT_, AS_SHIFT, NR_, true><<<grid, dim3(kMxThr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nblk, a_ld, sa_ld, y_ld); \
            else \
                v10_gemm_mxfp4_decode_kernel<MT_, AS_SHIFT, NR_, false><<<grid, dim3(kMxThr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nblk, a_ld, sa_ld, y_ld); \
        } while (0)
        if (M == 1u)      V10_MX_DEC(1u, 4u);
        else if (M == 2u) V10_MX_DEC(2u, 2u);
        else              V10_MX_DEC(4u, 2u);
#undef V10_MX_DEC
    } else {
#define V10_MX_TILED(TM_) \
        do { \
            const dim3 grid((N + kMxTN - 1u) / kMxTN, (M + (TM_) - 1u) / (TM_)); \
            if (a_al16) \
                v10_gemm_mxfp4_tiled_kernel<TM_, AS_SHIFT, true><<<grid, dim3(kMxThr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nblk, a_ld, sa_ld, y_ld); \
            else \
                v10_gemm_mxfp4_tiled_kernel<TM_, AS_SHIFT, false><<<grid, dim3(kMxThr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nblk, a_ld, sa_ld, y_ld); \
        } while (0)
        if (M <= 16u)      V10_MX_TILED(16u);
        else if (M <= 32u) V10_MX_TILED(32u);
        else               V10_MX_TILED(64u);
#undef V10_MX_TILED
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

static long long mx_rows_pitch(const RadTensor* t, long long width, long long* rows) {
    if (!t || t->rank < 1 || width <= 0) return -1;
    const long long nel = v10_numel(t);
    if (nel <= 0 || (nel % width) != 0) return -1;
    *rows = nel / width;
    if (t->rank == 1) return (t->shape[0] <= 1 || t->stride[0] == 1) ? width : -1;
    if (t->shape[t->rank - 1] == width) {
        if (t->stride[t->rank - 1] != 1) return -1;
        if (t->stride[t->rank - 2] < width) return -1;
        for (int i = (int)t->rank - 2; i >= 1; --i) {
            if (t->shape[i - 1] > 1 && t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
        }
        return t->stride[t->rank - 2];
    }
    if (v10_contig(t)) return width;
    return -1;
}

} /* namespace */

/* ================================================================== extern "C" entry point */

extern "C" int v10_rad_gemm_mxfp4(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* A    = v10_opt(a, 0);
    const RadTensor* AS   = v10_opt(a, 1);
    const RadTensor* B    = v10_opt(a, 2);
    const RadTensor* BS   = v10_opt(a, 3);
    const RadTensor* Y    = v10_opt(a, 4);
    const RadTensor* ASUM = v10_opt(a, 5);
    const RadTensor* BREF = v10_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V10_NO(RAD_E_INVAL);
    if (v10_has(ASUM)) return V10_NO(RAD_E_UNSUPPORTED);

    const char* dt = v10_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "mxfp4a8") != 0) return V10_NO(RAD_E_DTYPE);

    if (A->dtype != RAD_F8E4M3 || !v10_is_f32(AS) ||
        B->dtype != RAD_FP4E2M1 || BS->dtype != RAD_E8M0 || !v10_is_bf16(Y))
        return V10_NO(RAD_E_DTYPE);
    if (v10_has(BREF) && BREF->dtype != RAD_E8M0) return V10_NO(RAD_E_DTYPE);

    const long long grp = v10_geti_or(a, "group", 32);
    if (grp != 32 && grp != 128) return V10_NO(RAD_E_SHAPE);

    if (B->rank != 2 || BS->rank != 2 || !v10_contig(B) || !v10_contig(BS))
        return V10_NO(RAD_E_SHAPE);
    const long long N = v10_geti_or(a, "N", B->shape[0]);
    const long long K = v10_geti_or(a, "K", B->shape[1]);
    if (N <= 0 || N > 0x7fffffffLL || K < (long long)kMxBlk || K > 0x7fffffffLL ||
        (K % (long long)kMxBlk) != 0)
        return V10_NO(RAD_E_SHAPE);
    if (B->shape[0] != N || B->shape[1] != K) return V10_NO(RAD_E_SHAPE);

    const long long nblk = K / (long long)kMxBlk;
    if (BS->shape[0] != N || BS->shape[1] != nblk) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(B), 16u)) return V10_NO(RAD_E_ALIGN);

    const long long pb1 = v10_geti_or(a, "pb1", 0);
    const long long pb2 = v10_geti_or(a, "pb2", 0);
    if (pb1 < 0 || pb2 < 0 || (pb1 == 0 && pb2 > 0) || (pb2 > 0 && pb2 < pb1)) return V10_NO(RAD_E_SHAPE);
    const long long e1  = (pb1 > 0) ? std::min<long long>(pb1, N) : N;
    const long long e2  = (pb2 > 0) ? std::max<long long>(e1, std::min<long long>(pb2, N)) : N;
    const long long parts = (e2 < N) ? 3 : ((e1 < N) ? 2 : 1);
    const long long bound[4] = { 0, e1, e2, N };

    long long yrows = 0, arows = 0, sarows = 0;
    const long long y_ld = mx_rows_pitch(Y, N, &yrows);
    const long long a_ld = mx_rows_pitch(A, parts * K, &arows);
    if (y_ld < 0 || a_ld < 0) return V10_NO(RAD_E_STRIDE);
    const long long M = yrows;
    if (M < 1 || M > 65535LL * 64LL || arows < M) return V10_NO(RAD_E_SHAPE);

    /* Derive activation scale group from AS's last dimension: either ceil(K/128) or K/32.
     * Deliberately decoupled from `group` because libref/ref_shapes.cpp (gemm_q_shape) invokes
     * mxfp4a8 with group=32 (weight E8M0 block width) paired with quant_act_fp8's 128-wide
     * a_scale [M, ceil(K/128)], while group=32 activations supply [M, K/32]. */
    const long long akb128 = (K + 127) / 128;
    const long long akb32  = nblk;
    const long long as_cols = (AS->rank >= 1) ? AS->shape[AS->rank - 1] : 0;
    uint32_t as_shift = 0;
    long long sa_part_cols = 0;
    if (as_cols == parts * akb128 && (K >= 128 || akb128 != akb32)) {
        as_shift = 2u;
        sa_part_cols = akb128;
    } else if (as_cols == parts * akb32) {
        as_shift = 0u;
        sa_part_cols = akb32;
    } else {
        return V10_NO(RAD_E_SHAPE);
    }
    const long long sa_ld = mx_rows_pitch(AS, parts * sa_part_cols, &sarows);
    if (sa_ld < 0) return V10_NO(RAD_E_STRIDE);
    if (sarows < M) return V10_NO(RAD_E_SHAPE);
    if (a_ld > 0x7fffffffLL || sa_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);

    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint8_t* Ap  = static_cast<const uint8_t*>(v10_p(A));
    const float*   ASp = static_cast<const float*>(v10_p(AS));
    const uint8_t* Bp  = static_cast<const uint8_t*>(v10_p(B));
    const uint8_t* BSp = static_cast<const uint8_t*>(v10_p(BS));
    uint16_t*      Yp  = static_cast<uint16_t*>(v10_wp(Y));

    const size_t b_row_bytes = (size_t)(K >> 1);
    for (long long p = 0; p < parts; ++p) {
        const long long r0 = bound[p];
        const long long r1 = bound[p + 1];
        if (r1 <= r0) continue;
        const long long np = r1 - r0;
        const uint8_t* ap_p  = Ap  + (size_t)(p * K);
        const float*   asp_p = ASp + (size_t)(p * sa_part_cols);
        const uint8_t* bp_p  = Bp  + (size_t)r0 * b_row_bytes;
        const uint8_t* bsp_p = BSp + (size_t)r0 * (size_t)nblk;
        uint16_t*      yp_p  = Yp  + (size_t)r0;
        const int rc = (as_shift == 2u)
            ? dispatch_mxfp4_part<2u>(ap_p, asp_p, bp_p, bsp_p, yp_p, (uint32_t)M, (uint32_t)np,
                                      (uint32_t)K, (uint32_t)nblk, (uint32_t)a_ld, (uint32_t)sa_ld,
                                      (uint32_t)y_ld, st)
            : dispatch_mxfp4_part<0u>(ap_p, asp_p, bp_p, bsp_p, yp_p, (uint32_t)M, (uint32_t)np,
                                      (uint32_t)K, (uint32_t)nblk, (uint32_t)a_ld, (uint32_t)sa_ld,
                                      (uint32_t)y_ld, st);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

