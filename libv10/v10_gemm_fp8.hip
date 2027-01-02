/* v10_gemm_fp8.hip -- gfx900 (MI25, wave64) block-scaled FP8 (fp8a8 / fp8a8f32) GEMM.
 *
 * Implements `gemm_nt_q` for `dtype in {"fp8a8", "fp8a8f32"}`, `group = 128`, `K % 128 == 0`:
 *   Y[M, N] (bf16) = A[M, K] (fp8_e4m3, a_scale f32 [M, K/128]) *
 *                    B[N, K]^T (fp8_e4m3, b_scale bf16/f32 [ceil(N/128) or N, K/128])
 *
 * Architecture:
 *   - Hardware v_dot2_f32_f16 (__builtin_amdgcn_fdot2, 26.8 TFLOP/s peak on MI25, FP32 acc).
 *   - Exact E4M3 -> IEEE FP16 conversion via 256-byte LDS magnitude LUT (sLut[128], exact for
 *     all 256 E4M3 values including subnormals and NaN).
 *   - M <= 4  : 128-bit NT streaming (16B/lane = 1024B/wave64, 8 lanes per 128-group,
 *               NR=2 at M=1, NR=1 at M=2..4, zero K-loop barriers).
 *   - M >  4  : BK=64 unpacked-half2 LDS tiled GEMM (TM in {16, 32, 64}, TN=64, 16B-aligned
 *               kFp8Pad16=36 dwords for zero-bank-conflict ds_read_b128 + ds_write_b128,
 *               19.2 KiB LDS -> V10_WAVES(3) = 12 waves/CU at TM=64, overlapped 128-bit global
 *               prefetch, controlled unroll for 0 VGPR spills, 8-wide L2 tile swizzle).
 */
#include "v10_common.h"
#include "v10_args.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kFp8Group = 128u;
constexpr uint32_t kFp8TN    = 64u;
constexpr uint32_t kFp8BK    = 64u;
constexpr uint32_t kFp8Pad16 = 36u;  /* 32 half2 dwords + 4 pad = 144B, 16B-aligned for ds_read_b128 */
constexpr uint32_t kFp8Thr   = 256u;

template <bool BS_F32>
__device__ __forceinline__ float load_bscale(const void* __restrict__ bs, size_t idx) {
    if constexpr (BS_F32) {
        return ldg_f32(static_cast<const float*>(bs) + idx);
    } else {
        return bf16_to_f32((uint16_t)ldg_u16(static_cast<const uint16_t*>(bs) + idx));
    }
}

__device__ __forceinline__ float wave64_sum_f32(float v) {
    v += v10_xor_lane<1>(v);
    v += v10_xor_lane<2>(v);
    v += v10_xor_lane<4>(v);
    v += v10_xor_lane<8>(v);
    v += v10_xor_lane<16>(v);
    v += v10_xor_lane<32>(v);
    return v;
}

__device__ __forceinline__ void init_e4m3_lut(uint16_t sLut[128], uint32_t tid) {
    if (tid < 128u) sLut[tid] = e4m3_to_f16((uint8_t)tid);
}

__device__ __forceinline__ uint32_t e4m3x2_lut(const uint16_t sLut[128], uint32_t b0, uint32_t b1) {
    const uint32_t f0 = (uint32_t)sLut[b0 & 0x7fu] | ((b0 & 0x80u) << 8);
    const uint32_t f1 = (uint32_t)sLut[b1 & 0x7fu] | ((b1 & 0x80u) << 8);
    return f0 | (f1 << 16);
}

__device__ __forceinline__ v10_u32x2 e4m3x4_lut(const uint16_t sLut[128], uint32_t w) {
    v10_u32x2 r;
    r.x = e4m3x2_lut(sLut, w & 0xffu, (w >> 8) & 0xffu);
    r.y = e4m3x2_lut(sLut, (w >> 16) & 0xffu, w >> 24);
    return r;
}

__device__ __forceinline__ v10_u32x4 e4m3x8_lut(const uint16_t sLut[128], uint32_t w0, uint32_t w1) {
    const v10_u32x2 p0 = e4m3x4_lut(sLut, w0);
    const v10_u32x2 p1 = e4m3x4_lut(sLut, w1);
    return v10_u32x4{ p0.x, p0.y, p1.x, p1.y };
}

__device__ __forceinline__ v10_u32x4 load_u8x16_nt(const uint8_t* p) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    v10_u32x4 r;
    r.x = __builtin_nontemporal_load(q + 0);
    r.y = __builtin_nontemporal_load(q + 1);
    r.z = __builtin_nontemporal_load(q + 2);
    r.w = __builtin_nontemporal_load(q + 3);
    return r;
}

template <bool ALIGN16>
__device__ __forceinline__ v10_u32x4 load_u8x16(const uint8_t* p) {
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

/* ================================================================== 1. Decode / Verify NT streaming (M <= 4) */

/* 4 wave64s/block (256 threads). Each wave owns NR output rows.
 * 8 sub-groups of 8 lanes/wave: each 8-lane sub-group owns one 128-element K-group
 * (16 bytes/lane = 128B/group = 1024B/wave64 per iteration via NT global_load_dwordx4). */
template <uint32_t MT, bool BS_F32, bool BS_PER_ROW, uint32_t NR, bool A_AL16>
__global__ __launch_bounds__(kFp8Thr) void v10_gemm_fp8_decode_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint16_t* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    __shared__ uint16_t sLut[128];
    init_e4m3_lut(sLut, threadIdx.x);
    __syncthreads();

    const uint32_t wave = threadIdx.x / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t sg   = lane >> 3;   /* 0..7 -> 8 groups per wave64 */
    const uint32_t sl   = lane & 7u;   /* 0..7 -> 16 bytes/lane */

    const uint32_t n_base = (blockIdx.x * 4u + wave) * NR;
    if (n_base >= N) return;

    float acc[NR][MT];
#pragma unroll
    for (uint32_t r = 0; r < NR; ++r) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[r][m] = 0.0f;
    }

    for (uint32_t kb = sg; kb < nkb; kb += 8u) {
        const size_t k_off = (size_t)kb * kFp8Group + (size_t)sl * 16u;

        v10_u32x4 aw[MT];
        float sa[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            if (m < M) {
                aw[m] = load_u8x16<A_AL16>(A + (size_t)m * a_ld + k_off);
                sa[m] = ldg_f32(AS + (size_t)m * sa_ld + kb);
            } else {
                aw[m] = v10_u32x4{ 0u, 0u, 0u, 0u };
                sa[m] = 0.0f;
            }
        }

#pragma unroll
        for (uint32_t r = 0; r < NR; ++r) {
            const uint32_t n = n_base + r;
            if (n < N) {
                const v10_u32x4 bw = load_u8x16_nt(B + (size_t)n * K + k_off);
                const size_t bs_row = BS_PER_ROW ? (size_t)n : (size_t)(n >> 7);
                const float sb = load_bscale<BS_F32>(BS, bs_row * nkb + kb);

                const v10_u32x2 b0 = e4m3x4_lut(sLut, bw.x);
                const v10_u32x2 b1 = e4m3x4_lut(sLut, bw.y);
                const v10_u32x2 b2 = e4m3x4_lut(sLut, bw.z);
                const v10_u32x2 b3 = e4m3x4_lut(sLut, bw.w);
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    const v10_u32x2 a0 = e4m3x4_lut(sLut, aw[m].x);
                    const v10_u32x2 a1 = e4m3x4_lut(sLut, aw[m].y);
                    const v10_u32x2 a2 = e4m3x4_lut(sLut, aw[m].z);
                    const v10_u32x2 a3 = e4m3x4_lut(sLut, aw[m].w);
                    float d = dot4_f16x4(a0.x, a0.y, b0.x, b0.y, 0.0f);
                    d       = dot4_f16x4(a1.x, a1.y, b1.x, b1.y, d);
                    d       = dot4_f16x4(a2.x, a2.y, b2.x, b2.y, d);
                    d       = dot4_f16x4(a3.x, a3.y, b3.x, b3.y, d);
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
                const float tot = wave64_sum_f32(acc[r][m]);
                if (lane == 0u && m < M) {
                    Y[(size_t)m * y_ld + n] = f32_to_bf16(tot);
                }
            }
        }
    }
}

/* ================================================================== 2. BK=64 ds_read_b128 Tiled (M > 4) */

/* Single-buffered BK=64 unpacked-half2 LDS tiled FP8 GEMM with overlapped 128-bit global prefetch:
 *   - TM in {16, 32, 64}, TN = 64, BK = 64 (2 steps per 128-element scale group).
 *   - sA[TM][36], sB[64][36] -> 19.2 KiB LDS at TM=64 -> V10_WAVES(3) (12 waves/CU, 80 VGPR, 0 spills!).
 *   - Controlled unroll (#pragma unroll 1 on k) prevents ds_read_b128 hoisting spills.
 *   - 8-wide L2 tile swizzle for TM >= 32. */
template <uint32_t TM, bool BS_F32, bool BS_PER_ROW, bool A_AL16>
__global__ __launch_bounds__(kFp8Thr) V10_WAVES((TM == 16u) ? 4 : 3)
void v10_gemm_fp8_tiled_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ AS,
    const uint8_t* __restrict__ B, const void* __restrict__ BS,
    uint16_t* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    static_assert(TM == 16u || TM == 32u || TM == 64u, "TM must be 16, 32, or 64");
    constexpr uint32_t kRM = TM / 16u; /* 1, 2, or 4 */
    constexpr uint32_t kRN = 4u;

    __shared__ __align__(16) uint32_t sA[TM][kFp8Pad16];
    __shared__ __align__(16) uint32_t sB[kFp8TN][kFp8Pad16];
    __shared__ float sSA[TM];
    __shared__ float sSB[kFp8TN];
    __shared__ uint16_t sLut[128];

    const uint32_t tid = threadIdx.x;
    init_e4m3_lut(sLut, tid);

    const uint32_t tr = tid >> 4;   /* 0..15 */
    const uint32_t tc = tid & 15u;  /* 0..15 */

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
    const uint32_t n0 = bx * kFp8TN;

    /* Cooperative load: 256 threads = 64 rows x 4 chunks of 16 E4M3 bytes (= 8 half2 = 32B). */
    const uint32_t ld_row = tid >> 2;        /* 0..63 */
    const uint32_t ld_c4  = tid & 3u;        /* 0..3 */
    const uint32_t ld_col = ld_c4 * 16u;     /* 0, 16, 32, 48 */
    const uint32_t ld_h2  = ld_c4 * 8u;      /* 0, 8, 16, 24 */

    const bool a_row_ok = (ld_row < TM) && (m0 + ld_row < M);
    const bool b_row_ok = (n0 + ld_row < N);
    const uint8_t* a_row_ptr = A + (size_t)(a_row_ok ? (m0 + ld_row) : 0u) * a_ld;
    const uint8_t* b_row_ptr = B + (size_t)(b_row_ok ? (n0 + ld_row) : 0u) * K;

    const bool is_sa = (tid < TM);
    const bool is_sb = (tid >= TM) && (tid < TM + kFp8TN);
    const bool sa_ok = is_sa && (m0 + tid < M);
    const bool sb_ok = is_sb && (n0 + (tid - TM) < N);
    const float* as_row_ptr = AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld;
    const size_t bs_row_idx = sb_ok
        ? (BS_PER_ROW ? (size_t)(n0 + (tid - TM)) : (size_t)((n0 + (tid - TM)) >> 7))
        : 0u;

    float acc[kRM][kRN];
    float sub[kRM][kRN];
#pragma unroll
    for (uint32_t i = 0; i < kRM; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < kRN; ++j) {
            acc[i][j] = 0.0f;
            sub[i][j] = 0.0f;
        }
    }

    __syncthreads(); /* ensure sLut[128] is visible before step 0 unpack */

    const uint32_t nsteps = nkb * 2u;
    v10_u32x4 ar{ 0u, 0u, 0u, 0u }, br{ 0u, 0u, 0u, 0u };
    if (nsteps > 0u) {
        if (a_row_ok) ar = load_u8x16<A_AL16>(a_row_ptr + ld_col);
        if (b_row_ok) br = load_u8x16<true>(b_row_ptr + ld_col);
    }

    for (uint32_t t = 0; t < nsteps; ++t) {
        /* 1. Unpack prefetched 16 E4M3 bytes -> 8 half2 into LDS via 16B ds_write_b128. */
        if (ld_row < TM) {
            *(v10_u32x4*)(&sA[ld_row][ld_h2 + 0u]) = e4m3x8_lut(sLut, ar.x, ar.y);
            *(v10_u32x4*)(&sA[ld_row][ld_h2 + 4u]) = e4m3x8_lut(sLut, ar.z, ar.w);
        }
        *(v10_u32x4*)(&sB[ld_row][ld_h2 + 0u]) = e4m3x8_lut(sLut, br.x, br.y);
        *(v10_u32x4*)(&sB[ld_row][ld_h2 + 4u]) = e4m3x8_lut(sLut, br.z, br.w);

        const uint32_t g  = t >> 1;
        const uint32_t ss = t & 1u;
        if (ss == 0u) {
            if (is_sa)      sSA[tid]      = sa_ok ? ldg_f32(as_row_ptr + g) : 0.0f;
            else if (is_sb) sSB[tid - TM] = sb_ok ? load_bscale<BS_F32>(BS, bs_row_idx * nkb + g) : 0.0f;
        }
        __syncthreads();

        /* 2. Prefetch next BK=64 step into registers (overlapped with LDS MMA below). */
        if (t + 1u < nsteps) {
            const size_t k_off = (size_t)(t + 1u) * kFp8BK + ld_col;
            if (a_row_ok) ar = load_u8x16<A_AL16>(a_row_ptr + k_off);
            if (b_row_ok) br = load_u8x16<true>(b_row_ptr + k_off);
        }

        /* 3. Inner MMA over 64 FP16 elements (32 half2 = 8 ds_read_b128 steps). */
#pragma unroll 1
        for (uint32_t k = 0; k < 32u; k += 4u) {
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

        /* 4. End of 128-element group: fold per-group scales and reset sub-accumulators. */
        if (ss == 1u) {
            float sa_v[kRM], sb_v[kRN];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i) sa_v[i] = sSA[tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < kRN; ++j) sb_v[j] = sSB[tc + j * 16u];
#pragma unroll
            for (uint32_t i = 0; i < kRM; ++i) {
#pragma unroll
                for (uint32_t j = 0; j < kRN; ++j) {
                    acc[i][j] = acc[i][j] + (sub[i][j] * sa_v[i]) * sb_v[j];
                    sub[i][j] = 0.0f;
                }
            }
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

/* ================================================================== dispatch helpers */

template <bool BS_F32, bool BS_PER_ROW>
int dispatch_fp8_gemm(const uint8_t* A, const float* AS, const uint8_t* B, const void* BS,
                      uint16_t* Y, uint32_t M, uint32_t N, uint32_t K, uint32_t nkb,
                      uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld, hipStream_t st) {
    const bool a_al16 = v10_aligned(A, 16u) && ((a_ld & 15u) == 0u);
    if (M <= 4u) {
#define V10_FP8_DEC(MT_, NR_) \
        do { \
            const uint32_t rows_per_blk = 4u * (NR_); \
            const dim3 grid((N + rows_per_blk - 1u) / rows_per_blk); \
            if (a_al16) \
                v10_gemm_fp8_decode_kernel<MT_, BS_F32, BS_PER_ROW, NR_, true><<<grid, dim3(kFp8Thr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nkb, a_ld, sa_ld, y_ld); \
            else \
                v10_gemm_fp8_decode_kernel<MT_, BS_F32, BS_PER_ROW, NR_, false><<<grid, dim3(kFp8Thr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nkb, a_ld, sa_ld, y_ld); \
        } while (0)
        if (M == 1u)      V10_FP8_DEC(1u, 2u);
        else if (M == 2u) V10_FP8_DEC(2u, 1u);
        else              V10_FP8_DEC(4u, 1u);
#undef V10_FP8_DEC
    } else {
#define V10_FP8_TILED(TM_) \
        do { \
            const dim3 grid((N + kFp8TN - 1u) / kFp8TN, (M + (TM_) - 1u) / (TM_)); \
            if (a_al16) \
                v10_gemm_fp8_tiled_kernel<TM_, BS_F32, BS_PER_ROW, true><<<grid, dim3(kFp8Thr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nkb, a_ld, sa_ld, y_ld); \
            else \
                v10_gemm_fp8_tiled_kernel<TM_, BS_F32, BS_PER_ROW, false><<<grid, dim3(kFp8Thr), 0, st>>>( \
                    A, AS, B, BS, Y, M, N, K, nkb, a_ld, sa_ld, y_ld); \
        } while (0)
        if (M <= 16u)      V10_FP8_TILED(16u);
        else if (M <= 32u) V10_FP8_TILED(32u);
        else               V10_FP8_TILED(64u);
#undef V10_FP8_TILED
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

static long long fp8_rows_pitch(const RadTensor* t, long long width, long long* rows) {
    if (!t || t->rank < 1 || width <= 0) return -1;
    const long long nel = v10_numel(t);
    if (nel <= 0 || (nel % width) != 0) return -1;
    *rows = nel / width;
    if (t->rank == 1) return (t->stride[0] == 1) ? width : -1;
    if (t->shape[t->rank - 1] == width) {
        if (t->stride[t->rank - 1] != 1) return -1;
        if (t->stride[t->rank - 2] < width) return -1;
        for (int i = (int)t->rank - 2; i >= 1; --i) {
            if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
        }
        return t->stride[t->rank - 2];
    }
    if (v10_contig(t)) return width;
    return -1;
}

} /* namespace */

/* ================================================================== extern "C" entry point */

extern "C" int v10_rad_gemm_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    if (v10_geti_or(a, "pb1", 0) != 0 || v10_geti_or(a, "pb2", 0) != 0)
        return V10_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A  = v10_opt(a, 0);
    const RadTensor* AS = v10_opt(a, 1);
    const RadTensor* B  = v10_opt(a, 2);
    const RadTensor* BS = v10_opt(a, 3);
    const RadTensor* Y  = v10_opt(a, 4);
    if (!A || !AS || !B || !BS || !Y) return V10_NO(RAD_E_INVAL);
    if (v10_has(v10_opt(a, 5)) || v10_has(v10_opt(a, 6))) return V10_NO(RAD_E_UNSUPPORTED);

    const char* dt = v10_gets(a, "dtype");
    const bool is_f32s = (dt && std::strcmp(dt, "fp8a8f32") == 0);
    if (!dt || (!is_f32s && std::strcmp(dt, "fp8a8") != 0)) return V10_NO(RAD_E_DTYPE);

    if (A->dtype != RAD_F8E4M3 || !v10_is_f32(AS) || B->dtype != RAD_F8E4M3 || !v10_is_bf16(Y))
        return V10_NO(RAD_E_DTYPE);
    const bool bs_f32 = v10_is_f32(BS);
    if (is_f32s ? !bs_f32 : (!v10_is_bf16(BS) && !bs_f32)) return V10_NO(RAD_E_DTYPE);

    const long long grp = v10_geti_or(a, "group", (long long)kFp8Group);
    if (grp != (long long)kFp8Group) return V10_NO(RAD_E_SHAPE);

    if (B->rank != 2 || BS->rank != 2 || !v10_contig(B) || !v10_contig(BS))
        return V10_NO(RAD_E_SHAPE);
    const long long N = v10_geti_or(a, "N", B->shape[0]);
    const long long K = v10_geti_or(a, "K", B->shape[1]);
    if (N <= 0 || N > 0x7fffffffLL || K < (long long)kFp8Group || K > 0x7fffffffLL ||
        (K % (long long)kFp8Group) != 0)
        return V10_NO(RAD_E_SHAPE);
    if (B->shape[0] != N || B->shape[1] != K) return V10_NO(RAD_E_SHAPE);

    const long long nkb = K / (long long)kFp8Group;
    const long long nb  = (N + (long long)kFp8Group - 1) / (long long)kFp8Group;
    if (BS->shape[1] != nkb) return V10_NO(RAD_E_SHAPE);
    const bool bs_per_row = (BS->shape[0] == N && N != nb);
    if (BS->shape[0] != nb && BS->shape[0] != N) return V10_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, yrows = 0;
    const long long y_ld  = fp8_rows_pitch(Y,  N,   &yrows);
    const long long a_ld  = fp8_rows_pitch(A,  K,   &arows);
    const long long sa_ld = fp8_rows_pitch(AS, nkb, &sarows);
    if (y_ld < 0 || a_ld < 0 || sa_ld < 0) return V10_NO(RAD_E_STRIDE);
    const long long M = yrows;
    if (M < 1 || M > 65535LL * 64LL || arows < M || sarows < M) return V10_NO(RAD_E_SHAPE);
    if (a_ld > 0x7fffffffLL || sa_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);
    if (!v10_aligned(v10_p(B), 16u)) return V10_NO(RAD_E_ALIGN);

    hipStream_t st = static_cast<hipStream_t>(stream);
    const uint8_t* Ap  = static_cast<const uint8_t*>(v10_p(A));
    const float*   ASp = static_cast<const float*>(v10_p(AS));
    const uint8_t* Bp  = static_cast<const uint8_t*>(v10_p(B));
    const void*    BSp = v10_p(BS);
    uint16_t*      Yp  = static_cast<uint16_t*>(v10_wp(Y));

    if (bs_f32) {
        if (bs_per_row)
            return dispatch_fp8_gemm<true,  true >(Ap, ASp, Bp, BSp, Yp, (uint32_t)M, (uint32_t)N,
                                                   (uint32_t)K, (uint32_t)nkb, (uint32_t)a_ld,
                                                   (uint32_t)sa_ld, (uint32_t)y_ld, st);
        return dispatch_fp8_gemm<true,  false>(Ap, ASp, Bp, BSp, Yp, (uint32_t)M, (uint32_t)N,
                                               (uint32_t)K, (uint32_t)nkb, (uint32_t)a_ld,
                                               (uint32_t)sa_ld, (uint32_t)y_ld, st);
    } else {
        if (bs_per_row)
            return dispatch_fp8_gemm<false, true >(Ap, ASp, Bp, BSp, Yp, (uint32_t)M, (uint32_t)N,
                                                   (uint32_t)K, (uint32_t)nkb, (uint32_t)a_ld,
                                                   (uint32_t)sa_ld, (uint32_t)y_ld, st);
        return dispatch_fp8_gemm<false, false>(Ap, ASp, Bp, BSp, Yp, (uint32_t)M, (uint32_t)N,
                                               (uint32_t)K, (uint32_t)nkb, (uint32_t)a_ld,
                                               (uint32_t)sa_ld, (uint32_t)y_ld, st);
    }
}

