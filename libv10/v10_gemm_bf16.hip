/* v10_gemm_bf16.hip -- BF16 GEMM (gemm_nt, dtype="bf16") for Vega 10 (MI25, gfx900, wave64).
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T, f32 accumulation, single RTNE bf16 narrowing on store.
 *
 * Covers ALL M >= 1, N >= 1, K >= 1 (Gemma 4 MTP, Qwen ssm_ab, prefill fallback):
 *   - M <= 16: HBM2-streaming wave64 decode kernel with 64-byte cache-line coalesced weight loads
 *     (KL in {4, 16, 64} depending on N to fill all 64 CUs even at narrow N = 48), activation
 *     staged in LDS and reused across all M rows.
 *   - 17 <= M <= 64 (or N <= 1024): 64x64 tiled wave64 kernel (4x4 outputs/lane, V10_WAVES(4)).
 *   - M > 64 && N > 1024: 128x128 tiled wave64 kernel (8x8 outputs/lane, V10_WAVES(2)).
 *
 * Uses exact f32 MACs (bf16 -> f32 shift, no f16 narrowing) so the full bf16 exponent range is
 * preserved without f16 overflow (> 65504) or subnormal flushing, matching -ffp-contract=off.
 */

#include "v10_common.h"
#include "v10_args.h"
#include "v10_plugin.h"

namespace {

constexpr int kDecodeMaxM = 16;

/* Load 8 contiguous bf16 elements as 4 packed bf16x2 dwords, zero-padding past K. */
template <bool ALIGNED16, bool NT_LOAD = false>
__device__ __forceinline__ v10_u32x4 load_bf16x8(const uint16_t* __restrict__ row, int k, int K) {
    if constexpr (ALIGNED16) {
        if (k + 8 <= K) {
            if constexpr (NT_LOAD) {
                return __builtin_nontemporal_load((const v10_u32x4*)(row + k));
            } else {
                return *(const __attribute__((address_space(1))) v10_u32x4*)(row + k);
            }
        }
    }
    uint32_t d[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = k + 2 * i;
        const uint32_t lo = (c < K) ? ldg_u16(row + c) : 0u;
        const uint32_t hi = (c + 1 < K) ? ldg_u16(row + c + 1) : 0u;
        d[i] = lo | (hi << 16);
    }
    return v10_u32x4{ d[0], d[1], d[2], d[3] };
}

/* Skinny-N multi-wave NT streaming GEMV (M <= 64, N <= 128, K >= 1024, e.g. GDN ssm_ab N=48 K=5120):
 * 1 block per output row, NTHR = 256 (4 wave64s across K) -> 4 waves/CU on 48 CUs, zero LDS A
 * staging and zero barriers inside the K loop (A is <= 80 KiB and stays L1/L2-hot). */
template <int MT, int NTHR, bool ALIGNED16>
__global__ __launch_bounds__(NTHR) void gemm_bf16_skinny_nt_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    constexpr int kWaves = NTHR / kWave;
    __shared__ float s_red[kWaves][MT];

    const int n  = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * MT;
    if (n >= N || m0 >= M) return;
    const int m_lim = M - m0;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const uint16_t* __restrict__ b_row = B + (size_t)n * b_ld;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int k = tid * 8; k < K; k += NTHR * 8) {
        const v10_u32x4 bw = load_bf16x8<ALIGNED16, true>(b_row, k, K);
        const float b0 = bf16w_lo(bw.x), b1 = bf16w_hi(bw.x);
        const float b2 = bf16w_lo(bw.y), b3 = bf16w_hi(bw.y);
        const float b4 = bf16w_lo(bw.z), b5 = bf16w_hi(bw.z);
        const float b6 = bf16w_lo(bw.w), b7 = bf16w_hi(bw.w);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int rr = (m < m_lim) ? (m0 + m) : (M - 1);
            const v10_u32x4 aw = load_bf16x8<ALIGNED16, false>(A + (size_t)rr * a_ld, k, K);
            float v = acc[m];
            v = v + bf16w_lo(aw.x) * b0;
            v = v + bf16w_hi(aw.x) * b1;
            v = v + bf16w_lo(aw.y) * b2;
            v = v + bf16w_hi(aw.y) * b3;
            v = v + bf16w_lo(aw.z) * b4;
            v = v + bf16w_hi(aw.z) * b5;
            v = v + bf16w_lo(aw.w) * b6;
            v = v + bf16w_hi(aw.w) * b7;
            acc[m] = v;
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = wave_sum_dpp(acc[m]);
        if (lane == 0) s_red[wave][m] = s;
    }
    __syncthreads();

    if (tid < MT && tid < m_lim) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) tot = tot + s_red[w][tid];
        Y[(size_t)(m0 + tid) * y_ld + n] = f32_to_bf16(tot);
    }
}

/* Zero-LDS, zero-barrier wide NT streaming decode (M <= 4, N >= 2048, K >= 2048, e.g. mtp.fc):
 * 16 lanes/row x 4 rows/wave64 = 1024B contiguous NT loads/wave64, 4 waves/block (16 rows/blk),
 * 1-step weight prefetch, A read from L1/L2 (eliminates 80 __syncthreads() at K=10240). */
template <int MT, bool ALIGNED16>
__global__ __launch_bounds__(256) void gemm_bf16_wide_nt_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int rw   = lane >> 4;  /* 0..3: 4 rows per wave64 */
    const int kl   = lane & 15;  /* 0..15: 16 lanes x 8 bf16 = 128 elems/iter */
    const int n    = (int)blockIdx.x * 16 + wave * 4 + rw;
    if (n >= N) return;

    const uint16_t* __restrict__ b_row = B + (size_t)n * b_ld;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    v10_u32x4 bw_nxt = (kl * 8 < K) ? load_bf16x8<ALIGNED16, true>(b_row, kl * 8, K)
                                    : v10_u32x4{ 0u, 0u, 0u, 0u };
    for (int k = kl * 8; k < K; k += 128) {
        const v10_u32x4 bw = bw_nxt;
        if (k + 128 < K) bw_nxt = load_bf16x8<ALIGNED16, true>(b_row, k + 128, K);
        const float b0 = bf16w_lo(bw.x), b1 = bf16w_hi(bw.x);
        const float b2 = bf16w_lo(bw.y), b3 = bf16w_hi(bw.y);
        const float b4 = bf16w_lo(bw.z), b5 = bf16w_hi(bw.z);
        const float b6 = bf16w_lo(bw.w), b7 = bf16w_hi(bw.w);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const v10_u32x4 aw = load_bf16x8<ALIGNED16, false>(A + (size_t)mr * a_ld, k, K);
            float v = acc[m];
            v = v + bf16w_lo(aw.x) * b0;
            v = v + bf16w_hi(aw.x) * b1;
            v = v + bf16w_lo(aw.y) * b2;
            v = v + bf16w_hi(aw.y) * b3;
            v = v + bf16w_lo(aw.z) * b4;
            v = v + bf16w_hi(aw.z) * b5;
            v = v + bf16w_lo(aw.w) * b6;
            v = v + bf16w_hi(aw.w) * b7;
            acc[m] = v;
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = v10_xor_sum<16>(acc[m]);
        if (kl == 0 && m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
    }
}

/* ================================================================== decode kernel (M <= 16)
 *
 * Each weight row uses KL consecutive lanes along K (KL in {4, 16, 64}). Every 4 lanes load
 * 4 x 16B = 64B = one exact HBM2 cache line. Weight loads are reused across all MT activation
 * rows staged in LDS; final K-reduction uses v10_xor_sum<KL> (uniform per KL-lane group).
 */
template <int MT, int KL, int NTHR, bool ALIGNED16>
__global__ __launch_bounds__(NTHR) void gemm_bf16_decode_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    constexpr int kWaves    = NTHR / kWave;
    constexpr int kRowsWave = kWave / KL;
    constexpr int kRowsBlk  = kWaves * kRowsWave;
    constexpr int kSteps    = (KL == 4) ? 4 : ((KL == 16) ? 2 : 1);
    constexpr int kChunkK   = kSteps * KL * 8;         /* 128 (KL=4), 256 (KL=16), 512 (KL=64) */
    constexpr int kUnitsRow = kChunkK / 8;

    __shared__ __align__(16) uint32_t sA[MT][kChunkK / 2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int row_in_wave = lane / KL;
    const int kl   = lane & (KL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + row_in_wave;
    const bool live = n < N;
    const uint16_t* __restrict__ b_row = live ? (B + (size_t)n * b_ld) : B;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kChunkK) {
        const int total_units = MT * kUnitsRow;
        for (int idx = tid; idx < total_units; idx += NTHR) {
            const int r  = idx / kUnitsRow;
            const int c8 = idx % kUnitsRow;
            const int rr = (r < M) ? r : (M - 1);
            const int k  = k0 + c8 * 8;
            const v10_u32x4 av = (k < K) ? load_bf16x8<ALIGNED16>(A + (size_t)rr * a_ld, k, K)
                                         : v10_u32x4{ 0u, 0u, 0u, 0u };
            *(v10_u32x4*)(&sA[r][c8 * 4]) = av;
        }
        __syncthreads();

        if (live) {
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int k = k0 + s * (KL * 8) + kl * 8;
                if (k < K) {
                    const v10_u32x4 bw = load_bf16x8<ALIGNED16, true>(b_row, k, K);
                    const float b0 = bf16w_lo(bw.x), b1 = bf16w_hi(bw.x);
                    const float b2 = bf16w_lo(bw.y), b3 = bf16w_hi(bw.y);
                    const float b4 = bf16w_lo(bw.z), b5 = bf16w_hi(bw.z);
                    const float b6 = bf16w_lo(bw.w), b7 = bf16w_hi(bw.w);
                    const int a_off = s * (KL * 4) + kl * 4;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const v10_u32x4 aw = *(const v10_u32x4*)(&sA[m][a_off]);
                        float v = acc[m];
                        v = v + bf16w_lo(aw.x) * b0;
                        v = v + bf16w_hi(aw.x) * b1;
                        v = v + bf16w_lo(aw.y) * b2;
                        v = v + bf16w_hi(aw.y) * b3;
                        v = v + bf16w_lo(aw.z) * b4;
                        v = v + bf16w_hi(aw.z) * b5;
                        v = v + bf16w_lo(aw.w) * b6;
                        v = v + bf16w_hi(aw.w) * b7;
                        acc[m] = v;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (live) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float tot = v10_xor_sum<KL>(acc[m]);
            if (kl == 0 && m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(tot);
        }
    }
}

/* ================================================================== tiled kernels (M > 16)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Stride-17 bf16x2 LDS tiles + strided (tr + i*16, tc + j*16) output mapping -> zero bank
 * conflicts and coalesced output stores. Walks k strictly ascending (bit-identical to libref).
 */
constexpr int kTileThreads = 256;
constexpr int kKC          = 32;                       /* 16 bf16x2 dwords per K tile */
constexpr int kTilePad     = kKC / 2 + 1;              /* 17 dwords: odd stride avoids conflicts */

template <int TM, int TN, bool ALIGNED16>
__device__ __forceinline__ void gemm_bf16_tiled_body(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    constexpr int RM = TM / 16;
    constexpr int RN = TN / 16;
    constexpr int kChunksA = TM * (kKC / 8);
    constexpr int kChunksB = TN * (kKC / 8);

    __shared__ uint32_t sA[TM][kTilePad];
    __shared__ uint32_t sB[TN][kTilePad];

    const int tid = (int)threadIdx.x;
    const int tr  = tid >> 4;                          /* 0..15 */
    const int tc  = tid & 15;                          /* 0..15 */
    const int m0  = (int)blockIdx.y * TM;
    const int n0  = (int)blockIdx.x * TN;

    float acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i) {
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += kKC) {
#pragma unroll
        for (int idx = tid; idx < kChunksA; idx += kTileThreads) {
            const int r  = idx >> 2;
            const int c8 = idx & 3;
            const int m  = m0 + r;
            const int k  = k0 + c8 * 8;
            const v10_u32x4 v = (m < M && k < K)
                ? load_bf16x8<ALIGNED16>(A + (size_t)m * a_ld, k, K)
                : v10_u32x4{ 0u, 0u, 0u, 0u };
            sA[r][c8 * 4 + 0] = v.x;
            sA[r][c8 * 4 + 1] = v.y;
            sA[r][c8 * 4 + 2] = v.z;
            sA[r][c8 * 4 + 3] = v.w;
        }
#pragma unroll
        for (int idx = tid; idx < kChunksB; idx += kTileThreads) {
            const int r  = idx >> 2;
            const int c8 = idx & 3;
            const int n  = n0 + r;
            const int k  = k0 + c8 * 8;
            const v10_u32x4 v = (n < N && k < K)
                ? load_bf16x8<ALIGNED16>(B + (size_t)n * b_ld, k, K)
                : v10_u32x4{ 0u, 0u, 0u, 0u };
            sB[r][c8 * 4 + 0] = v.x;
            sB[r][c8 * 4 + 1] = v.y;
            sB[r][c8 * 4 + 2] = v.z;
            sB[r][c8 * 4 + 3] = v.w;
        }
        __syncthreads();

#pragma unroll
        for (int kc = 0; kc < kKC / 2; ++kc) {
            uint32_t ap[RM], bp[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) ap[i] = sA[tr + i * 16][kc];
#pragma unroll
            for (int j = 0; j < RN; ++j) bp[j] = sB[tc + j * 16][kc];

            float bt[RN];
#pragma unroll
            for (int j = 0; j < RN; ++j) bt[j] = bf16w_lo(bp[j]);
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float a = bf16w_lo(ap[i]);
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = acc[i][j] + a * bt[j];
            }

#pragma unroll
            for (int j = 0; j < RN; ++j) bt[j] = bf16w_hi(bp[j]);
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float a = bf16w_hi(ap[i]);
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = acc[i][j] + a * bt[j];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

template <bool ALIGNED16>
__global__ __launch_bounds__(kTileThreads) V10_WAVES(4) void gemm_bf16_tiled64_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    gemm_bf16_tiled_body<64, 64, ALIGNED16>(A, B, Y, M, N, K, a_ld, b_ld, y_ld);
}

template <bool ALIGNED16>
__global__ __launch_bounds__(kTileThreads) void gemm_bf16_tiled128_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    gemm_bf16_tiled_body<128, 128, ALIGNED16>(A, B, Y, M, N, K, a_ld, b_ld, y_ld);
}

}  /* namespace */

/* 3-operand gemm_nt schema: [a, b, y]. */
extern "C" int v10_rad_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* A = v10_opt(a, 0);
    const RadTensor* B = v10_opt(a, 1);
    const RadTensor* Y = v10_opt(a, 2);
    if (!A || !B || !Y) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(A) || !v10_is_bf16(B) || !v10_is_bf16(Y)) return V10_NO(RAD_E_DTYPE);

    const long long N = v10_geti_or(a, "N", B->rank >= 2 ? v10_dim(B, (int)B->rank - 2) : 0);
    const long long K = v10_geti_or(a, "K", B->rank >= 2 ? v10_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < 1 || N > 0x7fffffffLL || K > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);

    const long long ynel = v10_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(A) < M * K || v10_numel(B) < N * K) return V10_NO(RAD_E_SHAPE);

    long long arows = 0, brows = 0, yrows = 0;
    const long long a_ld = v10_rows_pitch(A, K, &arows);
    const long long b_ld = v10_rows_pitch(B, K, &brows);
    const long long y_ld = v10_rows_pitch(Y, N, &yrows);
    if (a_ld < K || b_ld < K || y_ld < N) return V10_NO(RAD_E_STRIDE);
    if (arows < M || brows < N || yrows < M) return V10_NO(RAD_E_SHAPE);

    const bool aligned16 = v10_aligned(v10_p(A), 16) && v10_aligned(v10_p(B), 16) &&
                           ((a_ld % 8) == 0) && ((b_ld % 8) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Ap = (const uint16_t*)v10_p(A);
    const uint16_t* Bp = (const uint16_t*)v10_p(B);
    uint16_t*       Yp = (uint16_t*)v10_wp(Y);

    if (M <= 64 && N <= 128 && K >= 1024) {
#define V10_BF16_SKINNY(MTV)                                                                    \
        do {                                                                                    \
            const dim3 grid((unsigned)N, (unsigned)((M + (MTV) - 1) / (MTV)));                  \
            const dim3 block(256u);                                                             \
            if (aligned16) {                                                                    \
                gemm_bf16_skinny_nt_kernel<MTV, 256, true><<<grid, block, 0, st>>>(             \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K,                                         \
                    (int)a_ld, (int)b_ld, (int)y_ld);                                           \
            } else {                                                                            \
                gemm_bf16_skinny_nt_kernel<MTV, 256, false><<<grid, block, 0, st>>>(            \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K,                                         \
                    (int)a_ld, (int)b_ld, (int)y_ld);                                           \
            }                                                                                   \
        } while (0)
        if (M == 1)      V10_BF16_SKINNY(1);
        else if (M <= 2) V10_BF16_SKINNY(2);
        else if (M <= 4) V10_BF16_SKINNY(4);
        else             V10_BF16_SKINNY(8);
#undef V10_BF16_SKINNY
    } else if (M <= 4 && N >= 2048 && K >= 2048) {
#define V10_BF16_WIDE(MTV)                                                                      \
        do {                                                                                    \
            const dim3 grid((unsigned)((N + 15) / 16));                                         \
            const dim3 block(256u);                                                             \
            if (aligned16) {                                                                    \
                gemm_bf16_wide_nt_kernel<MTV, true><<<grid, block, 0, st>>>(                    \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K, (int)a_ld, (int)b_ld, (int)y_ld);       \
            } else {                                                                            \
                gemm_bf16_wide_nt_kernel<MTV, false><<<grid, block, 0, st>>>(                   \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K, (int)a_ld, (int)b_ld, (int)y_ld);       \
            }                                                                                   \
        } while (0)
        if (M == 1)      V10_BF16_WIDE(1);
        else if (M <= 2) V10_BF16_WIDE(2);
        else             V10_BF16_WIDE(4);
#undef V10_BF16_WIDE
    } else if (M <= kDecodeMaxM) {
#define V10_BF16_DEC(MTV, KLV, NTHRV)                                                           \
        do {                                                                                    \
            constexpr int kRB_ = ((NTHRV) / kWave) * (kWave / (KLV));                           \
            const dim3 grid((unsigned)((N + kRB_ - 1) / kRB_));                                 \
            const dim3 block((unsigned)(NTHRV));                                                \
            if (aligned16) {                                                                    \
                gemm_bf16_decode_kernel<MTV, KLV, NTHRV, true><<<grid, block, 0, st>>>(         \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K,                                         \
                    (int)a_ld, (int)b_ld, (int)y_ld);                                           \
            } else {                                                                            \
                gemm_bf16_decode_kernel<MTV, KLV, NTHRV, false><<<grid, block, 0, st>>>(        \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K,                                         \
                    (int)a_ld, (int)b_ld, (int)y_ld);                                           \
            }                                                                                   \
        } while (0)
#define V10_BF16_DEC_MT(MTV)                                                                    \
        do {                                                                                    \
            if (N <= 256)       V10_BF16_DEC(MTV, 64, 64);                                      \
            else if (N <= 2048) V10_BF16_DEC(MTV, 16, 128);                                     \
            else                V10_BF16_DEC(MTV, 4, 128);                                      \
        } while (0)
        if (M == 1)      V10_BF16_DEC_MT(1);
        else if (M <= 2) V10_BF16_DEC_MT(2);
        else if (M <= 4) V10_BF16_DEC_MT(4);
        else if (M <= 8) V10_BF16_DEC_MT(8);
        else             V10_BF16_DEC_MT(16);
#undef V10_BF16_DEC_MT
#undef V10_BF16_DEC
    } else if (M <= 64 || N <= 1024) {
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        const dim3 block(kTileThreads);
        if (aligned16) {
            gemm_bf16_tiled64_kernel<true><<<grid, block, 0, st>>>(
                Ap, Bp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)y_ld);
        } else {
            gemm_bf16_tiled64_kernel<false><<<grid, block, 0, st>>>(
                Ap, Bp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)y_ld);
        }
    } else {
        const dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 127) / 128));
        const dim3 block(kTileThreads);
        if (aligned16) {
            gemm_bf16_tiled128_kernel<true><<<grid, block, 0, st>>>(
                Ap, Bp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)y_ld);
        } else {
            gemm_bf16_tiled128_kernel<false><<<grid, block, 0, st>>>(
                Ap, Bp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
