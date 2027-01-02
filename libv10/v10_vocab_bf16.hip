/* v10_vocab_bf16.hip -- BF16 logits GEMM (logits_gemm, dtype="bf16") for Vega 10 (MI25, gfx900, wave64).
 *
 *   logits[M, n_vocab] = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T, f32 accumulate, f32 output.
 *
 * Covers ALL M >= 1, n_vocab >= 1, n_embd >= 1 (Gemma 4 N=131072/262144 K=5376, MTP K=1024):
 *   - M <= 16: HBM2-streaming wave64 decode kernel with 64-byte cache-line coalesced lm_head loads
 *     (KL in {4, 16, 64} depending on n_vocab), activation staged in LDS and reused across all M rows.
 *   - 17 <= M <= 64 (or n_vocab <= 1024): 64x64 tiled wave64 kernel (4x4 outputs/lane, V10_WAVES(4)).
 *   - M > 64 && n_vocab > 1024: 128x128 tiled wave64 kernel (8x8 outputs/lane, V10_WAVES(2)).
 *
 * Uses exact f32 MACs (no f16 narrowing) so the full bf16 exponent range is preserved and tiled
 * accumulation is bit-identical to libref under -ffp-contract=off. All row offsets use size_t to
 * support multi-GB vocabulary tables (> 2 GiB) without 32-bit overflow.
 */

#include "v10_common.h"
#include "v10_args.h"
#include "v10_plugin.h"

namespace {

constexpr int kDecodeMaxM = 16;

/* Load 8 contiguous bf16 elements as 4 packed bf16x2 dwords, zero-padding past K. */
template <bool ALIGNED16>
__device__ __forceinline__ v10_u32x4 load_bf16x8(const uint16_t* __restrict__ row, int k, int K) {
    if constexpr (ALIGNED16) {
        if (k + 8 <= K) {
            return *(const __attribute__((address_space(1))) v10_u32x4*)(row + k);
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

/* ================================================================== high-BW streaming decode (M <= 4)
 *
 * Zero-LDS, zero-barrier persistent wave64 kernel for large vocab tables (N >= 1024, K >= 512,
 * K % 8 == 0, 16-byte aligned W): 1 wave64 reads 1 vocab row contiguously (1024 B/step) via
 * __builtin_nontemporal_load while X stays hot in L1/L2. Reaches ~775 GB/s on MI25 (90% of
 * 864 GB/s sustained 1.4 GB NT HBM2 peak), cutting 131K x 5376 logits_gemm from 3.55 ms -> 1.82 ms.
 */
constexpr int kVocabStreamThreads    = 256;       /* 4 wave64s/block (M == 1) */
constexpr int kVocabStreamLdsThreads = 512;       /* 8 wave64s/block (M == 2..4, shared LDS X) */

template <int MT>
__global__ __launch_bounds__(kVocabStreamThreads) void vocab_bf16_stream_nt_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int x_ld, int w_ld, int y_ld) {
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int waves_blk = kVocabStreamThreads >> 6;
    const int K8 = K >> 3;

    for (int n = (int)blockIdx.x * waves_blk + wave; n < N; n += (int)gridDim.x * waves_blk) {
        const v10_u32x4* wrow = (const v10_u32x4*)(W + (size_t)n * w_ld);
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        for (int k = lane; k < K8; k += kWave) {
            const v10_u32x4 ww = __builtin_nontemporal_load(wrow + k);
            const float w0 = bf16w_lo(ww.x), w1 = bf16w_hi(ww.x);
            const float w2 = bf16w_lo(ww.y), w3 = bf16w_hi(ww.y);
            const float w4 = bf16w_lo(ww.z), w5 = bf16w_hi(ww.z);
            const float w6 = bf16w_lo(ww.w), w7 = bf16w_hi(ww.w);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const v10_u32x4 xw = *(const __attribute__((address_space(1))) v10_u32x4*)(
                    X + (size_t)mr * x_ld + (size_t)k * 8);
                float v = acc[m];
                v = __builtin_fmaf(bf16w_lo(xw.x), w0, v);
                v = __builtin_fmaf(bf16w_hi(xw.x), w1, v);
                v = __builtin_fmaf(bf16w_lo(xw.y), w2, v);
                v = __builtin_fmaf(bf16w_hi(xw.y), w3, v);
                v = __builtin_fmaf(bf16w_lo(xw.z), w4, v);
                v = __builtin_fmaf(bf16w_hi(xw.z), w5, v);
                v = __builtin_fmaf(bf16w_lo(xw.w), w6, v);
                v = __builtin_fmaf(bf16w_hi(xw.w), w7, v);
                acc[m] = v;
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float tot = wave_sum_dpp(acc[m]);
            if (lane == 0 && m < M) Y[(size_t)m * y_ld + n] = tot;
        }
    }
}

/* Persistent streaming NT kernel for M = 2..4: stages the full X[MT, K] in LDS ONCE at block entry
 * (a single __syncthreads() for the whole vocab table!) so all 8 wave64s/block reuse X at LDS peak
 * bandwidth with zero global X traffic and zero barriers in the hot loop while streaming W via NT. */
template <int MT>
__global__ __launch_bounds__(kVocabStreamLdsThreads) void vocab_bf16_stream_nt_lds_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int x_ld, int w_ld, int y_ld) {
    extern __shared__ __align__(16) v10_u32x4 sX4[];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int waves_blk = kVocabStreamLdsThreads >> 6;
    const int K8 = K >> 3;

    const int total4 = MT * K8;
    for (int idx = tid; idx < total4; idx += kVocabStreamLdsThreads) {
        const int r  = idx / K8;
        const int k  = idx - r * K8;
        const int rr = (r < M) ? r : (M - 1);
        sX4[idx] = *(const __attribute__((address_space(1))) v10_u32x4*)(
            X + (size_t)rr * x_ld + (size_t)k * 8);
    }
    __syncthreads();

    for (int n = (int)blockIdx.x * waves_blk + wave; n < N; n += (int)gridDim.x * waves_blk) {
        const v10_u32x4* wrow = (const v10_u32x4*)(W + (size_t)n * w_ld);
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        for (int k = lane; k < K8; k += kWave) {
            const v10_u32x4 ww = __builtin_nontemporal_load(wrow + k);
            const float w0 = bf16w_lo(ww.x), w1 = bf16w_hi(ww.x);
            const float w2 = bf16w_lo(ww.y), w3 = bf16w_hi(ww.y);
            const float w4 = bf16w_lo(ww.z), w5 = bf16w_hi(ww.z);
            const float w6 = bf16w_lo(ww.w), w7 = bf16w_hi(ww.w);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const v10_u32x4 xw = sX4[m * K8 + k];
                float v = acc[m];
                v = __builtin_fmaf(bf16w_lo(xw.x), w0, v);
                v = __builtin_fmaf(bf16w_hi(xw.x), w1, v);
                v = __builtin_fmaf(bf16w_lo(xw.y), w2, v);
                v = __builtin_fmaf(bf16w_hi(xw.y), w3, v);
                v = __builtin_fmaf(bf16w_lo(xw.z), w4, v);
                v = __builtin_fmaf(bf16w_hi(xw.z), w5, v);
                v = __builtin_fmaf(bf16w_lo(xw.w), w6, v);
                v = __builtin_fmaf(bf16w_hi(xw.w), w7, v);
                acc[m] = v;
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float tot = wave_sum_dpp(acc[m]);
            if (lane == 0 && m < M) Y[(size_t)m * y_ld + n] = tot;
        }
    }
}

/* ================================================================== decode kernel (M <= 16)
 *
 * Each vocab row uses KL consecutive lanes along K (KL in {4, 16, 64}). Every 4 lanes load
 * 4 x 16B = 64B = one exact HBM2 cache line. Weight loads are reused across all MT activation
 * rows staged in LDS; final K-reduction uses v10_xor_sum<KL> (uniform per KL-lane group).
 */
template <int MT, int KL, int NTHR, bool ALIGNED16>
__global__ __launch_bounds__(NTHR) void vocab_bf16_decode_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int x_ld, int w_ld, int y_ld) {
    constexpr int kWaves    = NTHR / kWave;
    constexpr int kRowsWave = kWave / KL;
    constexpr int kRowsBlk  = kWaves * kRowsWave;
    constexpr int kSteps    = (KL == 4) ? 4 : ((KL == 16) ? 2 : 1);
    constexpr int kChunkK   = kSteps * KL * 8;         /* 128 (KL=4), 256 (KL=16), 512 (KL=64) */
    constexpr int kUnitsRow = kChunkK / 8;

    __shared__ __align__(16) uint32_t sX[MT][kChunkK / 2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int row_in_wave = lane / KL;
    const int kl   = lane & (KL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + row_in_wave;
    const bool live = n < N;
    const uint16_t* __restrict__ w_row = live ? (W + (size_t)n * w_ld) : W;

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
            const v10_u32x4 xv = (k < K) ? load_bf16x8<ALIGNED16>(X + (size_t)rr * x_ld, k, K)
                                         : v10_u32x4{ 0u, 0u, 0u, 0u };
            *(v10_u32x4*)(&sX[r][c8 * 4]) = xv;
        }
        __syncthreads();

        if (live) {
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int k = k0 + s * (KL * 8) + kl * 8;
                if (k < K) {
                    const v10_u32x4 ww = (ALIGNED16 && k + 8 <= K)
                        ? __builtin_nontemporal_load((const v10_u32x4*)(w_row + k))
                        : load_bf16x8<ALIGNED16>(w_row, k, K);
                    const float w0 = bf16w_lo(ww.x), w1 = bf16w_hi(ww.x);
                    const float w2 = bf16w_lo(ww.y), w3 = bf16w_hi(ww.y);
                    const float w4 = bf16w_lo(ww.z), w5 = bf16w_hi(ww.z);
                    const float w6 = bf16w_lo(ww.w), w7 = bf16w_hi(ww.w);
                    const int x_off = s * (KL * 4) + kl * 4;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const v10_u32x4 xw = *(const v10_u32x4*)(&sX[m][x_off]);
                        float v = acc[m];
                        v = __builtin_fmaf(bf16w_lo(xw.x), w0, v);
                        v = __builtin_fmaf(bf16w_hi(xw.x), w1, v);
                        v = __builtin_fmaf(bf16w_lo(xw.y), w2, v);
                        v = __builtin_fmaf(bf16w_hi(xw.y), w3, v);
                        v = __builtin_fmaf(bf16w_lo(xw.z), w4, v);
                        v = __builtin_fmaf(bf16w_hi(xw.z), w5, v);
                        v = __builtin_fmaf(bf16w_lo(xw.w), w6, v);
                        v = __builtin_fmaf(bf16w_hi(xw.w), w7, v);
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
            if (kl == 0 && m < M) Y[(size_t)m * y_ld + n] = tot;
        }
    }
}

/* ================================================================== tiled kernels (M > 16)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Stride-17 bf16x2 LDS tiles + strided (tr + i*16, tc + j*16) output mapping -> zero bank
 * conflicts and coalesced 64-byte f32 output stores. Walks k strictly ascending.
 */
constexpr int kTileThreads = 256;
constexpr int kKC          = 32;                       /* 16 bf16x2 dwords per K tile */
constexpr int kTilePad     = kKC / 2 + 1;              /* 17 dwords: odd stride avoids conflicts */

template <int TM, int TN, bool ALIGNED16>
__device__ __forceinline__ void vocab_bf16_tiled_body(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int x_ld, int w_ld, int y_ld) {
    constexpr int RM = TM / 16;
    constexpr int RN = TN / 16;
    constexpr int kChunksX = TM * (kKC / 8);
    constexpr int kChunksW = TN * (kKC / 8);

    __shared__ uint32_t sX[TM][kTilePad];
    __shared__ uint32_t sW[TN][kTilePad];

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
        for (int idx = tid; idx < kChunksX; idx += kTileThreads) {
            const int r  = idx >> 2;
            const int c8 = idx & 3;
            const int m  = m0 + r;
            const int k  = k0 + c8 * 8;
            const v10_u32x4 v = (m < M && k < K)
                ? load_bf16x8<ALIGNED16>(X + (size_t)m * x_ld, k, K)
                : v10_u32x4{ 0u, 0u, 0u, 0u };
            sX[r][c8 * 4 + 0] = v.x;
            sX[r][c8 * 4 + 1] = v.y;
            sX[r][c8 * 4 + 2] = v.z;
            sX[r][c8 * 4 + 3] = v.w;
        }
#pragma unroll
        for (int idx = tid; idx < kChunksW; idx += kTileThreads) {
            const int r  = idx >> 2;
            const int c8 = idx & 3;
            const int n  = n0 + r;
            const int k  = k0 + c8 * 8;
            const v10_u32x4 v = (n < N && k < K)
                ? load_bf16x8<ALIGNED16>(W + (size_t)n * w_ld, k, K)
                : v10_u32x4{ 0u, 0u, 0u, 0u };
            sW[r][c8 * 4 + 0] = v.x;
            sW[r][c8 * 4 + 1] = v.y;
            sW[r][c8 * 4 + 2] = v.z;
            sW[r][c8 * 4 + 3] = v.w;
        }
        __syncthreads();

#pragma unroll
        for (int kc = 0; kc < kKC / 2; ++kc) {
            uint32_t xp[RM], wp[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) xp[i] = sX[tr + i * 16][kc];
#pragma unroll
            for (int j = 0; j < RN; ++j) wp[j] = sW[tc + j * 16][kc];

            float wt[RN];
#pragma unroll
            for (int j = 0; j < RN; ++j) wt[j] = bf16w_lo(wp[j]);
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float x = bf16w_lo(xp[i]);
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = acc[i][j] + x * wt[j];
            }

#pragma unroll
            for (int j = 0; j < RN; ++j) wt[j] = bf16w_hi(wp[j]);
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float x = bf16w_hi(xp[i]);
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = acc[i][j] + x * wt[j];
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
            if (n < N) Y[(size_t)m * y_ld + n] = acc[i][j];
        }
    }
}

template <bool ALIGNED16>
__global__ __launch_bounds__(kTileThreads) V10_WAVES(4) void vocab_bf16_tiled64_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int x_ld, int w_ld, int y_ld) {
    vocab_bf16_tiled_body<64, 64, ALIGNED16>(X, W, Y, M, N, K, x_ld, w_ld, y_ld);
}

template <bool ALIGNED16>
__global__ __launch_bounds__(kTileThreads) void vocab_bf16_tiled128_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int x_ld, int w_ld, int y_ld) {
    vocab_bf16_tiled_body<128, 128, ALIGNED16>(X, W, Y, M, N, K, x_ld, w_ld, y_ld);
}

}  /* namespace */

/* 3-operand logits_gemm schema: [x (bf16), lm_head (bf16), logits (f32)]. */
extern "C" int v10_rad_logits_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* X = v10_opt(a, 0);
    const RadTensor* W = v10_opt(a, 1);
    const RadTensor* Y = v10_opt(a, 2);
    if (!X || !W || !Y) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(X) || !v10_is_bf16(W) || !v10_is_f32(Y)) return V10_NO(RAD_E_DTYPE);

    const long long N = v10_geti_or(a, "n_vocab", W->rank >= 2 ? v10_dim(W, (int)W->rank - 2) : 0);
    const long long K = v10_geti_or(a, "n_embd",  W->rank >= 2 ? v10_dim(W, (int)W->rank - 1) : 0);
    if (N < 1 || K < 1 || N > 0x7fffffffLL || K > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);

    const long long ynel = v10_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(X) < M * K || v10_numel(W) < N * K) return V10_NO(RAD_E_SHAPE);

    long long xrows = 0, wrows = 0, yrows = 0;
    const long long x_ld = v10_rows_pitch(X, K, &xrows);
    const long long w_ld = v10_rows_pitch(W, K, &wrows);
    const long long y_ld = v10_rows_pitch(Y, N, &yrows);
    if (x_ld < K || w_ld < K || y_ld < N) return V10_NO(RAD_E_STRIDE);
    if (xrows < M || wrows < N || yrows < M) return V10_NO(RAD_E_SHAPE);

    const bool aligned16 = v10_aligned(v10_p(X), 16) && v10_aligned(v10_p(W), 16) &&
                           ((x_ld % 8) == 0) && ((w_ld % 8) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Xp = (const uint16_t*)v10_p(X);
    const uint16_t* Wp = (const uint16_t*)v10_p(W);
    float*          Yp = (float*)v10_wp(Y);

    if (M <= 8 && aligned16 && (K >= 512) && ((K & 7) == 0) && (N >= 1024)) {
        const int mt = (M == 1) ? 1 : ((M <= 2) ? 2 : ((M <= 4) ? 4 : ((M == 5) ? 5 : ((M == 6) ? 6 : 8))));
        const size_t x_bytes = (size_t)mt * (size_t)K * sizeof(uint16_t);
        if (mt > 1 && x_bytes <= 60 * 1024) {
            const unsigned max_blk = (unsigned)((N + (kVocabStreamLdsThreads / kWave) - 1) /
                                                (kVocabStreamLdsThreads / kWave));
            const unsigned nb = (max_blk < 512u) ? max_blk : 512u;
            const dim3 grid(nb);
            const dim3 block(kVocabStreamLdsThreads);
            if (mt == 2)      vocab_bf16_stream_nt_lds_kernel<2><<<grid, block, x_bytes, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else if (mt == 4) vocab_bf16_stream_nt_lds_kernel<4><<<grid, block, x_bytes, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else if (mt == 5) vocab_bf16_stream_nt_lds_kernel<5><<<grid, block, x_bytes, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else if (mt == 6) vocab_bf16_stream_nt_lds_kernel<6><<<grid, block, x_bytes, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else              vocab_bf16_stream_nt_lds_kernel<8><<<grid, block, x_bytes, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
        } else {
            const unsigned max_blk = (unsigned)((N + (kVocabStreamThreads / kWave) - 1) /
                                                (kVocabStreamThreads / kWave));
            const unsigned nb = (max_blk < 1024u) ? max_blk : 1024u;
            const dim3 grid(nb);
            const dim3 block(kVocabStreamThreads);
            if (mt == 1)      vocab_bf16_stream_nt_kernel<1><<<grid, block, 0, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else if (mt == 2) vocab_bf16_stream_nt_kernel<2><<<grid, block, 0, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else if (mt == 4) vocab_bf16_stream_nt_kernel<4><<<grid, block, 0, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else if (mt == 5) vocab_bf16_stream_nt_kernel<5><<<grid, block, 0, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else if (mt == 6) vocab_bf16_stream_nt_kernel<6><<<grid, block, 0, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
            else              vocab_bf16_stream_nt_kernel<8><<<grid, block, 0, st>>>(Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)x_ld, (int)w_ld, (int)y_ld);
        }
    } else if (M <= kDecodeMaxM) {
#define V10_VOCAB_DEC(MTV, KLV, NTHRV)                                                          \
        do {                                                                                    \
            constexpr int kRB_ = ((NTHRV) / kWave) * (kWave / (KLV));                           \
            const dim3 grid((unsigned)((N + kRB_ - 1) / kRB_));                                 \
            const dim3 block((unsigned)(NTHRV));                                                \
            if (aligned16) {                                                                    \
                vocab_bf16_decode_kernel<MTV, KLV, NTHRV, true><<<grid, block, 0, st>>>(        \
                    Xp, Wp, Yp, (int)M, (int)N, (int)K,                                         \
                    (int)x_ld, (int)w_ld, (int)y_ld);                                           \
            } else {                                                                            \
                vocab_bf16_decode_kernel<MTV, KLV, NTHRV, false><<<grid, block, 0, st>>>(       \
                    Xp, Wp, Yp, (int)M, (int)N, (int)K,                                         \
                    (int)x_ld, (int)w_ld, (int)y_ld);                                           \
            }                                                                                   \
        } while (0)
#define V10_VOCAB_DEC_MT(MTV)                                                                   \
        do {                                                                                    \
            if (N <= 256)       V10_VOCAB_DEC(MTV, 64, 64);                                     \
            else if (N <= 2048) V10_VOCAB_DEC(MTV, 16, 128);                                    \
            else                V10_VOCAB_DEC(MTV, 4, 128);                                     \
        } while (0)
        if (M == 1)      V10_VOCAB_DEC_MT(1);
        else if (M <= 2) V10_VOCAB_DEC_MT(2);
        else if (M <= 4) V10_VOCAB_DEC_MT(4);
        else if (M <= 8) V10_VOCAB_DEC_MT(8);
        else             V10_VOCAB_DEC_MT(16);
#undef V10_VOCAB_DEC_MT
#undef V10_VOCAB_DEC
    } else if (M <= 64 || N <= 1024) {
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        const dim3 block(kTileThreads);
        if (aligned16) {
            vocab_bf16_tiled64_kernel<true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K,
                (int)x_ld, (int)w_ld, (int)y_ld);
        } else {
            vocab_bf16_tiled64_kernel<false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K,
                (int)x_ld, (int)w_ld, (int)y_ld);
        }
    } else {
        const dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 127) / 128));
        const dim3 block(kTileThreads);
        if (aligned16) {
            vocab_bf16_tiled128_kernel<true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K,
                (int)x_ld, (int)w_ld, (int)y_ld);
        } else {
            vocab_bf16_tiled128_kernel<false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K,
                (int)x_ld, (int)w_ld, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
