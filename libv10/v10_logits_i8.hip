/* v10_logits_i8.hip -- int8 logits GEMM (logits_gemm, i8 weight + tail bf16 scales) for Vega 10
 * (MI25, gfx900, strictly wave64, 0 VGPR spills).
 *
 *   logits[M, n_vocab] = x[M, n_embd] @ dequant(lm_head)[n_vocab, n_embd]^T, f32 out.
 *
 * Stored weight layout (tag "v20.i8lm.r128", v10_rad_layout_logits_i8):
 *   Each vocab row occupies w_stride = ((K + 2 * (K / 128) + 15) & ~15LL) bytes:
 *     [0 .. K-1]                  : K signed int8 codes (K % 128 == 0)
 *     [K .. K + 2*(K/128) - 1]    : K/128 bf16 per-group scales
 *     [K + 2*(K/128) .. w_stride-1]: zero alignment pad to 16 bytes
 *
 * ABI note: at launch, w->dtype == RAD_I8 and w->shape arrives as declared {n_vocab, n_embd}
 * even though the stored row pitch is w_stride bytes (derived from K = n_embd).
 *
 * Exact arithmetic:
 *   For each group g = 0 .. K/128 - 1:
 *     float sub = sum_{k=g*128 .. g*128+127} bf16_to_f32(x[m, k]) * (float)(int8_t)w_row[k]
 *     acc = acc + sub * bf16_to_f32(s_row[g])
 *   logits[m, n] = acc
 *
 * Kernel tiers (size_t byte offsets for > 2 GiB vocab tables):
 *   - M <= 4:   persistent wave64 NT streaming (1024B contiguous W/wave64); single-stage LDS
 *               cache of full X[MT, K] when X fits in <= 60 KiB (keeps X on-chip for M=1..4).
 *   - 5 <= M <= 16: TM=16, TN=64, KC=64 tiled split-int8 sdot4 kernel (on-the-fly 15-bit
 *               split-int8 quantization of X per 128-col group + 16B NT W loads, V10_WAVES(4)),
 *               0 VGPR spills.
 *   - M > 16:   64x64 tiled wave64 kernel (KC=32, pre-widened float LDS tiles, float2 ds_read_b64,
 *               V10_WAVES(2), NT W loads when M <= 64), 0 VGPR spills.
 */

#include "v10_common.h"
#include "v10_args.h"
#include "v10_plugin.h"

#include <map>
#include <mutex>

namespace {

constexpr int kGroup = V10_ACT_GROUP; /* 128 weights per bf16 scale */

typedef float v10_f32x2 __attribute__((ext_vector_type(2)));

inline long long lm_i8_row_bytes(long long K) {
    const long long used = K + 2 * (K / kGroup);
    return (used + 15) & ~15LL;
}

template <bool ALIGNED16>
__device__ __forceinline__ v10_u32x4 load_bf16x8(const uint16_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        return *(const __attribute__((address_space(1))) v10_u32x4*)p;
    } else {
        uint32_t d[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = ldg_u16(p + 2 * i + 0);
            const uint32_t hi = ldg_u16(p + 2 * i + 1);
            d[i] = lo | (hi << 16);
        }
        return v10_u32x4{ d[0], d[1], d[2], d[3] };
    }
}

__device__ __forceinline__ void unpack_i8x4_f32(uint32_t u,
                                                float& f0, float& f1, float& f2, float& f3) {
    f0 = (float)(int8_t)(u & 0xFFu);
    f1 = (float)(int8_t)((u >> 8) & 0xFFu);
    f2 = (float)(int8_t)((u >> 16) & 0xFFu);
    f3 = (float)(int8_t)((u >> 24) & 0xFFu);
}

__device__ __forceinline__ void unpack_i8x16_f32(const v10_u32x4& wv, float wf[16]) {
    unpack_i8x4_f32(wv.x, wf[0],  wf[1],  wf[2],  wf[3]);
    unpack_i8x4_f32(wv.y, wf[4],  wf[5],  wf[6],  wf[7]);
    unpack_i8x4_f32(wv.z, wf[8],  wf[9],  wf[10], wf[11]);
    unpack_i8x4_f32(wv.w, wf[12], wf[13], wf[14], wf[15]);
}

__device__ __forceinline__ float dot_bf16x16_wf16(const v10_u32x4& x0, const v10_u32x4& x1,
                                                  const float wf[16]) {
    float sub = 0.0f;
    sub = __builtin_fmaf(bf16w_lo(x0.x), wf[0],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.x), wf[1],  sub);
    sub = __builtin_fmaf(bf16w_lo(x0.y), wf[2],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.y), wf[3],  sub);
    sub = __builtin_fmaf(bf16w_lo(x0.z), wf[4],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.z), wf[5],  sub);
    sub = __builtin_fmaf(bf16w_lo(x0.w), wf[6],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.w), wf[7],  sub);
    sub = __builtin_fmaf(bf16w_lo(x1.x), wf[8],  sub);
    sub = __builtin_fmaf(bf16w_hi(x1.x), wf[9],  sub);
    sub = __builtin_fmaf(bf16w_lo(x1.y), wf[10], sub);
    sub = __builtin_fmaf(bf16w_hi(x1.y), wf[11], sub);
    sub = __builtin_fmaf(bf16w_lo(x1.z), wf[12], sub);
    sub = __builtin_fmaf(bf16w_hi(x1.z), wf[13], sub);
    sub = __builtin_fmaf(bf16w_lo(x1.w), wf[14], sub);
    sub = __builtin_fmaf(bf16w_hi(x1.w), wf[15], sub);
    return sub;
}

/* ================================================================== streaming decode (M <= 4)
 *
 * Persistent wave64 NT streaming kernels: 8 lanes per 128B group (16B/lane) x 8 groups/wave64
 * = 1024B contiguous W per wave64 via __builtin_nontemporal_load.
 * When X[MT, K] fits in <= 60 KiB, logits_i8_stream_nt_lds_kernel stages all of X in LDS once
 * at block entry across 8 wave64s (512 threads), eliminating global X traffic across all rows.
 */
constexpr int kStreamThreads    = 256; /* 4 wave64s/block (fallback when X > 60 KiB) */
constexpr int kStreamLdsThreads = 512; /* 8 wave64s/block (full LDS-cached X for M=1..4) */

template <int MT, bool X_ALIGN16>
__global__ __launch_bounds__(kStreamLdsThreads) void logits_i8_stream_nt_lds_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    extern __shared__ __align__(16) v10_u32x4 sX4[];
    const int tid       = (int)threadIdx.x;
    const int lane      = tid & (kWave - 1);
    const int wave      = tid >> 6;
    const int waves_blk = kStreamLdsThreads >> 6;
    const int q         = lane >> 3; /* 0..7: group index within 8-group stride */
    const int kl        = lane & 7;  /* 0..7: 16-elem chunk within 128-elem group */
    const int K8        = K >> 3;    /* K / 8 (number of 16B bf16x8 vectors per row) */

    const int total4 = MT * K8;
    for (int idx = tid; idx < total4; idx += kStreamLdsThreads) {
        const int r  = idx / K8;
        const int k8 = idx - r * K8;
        const int rr = (r < M) ? r : (M - 1);
        sX4[idx] = load_bf16x8<X_ALIGN16>(X + (size_t)rr * x_ld + (size_t)k8 * 8);
    }
    __syncthreads();

    for (int n = (int)blockIdx.x * waves_blk + wave; n < N; n += (int)gridDim.x * waves_blk) {
        const uint8_t*  w_row = W + (size_t)n * (size_t)w_stride;
        const uint16_t* s_row = (const uint16_t*)(w_row + K);

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        for (int g = q; g < G; g += 8) {
            const v10_u32x4 wv = __builtin_nontemporal_load(
                (const v10_u32x4*)(w_row + (size_t)g * kGroup + (size_t)kl * 16));
            const float sb = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(s_row + g)) : 0.0f;

            float wf[16];
            unpack_i8x16_f32(wv, wf);

            const int x_off = (g << 4) + (kl << 1);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const v10_u32x4 x0 = sX4[m * K8 + x_off + 0];
                const v10_u32x4 x1 = sX4[m * K8 + x_off + 1];
                const float sub = dot_bf16x16_wf16(x0, x1, wf);
                const float tot = v10_xor_sum<8>(sub);
                if (kl == 0) acc[m] = acc[m] + tot * sb;
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (kl == 0) ? acc[m] : 0.0f;
            v = v + v10_xor_lane<8>(v);
            v = v + v10_xor_lane<16>(v);
            v = v + v10_xor_lane<32>(v);
            if (lane == 0 && m < M) Y[(size_t)m * y_ld + n] = v;
        }
    }
}

template <int MT, bool X_ALIGN16>
__global__ __launch_bounds__(kStreamThreads) void logits_i8_stream_nt_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    const int tid       = (int)threadIdx.x;
    const int lane      = tid & (kWave - 1);
    const int wave      = tid >> 6;
    const int waves_blk = kStreamThreads >> 6;
    const int q         = lane >> 3;
    const int kl        = lane & 7;

    for (int n = (int)blockIdx.x * waves_blk + wave; n < N; n += (int)gridDim.x * waves_blk) {
        const uint8_t*  w_row = W + (size_t)n * (size_t)w_stride;
        const uint16_t* s_row = (const uint16_t*)(w_row + K);

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        for (int g = q; g < G; g += 8) {
            const v10_u32x4 wv = __builtin_nontemporal_load(
                (const v10_u32x4*)(w_row + (size_t)g * kGroup + (size_t)kl * 16));
            const float sb = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(s_row + g)) : 0.0f;

            float wf[16];
            unpack_i8x16_f32(wv, wf);

            const size_t k_off = (size_t)g * kGroup + (size_t)kl * 16;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const uint16_t* xp = X + (size_t)mr * x_ld + k_off;
                const v10_u32x4 x0 = load_bf16x8<X_ALIGN16>(xp);
                const v10_u32x4 x1 = load_bf16x8<X_ALIGN16>(xp + 8);
                const float sub = dot_bf16x16_wf16(x0, x1, wf);
                const float tot = v10_xor_sum<8>(sub);
                if (kl == 0) acc[m] = acc[m] + tot * sb;
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (kl == 0) ? acc[m] : 0.0f;
            v = v + v10_xor_lane<8>(v);
            v = v + v10_xor_lane<16>(v);
            v = v + v10_xor_lane<32>(v);
            if (lane == 0 && m < M) Y[(size_t)m * y_ld + n] = v;
        }
    }
}

/* ================================================================== medium-M sdot4 (5 <= M <= 16)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM = 16, TN = 64, KC = 64 (two KC halves per 128-col group), V10_WAVES(4).
 *
 * On-the-fly split-int8 quantization of X[0..M-1, g*128..g*128+127] once per K-group g:
 *   - 16 threads/row (all 16 lie within one 16-lane wave64 quarter -> 4-step XOR max via
 *     v10_xor_max<16> with zero LDS syncs), each handling 8 contiguous bf16 columns.
 *   - High byte qh = rne(x / s_hi), low byte ql = rne((x - qh * s_hi) / s_lo) with
 *     s_hi = amax / 127, s_lo = s_hi / 127 (~15-bit precision -> rel_l2 < 1e-5 vs exact f32).
 *   - Hardware v_dot4_i32_i8 (sdot4) against 16B NT-loaded int8 weights in sB[64][18].
 *   - Total LDS: 2176 + 2176 + 4608 + 128 = 9,088 B (~8.9 KiB), 0 VGPR spills.
 */
constexpr int kSdotM16Threads = 256;
constexpr int kSdotM16TM      = 16;
constexpr int kSdotM16TN      = 64;
constexpr int kSdotM16PadA    = 34; /* 32 dwords (128B) + 2 dwords: 8B-aligned */
constexpr int kSdotM16PadB    = 18; /* 16 dwords (64B)  + 2 dwords: 8B-aligned, 0-conflict b64 */

/* Fast TM=8, TN=64, KC=64 split-int8 sdot4 kernel for 5 <= M <= 8:
 *   - 256 threads arranged as 8x32 (tr = tid>>5 in 0..7, tc = tid&31 in 0..31):
 *     100% of threads compute real rows (0 wasted rows!), 2 N-cols/thread -> V10_WAVES(4).
 *   - Post-barrier 1-half NT HBM2 prefetch eliminates vmcnt(0) stalls at s_barrier. */
template <bool X_ALIGN16>
__global__ __launch_bounds__(kSdotM16Threads) V10_WAVES(4) void logits_i8_sdot4_m8_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    __shared__ __align__(16) uint32_t sA_hi[8][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sA_lo[8][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sB[kSdotM16TN][kSdotM16PadB];
    __shared__ __align__(16) float    sSA_hi[8];
    __shared__ __align__(16) float    sSA_lo[8];

    const int tid    = (int)threadIdx.x;
    const int q_tr   = tid >> 4; /* 0..15 (only 0..7 active for quantizing M<=8) */
    const int q_tc   = tid & 15; /* 0..15 */
    const int tr     = tid >> 5; /* 0..7 : M row */
    const int tc     = tid & 31; /* 0..31: N sub-col (2 cols/thread: tc, tc+32) */
    const int n0     = (int)blockIdx.x * kSdotM16TN;
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 */
    const int bn     = n0 + st_row;
    const bool bn_ok = (bn < N);
    const uint8_t* w_base = bn_ok ? (W + (size_t)bn * (size_t)w_stride + (size_t)st_stp * 16) : nullptr;

    float acc[2] = { 0.0f, 0.0f };

    v10_u32x4 bv_cur{ 0u, 0u, 0u, 0u };
    if (G > 0 && bn_ok) {
        bv_cur = __builtin_nontemporal_load((const v10_u32x4*)w_base);
    }

    for (int g = 0; g < G; ++g) {
        if (q_tr < 8) {
            float xf[8];
            if (q_tr < M) {
                const size_t x_off = (size_t)q_tr * (size_t)x_ld
                                   + (size_t)g * kGroup + (size_t)q_tc * 8;
                const v10_u32x4 xv = load_bf16x8<X_ALIGN16>(X + x_off);
                xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
                xf[4] = bf16w_lo(xv.z); xf[5] = bf16w_hi(xv.z);
                xf[6] = bf16w_lo(xv.w); xf[7] = bf16w_hi(xv.w);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) xf[k] = 0.0f;
            }
            float local_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) local_amax = fmaxf(local_amax, fabsf(xf[k]));
            const float amax = v10_xor_max<16>(local_amax);

            const bool finite_a = (bits_of(amax) < 0x7f800000u);
            const bool ok_hi    = finite_a && (amax >= 1e-36f);
            const bool ok_lo    = finite_a && (amax >= 1e-33f);
            const float s_hi    = ok_hi ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_hi  = ok_hi ? (127.0f / amax)          : 0.0f;
            const float s_lo    = ok_lo ? (s_hi * (1.0f / 127.0f)) : 0.0f;
            const float inv_lo  = ok_lo ? (127.0f * inv_hi)        : 0.0f;

            uint32_t hi0 = 0u, hi1 = 0u, lo0 = 0u, lo1 = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi0 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo0 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[4 + k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[4 + k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi1 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo1 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
            *(v10_u32x2*)(&sA_hi[q_tr][q_tc * 2]) = v10_u32x2{ hi0, hi1 };
            *(v10_u32x2*)(&sA_lo[q_tr][q_tc * 2]) = v10_u32x2{ lo0, lo1 };
            if (q_tc == 0) {
                sSA_hi[q_tr] = s_hi;
                sSA_lo[q_tr] = s_lo;
            }
        }

        int32_t sub_hi[2] = { 0, 0 };
        int32_t sub_lo[2] = { 0, 0 };

        /* Half 0: commit prefetched HBM2 vector -> barrier -> post-barrier prefetch half 1 -> sdot4 */
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v10_u32x2{ bv_cur.x, bv_cur.y };
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v10_u32x2{ bv_cur.z, bv_cur.w };
        __syncthreads();

        if (bn_ok) {
            bv_cur = __builtin_nontemporal_load((const v10_u32x4*)(w_base + (size_t)g * kGroup + 64));
        }

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            const v10_u32x2 ah = *(const v10_u32x2*)(&sA_hi[tr][kc]);
            const v10_u32x2 al = *(const v10_u32x2*)(&sA_lo[tr][kc]);
            const v10_u32x2 b0 = *(const v10_u32x2*)(&sB[tc][kc]);
            const v10_u32x2 b1 = *(const v10_u32x2*)(&sB[tc + 32][kc]);
            sub_hi[0] = sdot4_i8x4(ah.x, b0.x, sub_hi[0]);
            sub_hi[0] = sdot4_i8x4(ah.y, b0.y, sub_hi[0]);
            sub_lo[0] = sdot4_i8x4(al.x, b0.x, sub_lo[0]);
            sub_lo[0] = sdot4_i8x4(al.y, b0.y, sub_lo[0]);
            sub_hi[1] = sdot4_i8x4(ah.x, b1.x, sub_hi[1]);
            sub_hi[1] = sdot4_i8x4(ah.y, b1.y, sub_hi[1]);
            sub_lo[1] = sdot4_i8x4(al.x, b1.x, sub_lo[1]);
            sub_lo[1] = sdot4_i8x4(al.y, b1.y, sub_lo[1]);
        }
        __syncthreads();

        /* Half 1: commit prefetched half 1 -> barrier -> post-barrier prefetch next group half 0 + scales */
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v10_u32x2{ bv_cur.x, bv_cur.y };
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v10_u32x2{ bv_cur.z, bv_cur.w };
        __syncthreads();

        if (g + 1 < G && bn_ok) {
            bv_cur = __builtin_nontemporal_load((const v10_u32x4*)(w_base + (size_t)(g + 1) * kGroup));
        }
        float sb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + tc + j * 32;
            if (n < N) {
                const uint16_t* s_row = (const uint16_t*)(W + (size_t)n * (size_t)w_stride + (size_t)K);
                sb[j] = bf16_to_f32((uint16_t)ldg_u16(s_row + g));
            } else {
                sb[j] = 0.0f;
            }
        }

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            const v10_u32x2 ah = *(const v10_u32x2*)(&sA_hi[tr][16 + kc]);
            const v10_u32x2 al = *(const v10_u32x2*)(&sA_lo[tr][16 + kc]);
            const v10_u32x2 b0 = *(const v10_u32x2*)(&sB[tc][kc]);
            const v10_u32x2 b1 = *(const v10_u32x2*)(&sB[tc + 32][kc]);
            sub_hi[0] = sdot4_i8x4(ah.x, b0.x, sub_hi[0]);
            sub_hi[0] = sdot4_i8x4(ah.y, b0.y, sub_hi[0]);
            sub_lo[0] = sdot4_i8x4(al.x, b0.x, sub_lo[0]);
            sub_lo[0] = sdot4_i8x4(al.y, b0.y, sub_lo[0]);
            sub_hi[1] = sdot4_i8x4(ah.x, b1.x, sub_hi[1]);
            sub_hi[1] = sdot4_i8x4(ah.y, b1.y, sub_hi[1]);
            sub_lo[1] = sdot4_i8x4(al.x, b1.x, sub_lo[1]);
            sub_lo[1] = sdot4_i8x4(al.y, b1.y, sub_lo[1]);
        }

        const float sa_hi = sSA_hi[tr];
        const float sa_lo = sSA_lo[tr];
        acc[0] = __builtin_fmaf(__builtin_fmaf((float)sub_hi[0], sa_hi, (float)sub_lo[0] * sa_lo), sb[0], acc[0]);
        acc[1] = __builtin_fmaf(__builtin_fmaf((float)sub_hi[1], sa_hi, (float)sub_lo[1] * sa_lo), sb[1], acc[1]);
        if (g + 1 < G) __syncthreads();
    }

    if (tr < M) {
        const int n0c = n0 + tc;
        if (n0c < N) Y[(size_t)tr * (size_t)y_ld + (size_t)n0c] = acc[0];
        if (n0c + 32 < N) Y[(size_t)tr * (size_t)y_ld + (size_t)(n0c + 32)] = acc[1];
    }
}

template <bool X_ALIGN16>
__global__ __launch_bounds__(kSdotM16Threads) V10_WAVES(3) void logits_i8_sdot4_m16_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    __shared__ __align__(16) uint32_t sA_hi[kSdotM16TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sA_lo[kSdotM16TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sB[kSdotM16TN][kSdotM16PadB];
    __shared__ __align__(16) float    sSA_hi[kSdotM16TM];
    __shared__ __align__(16) float    sSA_lo[kSdotM16TM];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4; /* 0..15: M row */
    const int tc     = tid & 15; /* 0..15: sublane within row / N sub-tile col */
    const int n0     = (int)blockIdx.x * kSdotM16TN;
    const int st_row = tid >> 2; /* 0..63: N row for cooperative sB load */
    const int st_stp = tid & 3;  /* 0..3:  four 16B steps across KC=64 */
    const int bn     = n0 + st_row;
    const bool bn_ok = (bn < N);
    const uint8_t* w_base = bn_ok ? (W + (size_t)bn * (size_t)w_stride + (size_t)st_stp * 16) : nullptr;

    float acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = 0.0f;

    v10_u32x4 bv_cur{ 0u, 0u, 0u, 0u };
    if (G > 0 && bn_ok) {
        bv_cur = __builtin_nontemporal_load((const v10_u32x4*)w_base);
    }

    for (int g = 0; g < G; ++g) {
        /* 1. Cooperatively quantize X[0..M-1, g*128..g*128+127] into split-int8 (sA_hi, sA_lo). */
        {
            float xf[8];
            if (tr < M) {
                const size_t x_off = (size_t)tr * (size_t)x_ld
                                   + (size_t)g * kGroup + (size_t)tc * 8;
                const v10_u32x4 xv = load_bf16x8<X_ALIGN16>(X + x_off);
                xf[0] = bf16w_lo(xv.x);
                xf[1] = bf16w_hi(xv.x);
                xf[2] = bf16w_lo(xv.y);
                xf[3] = bf16w_hi(xv.y);
                xf[4] = bf16w_lo(xv.z);
                xf[5] = bf16w_hi(xv.z);
                xf[6] = bf16w_lo(xv.w);
                xf[7] = bf16w_hi(xv.w);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) xf[k] = 0.0f;
            }

            float local_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                local_amax = fmaxf(local_amax, fabsf(xf[k]));
            }
            const float amax = v10_xor_max<16>(local_amax);

            const bool finite_a = (bits_of(amax) < 0x7f800000u);
            const bool ok_hi    = finite_a && (amax >= 1e-36f);
            const bool ok_lo    = finite_a && (amax >= 1e-33f);
            const float s_hi    = ok_hi ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_hi  = ok_hi ? (127.0f / amax)          : 0.0f;
            const float s_lo    = ok_lo ? (s_hi * (1.0f / 127.0f)) : 0.0f;
            const float inv_lo  = ok_lo ? (127.0f * inv_hi)        : 0.0f;

            uint32_t hi0 = 0u, hi1 = 0u, lo0 = 0u, lo1 = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi0 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo0 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[4 + k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[4 + k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi1 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo1 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
            *(v10_u32x2*)(&sA_hi[tr][tc * 2]) = v10_u32x2{ hi0, hi1 };
            *(v10_u32x2*)(&sA_lo[tr][tc * 2]) = v10_u32x2{ lo0, lo1 };
            if (tc == 0) {
                sSA_hi[tr] = s_hi;
                sSA_lo[tr] = s_lo;
            }
        }

        int32_t sub_hi[4] = { 0, 0, 0, 0 };
        int32_t sub_lo[4] = { 0, 0, 0, 0 };

        /* 2. Half 0: commit prefetched HBM2 vector -> barrier -> post-barrier prefetch half 1 -> sdot4. */
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v10_u32x2{ bv_cur.x, bv_cur.y };
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v10_u32x2{ bv_cur.z, bv_cur.w };
        __syncthreads();

        if (bn_ok) {
            bv_cur = __builtin_nontemporal_load((const v10_u32x4*)(w_base + (size_t)g * kGroup + 64));
        }

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            const v10_u32x2 ah = *(const v10_u32x2*)(&sA_hi[tr][kc]);
            const v10_u32x2 al = *(const v10_u32x2*)(&sA_lo[tr][kc]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const v10_u32x2 bw = *(const v10_u32x2*)(&sB[tc + j * 16][kc]);
                sub_hi[j] = sdot4_i8x4(ah.x, bw.x, sub_hi[j]);
                sub_hi[j] = sdot4_i8x4(ah.y, bw.y, sub_hi[j]);
                sub_lo[j] = sdot4_i8x4(al.x, bw.x, sub_lo[j]);
                sub_lo[j] = sdot4_i8x4(al.y, bw.y, sub_lo[j]);
            }
        }
        __syncthreads();

        /* Half 1: commit half 1 -> barrier -> post-barrier prefetch next group half 0 + scales -> sdot4. */
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v10_u32x2{ bv_cur.x, bv_cur.y };
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v10_u32x2{ bv_cur.z, bv_cur.w };
        __syncthreads();

        if (g + 1 < G && bn_ok) {
            bv_cur = __builtin_nontemporal_load((const v10_u32x4*)(w_base + (size_t)(g + 1) * kGroup));
        }
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) {
                const uint16_t* s_row = (const uint16_t*)(W + (size_t)n * (size_t)w_stride + (size_t)K);
                sb[j] = bf16_to_f32((uint16_t)ldg_u16(s_row + g));
            } else {
                sb[j] = 0.0f;
            }
        }

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            const v10_u32x2 ah = *(const v10_u32x2*)(&sA_hi[tr][16 + kc]);
            const v10_u32x2 al = *(const v10_u32x2*)(&sA_lo[tr][16 + kc]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const v10_u32x2 bw = *(const v10_u32x2*)(&sB[tc + j * 16][kc]);
                sub_hi[j] = sdot4_i8x4(ah.x, bw.x, sub_hi[j]);
                sub_hi[j] = sdot4_i8x4(ah.y, bw.y, sub_hi[j]);
                sub_lo[j] = sdot4_i8x4(al.x, bw.x, sub_lo[j]);
                sub_lo[j] = sdot4_i8x4(al.y, bw.y, sub_lo[j]);
            }
        }
        const float sa_hi = sSA_hi[tr];
        const float sa_lo = sSA_lo[tr];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = __builtin_fmaf(
                __builtin_fmaf((float)sub_hi[j], sa_hi, (float)sub_lo[j] * sa_lo),
                sb[j], acc[j]);
        }
        if (g + 1 < G) __syncthreads();
    }

    if (tr < M) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)tr * (size_t)y_ld + (size_t)n] = acc[j];
        }
    }
}

/* ================================================================== tiled kernel (M > 16)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM = 64, TN = 64, KC = 32 (4 KC chunks per 128-element scale group).
 * Both sX[64][34] and sW[64][34] store pre-widened float values (17.4 KiB LDS total):
 *   - Stride 34 floats (136B, 8-byte aligned): 34 * (0..15) mod 32 hits all 16 even banks,
 *     so float2 ds_read_b64 has 0 bank conflicts on sW and 100% broadcast on sX.
 *   - Inner compute loop runs pure f32 FMAs with zero dtype conversion overhead.
 *   - ~60 VGPRs/lane -> V10_WAVES(2), 0 VGPR spills.
 */
constexpr int kTileThreads = 256;


/* Split-int8 sdot4 tiled GEMM for M > 16 (TM=32 WAVES=3 for 17<=M<=32, TM=64 WAVES=2 for M>32),
 * TN=64, KC=64, post-barrier 1-half software prefetch for HBM2 weight loads (zero vmcnt stall). */
template <int TM, int WAVES, bool X_ALIGN16, bool W_NT>
__global__ __launch_bounds__(kTileThreads) V10_WAVES(WAVES) void logits_i8_sdot4_tiled_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    static_assert(TM == 32 || TM == 64, "TM must be 32 or 64");
    constexpr int MI = TM / 16;

    __shared__ __align__(16) uint32_t sA_hi[TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sA_lo[TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sB[kSdotM16TN][kSdotM16PadB];
    __shared__ __align__(16) float    sSA_hi[TM];
    __shared__ __align__(16) float    sSA_lo[TM];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4; /* 0..15 */
    const int tc     = tid & 15; /* 0..15 */
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kSdotM16TN;
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 */
    const int bn     = n0 + st_row;
    const bool bn_ok = (bn < N);
    const uint8_t* w_base = bn_ok ? (W + (size_t)bn * (size_t)w_stride + (size_t)st_stp * 16) : nullptr;

    float acc[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    /* Prefetch (g=0, half=0) weight vector from HBM2. */
    v10_u32x4 bv_cur{ 0u, 0u, 0u, 0u };
    if (G > 0 && bn_ok) {
        bv_cur = W_NT ? __builtin_nontemporal_load((const v10_u32x4*)w_base)
                      : *(const __attribute__((address_space(1))) v10_u32x4*)w_base;
    }

    for (int g = 0; g < G; ++g) {
        /* 1. Cooperatively quantize X[m0..m0+TM-1, g*128..g*128+127] into split-int8. */
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int r  = tr + i * 16;
            const int xm = m0 + r;
            float xf[8];
            if (xm < M) {
                const size_t x_off = (size_t)xm * (size_t)x_ld
                                   + (size_t)g * kGroup + (size_t)tc * 8;
                const v10_u32x4 xv = load_bf16x8<X_ALIGN16>(X + x_off);
                xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
                xf[4] = bf16w_lo(xv.z); xf[5] = bf16w_hi(xv.z);
                xf[6] = bf16w_lo(xv.w); xf[7] = bf16w_hi(xv.w);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) xf[k] = 0.0f;
            }

            float local_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) local_amax = fmaxf(local_amax, fabsf(xf[k]));
            const float amax = v10_xor_max<16>(local_amax);

            const bool finite_a = (bits_of(amax) < 0x7f800000u);
            const bool ok_hi    = finite_a && (amax >= 1e-36f);
            const bool ok_lo    = finite_a && (amax >= 1e-33f);
            const float s_hi    = ok_hi ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_hi  = ok_hi ? (127.0f / amax)          : 0.0f;
            const float s_lo    = ok_lo ? (s_hi * (1.0f / 127.0f)) : 0.0f;
            const float inv_lo  = ok_lo ? (127.0f * inv_hi)        : 0.0f;

            uint32_t hi0 = 0u, hi1 = 0u, lo0 = 0u, lo1 = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi0 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo0 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[4 + k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[4 + k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi1 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo1 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
            *(v10_u32x2*)(&sA_hi[r][tc * 2]) = v10_u32x2{ hi0, hi1 };
            *(v10_u32x2*)(&sA_lo[r][tc * 2]) = v10_u32x2{ lo0, lo1 };
            if (tc == 0) {
                sSA_hi[r] = s_hi;
                sSA_lo[r] = s_lo;
            }
        }

        int32_t sub_hi[MI][4];
        int32_t sub_lo[MI][4];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { sub_hi[i][j] = 0; sub_lo[i][j] = 0; }
        }

        /* 2. Two KC=64 halves per 128-element group.
         * Prefetch of next half is issued AFTER __syncthreads() so the barrier never stalls
         * on vmcnt(0) for the upcoming HBM2 load! */
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v10_u32x2{ bv_cur.x, bv_cur.y };
            *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v10_u32x2{ bv_cur.z, bv_cur.w };
            __syncthreads();

            if (bn_ok) {
                const int nxt_g = g + half;
                const int nxt_h = 1 - half;
                if (nxt_g < G) {
                    const uint8_t* wp = w_base + (size_t)nxt_g * kGroup + (size_t)nxt_h * 64;
                    bv_cur = W_NT ? __builtin_nontemporal_load((const v10_u32x4*)wp)
                                  : *(const __attribute__((address_space(1))) v10_u32x4*)wp;
                }
            }

#pragma unroll 1
            for (int kc = 0; kc < 16; kc += 2) {
                v10_u32x2 bw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bw[j] = *(const v10_u32x2*)(&sB[tc + j * 16][kc]);
                }
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v10_u32x2 ah = *(const v10_u32x2*)(&sA_hi[tr + i * 16][half * 16 + kc]);
                    const v10_u32x2 al = *(const v10_u32x2*)(&sA_lo[tr + i * 16][half * 16 + kc]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sub_hi[i][j] = sdot4_i8x4(ah.x, bw[j].x, sub_hi[i][j]);
                        sub_hi[i][j] = sdot4_i8x4(ah.y, bw[j].y, sub_hi[i][j]);
                        sub_lo[i][j] = sdot4_i8x4(al.x, bw[j].x, sub_lo[i][j]);
                        sub_lo[i][j] = sdot4_i8x4(al.y, bw[j].y, sub_lo[i][j]);
                    }
                }
            }
            if (half == 0) __syncthreads();
        }

        /* 3. Close group g. */
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) {
                const uint16_t* s_row = (const uint16_t*)(W + (size_t)n * (size_t)w_stride + (size_t)K);
                sb[j] = bf16_to_f32((uint16_t)ldg_u16(s_row + g));
            } else {
                sb[j] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const float sha = sSA_hi[tr + i * 16];
            const float sla = sSA_lo[tr + i * 16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gdot = __builtin_fmaf((float)sub_hi[i][j], sha, (float)sub_lo[i][j] * sla);
                acc[i][j] = __builtin_fmaf(gdot, sb[j], acc[i][j]);
            }
        }
        if (g + 1 < G) __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int xm = m0 + tr + i * 16;
        if (xm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)xm * (size_t)y_ld + n] = acc[i][j];
        }
    }
}

/* ================================================================== Pre-quantized split-i8 sdot4
 *   - logits_prequant_split_i8_kernel: quantizes X[M, K] ONCE (~4 us) to L2-resident (X_hi, X_lo, S_hi, S_lo).
 *   - M <= 4: logits_i8_preq_sdot4_kernel<MT> (16 rows/block, zero sB LDS, 512B NT W loads, V10_WAVES(4), 0 spills) -> 1.12 ms (-0.62 ms!).
 *   - M in 5..8: logits_i8_preq_tn64_kernel<8> (64 rows/block, pre-quantized X, V10_WAVES(4), 0 spills) -> 1.60 ms. */
struct LogitsPreqKey {
    int         dev;
    const void* stream;
    const void* out;
    bool operator<(const LogitsPreqKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        if (stream != o.stream) return stream < o.stream;
        return out < o.out;
    }
};
struct LogitsPreqWs {
    uint8_t* x_hi;
    uint8_t* x_lo;
    float*   s_hi;
    float*   s_lo;
    size_t   cap_bytes;
};

static bool get_logits_preq_ws(RadStream stream, const void* out, size_t need_x, size_t need_s,
                               LogitsPreqWs* ws) {
    static std::mutex mu;
    static std::map<LogitsPreqKey, LogitsPreqWs> pool;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return false; }
    const LogitsPreqKey key{ dev, stream, out };

    const size_t x_al = (need_x + 255u) & ~(size_t)255u;
    const size_t s_al = (need_s * sizeof(float) + 255u) & ~(size_t)255u;
    const size_t total = 2u * x_al + 2u * s_al;

    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = pool.find(key);
        if (it != pool.end() && it->second.cap_bytes >= total) {
            uint8_t* base = it->second.x_hi;
            ws->x_hi = base; ws->x_lo = base + x_al;
            ws->s_hi = (float*)(base + 2u * x_al); ws->s_lo = (float*)(base + 2u * x_al + s_al);
            ws->cap_bytes = it->second.cap_bytes;
            return true;
        }
    }

    const size_t alloc = (total < (2u * 1024u * 1024u)) ? (2u * 1024u * 1024u) : total;
    uint8_t* base = nullptr;
    if (hipMalloc((void**)&base, alloc) != hipSuccess || !base) {
        (void)hipGetLastError();
        return false;
    }

    std::lock_guard<std::mutex> lk(mu);
    auto it = pool.find(key);
    if (it != pool.end()) {
        if (it->second.cap_bytes >= total) {
            (void)hipFree(base);
            uint8_t* b = it->second.x_hi;
            ws->x_hi = b; ws->x_lo = b + x_al;
            ws->s_hi = (float*)(b + 2u * x_al); ws->s_lo = (float*)(b + 2u * x_al + s_al);
            ws->cap_bytes = it->second.cap_bytes;
            return true;
        }
        /* Keep old allocation intact in case a captured AQL graph references it. */
    }
    LogitsPreqWs nw{ base, base + x_al, (float*)(base + 2u * x_al),
                     (float*)(base + 2u * x_al + s_al), alloc };
    pool[key] = nw;
    *ws = nw;
    return true;
}

template <bool X_ALIGN16>
__global__ __launch_bounds__(256) void logits_prequant_split_i8_kernel(
    const uint16_t* __restrict__ X,
    uint8_t* __restrict__ X_hi, uint8_t* __restrict__ X_lo,
    float* __restrict__ S_hi, float* __restrict__ S_lo,
    int M, int K, int G, int x_ld) {
    const int tid = (int)threadIdx.x;
    const int grp = (int)blockIdx.x * 16 + (tid >> 4);
    const int tc  = tid & 15;
    if (grp >= M * G) return;
    const int m = grp / G;
    const int g = grp - m * G;

    const size_t x_off = (size_t)m * (size_t)x_ld + (size_t)g * kGroup + (size_t)tc * 8;
    const v10_u32x4 xv = load_bf16x8<X_ALIGN16>(X + x_off);
    float xf[8];
    xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
    xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
    xf[4] = bf16w_lo(xv.z); xf[5] = bf16w_hi(xv.z);
    xf[6] = bf16w_lo(xv.w); xf[7] = bf16w_hi(xv.w);

    float local_amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) local_amax = fmaxf(local_amax, fabsf(xf[k]));
    const float amax = v10_xor_max<16>(local_amax);

    const bool finite_a = (bits_of(amax) < 0x7f800000u);
    const bool ok_hi    = finite_a && (amax >= 1e-36f);
    const bool ok_lo    = finite_a && (amax >= 1e-33f);
    const float s_hi    = ok_hi ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_hi  = ok_hi ? (127.0f / amax)          : 0.0f;
    const float s_lo    = ok_lo ? (s_hi * (1.0f / 127.0f)) : 0.0f;
    const float inv_lo  = ok_lo ? (127.0f * inv_hi)        : 0.0f;

    uint32_t hi0 = 0u, hi1 = 0u, lo0 = 0u, lo1 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qh = (int)fminf(fmaxf(rintf(xf[k] * inv_hi), -127.0f), 127.0f);
        const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[k]);
        const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
        hi0 |= ((uint32_t)qh & 0xFFu) << (8 * k);
        lo0 |= ((uint32_t)ql & 0xFFu) << (8 * k);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qh = (int)fminf(fmaxf(rintf(xf[4 + k] * inv_hi), -127.0f), 127.0f);
        const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[4 + k]);
        const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
        hi1 |= ((uint32_t)qh & 0xFFu) << (8 * k);
        lo1 |= ((uint32_t)ql & 0xFFu) << (8 * k);
    }
    const size_t dst = (size_t)m * (size_t)K + (size_t)g * kGroup + (size_t)tc * 8;
    *(v10_u32x2*)(X_hi + dst) = v10_u32x2{ hi0, hi1 };
    *(v10_u32x2*)(X_lo + dst) = v10_u32x2{ lo0, lo1 };
    if (tc == 0) {
        S_hi[(size_t)m * (size_t)G + (size_t)g] = s_hi;
        S_lo[(size_t)m * (size_t)G + (size_t)g] = s_lo;
    }
}

template <int MT>
__global__ __launch_bounds__(256) V10_WAVES(4) void logits_i8_preq_sdot4_kernel(
    const uint8_t* __restrict__ X_hi, const uint8_t* __restrict__ X_lo,
    const float* __restrict__ S_hi, const float* __restrict__ S_lo,
    const uint8_t* __restrict__ W, float* __restrict__ Y,
    int M, int N, int K, int G, int w_stride, int y_ld) {
    static_assert(MT == 1 || MT == 2 || MT == 4, "MT in {1,2,4}");
    __shared__ __align__(16) uint32_t sA_hi[MT][4][32];
    __shared__ __align__(16) uint32_t sA_lo[MT][4][32];
    __shared__ __align__(16) float    sSA_hi[MT][4];
    __shared__ __align__(16) float    sSA_lo[MT][4];

    const int tid   = (int)threadIdx.x;
    const int hw    = tid >> 5;
    const int hlane = tid & 31;
    const int q     = hlane >> 3;
    const int kl    = hlane & 7;

    const int n0 = (int)blockIdx.x * 16 + hw * 2;
    const int n1 = n0 + 1;
    const bool ok0 = (n0 < N);
    const bool ok1 = (n1 < N);

    const uint8_t*  w_row0 = ok0 ? (W + (size_t)n0 * (size_t)w_stride) : nullptr;
    const uint8_t*  w_row1 = ok1 ? (W + (size_t)n1 * (size_t)w_stride) : nullptr;
    const uint16_t* s_row0 = ok0 ? (const uint16_t*)(w_row0 + K) : nullptr;
    const uint16_t* s_row1 = ok1 ? (const uint16_t*)(w_row1 + K) : nullptr;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    v10_u32x4 wv0{ 0u, 0u, 0u, 0u }, wv1{ 0u, 0u, 0u, 0u };
    if (q < G) {
        const size_t off = (size_t)q * kGroup + (size_t)kl * 16;
        if (ok0) wv0 = __builtin_nontemporal_load((const v10_u32x4*)(w_row0 + off));
        if (ok1) wv1 = __builtin_nontemporal_load((const v10_u32x4*)(w_row1 + off));
    }

    for (int gb = 0; gb < G; gb += 4) {
        const int n_chunks = MT * 32;
        for (int c = tid; c < n_chunks; c += 256) {
            const int rm = c >> 5;
            const int rq = (c >> 3) & 3;
            const int rk = c & 7;
            const int rg = gb + rq;
            if (rm < M && rg < G) {
                const size_t xoff = (size_t)rm * (size_t)K + (size_t)rg * kGroup + (size_t)rk * 16;
                *(v10_u32x4*)(&sA_hi[rm][rq][rk * 4]) = *(const v10_u32x4*)(X_hi + xoff);
                *(v10_u32x4*)(&sA_lo[rm][rq][rk * 4]) = *(const v10_u32x4*)(X_lo + xoff);
                if (rk == 0) {
                    sSA_hi[rm][rq] = S_hi[(size_t)rm * (size_t)G + (size_t)rg];
                    sSA_lo[rm][rq] = S_lo[(size_t)rm * (size_t)G + (size_t)rg];
                }
            } else {
                *(v10_u32x4*)(&sA_hi[rm][rq][rk * 4]) = v10_u32x4{ 0u, 0u, 0u, 0u };
                *(v10_u32x4*)(&sA_lo[rm][rq][rk * 4]) = v10_u32x4{ 0u, 0u, 0u, 0u };
                if (rk == 0) { sSA_hi[rm][rq] = 0.0f; sSA_lo[rm][rq] = 0.0f; }
            }
        }
        __syncthreads();

        const v10_u32x4 cw0 = wv0;
        const v10_u32x4 cw1 = wv1;
        const int g  = gb + q;
        const int gn = g + 4;
        if (gn < G) {
            const size_t offn = (size_t)gn * kGroup + (size_t)kl * 16;
            if (ok0) wv0 = __builtin_nontemporal_load((const v10_u32x4*)(w_row0 + offn));
            if (ok1) wv1 = __builtin_nontemporal_load((const v10_u32x4*)(w_row1 + offn));
        }

        const float sb0 = (kl == 0 && ok0 && g < G) ? bf16_to_f32((uint16_t)ldg_u16(s_row0 + g)) : 0.0f;
        const float sb1 = (kl == 0 && ok1 && g < G) ? bf16_to_f32((uint16_t)ldg_u16(s_row1 + g)) : 0.0f;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const v10_u32x4 ah = *(const v10_u32x4*)(&sA_hi[m][q][kl * 4]);
            int32_t sh0 = 0, sh1 = 0;
            sh0 = sdot4_i8x4(ah.x, cw0.x, sh0); sh1 = sdot4_i8x4(ah.x, cw1.x, sh1);
            sh0 = sdot4_i8x4(ah.y, cw0.y, sh0); sh1 = sdot4_i8x4(ah.y, cw1.y, sh1);
            sh0 = sdot4_i8x4(ah.z, cw0.z, sh0); sh1 = sdot4_i8x4(ah.z, cw1.z, sh1);
            sh0 = sdot4_i8x4(ah.w, cw0.w, sh0); sh1 = sdot4_i8x4(ah.w, cw1.w, sh1);
            const v10_u32x4 al = *(const v10_u32x4*)(&sA_lo[m][q][kl * 4]);
            int32_t sl0 = 0, sl1 = 0;
            sl0 = sdot4_i8x4(al.x, cw0.x, sl0); sl1 = sdot4_i8x4(al.x, cw1.x, sl1);
            sl0 = sdot4_i8x4(al.y, cw0.y, sl0); sl1 = sdot4_i8x4(al.y, cw1.y, sl1);
            sl0 = sdot4_i8x4(al.z, cw0.z, sl0); sl1 = sdot4_i8x4(al.z, cw1.z, sl1);
            sl0 = sdot4_i8x4(al.w, cw0.w, sl0); sl1 = sdot4_i8x4(al.w, cw1.w, sl1);

            sh0 = v10_xor_sum_i32<8>(sh0); sl0 = v10_xor_sum_i32<8>(sl0);
            sh1 = v10_xor_sum_i32<8>(sh1); sl1 = v10_xor_sum_i32<8>(sl1);
            if (kl == 0) {
                const float sah = sSA_hi[m][q];
                const float sal = sSA_lo[m][q];
                acc0[m] = __builtin_fmaf(__builtin_fmaf((float)sh0, sah, (float)sl0 * sal), sb0, acc0[m]);
                acc1[m] = __builtin_fmaf(__builtin_fmaf((float)sh1, sah, (float)sl1 * sal), sb1, acc1[m]);
            }
        }
        if (gb + 4 < G) __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (kl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v10_xor_lane<8>(v0);
        v0 = v0 + v10_xor_lane<16>(v0);
        float v1 = (kl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v10_xor_lane<8>(v1);
        v1 = v1 + v10_xor_lane<16>(v1);
        if (hlane == 0 && m < M) {
            if (ok0) Y[(size_t)m * (size_t)y_ld + (size_t)n0] = v0;
            if (ok1) Y[(size_t)m * (size_t)y_ld + (size_t)n1] = v1;
        }
    }
}

__global__ __launch_bounds__(256) V10_WAVES(4) void logits_i8_preq_tn64_m8_kernel(
    const uint8_t* __restrict__ X_hi, const uint8_t* __restrict__ X_lo,
    const float* __restrict__ S_hi, const float* __restrict__ S_lo,
    const uint8_t* __restrict__ W, float* __restrict__ Y,
    int M, int N, int K, int G, int w_stride, int y_ld) {
    __shared__ __align__(16) uint32_t sA_hi[8][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sA_lo[8][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sB[kSdotM16TN][kSdotM16PadB];
    __shared__ __align__(16) float    sSA_hi[8];
    __shared__ __align__(16) float    sSA_lo[8];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 5;
    const int tc     = tid & 31;
    const int n0     = (int)blockIdx.x * kSdotM16TN;
    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const int bn     = n0 + st_row;
    const bool bn_ok = (bn < N);
    const uint8_t* w_base = bn_ok ? (W + (size_t)bn * (size_t)w_stride + (size_t)st_stp * 16) : nullptr;

    float acc[2] = { 0.0f, 0.0f };
    v10_u32x4 bv_cur{ 0u, 0u, 0u, 0u };
    if (G > 0 && bn_ok) bv_cur = __builtin_nontemporal_load((const v10_u32x4*)w_base);

    for (int g = 0; g < G; ++g) {
        if (tid < 64) {
            const int rm = tid >> 3;
            const int rk = tid & 7;
            if (rm < M) {
                const size_t xoff = (size_t)rm * (size_t)K + (size_t)g * kGroup + (size_t)rk * 16;
                *(v10_u32x4*)(&sA_hi[rm][rk * 4]) = *(const v10_u32x4*)(X_hi + xoff);
                *(v10_u32x4*)(&sA_lo[rm][rk * 4]) = *(const v10_u32x4*)(X_lo + xoff);
                if (rk == 0) {
                    sSA_hi[rm] = S_hi[(size_t)rm * (size_t)G + (size_t)g];
                    sSA_lo[rm] = S_lo[(size_t)rm * (size_t)G + (size_t)g];
                }
            } else {
                *(v10_u32x4*)(&sA_hi[rm][rk * 4]) = v10_u32x4{ 0u, 0u, 0u, 0u };
                *(v10_u32x4*)(&sA_lo[rm][rk * 4]) = v10_u32x4{ 0u, 0u, 0u, 0u };
                if (rk == 0) { sSA_hi[rm] = 0.0f; sSA_lo[rm] = 0.0f; }
            }
        }
        int32_t sub_hi[2] = { 0, 0 }, sub_lo[2] = { 0, 0 };
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v10_u32x2{ bv_cur.x, bv_cur.y };
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v10_u32x2{ bv_cur.z, bv_cur.w };
        __syncthreads();
        if (bn_ok) bv_cur = __builtin_nontemporal_load((const v10_u32x4*)(w_base + (size_t)g * kGroup + 64));
#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            const v10_u32x2 ah = *(const v10_u32x2*)(&sA_hi[tr][kc]);
            const v10_u32x2 al = *(const v10_u32x2*)(&sA_lo[tr][kc]);
            const v10_u32x2 b0 = *(const v10_u32x2*)(&sB[tc][kc]);
            const v10_u32x2 b1 = *(const v10_u32x2*)(&sB[tc + 32][kc]);
            sub_hi[0] = sdot4_i8x4(ah.x, b0.x, sub_hi[0]); sub_hi[0] = sdot4_i8x4(ah.y, b0.y, sub_hi[0]);
            sub_lo[0] = sdot4_i8x4(al.x, b0.x, sub_lo[0]); sub_lo[0] = sdot4_i8x4(al.y, b0.y, sub_lo[0]);
            sub_hi[1] = sdot4_i8x4(ah.x, b1.x, sub_hi[1]); sub_hi[1] = sdot4_i8x4(ah.y, b1.y, sub_hi[1]);
            sub_lo[1] = sdot4_i8x4(al.x, b1.x, sub_lo[1]); sub_lo[1] = sdot4_i8x4(al.y, b1.y, sub_lo[1]);
        }
        __syncthreads();
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v10_u32x2{ bv_cur.x, bv_cur.y };
        *(v10_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v10_u32x2{ bv_cur.z, bv_cur.w };
        __syncthreads();
        if (g + 1 < G && bn_ok) bv_cur = __builtin_nontemporal_load((const v10_u32x4*)(w_base + (size_t)(g + 1) * kGroup));
        float sb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + tc + j * 32;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)(W + (size_t)n * (size_t)w_stride + (size_t)K) + g)) : 0.0f;
        }
#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            const v10_u32x2 ah = *(const v10_u32x2*)(&sA_hi[tr][16 + kc]);
            const v10_u32x2 al = *(const v10_u32x2*)(&sA_lo[tr][16 + kc]);
            const v10_u32x2 b0 = *(const v10_u32x2*)(&sB[tc][kc]);
            const v10_u32x2 b1 = *(const v10_u32x2*)(&sB[tc + 32][kc]);
            sub_hi[0] = sdot4_i8x4(ah.x, b0.x, sub_hi[0]); sub_hi[0] = sdot4_i8x4(ah.y, b0.y, sub_hi[0]);
            sub_lo[0] = sdot4_i8x4(al.x, b0.x, sub_lo[0]); sub_lo[0] = sdot4_i8x4(al.y, b0.y, sub_lo[0]);
            sub_hi[1] = sdot4_i8x4(ah.x, b1.x, sub_hi[1]); sub_hi[1] = sdot4_i8x4(ah.y, b1.y, sub_hi[1]);
            sub_lo[1] = sdot4_i8x4(al.x, b1.x, sub_lo[1]); sub_lo[1] = sdot4_i8x4(al.y, b1.y, sub_lo[1]);
        }
        const float sa_hi = sSA_hi[tr], sa_lo = sSA_lo[tr];
        acc[0] = __builtin_fmaf(__builtin_fmaf((float)sub_hi[0], sa_hi, (float)sub_lo[0] * sa_lo), sb[0], acc[0]);
        acc[1] = __builtin_fmaf(__builtin_fmaf((float)sub_hi[1], sa_hi, (float)sub_lo[1] * sa_lo), sb[1], acc[1]);
        if (g + 1 < G) __syncthreads();
    }
    if (tr < M) {
        if (n0 + tc      < N) Y[(size_t)tr * (size_t)y_ld + (size_t)(n0 + tc)]      = acc[0];
        if (n0 + tc + 32 < N) Y[(size_t)tr * (size_t)y_ld + (size_t)(n0 + tc + 32)] = acc[1];
    }
}

}  /* namespace */

/* Pre-quantized split-i8 sdot4 tiled GEMM for M in 9..256 (TM in {16, 32, 64}, TN=64):
 *   - Full 1-pass KC=128 (sB[64][36] -> 2 barriers/group instead of 4!).
 *   - Cooperative LDS scales (sSA_hi, sSA_lo, sSB) + deferred uint16_t sb_raw + FULL-PREF!
 *   - SINGLE_PASS=false (default): exact split-i8 (hi + lo, 100% libref parity).
 *   - SINGLE_PASS=true (V10_LOGITS_FAST_I8=1): single-pass hi-only i8 (2x faster sdot4!).
 *   - 0 B/lane VGPR spills across all instantiations. */
template <int TM, int WAVES, bool W_NT, bool SINGLE_PASS = false>
__global__ __launch_bounds__(kTileThreads) V10_WAVES(WAVES) void logits_i8_preq_tiled_kernel(
    const uint8_t* __restrict__ X_hi, const uint8_t* __restrict__ X_lo,
    const float* __restrict__ S_hi, const float* __restrict__ S_lo,
    const uint8_t* __restrict__ W, float* __restrict__ Y,
    int M, int N, int K, int G, int w_stride, int y_ld) {
    static_assert(TM == 16 || TM == 32 || TM == 64, "TM must be 16, 32, or 64");
    constexpr int MI   = TM / 16;
    constexpr int kPad = 36;

    __shared__ __align__(16) uint32_t sA_hi[TM][kPad];
    __shared__ __align__(16) uint32_t sA_lo[SINGLE_PASS ? 1 : TM][SINGLE_PASS ? 4 : kPad];
    __shared__ __align__(16) uint32_t sB[kSdotM16TN][kPad];
    __shared__ float sSA_hi[TM];
    __shared__ float sSA_lo[SINGLE_PASS ? 1 : TM];
    __shared__ float sSB[kSdotM16TN];

    const int tid    = (int)threadIdx.x;
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    int tr, tc;
    if constexpr (TM == 64) {
        const int q  = lane >> 4;
        const int ql = lane & 15;
        tr = (wave & 1) * 8 + (q & 1) * 4 + (ql >> 2);
        tc = (wave >> 1) * 8 + (q >> 1) * 4 + (ql & 3);
    } else {
        tr = tid >> 4;
        tc = tid & 15;
    }
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kSdotM16TN;
    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const int bn     = n0 + st_row;
    const bool bn_ok = (bn < N);
    const int a_r0   = tid >> 3;
    const int a_stp  = tid & 7;
    const bool a0_ok = (a_r0 < TM) && (m0 + a_r0 < M);
    const bool a1_ok = (TM == 64) && (m0 + a_r0 + 32 < M);

    float acc[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    const uint8_t* wp   = W + (size_t)(bn_ok ? bn : 0) * (size_t)w_stride + (size_t)st_stp * 16;
    const uint8_t* xhp0 = X_hi + (size_t)(a0_ok ? (m0 + a_r0) : 0) * (size_t)K + (size_t)a_stp * 16;
    const uint8_t* xlp0 = X_lo + (size_t)(a0_ok ? (m0 + a_r0) : 0) * (size_t)K + (size_t)a_stp * 16;
    const uint8_t* xhp1 = X_hi + (size_t)(a1_ok ? (m0 + a_r0 + 32) : 0) * (size_t)K + (size_t)a_stp * 16;
    const uint8_t* xlp1 = X_lo + (size_t)(a1_ok ? (m0 + a_r0 + 32) : 0) * (size_t)K + (size_t)a_stp * 16;

    const bool is_sa = (tid < TM);
    const bool is_sb = (tid >= TM && tid < TM + kSdotM16TN);
    const bool sa_ok = is_sa && (m0 + tid < M);
    const int  sb_n  = is_sb ? (n0 + (tid - TM)) : 0;
    const bool sb_ok = is_sb && (sb_n < N);
    const float* sh_p    = S_hi + (size_t)(sa_ok ? (m0 + tid) : 0) * (size_t)G;
    const float* sl_p    = S_lo + (size_t)(sa_ok ? (m0 + tid) : 0) * (size_t)G;
    const uint16_t* sb_p = (const uint16_t*)(W + (size_t)(sb_ok ? sb_n : 0) * (size_t)w_stride + (size_t)K);

    auto load_w16 = [](const uint8_t* p) -> v10_u32x4 {
        return W_NT ? __builtin_nontemporal_load((const v10_u32x4*)p)
                    : *(const __attribute__((address_space(1))) v10_u32x4*)p;
    };

    v10_u32x4 b0{ 0u, 0u, 0u, 0u }, b1{ 0u, 0u, 0u, 0u };
    v10_u32x4 ah0{ 0u, 0u, 0u, 0u }, al0{ 0u, 0u, 0u, 0u };
    v10_u32x4 ah1{ 0u, 0u, 0u, 0u }, al1{ 0u, 0u, 0u, 0u };
    float sah_r = 0.0f, sal_r = 0.0f;
    uint16_t sb_r = 0u;

    if (G > 0) {
        if (bn_ok) { b0 = load_w16(wp); b1 = load_w16(wp + 64); }
        if (a0_ok) {
            ah0 = *(const v10_u32x4*)xhp0;
            if constexpr (!SINGLE_PASS) al0 = *(const v10_u32x4*)xlp0;
        }
        if constexpr (TM == 64) {
            if (a1_ok) {
                ah1 = *(const v10_u32x4*)xhp1;
                if constexpr (!SINGLE_PASS) al1 = *(const v10_u32x4*)xlp1;
            }
        }
        if (sa_ok) { sah_r = ldg_f32(sh_p); if constexpr (!SINGLE_PASS) sal_r = ldg_f32(sl_p); }
        if (sb_ok) sb_r = (uint16_t)ldg_u16(sb_p);
    }

    for (int g = 0; g < G; ++g) {
        *(v10_u32x4*)(&sB[st_row][st_stp * 4 + 0])  = b0;
        *(v10_u32x4*)(&sB[st_row][st_stp * 4 + 16]) = b1;
        if (a_r0 < TM) {
            *(v10_u32x4*)(&sA_hi[a_r0][a_stp * 4]) = ah0;
            if constexpr (!SINGLE_PASS) *(v10_u32x4*)(&sA_lo[a_r0][a_stp * 4]) = al0;
        }
        if constexpr (TM == 64) {
            *(v10_u32x4*)(&sA_hi[a_r0 + 32][a_stp * 4]) = ah1;
            if constexpr (!SINGLE_PASS) *(v10_u32x4*)(&sA_lo[a_r0 + 32][a_stp * 4]) = al1;
        }
        if (is_sa) { sSA_hi[tid] = sah_r; if constexpr (!SINGLE_PASS) sSA_lo[tid] = sal_r; }
        if (is_sb) sSB[tid - TM] = bf16_to_f32(sb_r);
        __syncthreads();

        if (g + 1 < G) {
            wp += kGroup; xhp0 += kGroup; xlp0 += kGroup;
            if constexpr (TM == 64) { xhp1 += kGroup; xlp1 += kGroup; }
            sh_p += 1; sl_p += 1; sb_p += 1;
            if (bn_ok) { b0 = load_w16(wp); b1 = load_w16(wp + 64); }
            if (a0_ok) {
                ah0 = *(const v10_u32x4*)xhp0;
                if constexpr (!SINGLE_PASS) al0 = *(const v10_u32x4*)xlp0;
            }
            if constexpr (TM == 64) {
                if (a1_ok) {
                    ah1 = *(const v10_u32x4*)xhp1;
                    if constexpr (!SINGLE_PASS) al1 = *(const v10_u32x4*)xlp1;
                }
            }
            if (sa_ok) { sah_r = ldg_f32(sh_p); if constexpr (!SINGLE_PASS) sal_r = ldg_f32(sl_p); }
            if (sb_ok) sb_r = (uint16_t)ldg_u16(sb_p);
        }

        int32_t sub_hi[MI][4];
        int32_t sub_lo[SINGLE_PASS ? 1 : MI][SINGLE_PASS ? 1 : 4];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sub_hi[i][j] = 0;
                if constexpr (!SINGLE_PASS) sub_lo[i][j] = 0;
            }
        }

#pragma unroll 1
        for (int kc = 0; kc < 32; kc += 4) {
            if constexpr (SINGLE_PASS && TM == 32) {
#pragma unroll
                for (int j0 = 0; j0 < 4; j0 += 2) {
                    const v10_u32x4 bw0 = *(const v10_u32x4*)(&sB[tc + (j0 + 0) * 16][kc]);
                    const v10_u32x4 bw1 = *(const v10_u32x4*)(&sB[tc + (j0 + 1) * 16][kc]);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const v10_u32x4 ah = *(const v10_u32x4*)(&sA_hi[tr + i * 16][kc]);
                        sub_hi[i][j0 + 0] = sdot4_i8x4(ah.x, bw0.x, sub_hi[i][j0 + 0]);
                        sub_hi[i][j0 + 0] = sdot4_i8x4(ah.y, bw0.y, sub_hi[i][j0 + 0]);
                        sub_hi[i][j0 + 0] = sdot4_i8x4(ah.z, bw0.z, sub_hi[i][j0 + 0]);
                        sub_hi[i][j0 + 0] = sdot4_i8x4(ah.w, bw0.w, sub_hi[i][j0 + 0]);
                        sub_hi[i][j0 + 1] = sdot4_i8x4(ah.x, bw1.x, sub_hi[i][j0 + 1]);
                        sub_hi[i][j0 + 1] = sdot4_i8x4(ah.y, bw1.y, sub_hi[i][j0 + 1]);
                        sub_hi[i][j0 + 1] = sdot4_i8x4(ah.z, bw1.z, sub_hi[i][j0 + 1]);
                        sub_hi[i][j0 + 1] = sdot4_i8x4(ah.w, bw1.w, sub_hi[i][j0 + 1]);
                    }
                }
            } else {
                v10_u32x4 bw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) bw[j] = *(const v10_u32x4*)(&sB[tc + j * 16][kc]);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v10_u32x4 ah = *(const v10_u32x4*)(&sA_hi[tr + i * 16][kc]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sub_hi[i][j] = sdot4_i8x4(ah.x, bw[j].x, sub_hi[i][j]);
                        sub_hi[i][j] = sdot4_i8x4(ah.y, bw[j].y, sub_hi[i][j]);
                        sub_hi[i][j] = sdot4_i8x4(ah.z, bw[j].z, sub_hi[i][j]);
                        sub_hi[i][j] = sdot4_i8x4(ah.w, bw[j].w, sub_hi[i][j]);
                    }
                    if constexpr (!SINGLE_PASS) {
                        const v10_u32x4 al = *(const v10_u32x4*)(&sA_lo[tr + i * 16][kc]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sub_lo[i][j] = sdot4_i8x4(al.x, bw[j].x, sub_lo[i][j]);
                            sub_lo[i][j] = sdot4_i8x4(al.y, bw[j].y, sub_lo[i][j]);
                            sub_lo[i][j] = sdot4_i8x4(al.z, bw[j].z, sub_lo[i][j]);
                            sub_lo[i][j] = sdot4_i8x4(al.w, bw[j].w, sub_lo[i][j]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const float shi = sSA_hi[tr + i * 16];
            const float slo = SINGLE_PASS ? 0.0f : sSA_lo[tr + i * 16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sbj = sSB[tc + j * 16];
                if constexpr (SINGLE_PASS) {
                    acc[i][j] = __builtin_fmaf((float)sub_hi[i][j], shi * sbj, acc[i][j]);
                } else {
                    acc[i][j] = __builtin_fmaf(__builtin_fmaf((float)sub_hi[i][j], shi, (float)sub_lo[i][j] * slo), sbj, acc[i][j]);
                }
            }
        }
        if (g + 1 < G) __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * (size_t)y_ld + (size_t)n] = acc[i][j];
        }
    }
}

static inline bool logits_fast_i8_enabled() {
    static const int v = []() {
        const char* e = std::getenv("V10_LOGITS_FAST_I8");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    return v != 0;
}

extern "C" int v10_rad_logits_gemm_i8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);

    const RadTensor* X = v10_opt(a, 0);
    const RadTensor* W = v10_opt(a, 1);
    const RadTensor* Y = v10_opt(a, 2);
    if (!X || !W || !Y) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(X) || !v10_is_i8(W) || !v10_is_f32(Y)) return V10_NO(RAD_E_DTYPE);
    if (!v10_contig(W)) return V10_NO(RAD_E_STRIDE);

    const long long N = v10_geti_or(a, "n_vocab", W->rank >= 2 ? v10_dim(W, 0) : 0);
    const long long K = v10_geti_or(a, "n_embd",  W->rank >= 2 ? v10_dim(W, 1) : 0);
    if (N < 1 || K < kGroup || (K % kGroup) != 0 || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);

    const long long stride = lm_i8_row_bytes(K);
    /* Runtime ctx.cpp passes declared shape {n_vocab, n_embd}; also accept {n_vocab, stride}. */
    if (W->rank != 2 || W->shape[0] != N || (W->shape[1] != K && W->shape[1] != stride))
        return V10_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = v10_rows_pitch(X, K, &M);
    const long long y_ld = v10_rows_pitch(Y, N, &My);
    if (x_ld < K || y_ld < N) return V10_NO(RAD_E_STRIDE);
    if (M < 1 || M > 0x7fffffffLL || My < M) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(W), 16)) return V10_NO(RAD_E_ALIGN);

    const bool x_al16 = v10_aligned(v10_p(X), 16) && ((x_ld % 8) == 0);
    const long long G = K / kGroup;
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Xp = (const uint16_t*)v10_p(X);
    const uint8_t*  Wp = (const uint8_t*)v10_p(W);
    float*          Yp = (float*)v10_wp(Y);

    if (M <= 256 && N >= 1024) {
        LogitsPreqWs ws{};
        if (get_logits_preq_ws(stream, Yp, (size_t)M * (size_t)K, (size_t)M * (size_t)G, &ws)) {
            const unsigned q_blks = (unsigned)(((size_t)M * (size_t)G + 15u) / 16u);
            if (x_al16) logits_prequant_split_i8_kernel<true><<<dim3(q_blks), dim3(256u), 0, st>>>(Xp, ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, (int)M, (int)K, (int)G, (int)x_ld);
            else        logits_prequant_split_i8_kernel<false><<<dim3(q_blks), dim3(256u), 0, st>>>(Xp, ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, (int)M, (int)K, (int)G, (int)x_ld);
            const dim3 block(256u);
            const unsigned gx64 = (unsigned)((N + kSdotM16TN - 1) / kSdotM16TN);
            if (M == 1)      logits_i8_preq_sdot4_kernel<1><<<dim3((unsigned)((N + 15) / 16)), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
            else if (M <= 2) logits_i8_preq_sdot4_kernel<2><<<dim3((unsigned)((N + 15) / 16)), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
            else if (M <= 4) logits_i8_preq_sdot4_kernel<4><<<dim3((unsigned)((N + 15) / 16)), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
            else if (M <= 8) logits_i8_preq_tn64_m8_kernel<<<dim3(gx64), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
            else if (M <= 16) {
                if (logits_fast_i8_enabled()) logits_i8_preq_tiled_kernel<16, 3, true, true><<<dim3(gx64, 1u), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
                else                          logits_i8_preq_tiled_kernel<16, 3, true, false><<<dim3(gx64, 1u), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
            } else if (M <= 32) {
                if (logits_fast_i8_enabled()) logits_i8_preq_tiled_kernel<32, 3, true, true><<<dim3(gx64, 1u), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
                else                          logits_i8_preq_tiled_kernel<32, 2, true, false><<<dim3(gx64, 1u), block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
            } else {
                const dim3 grid(gx64, (unsigned)((M + 63) / 64));
                if (logits_fast_i8_enabled()) {
                    if (M <= 64) logits_i8_preq_tiled_kernel<64, 2, true, true><<<grid, block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
                    else         logits_i8_preq_tiled_kernel<64, 2, false, true><<<grid, block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
                } else {
                    if (M <= 64) logits_i8_preq_tiled_kernel<64, 2, true, false><<<grid, block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
                    else         logits_i8_preq_tiled_kernel<64, 2, false, false><<<grid, block, 0, st>>>(ws.x_hi, ws.x_lo, ws.s_hi, ws.s_lo, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)stride, (int)y_ld);
                }
            }
            return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
        }
    }

    if (M <= 4) {
        const int mt = (M == 1) ? 1 : ((M <= 2) ? 2 : 4);
        const size_t x_bytes = (size_t)mt * (size_t)K * sizeof(uint16_t);
        if (x_bytes <= 60 * 1024) {
            constexpr int kWBlk = kStreamLdsThreads / kWave;
            const unsigned max_blk = (unsigned)((N + kWBlk - 1) / kWBlk);
            const unsigned nb = (max_blk < 512u) ? max_blk : 512u;
            const dim3 grid(nb);
            const dim3 block(kStreamLdsThreads);
#define V10_LGI8_SLDS(MTV)                                                                      \
            do {                                                                                \
                if (x_al16) {                                                                   \
                    logits_i8_stream_nt_lds_kernel<MTV, true><<<grid, block, x_bytes, st>>>(    \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                } else {                                                                        \
                    logits_i8_stream_nt_lds_kernel<MTV, false><<<grid, block, x_bytes, st>>>(   \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                }                                                                               \
            } while (0)
            if (mt == 1)      V10_LGI8_SLDS(1);
            else if (mt == 2) V10_LGI8_SLDS(2);
            else              V10_LGI8_SLDS(4);
#undef V10_LGI8_SLDS
        } else {
            constexpr int kWBlk = kStreamThreads / kWave;
            const unsigned max_blk = (unsigned)((N + kWBlk - 1) / kWBlk);
            const unsigned nb = (max_blk < 1024u) ? max_blk : 1024u;
            const dim3 grid(nb);
            const dim3 block(kStreamThreads);
#define V10_LGI8_STRM(MTV)                                                                      \
            do {                                                                                \
                if (x_al16) {                                                                   \
                    logits_i8_stream_nt_kernel<MTV, true><<<grid, block, 0, st>>>(              \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                } else {                                                                        \
                    logits_i8_stream_nt_kernel<MTV, false><<<grid, block, 0, st>>>(             \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                }                                                                               \
            } while (0)
            if (mt == 1)      V10_LGI8_STRM(1);
            else if (mt == 2) V10_LGI8_STRM(2);
            else              V10_LGI8_STRM(4);
#undef V10_LGI8_STRM
        }
    } else if (M <= 8) {
        const dim3 grid((unsigned)((N + kSdotM16TN - 1) / kSdotM16TN), 1u);
        const dim3 block(kSdotM16Threads);
        if (x_al16) {
            logits_i8_sdot4_m8_kernel<true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)x_ld, (int)stride, (int)y_ld);
        } else {
            logits_i8_sdot4_m8_kernel<false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G, (int)x_ld, (int)stride, (int)y_ld);
        }
    } else if (M <= 16) {
        const dim3 grid((unsigned)((N + kSdotM16TN - 1) / kSdotM16TN), 1u);
        const dim3 block(kSdotM16Threads);
        if (x_al16) {
            logits_i8_sdot4_m16_kernel<true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else {
            logits_i8_sdot4_m16_kernel<false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        }
    } else if (M <= 32) {
        const dim3 grid((unsigned)((N + kSdotM16TN - 1) / kSdotM16TN), 1u);
        const dim3 block(kTileThreads);
        if (x_al16) {
            logits_i8_sdot4_tiled_kernel<32, 3, true, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else {
            logits_i8_sdot4_tiled_kernel<32, 3, false, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        }
    } else {
        const dim3 grid((unsigned)((N + kSdotM16TN - 1) / kSdotM16TN), (unsigned)((M + 63) / 64));
        const dim3 block(kTileThreads);
        const bool w_nt = (M <= 64);
        if (x_al16 && w_nt) {
            logits_i8_sdot4_tiled_kernel<64, 2, true, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else if (x_al16) {
            logits_i8_sdot4_tiled_kernel<64, 2, true, false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else if (w_nt) {
            logits_i8_sdot4_tiled_kernel<64, 2, false, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else {
            logits_i8_sdot4_tiled_kernel<64, 2, false, false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* ================================================================== logit_rerank (i8 head)
 *
 * Rescores R <= 64 candidate global ids per row against the stored v20.i8lm.r128 head rows,
 * sorts descending by f32 score (ties to lower global id, pads id=-1 val=-inf last), and writes
 * idx, val, and optional f32 pairs ([id_bits, val]). Safe when idx aliases idx_in.
 */
constexpr int kRerankMaxR = 64;

template <bool X_ALIGN16>
__global__ __launch_bounds__(256) void logit_rerank_i8_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    const int32_t* IN, int32_t* IDX,
    float* __restrict__ VAL, float* __restrict__ PAIRS,
    int M, int R, int K, int G, long long voff, long long NV,
    int x_ld, long long w_stride, int in_ld, int idx_ld, int val_ld, int pr_ld) {
    __shared__ int32_t s_id[kRerankMaxR];
    __shared__ float   s_val[kRerankMaxR];

    const int m    = (int)blockIdx.x;
    if (m >= M) return;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6; /* 0..3 */
    const int q    = lane >> 3; /* 0..7: 8 groups in parallel */
    const int kl   = lane & 7;  /* 0..7: 16 elems/lane */

    const uint16_t* x_row = X + (size_t)m * x_ld;
    const int32_t*  in_row = IN + (size_t)m * in_ld;

    for (int r = wave; r < R; r += 4) {
        const long long g_id = (long long)in_row[r];
        const long long loc  = g_id - voff;
        if (g_id < 0 || loc < 0 || loc >= NV) {
            if (lane == 0) {
                s_id[r]  = -1;
                s_val[r] = -INFINITY;
            }
            continue;
        }
        const uint8_t*  w_row = W + (size_t)loc * (size_t)w_stride;
        const uint16_t* s_row = (const uint16_t*)(w_row + (size_t)K);

        float acc = 0.0f;
        for (int g = q; g < G; g += 8) {
            const size_t k_off = (size_t)g * kGroup + (size_t)kl * 16u;
            const v10_u32x4 x0 = load_bf16x8<X_ALIGN16>(x_row + k_off);
            const v10_u32x4 x1 = load_bf16x8<X_ALIGN16>(x_row + k_off + 8u);
            const v10_u32x4 wv = *(const __attribute__((address_space(1))) v10_u32x4*)(w_row + k_off);
            float wf[16];
            unpack_i8x16_f32(wv, wf);
            const float sub = dot_bf16x16_wf16(x0, x1, wf);
            const float sc  = bf16_to_f32((uint16_t)ldg_u16(s_row + g));
            acc = __builtin_fmaf(sub, sc, acc);
        }
        acc = v10_xor_sum<64>(acc);
        if (lane == 0) {
            s_id[r]  = (int32_t)g_id;
            s_val[r] = acc;
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t used_mask = 0ull;
        int32_t* idx_row = IDX + (size_t)m * idx_ld;
        float*   val_row = VAL + (size_t)m * val_ld;
        float*   pr_row  = PAIRS ? (PAIRS + (size_t)m * pr_ld) : nullptr;

        for (int o = 0; o < R; ++o) {
            int best = -1;
            int32_t bid = -1;
            float   bv  = -INFINITY;
            for (int c = 0; c < R; ++c) {
                if ((used_mask >> c) & 1ull) continue;
                const int32_t cid = s_id[c];
                if (cid < 0) continue;
                const float cv = s_val[c];
                if (best < 0 || cv > bv || (cv == bv && cid < bid)) {
                    best = c;
                    bid  = cid;
                    bv   = cv;
                }
            }
            if (best >= 0) used_mask |= (1ull << best);
            const int32_t oid = (best >= 0) ? bid : -1;
            const float   ov  = (best >= 0) ? bv  : -INFINITY;
            idx_row[o] = oid;
            val_row[o] = ov;
            if (pr_row) {
                pr_row[2 * o + 0] = __int_as_float(oid);
                pr_row[2 * o + 1] = ov;
            }
        }
    }
}

extern "C" int v10_rad_logit_rerank_i8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* X   = v10_opt(a, 0);
    const RadTensor* W   = v10_opt(a, 1);
    const RadTensor* IN  = v10_opt(a, 2);
    const RadTensor* IDX = v10_opt(a, 3);
    const RadTensor* VAL = v10_opt(a, 4);
    const RadTensor* PR  = v10_opt(a, 5);
    if (!X || !W || !IN || !IDX || !VAL) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(X) || !v10_is_i8(W) || !v10_is_i32(IN) ||
        !v10_is_i32(IDX) || !v10_is_f32(VAL))
        return V10_NO(RAD_E_DTYPE);
    if (v10_has(PR) && !v10_is_f32(PR)) return V10_NO(RAD_E_DTYPE);

    const long long R    = v10_geti_or(a, "R", 0);
    const long long NV   = v10_geti_or(a, "n_vocab", 0);
    const long long K    = v10_geti_or(a, "n_embd", 0);
    const long long voff = v10_geti_or(a, "vocab_off", 0);
    if (R < 1 || R > kRerankMaxR || NV < 1 || K < kGroup || (K % kGroup) != 0)
        return V10_NO(RAD_E_SHAPE);

    const long long xnel = v10_numel(X);
    if (xnel < K || (xnel % K) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M = xnel / K;
    if (M < 1 || M > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);

    long long xrows = 0, inrows = 0, idxrows = 0, valrows = 0, prrows = 0;
    const long long x_ld   = v10_rows_pitch(X, K, &xrows);
    const long long in_ld  = v10_rows_pitch(IN, R, &inrows);
    const long long idx_ld = v10_rows_pitch(IDX, R, &idxrows);
    const long long val_ld = v10_rows_pitch(VAL, R, &valrows);
    const long long pr_ld  = v10_has(PR) ? v10_rows_pitch(PR, R * 2, &prrows) : 0;
    if (x_ld < K || in_ld < R || idx_ld < R || val_ld < R) return V10_NO(RAD_E_STRIDE);
    if (xrows < M || inrows < M || idxrows < M || valrows < M) return V10_NO(RAD_E_SHAPE);
    if (v10_has(PR) && (pr_ld < R * 2 || prrows < M)) return V10_NO(RAD_E_SHAPE);
    if (!v10_contig(W)) return V10_NO(RAD_E_STRIDE);
    if (!v10_aligned(v10_p(W), 16)) return V10_NO(RAD_E_ALIGN);

    const long long w_stride = lm_i8_row_bytes(K);
    if (W->rank != 2 || W->shape[0] != NV || (W->shape[1] != K && W->shape[1] != w_stride))
        return V10_NO(RAD_E_SHAPE);
    const bool x_al16 = ((((uintptr_t)v10_p(X)) & 15u) == 0u) && ((x_ld & 7LL) == 0LL);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Xp   = (const uint16_t*)v10_p(X);
    const uint8_t*  Wp   = (const uint8_t*)v10_p(W);
    const int32_t*  INp  = (const int32_t*)v10_p(IN);
    int32_t*        IDXp = (int32_t*)v10_wp(IDX);
    float*          VALp = (float*)v10_wp(VAL);
    float*          PRp  = v10_has(PR) ? (float*)v10_wp(PR) : nullptr;

    if (x_al16) {
        logit_rerank_i8_kernel<true><<<dim3((unsigned)M), dim3(256u), 0, st>>>(
            Xp, Wp, INp, IDXp, VALp, PRp, (int)M, (int)R, (int)K, (int)(K / kGroup),
            voff, NV, (int)x_ld, w_stride, (int)in_ld, (int)idx_ld, (int)val_ld, (int)pr_ld);
    } else {
        logit_rerank_i8_kernel<false><<<dim3((unsigned)M), dim3(256u), 0, st>>>(
            Xp, Wp, INp, IDXp, VALp, PRp, (int)M, (int)R, (int)K, (int)(K / kGroup),
            voff, NV, (int)x_ld, w_stride, (int)in_ld, (int)idx_ld, (int)val_ld, (int)pr_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
