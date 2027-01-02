/* v10_had_quant_i8g.hip -- FWHT-128 + per-(row, 128/256) symmetric int8 activation quantisers
 * (standalone and fused with RMSNorm / gated MLP / gated attention) for Vega 10 (MI25, gfx900).
 *
 * Exported entry points (extern "C"):
 *   1. v10_rad_had_quant_act_i8g
 *   2. v10_rad_rmsnorm_had_quant_i8g
 *   3. v10_rad_gated_had_quant_i8g
 *   4. v10_rad_gate_had_quant_i8g
 *
 * Numeric & architectural contract:
 *   - Strictly wave64 (kWave = 64), thread counts 256 or 512, 0 VGPR spills, -ffp-contract=off.
 *   - Unnormalised FWHT-128 in FP32 via v10_fwht128_half32 (2 groups/wave64, zero cross-half
 *     shuffle) or v10_fwht128_wave64 (1 group/wave64 for n == 128).
 *   - Symmetric int8 RTNE clamped to [-127, 127], scale = (amax > 0) ? amax * (1/127) : 1.0f,
 *     written in plain row-major order (NOT step order).
 *   - Bit-identical to libr4d/r4d_quant_act_fp8.hip, libr4d/r4d_fused_quant.hip, and libref.
 */
#include "v10_common.h"
#include "v10_fwht.h"
#include "v10_args.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kGroup  = 128;
constexpr float    kTopI8  = 127.0f;
constexpr uint32_t kThr256 = 256;
constexpr uint32_t kThr512 = 512;

/* ================================================================== load / pack / store helpers */

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float v[4], bool align8) {
    if (align8) {
        const v10_u32x2 w = *(const __attribute__((address_space(1))) v10_u32x2*)p;
        v[0] = bf16w_lo(w.x);
        v[1] = bf16w_hi(w.x);
        v[2] = bf16w_lo(w.y);
        v[3] = bf16w_hi(w.y);
    } else {
        v[0] = bf16_to_f32((uint16_t)ldg_u16(p + 0));
        v[1] = bf16_to_f32((uint16_t)ldg_u16(p + 1));
        v[2] = bf16_to_f32((uint16_t)ldg_u16(p + 2));
        v[3] = bf16_to_f32((uint16_t)ldg_u16(p + 3));
    }
}

__device__ __forceinline__ void load_bf16x2(const uint16_t* p, float v[2], bool align4) {
    if (align4) {
        const uint32_t w = ldg_u32((const uint32_t*)p);
        v[0] = bf16w_lo(w);
        v[1] = bf16w_hi(w);
    } else {
        v[0] = bf16_to_f32((uint16_t)ldg_u16(p + 0));
        v[1] = bf16_to_f32((uint16_t)ldg_u16(p + 1));
    }
}

__device__ __forceinline__ uint32_t pack_i8x4_sym(float v0, float v1, float v2, float v3,
                                                  float inv) {
    const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v0 * inv);
    const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v1 * inv);
    const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v2 * inv);
    const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v3 * inv);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint16_t pack_i8x2_sym(float v0, float v1, float inv) {
    const uint16_t b0 = (uint16_t)(uint8_t)f32_to_i8_sym_rtne(v0 * inv);
    const uint16_t b1 = (uint16_t)(uint8_t)f32_to_i8_sym_rtne(v1 * inv);
    return (uint16_t)(b0 | (b1 << 8));
}

__device__ __forceinline__ void store_i8x4(uint8_t* dst, uint32_t pk, bool align4) {
    if (align4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)(pk & 0xffu);
        dst[1] = (uint8_t)((pk >> 8) & 0xffu);
        dst[2] = (uint8_t)((pk >> 16) & 0xffu);
        dst[3] = (uint8_t)((pk >> 24) & 0xffu);
    }
}

__device__ __forceinline__ void store_i8x2(uint8_t* dst, uint16_t pk, bool align2) {
    if (align2) {
        *(uint16_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)(pk & 0xffu);
        dst[1] = (uint8_t)((pk >> 8) & 0xffu);
    }
}

/* Rotate 128 elements held across a 32-lane half-wave (4 values/lane) and write row-major i8 + scale. */
__device__ __forceinline__ void had_quant_group_half32(
    float v[4], uint8_t* __restrict__ qr, float* __restrict__ sr,
    uint32_t grp, uint32_t hlane, bool q_align4) {
    v10_fwht128_half32(v, (int)hlane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = v10_xor_max<32>(m);
    const float sc = (m > 0.0f) ? m * (1.0f / kTopI8) : 1.0f;
    if (hlane == 0u) sr[grp] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = pack_i8x4_sym(v[0], v[1], v[2], v[3], inv);
    store_i8x4(qr + grp * kGroup + hlane * 4u, pk, q_align4);
}

/* Rotate 128 elements held across a full wave64 (2 values/lane) and write row-major i8 + scale. */
__device__ __forceinline__ void had_quant_group_wave64(
    float v[2], uint8_t* __restrict__ qr, float* __restrict__ sr,
    uint32_t grp, uint32_t lane, bool q_align2) {
    v10_fwht128_wave64(v, (int)lane);
    float m = fmaxf(fabsf(v[0]), fabsf(v[1]));
    m = wave_max(m);
    const float sc = (m > 0.0f) ? m * (1.0f / kTopI8) : 1.0f;
    if (lane == 0u) sr[grp] = sc;
    const float inv = 1.0f / sc;
    const uint16_t pk = pack_i8x2_sym(v[0], v[1], inv);
    store_i8x2(qr + grp * kGroup + lane * 2u, pk, q_align2);
}

/* Rotate 256 elements held across a full wave64 as two independent 128-wide FWHT half-waves
 * sharing one per-256 scale (IQ8R group=256): half 0 holds cols [0..127], half 1 holds [128..255]. */
__device__ __forceinline__ void had_quant_group256_wave64(
    float v[4], uint8_t* __restrict__ qr, float* __restrict__ sr,
    uint32_t grp256, uint32_t lane, bool q_align4) {
    const uint32_t half  = (lane >> 5) & 1u;
    const uint32_t hlane = lane & 31u;
    v10_fwht128_half32(v, (int)hlane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = (m > 0.0f) ? m * (1.0f / kTopI8) : 1.0f;
    if (lane == 0u) sr[grp256] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = pack_i8x4_sym(v[0], v[1], v[2], v[3], inv);
    store_i8x4(qr + grp256 * (2u * kGroup) + half * kGroup + hlane * 4u, pk, q_align4);
}

/* ================================================================== 1. had_quant_act_i8g */

/* K == 128 (ngrp == 1): 4 wave64s per block, 1 row per wave64. */
__global__ __launch_bounds__(kThr256) void had_quant_act_i8g_g1_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld, int x_align4, int q_align2) {
    const uint32_t wave = threadIdx.x / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row  = blockIdx.x * (kThr256 / kWave) + wave;
    if (row >= M) return;

    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    float v[2];
    load_bf16x2(xr + lane * 2u, v, x_align4 != 0);
    had_quant_group_wave64(v, qr, sr, 0u, lane, q_align2 != 0);
}

/* K == 256 (nkb128 == 2): 4 wave64s per block, 1 row per wave64 (2 half-waves). */
template <uint32_t GROUP>
__global__ __launch_bounds__(kThr256) void had_quant_act_i8g_g2_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld, int x_align8, int q_align4) {
    static_assert(GROUP == 128u || GROUP == 256u, "GROUP must be 128 or 256");
    const uint32_t wave  = threadIdx.x / kWave;
    const uint32_t lane  = threadIdx.x & (kWave - 1u);
    const uint32_t half  = (lane >> 5) & 1u;
    const uint32_t hlane = lane & 31u;
    const uint32_t row   = blockIdx.x * (kThr256 / kWave) + wave;
    if (row >= M) return;

    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    float v[4];
    load_bf16x4(xr + half * kGroup + hlane * 4u, v, x_align8 != 0);
    if constexpr (GROUP == 256u)
        had_quant_group256_wave64(v, qr, sr, 0u, lane, q_align4 != 0);
    else
        had_quant_group_half32(v, qr, sr, half, hlane, q_align4 != 0);
}

/* K >= 384 (nkb128 >= 3, even when GROUP == 256): 1 block per row, 2 half-waves per wave64. */
template <uint32_t THR, uint32_t GROUP>
__global__ __launch_bounds__(THR) void had_quant_act_i8g_wide_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t ngrp, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld, int x_align8, int q_align4) {
    static_assert(GROUP == 128u || GROUP == 256u, "GROUP must be 128 or 256");
    const uint32_t row   = blockIdx.x;
    const uint32_t lane  = threadIdx.x & (kWave - 1u);
    const uint32_t hwave = threadIdx.x >> 5;
    const uint32_t hlane = threadIdx.x & 31u;
    constexpr uint32_t kHalves = THR >> 5;

    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    for (uint32_t g = hwave; g < ngrp; g += kHalves) {
        float v[4];
        load_bf16x4(xr + g * kGroup + hlane * 4u, v, x_align8 != 0);
        if constexpr (GROUP == 256u)
            had_quant_group256_wave64(v, qr, sr, g >> 1, lane, q_align4 != 0);
        else
            had_quant_group_half32(v, qr, sr, g, hlane, q_align4 != 0);
    }
}

/* ================================================================== 2. rmsnorm_had_quant_i8g */

/* Note: x, res, and y intentionally omit __restrict__ so aliasing (out_bf16 == x or
 * out_bf16 == res) is strictly well-defined across the pass-1/pass-2 barrier. */
template <bool WF32, bool RES, uint32_t THR, uint32_t GROUP>
__global__ __launch_bounds__(THR) void rmsnorm_had_quant_i8g_kernel(
    const uint16_t* x, uint16_t* res, const void* __restrict__ w,
    uint16_t* y, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t n, uint32_t ngrp, float eps, float wadd,
    uint32_t x_ld, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int q_align4, int q_align2) {
    __shared__ float lds[THR / kWave];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    const uint16_t* xr = x + (size_t)row * x_ld;
    uint16_t*       rr = RES ? (res + (size_t)row * r_ld) : nullptr;
    const uint16_t* nr = RES ? rr : xr;
    uint16_t*       yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;
    float*    __restrict__ sr = s + (size_t)row * s_ld;

    /* Fast single-read register-cached path for standard hidden sizes (ngrp in 2..4*kHalves,
     * i.e. n <= 8192 for THR=512, 8B-aligned x & res): vectorizes pass 1 into 64-bit uint2 loads
     * and keeps the BF16 post-residual values in <=8 VGPRs so pass 2 has ZERO global nr re-reads! */
    constexpr uint32_t kHalves = THR >> 5;
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    const bool fast_vec = (ngrp >= 2u) && (ngrp <= 4u * kHalves) &&
        ((((uintptr_t)xr) & 7u) == 0u) && (!RES || (((uintptr_t)rr) & 7u) == 0u) &&
        (WF32 ? ((((uintptr_t)w) & 15u) == 0u) : ((((uintptr_t)w) & 7u) == 0u));

    if (fast_vec) {
        uint2 hcache[4];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t gi = 0u; gi < 4u; ++gi) {
            const uint32_t g = hwave + gi * kHalves;
            if (g < ngrp) {
                const uint32_t c0 = g * kGroup + hlane * 4u;
                const uint2 xv = *(const uint2*)(xr + c0);
                uint2 hv;
                if constexpr (RES) {
                    const uint2 rv = *(const uint2*)(rr + c0);
                    const uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)(rv.x & 0xFFFFu)) + bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)));
                    const uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(rv.x >> 16))     + bf16_to_f32((uint16_t)(xv.x >> 16)));
                    const uint16_t h2 = f32_to_bf16(bf16_to_f32((uint16_t)(rv.y & 0xFFFFu)) + bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)));
                    const uint16_t h3 = f32_to_bf16(bf16_to_f32((uint16_t)(rv.y >> 16))     + bf16_to_f32((uint16_t)(xv.y >> 16)));
                    hv.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    hv.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
                    *(uint2*)(rr + c0) = hv;
                } else {
                    hv = xv;
                }
                hcache[gi] = hv;
                const float f0 = bf16_to_f32((uint16_t)(hv.x & 0xFFFFu));
                const float f1 = bf16_to_f32((uint16_t)(hv.x >> 16));
                const float f2 = bf16_to_f32((uint16_t)(hv.y & 0xFFFFu));
                const float f3 = bf16_to_f32((uint16_t)(hv.y >> 16));
                ss = __builtin_fmaf(f0, f0, ss);
                ss = __builtin_fmaf(f1, f1, ss);
                ss = __builtin_fmaf(f2, f2, ss);
                ss = __builtin_fmaf(f3, f3, ss);
            }
        }

        const float rs = rsqrtf(block_sum<THR>(ss, lds) / (float)n + eps);

#pragma unroll
        for (uint32_t gi = 0u; gi < 4u; ++gi) {
            const uint32_t g = hwave + gi * kHalves;
            if (g < ngrp) {
                const uint32_t c0 = g * kGroup + hlane * 4u;
                const uint2 hv = hcache[gi];
                const float x0 = bf16_to_f32((uint16_t)(hv.x & 0xFFFFu));
                const float x1 = bf16_to_f32((uint16_t)(hv.x >> 16));
                const float x2 = bf16_to_f32((uint16_t)(hv.y & 0xFFFFu));
                const float x3 = bf16_to_f32((uint16_t)(hv.y >> 16));
                float g0, g1, g2, g3;
                if constexpr (WF32) {
                    const float4 wv = *(const float4*)((const float*)w + c0);
                    g0 = wv.x; g1 = wv.y; g2 = wv.z; g3 = wv.w;
                } else {
                    const uint2 wv = *(const uint2*)((const uint16_t*)w + c0);
                    g0 = bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
                    g1 = bf16_to_f32((uint16_t)(wv.x >> 16));
                    g2 = bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
                    g3 = bf16_to_f32((uint16_t)(wv.y >> 16));
                }
                const uint16_t o0 = f32_to_bf16(x0 * rs * (g0 + wadd));
                const uint16_t o1 = f32_to_bf16(x1 * rs * (g1 + wadd));
                const uint16_t o2 = f32_to_bf16(x2 * rs * (g2 + wadd));
                const uint16_t o3 = f32_to_bf16(x3 * rs * (g3 + wadd));
                if (yr) {
                    yr[c0 + 0u] = o0; yr[c0 + 1u] = o1;
                    yr[c0 + 2u] = o2; yr[c0 + 3u] = o3;
                }
                float v[4] = { bf16_to_f32(o0), bf16_to_f32(o1), bf16_to_f32(o2), bf16_to_f32(o3) };
                if constexpr (GROUP == 256u)
                    had_quant_group256_wave64(v, qr, sr, g >> 1, tid & (kWave - 1u), q_align4 != 0);
                else
                    had_quant_group_half32(v, qr, sr, g, hlane, q_align4 != 0);
            }
        }
        return;
    }

    /* Generic fallback: arbitrary alignment / ngrp == 1 / n > 8192. */
    float ss = 0.0f;
    for (uint32_t i = tid; i < n; i += THR) {
        float v;
        if constexpr (RES) {
            const uint16_t h = f32_to_bf16(bf16_to_f32(rr[i]) + bf16_to_f32(xr[i]));
            rr[i] = h;
            v = bf16_to_f32(h);
        } else {
            v = bf16_to_f32(xr[i]);
        }
        ss += v * v;
    }

    const float rs = rsqrtf(block_sum<THR>(ss, lds) / (float)n + eps);

    if constexpr (GROUP == 128u) {
        if (ngrp == 1u) {
            if ((tid >> 6) == 0u) {
                const uint32_t lane = tid & (kWave - 1u);
                const uint32_t c0   = lane * 2u;
                float v[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t c  = c0 + (uint32_t)j;
                    const float    gv = WF32 ? ldg_f32((const float*)w + c)
                                             : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + c));
                    const float    xv = bf16_to_f32(nr[c]);
                    const uint16_t h  = f32_to_bf16(xv * rs * (gv + wadd));
                    if (yr) yr[c] = h;
                    v[j] = bf16_to_f32(h);
                }
                had_quant_group_wave64(v, qr, sr, 0u, lane, q_align2 != 0);
            }
            return;
        }
    }

    for (uint32_t g = hwave; g < ngrp; g += kHalves) {
        const uint32_t c0 = g * kGroup + hlane * 4u;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c  = c0 + (uint32_t)j;
            const float    gv = WF32 ? ldg_f32((const float*)w + c)
                                     : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + c));
            const float    xv = bf16_to_f32(nr[c]);
            const uint16_t h  = f32_to_bf16(xv * rs * (gv + wadd));
            if (yr) yr[c] = h;
            v[j] = bf16_to_f32(h);
        }
        if constexpr (GROUP == 256u)
            had_quant_group256_wave64(v, qr, sr, g >> 1, tid & (kWave - 1u), q_align4 != 0);
        else
            had_quant_group_half32(v, qr, sr, g, hlane, q_align4 != 0);
    }
}

/* ================================================================== 3. gated_had_quant_i8g */

/* ACT: 0 = silu, 1 = sigmoid, 3 = gelu_tanh. Activation stays in FP32 before multiplying by up. */
template <int ACT>
__device__ __forceinline__ uint16_t gated_eval(uint16_t gb, uint16_t ub) {
    const float g = bf16_to_f32(gb);
    float a;
    if constexpr (ACT == 3) {
        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
        a = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
    } else {
        a = (ACT == 0) ? (g / (1.0f + expf(-g))) : (1.0f / (1.0f + expf(-g)));
    }
    return f32_to_bf16(a * bf16_to_f32(ub));
}

template <int ACT>
__global__ __launch_bounds__(kThr256) void gated_had_quant_i8g_g1_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t n, uint32_t gu_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int q_align2) {
    const uint32_t wave = threadIdx.x / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row  = blockIdx.x * (kThr256 / kWave) + wave;
    if (row >= M) return;

    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t*       __restrict__ yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    const uint32_t c0 = lane * 2u;
    float v[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t c = c0 + (uint32_t)j;
        const uint16_t h = gated_eval<ACT>((uint16_t)ldg_u16(gr + c),
                                           (uint16_t)ldg_u16(gr + n + c));
        if (yr) yr[c] = h;
        v[j] = bf16_to_f32(h);
    }
    had_quant_group_wave64(v, qr, sr, 0u, lane, q_align2 != 0);
}

template <int ACT, uint32_t GROUP>
__global__ __launch_bounds__(kThr256) void gated_had_quant_i8g_g2_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t n, uint32_t gu_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int q_align4) {
    static_assert(GROUP == 128u || GROUP == 256u, "GROUP must be 128 or 256");
    const uint32_t wave  = threadIdx.x / kWave;
    const uint32_t lane  = threadIdx.x & (kWave - 1u);
    const uint32_t half  = (lane >> 5) & 1u;
    const uint32_t hlane = lane & 31u;
    const uint32_t row   = blockIdx.x * (kThr256 / kWave) + wave;
    if (row >= M) return;

    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t*       __restrict__ yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    const uint32_t c0 = half * kGroup + hlane * 4u;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = c0 + (uint32_t)j;
        const uint16_t h = gated_eval<ACT>((uint16_t)ldg_u16(gr + c),
                                           (uint16_t)ldg_u16(gr + n + c));
        if (yr) yr[c] = h;
        v[j] = bf16_to_f32(h);
    }
    if constexpr (GROUP == 256u)
        had_quant_group256_wave64(v, qr, sr, 0u, lane, q_align4 != 0);
    else
        had_quant_group_half32(v, qr, sr, half, hlane, q_align4 != 0);
}

template <int ACT, uint32_t THR, uint32_t GROUP>
__global__ __launch_bounds__(THR) void gated_had_quant_i8g_wide_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t n, uint32_t ngrp, uint32_t gu_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int q_align4) {
    static_assert(GROUP == 128u || GROUP == 256u, "GROUP must be 128 or 256");
    const uint32_t row   = blockIdx.x;
    const uint32_t lane  = threadIdx.x & (kWave - 1u);
    const uint32_t hwave = threadIdx.x >> 5;
    const uint32_t hlane = threadIdx.x & 31u;
    constexpr uint32_t kHalves = THR >> 5;

    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t*       __restrict__ yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    for (uint32_t g = hwave; g < ngrp; g += kHalves) {
        const uint32_t c0 = g * kGroup + hlane * 4u;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c = c0 + (uint32_t)j;
            const uint16_t h = gated_eval<ACT>((uint16_t)ldg_u16(gr + c),
                                               (uint16_t)ldg_u16(gr + n + c));
            if (yr) yr[c] = h;
            v[j] = bf16_to_f32(h);
        }
        if constexpr (GROUP == 256u)
            had_quant_group256_wave64(v, qr, sr, g >> 1, lane, q_align4 != 0);
        else
            had_quant_group_half32(v, qr, sr, g, hlane, q_align4 != 0);
    }
}

/* ================================================================== 4. gate_had_quant_i8g */

/* ACT: 0 = silu, 1 = sigmoid, 2 = none.
 * CRITICAL: when ACT != 2, the activation IS rounded to bf16 before multiplying x, matching the
 * unfused (sigmoid/silu -> bf16 buffer -> mul) reference and libr4d/r4d_fused_quant.hip:384-392. */
template <int ACT>
__device__ __forceinline__ uint16_t gate_eval(uint16_t gb, uint16_t xb) {
    if constexpr (ACT == 2) {
        return f32_to_bf16(bf16_to_f32(gb) * bf16_to_f32(xb));
    } else {
        const float    gv = bf16_to_f32(gb);
        const uint16_t ab = f32_to_bf16(ACT == 0 ? (gv / (1.0f + expf(-gv)))
                                                 : (1.0f / (1.0f + expf(-gv))));
        return f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xb));
    }
}

/* Note: x and y omit __restrict__ because out_bf16 may alias x in place. */
template <int ACT>
__global__ __launch_bounds__(kThr256) void gate_had_quant_i8g_g1_kernel(
    const uint16_t* __restrict__ g, const uint16_t* x, uint16_t* y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t g_ld, uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int q_align2) {
    const uint32_t wave = threadIdx.x / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row  = blockIdx.x * (kThr256 / kWave) + wave;
    if (row >= M) return;

    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    const uint16_t*              xr = x + (size_t)row * x_ld;
    uint16_t*                    yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    const uint32_t c0 = lane * 2u;
    float v[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t c  = c0 + (uint32_t)j;
        const uint16_t gb = (uint16_t)ldg_u16(gr + c);
        const uint16_t xb = xr[c];
        const uint16_t h  = gate_eval<ACT>(gb, xb);
        if (yr) yr[c] = h;
        v[j] = bf16_to_f32(h);
    }
    had_quant_group_wave64(v, qr, sr, 0u, lane, q_align2 != 0);
}

template <int ACT, uint32_t GROUP>
__global__ __launch_bounds__(kThr256) void gate_had_quant_i8g_g2_kernel(
    const uint16_t* __restrict__ g, const uint16_t* x, uint16_t* y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t g_ld, uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int q_align4) {
    static_assert(GROUP == 128u || GROUP == 256u, "GROUP must be 128 or 256");
    const uint32_t wave  = threadIdx.x / kWave;
    const uint32_t lane  = threadIdx.x & (kWave - 1u);
    const uint32_t half  = (lane >> 5) & 1u;
    const uint32_t hlane = lane & 31u;
    const uint32_t row   = blockIdx.x * (kThr256 / kWave) + wave;
    if (row >= M) return;

    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    const uint16_t*              xr = x + (size_t)row * x_ld;
    uint16_t*                    yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    const uint32_t c0 = half * kGroup + hlane * 4u;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c  = c0 + (uint32_t)j;
        const uint16_t gb = (uint16_t)ldg_u16(gr + c);
        const uint16_t xb = xr[c];
        const uint16_t h  = gate_eval<ACT>(gb, xb);
        if (yr) yr[c] = h;
        v[j] = bf16_to_f32(h);
    }
    if constexpr (GROUP == 256u)
        had_quant_group256_wave64(v, qr, sr, 0u, lane, q_align4 != 0);
    else
        had_quant_group_half32(v, qr, sr, half, hlane, q_align4 != 0);
}

template <int ACT, uint32_t THR, uint32_t GROUP>
__global__ __launch_bounds__(THR) void gate_had_quant_i8g_wide_kernel(
    const uint16_t* __restrict__ g, const uint16_t* x, uint16_t* y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t ngrp, uint32_t g_ld, uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int q_align4) {
    static_assert(GROUP == 128u || GROUP == 256u, "GROUP must be 128 or 256");
    const uint32_t row   = blockIdx.x;
    const uint32_t lane  = threadIdx.x & (kWave - 1u);
    const uint32_t hwave = threadIdx.x >> 5;
    const uint32_t hlane = threadIdx.x & 31u;
    constexpr uint32_t kHalves = THR >> 5;

    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    const uint16_t*              xr = x + (size_t)row * x_ld;
    uint16_t*                    yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*        __restrict__ qr = q + (size_t)row * q_ld;
    float*          __restrict__ sr = s + (size_t)row * s_ld;

    for (uint32_t grp = hwave; grp < ngrp; grp += kHalves) {
        const uint32_t c0 = grp * kGroup + hlane * 4u;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c  = c0 + (uint32_t)j;
            const uint16_t gb = (uint16_t)ldg_u16(gr + c);
            const uint16_t xb = xr[c];
            const uint16_t h  = gate_eval<ACT>(gb, xb);
            if (yr) yr[c] = h;
            v[j] = bf16_to_f32(h);
        }
        if constexpr (GROUP == 256u)
            had_quant_group256_wave64(v, qr, sr, grp >> 1, lane, q_align4 != 0);
        else
            had_quant_group_half32(v, qr, sr, grp, hlane, q_align4 != 0);
    }
}

/* ================================================================== host arg helpers */

static int parse_act_mode(const RadArgs* a, int dflt, bool allow_none,
                          bool allow_gelu_tanh = false) {
    const char* act = v10_gets(a, "act");
    if (!act) {
        const int m = (int)v10_geti_or(a, "mode", dflt);
        if (m == 0 || m == 1) return m;
        if (allow_none && m == 2) return m;
        return -1;
    }
    if (std::strcmp(act, "silu") == 0) return 0;
    if (std::strcmp(act, "sigmoid") == 0) return 1;
    if (allow_none && std::strcmp(act, "none") == 0) return 2;
    if (allow_gelu_tanh && std::strcmp(act, "gelu_tanh") == 0) return 3;
    return -1;
}

/* Row pitch between consecutive `width`-wide rows, matching libr4d/r4d_fused_quant.hip:tq_pitch.
 * Supports rank-3 column views of interleaved [T, n_head, 2*head_dim] projections as well as
 * contiguous flattened [T, n_head * head_dim] buffers. */
static long long tq_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return v10_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i) {
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    }
    return t->stride[t->rank - 2];
}

}  /* namespace */

/* ================================================================== exported C ABI */

/* ------------------------------------------------------------------ 1. had_quant_act_i8g */
extern "C" int v10_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* x  = v10_opt(a, 0);
    const RadTensor* q  = v10_opt(a, 1);
    const RadTensor* sc = v10_opt(a, 2);
    if (!x || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (!v10_is_bf16(x) || !v10_is_i8(q) || !v10_is_f32(sc)) return V10_NO(RAD_E_DTYPE);
    if (x->rank < 2 || q->rank != 2 || sc->rank != 2) return V10_NO(RAD_E_SHAPE);

    const long long M = x->shape[0];
    const long long nel = v10_numel(x);
    if (M <= 0 || M > 0x7fffffffLL || nel <= 0 || (nel % M) != 0) return V10_NO(RAD_E_SHAPE);
    const long long K = nel / M;
    if (K <= 0 || K > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);

    const long long grp = v10_geti_or(a, "group", V10_ACT_GROUP);
    if ((grp != V10_ACT_GROUP && grp != 2 * V10_ACT_GROUP) || (K % grp) != 0)
        return V10_NO(RAD_E_SHAPE);
    const long long nkb = K / V10_ACT_GROUP;
    const long long nsc = K / grp;

    if (q->shape[0] != M || q->shape[1] != K) return V10_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nsc) return V10_NO(RAD_E_SHAPE);

    const long long xp = v10_row_pitch(x);
    const long long qp = v10_row_pitch(q);
    const long long sp = v10_row_pitch(sc);
    if (xp < 0 || qp < 0 || sp < 0) return V10_NO(RAD_E_STRIDE);

    const int x_align8 = (v10_aligned(x->data, 8) && ((xp & 3) == 0)) ? 1 : 0;
    const int x_align4 = (v10_aligned(x->data, 4) && ((xp & 1) == 0)) ? 1 : 0;
    const int q_align4 = (v10_aligned(q->data, 4) && ((qp & 3) == 0)) ? 1 : 0;
    const int q_align2 = (v10_aligned(q->data, 2) && ((qp & 1) == 0)) ? 1 : 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define V10_HQ_ACT_LAUNCH(G)                                                                     \
    do {                                                                                         \
        if (nkb == 2) {                                                                          \
            const uint32_t nb = ((uint32_t)M + (kThr256 / kWave) - 1u) / (kThr256 / kWave);      \
            hipLaunchKernelGGL((had_quant_act_i8g_g2_kernel<G>), dim3(nb), dim3(kThr256), 0, st, \
                               (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,    \
                               (uint32_t)M, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp,            \
                               x_align8, q_align4);                                              \
        } else if (nkb < 16) {                                                                   \
            hipLaunchKernelGGL((had_quant_act_i8g_wide_kernel<kThr256, G>), dim3((uint32_t)M),   \
                               dim3(kThr256), 0, st, (const uint16_t*)x->data, (uint8_t*)q->data,\
                               (float*)sc->data, (uint32_t)nkb, (uint32_t)xp, (uint32_t)qp,      \
                               (uint32_t)sp, x_align8, q_align4);                                \
        } else {                                                                                 \
            hipLaunchKernelGGL((had_quant_act_i8g_wide_kernel<kThr512, G>), dim3((uint32_t)M),   \
                               dim3(kThr512), 0, st, (const uint16_t*)x->data, (uint8_t*)q->data,\
                               (float*)sc->data, (uint32_t)nkb, (uint32_t)xp, (uint32_t)qp,      \
                               (uint32_t)sp, x_align8, q_align4);                                \
        }                                                                                        \
    } while (0)

    if (nkb == 1) {
        const uint32_t nb = ((uint32_t)M + (kThr256 / kWave) - 1u) / (kThr256 / kWave);
        hipLaunchKernelGGL(had_quant_act_i8g_g1_kernel, dim3(nb), dim3(kThr256), 0, st,
                           (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                           (uint32_t)M, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp,
                           x_align4, q_align2);
    } else if (grp == 256) {
        V10_HQ_ACT_LAUNCH(256u);
    } else {
        V10_HQ_ACT_LAUNCH(128u);
    }
#undef V10_HQ_ACT_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ 2. rmsnorm_had_quant_i8g */
extern "C" int v10_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* x  = v10_opt(a, 0);
    const RadTensor* rs = v10_opt(a, 1);
    const RadTensor* w  = v10_opt(a, 2);
    const RadTensor* q  = v10_opt(a, 3);
    const RadTensor* sc = v10_opt(a, 4);
    const RadTensor* y  = v10_opt(a, 5);
    if (!x || !w || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (const char* dt = v10_gets(a, "dtype")) {
        if (std::strcmp(dt, "bf16") != 0) return V10_NO(RAD_E_DTYPE);
    }
    if (!v10_is_bf16(x) || !v10_is_i8(q) || !v10_is_f32(sc)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(w) && !v10_is_bf16(w)) return V10_NO(RAD_E_DTYPE);
    if (rs && !v10_is_bf16(rs)) return V10_NO(RAD_E_DTYPE);
    if (y && !v10_is_bf16(y)) return V10_NO(RAD_E_DTYPE);

    if (!v10_contig(w)) return V10_NO(RAD_E_STRIDE);
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return V10_NO(RAD_E_SHAPE);
    if (rs && rs->rank != 2) return V10_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return V10_NO(RAD_E_SHAPE);

    const long long M = x->shape[0];
    const long long n = x->shape[1];
    if (M <= 0 || M > 0x7fffffffLL || n <= 0 || n > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);

    const long long grp = v10_geti_or(a, "group", V10_ACT_GROUP);
    if ((grp != V10_ACT_GROUP && grp != 2 * V10_ACT_GROUP) || (n % grp) != 0)
        return V10_NO(RAD_E_SHAPE);
    const long long nkb = n / V10_ACT_GROUP;
    const long long nsc = n / grp;

    if (v10_numel(w) != n) return V10_NO(RAD_E_SHAPE);
    if (q->shape[0] != M || q->shape[1] != n) return V10_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nsc) return V10_NO(RAD_E_SHAPE);
    if (rs && (rs->shape[0] != M || rs->shape[1] != n)) return V10_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != n)) return V10_NO(RAD_E_SHAPE);

    const long long xp = v10_row_pitch(x);
    const long long qp = v10_row_pitch(q);
    const long long sp = v10_row_pitch(sc);
    const long long rp = rs ? v10_row_pitch(rs) : 0;
    const long long yp = y ? v10_row_pitch(y) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || rp < 0 || yp < 0) return V10_NO(RAD_E_STRIDE);

    const float eps  = (float)v10_getf(a, "eps", 1e-6);
    const float wadd = (float)v10_getf(a, "wadd", 0.0);
    const bool  wf32 = v10_is_f32(w) != 0;
    const bool  hasr = rs != nullptr;
    const int   q_align4 = (v10_aligned(q->data, 4) && ((qp & 3) == 0)) ? 1 : 0;
    const int   q_align2 = (v10_aligned(q->data, 2) && ((qp & 1) == 0)) ? 1 : 0;
    const bool  wide = nkb >= 16;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define V10_RMS_HQ_LAUNCH(WF, RS, T, G)                                                          \
    hipLaunchKernelGGL((rmsnorm_had_quant_i8g_kernel<WF, RS, T, G>), dim3((uint32_t)M), dim3(T), \
                       0, st, (const uint16_t*)x->data, rs ? (uint16_t*)rs->data : nullptr,      \
                       w->data, y ? (uint16_t*)y->data : nullptr, (uint8_t*)q->data,             \
                       (float*)sc->data, (uint32_t)n, (uint32_t)nkb, eps, wadd,                  \
                       (uint32_t)xp, (uint32_t)rp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp,     \
                       q_align4, q_align2)
#define V10_RMS_HQ_TG(WF, RS, G)                                                                 \
    do {                                                                                         \
        if (wide) V10_RMS_HQ_LAUNCH(WF, RS, kThr512, G);                                         \
        else      V10_RMS_HQ_LAUNCH(WF, RS, kThr256, G);                                         \
    } while (0)
#define V10_RMS_HQ_T(WF, RS)                                                                     \
    do {                                                                                         \
        if (grp == 256) V10_RMS_HQ_TG(WF, RS, 256u);                                             \
        else            V10_RMS_HQ_TG(WF, RS, 128u);                                             \
    } while (0)
    if (wf32) {
        if (hasr) V10_RMS_HQ_T(true, true);
        else      V10_RMS_HQ_T(true, false);
    } else {
        if (hasr) V10_RMS_HQ_T(false, true);
        else      V10_RMS_HQ_T(false, false);
    }
#undef V10_RMS_HQ_T
#undef V10_RMS_HQ_TG
#undef V10_RMS_HQ_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ 3. gated_had_quant_i8g */
extern "C" int v10_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    if (v10_getf(a, "gate_cap", 0.0) != 0.0 || v10_getf(a, "up_cap", 0.0) != 0.0)
        return V10_NO(RAD_E_UNSUPPORTED);
    const RadTensor* gu = v10_opt(a, 0);
    const RadTensor* q  = v10_opt(a, 1);
    const RadTensor* sc = v10_opt(a, 2);
    const RadTensor* y  = v10_opt(a, 3);
    if (!gu || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (!v10_is_bf16(gu) || !v10_is_i8(q) || !v10_is_f32(sc)) return V10_NO(RAD_E_DTYPE);
    if (y && !v10_is_bf16(y)) return V10_NO(RAD_E_DTYPE);

    if (gu->rank != 2 || q->rank != 2 || sc->rank != 2) return V10_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return V10_NO(RAD_E_SHAPE);

    const long long M = gu->shape[0];
    const long long n = q->shape[1];
    if (M <= 0 || M > 0x7fffffffLL || n <= 0 || n > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);

    const long long grp = v10_geti_or(a, "group", V10_ACT_GROUP);
    if ((grp != V10_ACT_GROUP && grp != 2 * V10_ACT_GROUP) || (n % grp) != 0)
        return V10_NO(RAD_E_SHAPE);
    const long long nkb = n / V10_ACT_GROUP;
    const long long nsc = n / grp;

    if (gu->shape[1] != 2 * n || q->shape[0] != M) return V10_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nsc) return V10_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != n)) return V10_NO(RAD_E_SHAPE);

    const long long gp = v10_row_pitch(gu);
    const long long qp = v10_row_pitch(q);
    const long long sp = v10_row_pitch(sc);
    const long long yp = y ? v10_row_pitch(y) : 0;
    if (gp < 0 || qp < 0 || sp < 0 || yp < 0) return V10_NO(RAD_E_STRIDE);

    const int mode = parse_act_mode(a, 0 /* silu */, false, true);
    if (mode < 0) return V10_NO(RAD_E_UNSUPPORTED);

    const int q_align4 = (v10_aligned(q->data, 4) && ((qp & 3) == 0)) ? 1 : 0;
    const int q_align2 = (v10_aligned(q->data, 2) && ((qp & 1) == 0)) ? 1 : 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define V10_GATED_LAUNCH_G(ACT, G)                                                               \
    do {                                                                                         \
        if (nkb == 2) {                                                                          \
            const uint32_t nb = ((uint32_t)M + (kThr256 / kWave) - 1u) / (kThr256 / kWave);      \
            hipLaunchKernelGGL((gated_had_quant_i8g_g2_kernel<ACT, G>), dim3(nb), dim3(kThr256), \
                               0, st, (const uint16_t*)gu->data,                                 \
                               y ? (uint16_t*)y->data : nullptr, (uint8_t*)q->data,              \
                               (float*)sc->data, (uint32_t)M, (uint32_t)n, (uint32_t)gp,         \
                               (uint32_t)yp, (uint32_t)qp, (uint32_t)sp, q_align4);              \
        } else if (nkb < 16) {                                                                   \
            hipLaunchKernelGGL((gated_had_quant_i8g_wide_kernel<ACT, kThr256, G>),               \
                               dim3((uint32_t)M), dim3(kThr256), 0, st,                          \
                               (const uint16_t*)gu->data, y ? (uint16_t*)y->data : nullptr,      \
                               (uint8_t*)q->data, (float*)sc->data, (uint32_t)n, (uint32_t)nkb,  \
                               (uint32_t)gp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp,           \
                               q_align4);                                                        \
        } else {                                                                                 \
            hipLaunchKernelGGL((gated_had_quant_i8g_wide_kernel<ACT, kThr512, G>),               \
                               dim3((uint32_t)M), dim3(kThr512), 0, st,                          \
                               (const uint16_t*)gu->data, y ? (uint16_t*)y->data : nullptr,      \
                               (uint8_t*)q->data, (float*)sc->data, (uint32_t)n, (uint32_t)nkb,  \
                               (uint32_t)gp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp,           \
                               q_align4);                                                        \
        }                                                                                        \
    } while (0)
#define V10_GATED_LAUNCH(ACT)                                                                    \
    do {                                                                                         \
        if (nkb == 1) {                                                                          \
            const uint32_t nb = ((uint32_t)M + (kThr256 / kWave) - 1u) / (kThr256 / kWave);      \
            hipLaunchKernelGGL(gated_had_quant_i8g_g1_kernel<ACT>, dim3(nb), dim3(kThr256), 0,   \
                               st, (const uint16_t*)gu->data,                                    \
                               y ? (uint16_t*)y->data : nullptr, (uint8_t*)q->data,              \
                               (float*)sc->data, (uint32_t)M, (uint32_t)n, (uint32_t)gp,         \
                               (uint32_t)yp, (uint32_t)qp, (uint32_t)sp, q_align2);              \
        } else if (grp == 256) {                                                                 \
            V10_GATED_LAUNCH_G(ACT, 256u);                                                       \
        } else {                                                                                 \
            V10_GATED_LAUNCH_G(ACT, 128u);                                                       \
        }                                                                                        \
    } while (0)
    if (mode == 0)      V10_GATED_LAUNCH(0);
    else if (mode == 1) V10_GATED_LAUNCH(1);
    else                V10_GATED_LAUNCH(3);
#undef V10_GATED_LAUNCH
#undef V10_GATED_LAUNCH_G
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ 4. gate_had_quant_i8g */
extern "C" int v10_rad_gate_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    if (v10_geti_or(a, "x_groups", 1) != 1) return V10_NO(RAD_E_UNSUPPORTED);
    const RadTensor* g  = v10_opt(a, 0);
    const RadTensor* x  = v10_opt(a, 1);
    const RadTensor* q  = v10_opt(a, 2);
    const RadTensor* sc = v10_opt(a, 3);
    const RadTensor* y  = v10_opt(a, 4);
    if (!g || !x || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (!v10_is_bf16(g) || !v10_is_bf16(x) || !v10_is_i8(q) || !v10_is_f32(sc))
        return V10_NO(RAD_E_DTYPE);
    if (y && !v10_is_bf16(y)) return V10_NO(RAD_E_DTYPE);

    const long long K = v10_geti_or(a, "n", x->rank >= 1 ? x->shape[x->rank - 1] : 0);
    const long long grp = v10_geti_or(a, "group", V10_ACT_GROUP);
    if (grp != V10_ACT_GROUP && grp != 2 * V10_ACT_GROUP) return V10_NO(RAD_E_SHAPE);
    if (K <= 0 || K > 0x7fffffffLL || (K % grp) != 0) return V10_NO(RAD_E_SHAPE);

    const long long xnel = v10_numel(x);
    if (xnel <= 0 || (xnel % K) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M = xnel / K;
    if (M <= 0 || M > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);

    const long long nkb = K / V10_ACT_GROUP;
    const long long nsc = K / grp;
    if (v10_numel(g) < M * K || v10_numel(q) < M * K || v10_numel(sc) < M * nsc)
        return V10_NO(RAD_E_SHAPE);
    if (y && v10_numel(y) < M * K) return V10_NO(RAD_E_SHAPE);

    const long long gp = tq_pitch(g, K);
    const long long xp = tq_pitch(x, K);
    const long long qp = tq_pitch(q, K);
    const long long sp = tq_pitch(sc, nsc);
    const long long yp = y ? tq_pitch(y, K) : 0;
    if (gp < 0 || xp < 0 || qp < 0 || sp < 0 || yp < 0) return V10_NO(RAD_E_STRIDE);

    const int mode = parse_act_mode(a, 1 /* sigmoid */, true);
    if (mode < 0) return V10_NO(RAD_E_UNSUPPORTED);

    const int q_align4 = (v10_aligned(q->data, 4) && ((qp & 3) == 0)) ? 1 : 0;
    const int q_align2 = (v10_aligned(q->data, 2) && ((qp & 1) == 0)) ? 1 : 0;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define V10_GATE_LAUNCH_G(ACT, G)                                                                \
    do {                                                                                         \
        if (nkb == 2) {                                                                          \
            const uint32_t nb = ((uint32_t)M + (kThr256 / kWave) - 1u) / (kThr256 / kWave);      \
            hipLaunchKernelGGL((gate_had_quant_i8g_g2_kernel<ACT, G>), dim3(nb), dim3(kThr256),  \
                               0, st, (const uint16_t*)g->data, (const uint16_t*)x->data,        \
                               y ? (uint16_t*)y->data : nullptr, (uint8_t*)q->data,              \
                               (float*)sc->data, (uint32_t)M, (uint32_t)gp, (uint32_t)xp,        \
                               (uint32_t)yp, (uint32_t)qp, (uint32_t)sp, q_align4);              \
        } else if (nkb < 16) {                                                                   \
            hipLaunchKernelGGL((gate_had_quant_i8g_wide_kernel<ACT, kThr256, G>),                \
                               dim3((uint32_t)M), dim3(kThr256), 0, st,                          \
                               (const uint16_t*)g->data, (const uint16_t*)x->data,               \
                               y ? (uint16_t*)y->data : nullptr, (uint8_t*)q->data,              \
                               (float*)sc->data, (uint32_t)nkb, (uint32_t)gp, (uint32_t)xp,      \
                               (uint32_t)yp, (uint32_t)qp, (uint32_t)sp, q_align4);              \
        } else {                                                                                 \
            hipLaunchKernelGGL((gate_had_quant_i8g_wide_kernel<ACT, kThr512, G>),                \
                               dim3((uint32_t)M), dim3(kThr512), 0, st,                          \
                               (const uint16_t*)g->data, (const uint16_t*)x->data,               \
                               y ? (uint16_t*)y->data : nullptr, (uint8_t*)q->data,              \
                               (float*)sc->data, (uint32_t)nkb, (uint32_t)gp, (uint32_t)xp,      \
                               (uint32_t)yp, (uint32_t)qp, (uint32_t)sp, q_align4);              \
        }                                                                                        \
    } while (0)
#define V10_GATE_LAUNCH(ACT)                                                                     \
    do {                                                                                         \
        if (nkb == 1) {                                                                          \
            const uint32_t nb = ((uint32_t)M + (kThr256 / kWave) - 1u) / (kThr256 / kWave);      \
            hipLaunchKernelGGL(gate_had_quant_i8g_g1_kernel<ACT>, dim3(nb), dim3(kThr256), 0,    \
                               st, (const uint16_t*)g->data, (const uint16_t*)x->data,           \
                               y ? (uint16_t*)y->data : nullptr, (uint8_t*)q->data,              \
                               (float*)sc->data, (uint32_t)M, (uint32_t)gp, (uint32_t)xp,        \
                               (uint32_t)yp, (uint32_t)qp, (uint32_t)sp, q_align2);              \
        } else if (grp == 256) {                                                                 \
            V10_GATE_LAUNCH_G(ACT, 256u);                                                        \
        } else {                                                                                 \
            V10_GATE_LAUNCH_G(ACT, 128u);                                                        \
        }                                                                                        \
    } while (0)
    if (mode == 0)      V10_GATE_LAUNCH(0);
    else if (mode == 1) V10_GATE_LAUNCH(1);
    else                V10_GATE_LAUNCH(2);
#undef V10_GATE_LAUNCH
#undef V10_GATE_LAUNCH_G
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
