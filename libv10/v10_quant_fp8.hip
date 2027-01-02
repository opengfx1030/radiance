/* v10_quant_fp8.hip -- wave64 block-scaled FP8 (E4M3) activation quantisers
 * (standalone and fused with RMSNorm / gated MLP / gated attention) for Vega 10 (MI25, gfx900).
 *
 * Exported entry points (extern "C"):
 *   1. v10_rad_quant_act_fp8      (group in {32, 128}, dtype in {bf16, f16, f32}, ue8m0 in {0, 1})
 *   2. v10_rad_rmsnorm_quant_fp8  (group = 128, dtype = bf16, opt residual / out_bf16, wadd)
 *   3. v10_rad_gated_quant_fp8    (group = 128, dtype = bf16, silu / sigmoid, opt out_bf16)
 *   4. v10_rad_gate_quant_fp8     (group = 128, dtype = bf16, sigmoid / silu, opt out_bf16)
 *
 * Numeric & architectural contract:
 *   - Strictly wave64 (kWave = 64), 0 VGPR spills, -ffp-contract=off.
 *   - Exact E4M3 RTNE rounding (matching abi/rad_plugin.h rad_f32_to_fp8e4m3 bit-for-bit,
 *     including subnormals, ties-to-even, and clamping to +/-448.0f).
 *   - Scale = (amax > 0) ? (ue8m0 ? ue8m0_ceil(amax / 448) : amax / 448) : 1.0f.
 *   - Half-wave32 (group=128) and sub-group8 (group=32) reductions use only DPP + ds_swizzle
 *     (zero cross-half shuffles, zero LDS for standalone/gated/gate).
 */
#include "v10_common.h"
#include "v10_args.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kGroup128 = 128;
constexpr uint32_t kGroup32  = 32;
constexpr float    kTopFp8   = 448.0f;
constexpr float    kInvTopFp8 = 1.0f / 448.0f;
constexpr uint32_t kThr256   = 256;
constexpr uint32_t kThr512   = 512;

/* ================================================================== reduction helpers */

/* Max over 32 lanes (one half of wave64): DPP(1,2) + ds_swizzle(4,8,16). Zero cross-half shfl. */
__device__ __forceinline__ float half32_max(float v) {
    v = fmaxf(v, v10_xor_lane<1>(v));
    v = fmaxf(v, v10_xor_lane<2>(v));
    v = fmaxf(v, v10_xor_lane<4>(v));
    v = fmaxf(v, v10_xor_lane<8>(v));
    v = fmaxf(v, v10_xor_lane<16>(v));
    return v;
}

/* Max over 8 contiguous lanes (one 32-element group): DPP(1,2) + ds_swizzle(4). */
__device__ __forceinline__ float sub8_max(float v) {
    v = fmaxf(v, v10_xor_lane<1>(v));
    v = fmaxf(v, v10_xor_lane<2>(v));
    v = fmaxf(v, v10_xor_lane<4>(v));
    return v;
}

/* Sum over wave64. */
__device__ __forceinline__ float wave64_sum(float v) {
    v += v10_xor_lane<1>(v);
    v += v10_xor_lane<2>(v);
    v += v10_xor_lane<4>(v);
    v += v10_xor_lane<8>(v);
    v += v10_xor_lane<16>(v);
    v += v10_xor_lane<32>(v);
    return v;
}

/* ================================================================== load / pack / store helpers */

template <int IN_DT>
__device__ __forceinline__ float load_elem(const void* base, size_t idx) {
    if constexpr (IN_DT == 0) {
        return bf16_to_f32((uint16_t)ldg_u16(static_cast<const uint16_t*>(base) + idx));
    } else if constexpr (IN_DT == 1) {
        return f16_to_f32((uint16_t)ldg_u16(static_cast<const uint16_t*>(base) + idx));
    } else {
        return ldg_f32(static_cast<const float*>(base) + idx);
    }
}

template <int IN_DT>
__device__ __forceinline__ void load_elem4_aligned(const void* base, size_t idx, float v[4]) {
    if constexpr (IN_DT == 0) {
        const v10_u32x2 w = *(const __attribute__((address_space(1))) v10_u32x2*)(
            static_cast<const uint16_t*>(base) + idx);
        v[0] = bf16w_lo(w.x);
        v[1] = bf16w_hi(w.x);
        v[2] = bf16w_lo(w.y);
        v[3] = bf16w_hi(w.y);
    } else if constexpr (IN_DT == 1) {
        const v10_u32x2 w = *(const __attribute__((address_space(1))) v10_u32x2*)(
            static_cast<const uint16_t*>(base) + idx);
        v[0] = f16_to_f32((uint16_t)(w.x & 0xffffu));
        v[1] = f16_to_f32((uint16_t)(w.x >> 16));
        v[2] = f16_to_f32((uint16_t)(w.y & 0xffffu));
        v[3] = f16_to_f32((uint16_t)(w.y >> 16));
    } else {
        const v10_u32x4 w = *(const __attribute__((address_space(1))) v10_u32x4*)(
            static_cast<const float*>(base) + idx);
        v[0] = float_of(w.x);
        v[1] = float_of(w.y);
        v[2] = float_of(w.z);
        v[3] = float_of(w.w);
    }
}

__device__ __forceinline__ uint8_t quant_e4m3_clamped(float x, float inv) {
    if (x == 0.0f) return (uint8_t)((bits_of(x) >> 24) & 0x80u);
    float c = (inv == 0.0f) ? ((x * 0.5f) * 1.17549435e-38f) : (x * inv);
    if (c >  kTopFp8) c =  kTopFp8;
    if (c < -kTopFp8) c = -kTopFp8;
    return f32_to_e4m3_rtne(c);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(const float v[4], float inv) {
    const uint32_t b0 = (uint32_t)quant_e4m3_clamped(v[0], inv);
    const uint32_t b1 = (uint32_t)quant_e4m3_clamped(v[1], inv);
    const uint32_t b2 = (uint32_t)quant_e4m3_clamped(v[2], inv);
    const uint32_t b3 = (uint32_t)quant_e4m3_clamped(v[3], inv);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void store_u8x4(uint8_t* dst, uint32_t pk, bool align4) {
    if (align4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)(pk & 0xffu);
        dst[1] = (uint8_t)((pk >> 8) & 0xffu);
        dst[2] = (uint8_t)((pk >> 16) & 0xffu);
        dst[3] = (uint8_t)((pk >> 24) & 0xffu);
    }
}

__device__ __forceinline__ void store_bf16x4(uint16_t* dst, const uint16_t h[4], bool align8) {
    if (align8) {
        v10_u32x2 w;
        w.x = (uint32_t)h[0] | ((uint32_t)h[1] << 16);
        w.y = (uint32_t)h[2] | ((uint32_t)h[3] << 16);
        *(v10_u32x2*)dst = w;
    } else {
        dst[0] = h[0];
        dst[1] = h[1];
        dst[2] = h[2];
        dst[3] = h[3];
    }
}

template <bool UE8M0>
__device__ __forceinline__ float fp8_group_scale(float amax) {
    if (amax <= 0.0f) return 1.0f;
    const float raw = amax * kInvTopFp8;
    if constexpr (UE8M0) return ue8m0_ceil(raw);
    if (raw < 1.17549435e-38f) return 1.17549435e-38f;
    if (raw > 8.50705917e+37f) return 8.50705917e+37f;
    return raw;
}

__device__ __forceinline__ void quant_store_group_half32(
    const float v[4], uint8_t* __restrict__ qr, float* __restrict__ sr,
    uint32_t grp, uint32_t c0, uint32_t n, uint32_t hlane, bool q_align4) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = half32_max(amax);
    const float sc = fp8_group_scale<false>(amax);
    if (hlane == 0u) sr[grp] = sc;
    const float inv = 1.0f / sc;
    if (c0 + 4u <= n) {
        store_u8x4(qr + c0, pack_e4m3x4(v, inv), q_align4);
    } else {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (c0 + j < n) qr[c0 + j] = quant_e4m3_clamped(v[j], inv);
        }
    }
}

/* ================================================================== 1. quant_act_fp8 */

/* Standalone FP8 E4M3 quantiser for group=128 (32 lanes/group, 8 groups/block)
 * and group=32 (8 lanes/group, 32 groups/block). Zero LDS, zero cross-half shuffles. */
template <int IN_DT, uint32_t GRP, bool UE8M0>
__global__ __launch_bounds__(kThr256) void v10_quant_act_fp8_kernel(
    const void* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t n, uint32_t ngrp, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld,
    int x_align, int q_align4) {
    static_assert(GRP == kGroup128 || GRP == kGroup32, "group must be 32 or 128");
    constexpr uint32_t kLanesPerGrp = GRP / 4u; /* 32 for g=128, 8 for g=32 */
    constexpr uint32_t kGrpsPerBlk  = kThr256 / kLanesPerGrp; /* 8 for g=128, 32 for g=32 */

    const uint32_t row   = blockIdx.x;
    const uint32_t glane = threadIdx.x & (kLanesPerGrp - 1u);
    const uint32_t gidx  = threadIdx.x / kLanesPerGrp;

    const size_t x_row = (size_t)row * x_ld;
    uint8_t* __restrict__ qr = q + (size_t)row * q_ld;
    float*   __restrict__ sr = s + (size_t)row * s_ld;

    for (uint32_t grp = blockIdx.y * kGrpsPerBlk + gidx; grp < ngrp; grp += gridDim.y * kGrpsPerBlk) {
        const uint32_t c0 = grp * GRP + glane * 4u;
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (c0 + 4u <= n) {
            if (x_align) {
                load_elem4_aligned<IN_DT>(x, x_row + c0, v);
            } else {
                v[0] = load_elem<IN_DT>(x, x_row + c0 + 0u);
                v[1] = load_elem<IN_DT>(x, x_row + c0 + 1u);
                v[2] = load_elem<IN_DT>(x, x_row + c0 + 2u);
                v[3] = load_elem<IN_DT>(x, x_row + c0 + 3u);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (c0 + j < n) v[j] = load_elem<IN_DT>(x, x_row + c0 + j);
            }
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        if constexpr (GRP == kGroup128) amax = half32_max(amax);
        else                            amax = sub8_max(amax);

        const float sc = fp8_group_scale<UE8M0>(amax);
        if (glane == 0u) sr[grp] = sc;
        const float inv = 1.0f / sc;

        if (c0 + 4u <= n) {
            store_u8x4(qr + c0, pack_e4m3x4(v, inv), q_align4 != 0);
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (c0 + j < n) qr[c0 + j] = quant_e4m3_clamped(v[j], inv);
            }
        }
    }
}

/* ================================================================== 2. rmsnorm_quant_fp8 */

/* Fused [residual add +] RMSNorm + per-128-group E4M3 quant (+ optional out_bf16).
 * Note: x, res, and y omit __restrict__ so aliasing (out_bf16 == x or res) is safe. */
template <bool WF32, bool RES, uint32_t THR>
__global__ __launch_bounds__(THR) void v10_rmsnorm_quant_fp8_kernel(
    const uint16_t* x, uint16_t* res, const void* __restrict__ w,
    uint16_t* y, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t n, uint32_t ngrp, float eps, float wadd,
    uint32_t x_ld, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int x_align8, int r_align8, int y_align8, int q_align4) {
    constexpr uint32_t kNWaves   = THR / kWave;
    constexpr uint32_t kHalfGrps = THR / 32u;

    __shared__ float s_wave[kNWaves];
    __shared__ float s_rs;

    const uint32_t row   = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid / kWave;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t hgrp  = tid / 32u;
    const uint32_t hlane = tid & 31u;

    const uint16_t* xr = x + (size_t)row * x_ld;
    uint16_t*       rr = RES ? (res + (size_t)row * r_ld) : nullptr;
    uint16_t*       yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t* __restrict__ qr = q + (size_t)row * q_ld;
    float*   __restrict__ sr = s + (size_t)row * s_ld;

    /* Pass 1: optional residual add (bf16 rounded) + sum of squares. */
    float ss = 0.0f;
    for (uint32_t c0 = tid * 4u; c0 < n; c0 += THR * 4u) {
        if (c0 + 4u <= n) {
            float xv[4];
            if (x_align8) load_elem4_aligned<0>(xr, c0, xv);
            else {
                xv[0] = bf16_to_f32(xr[c0 + 0u]);
                xv[1] = bf16_to_f32(xr[c0 + 1u]);
                xv[2] = bf16_to_f32(xr[c0 + 2u]);
                xv[3] = bf16_to_f32(xr[c0 + 3u]);
            }
            if constexpr (RES) {
                float rv[4];
                if (r_align8) load_elem4_aligned<0>(rr, c0, rv);
                else {
                    rv[0] = bf16_to_f32(rr[c0 + 0u]);
                    rv[1] = bf16_to_f32(rr[c0 + 1u]);
                    rv[2] = bf16_to_f32(rr[c0 + 2u]);
                    rv[3] = bf16_to_f32(rr[c0 + 3u]);
                }
                uint16_t rh[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rh[j] = f32_to_bf16(xv[j] + rv[j]);
                    const float t = bf16_to_f32(rh[j]);
                    ss += t * t;
                }
                store_bf16x4(rr + c0, rh, r_align8 != 0);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) ss += xv[j] * xv[j];
            }
        } else {
            for (uint32_t j = 0; c0 + j < n; ++j) {
                float t = bf16_to_f32(xr[c0 + j]);
                if constexpr (RES) {
                    const uint16_t rh = f32_to_bf16(t + bf16_to_f32(rr[c0 + j]));
                    rr[c0 + j] = rh;
                    t = bf16_to_f32(rh);
                }
                ss += t * t;
            }
        }
    }

    ss = wave64_sum(ss);
    if (lane == 0u) s_wave[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t wv = 0; wv < kNWaves; ++wv) tot += s_wave[wv];
        s_rs = 1.0f / sqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    const float rs = s_rs;

    /* Pass 2: normalise, narrow to bf16 (+ opt out_bf16), quantise per 128-group. */
    const uint16_t* src_r = RES ? rr : xr;
    const int src_al8 = RES ? r_align8 : x_align8;

    for (uint32_t grp = hgrp; grp < ngrp; grp += kHalfGrps) {
        const uint32_t c0 = grp * kGroup128 + hlane * 4u;
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (c0 + 4u <= n) {
            float sv[4];
            if (src_al8) load_elem4_aligned<0>(src_r, c0, sv);
            else {
                sv[0] = bf16_to_f32(src_r[c0 + 0u]);
                sv[1] = bf16_to_f32(src_r[c0 + 1u]);
                sv[2] = bf16_to_f32(src_r[c0 + 2u]);
                sv[3] = bf16_to_f32(src_r[c0 + 3u]);
            }
            float wv[4];
            if constexpr (WF32) {
                const float* wp = static_cast<const float*>(w) + c0;
                wv[0] = ldg_f32(wp + 0); wv[1] = ldg_f32(wp + 1);
                wv[2] = ldg_f32(wp + 2); wv[3] = ldg_f32(wp + 3);
            } else {
                const uint16_t* wp = static_cast<const uint16_t*>(w) + c0;
                wv[0] = bf16_to_f32((uint16_t)ldg_u16(wp + 0));
                wv[1] = bf16_to_f32((uint16_t)ldg_u16(wp + 1));
                wv[2] = bf16_to_f32((uint16_t)ldg_u16(wp + 2));
                wv[3] = bf16_to_f32((uint16_t)ldg_u16(wp + 3));
            }
            uint16_t oh[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                oh[j] = f32_to_bf16(sv[j] * rs * (wv[j] + wadd));
                v[j]  = bf16_to_f32(oh[j]);
            }
            if (yr) store_bf16x4(yr + c0, oh, y_align8 != 0);
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (c0 + j < n) {
                    const float s0 = bf16_to_f32(src_r[c0 + j]);
                    const float w0 = WF32
                        ? ldg_f32(static_cast<const float*>(w) + c0 + j)
                        : bf16_to_f32((uint16_t)ldg_u16(static_cast<const uint16_t*>(w) + c0 + j));
                    const uint16_t oh = f32_to_bf16(s0 * rs * (w0 + wadd));
                    if (yr) yr[c0 + j] = oh;
                    v[j] = bf16_to_f32(oh);
                }
            }
        }
        quant_store_group_half32(v, qr, sr, grp, c0, n, hlane, q_align4 != 0);
    }
}

/* ================================================================== 3. gated_quant_fp8 */

/* Packed [M, 2n] gate_up -> act(gate) * up -> bf16 round (+ opt out_bf16) -> E4M3 group=128.
 * ACT: 0 = silu(g) * u, 1 = sigmoid(g) * u. Single bf16 rounding matching libref/ref_quant.cpp. */
template <int ACT>
__global__ __launch_bounds__(kThr256) void v10_gated_quant_fp8_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t n, uint32_t ngrp, uint32_t gu_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int gu_align8, int up_align8, int y_align8, int q_align4) {
    constexpr uint32_t kHalfGrps = kThr256 / 32u;

    const uint32_t row   = blockIdx.x;
    const uint32_t hgrp  = threadIdx.x / 32u;
    const uint32_t hlane = threadIdx.x & 31u;

    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    const uint16_t* __restrict__ ur = gr + n;
    uint16_t* __restrict__ yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;
    float*    __restrict__ sr = s + (size_t)row * s_ld;

    for (uint32_t grp = blockIdx.y * kHalfGrps + hgrp; grp < ngrp; grp += gridDim.y * kHalfGrps) {
        const uint32_t c0 = grp * kGroup128 + hlane * 4u;
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (c0 + 4u <= n) {
            float gv[4], uv[4];
            if (gu_align8) load_elem4_aligned<0>(gr, c0, gv);
            else {
                gv[0] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 0u));
                gv[1] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 1u));
                gv[2] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 2u));
                gv[3] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 3u));
            }
            if (up_align8) load_elem4_aligned<0>(ur, c0, uv);
            else {
                uv[0] = bf16_to_f32((uint16_t)ldg_u16(ur + c0 + 0u));
                uv[1] = bf16_to_f32((uint16_t)ldg_u16(ur + c0 + 1u));
                uv[2] = bf16_to_f32((uint16_t)ldg_u16(ur + c0 + 2u));
                uv[3] = bf16_to_f32((uint16_t)ldg_u16(ur + c0 + 3u));
            }
            uint16_t oh[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a;
                if constexpr (ACT == 2) {
                    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                    const float g = gv[j];
                    a = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
                } else {
                    const float sg = 1.0f / (1.0f + expf(-gv[j]));
                    a = (ACT == 0) ? (gv[j] * sg) : sg;
                }
                oh[j] = f32_to_bf16(a * uv[j]);
                v[j]  = bf16_to_f32(oh[j]);
            }
            if (yr) store_bf16x4(yr + c0, oh, y_align8 != 0);
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (c0 + j < n) {
                    const float gt = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + j));
                    const float up = bf16_to_f32((uint16_t)ldg_u16(ur + c0 + j));
                    float a;
                    if constexpr (ACT == 2) {
                        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                        a = 0.5f * gt * (1.0f + tanhf(k0 * (gt + k1 * gt * gt * gt)));
                    } else {
                        const float sg = 1.0f / (1.0f + expf(-gt));
                        a = (ACT == 0) ? (gt * sg) : sg;
                    }
                    const uint16_t oh = f32_to_bf16(a * up);
                    if (yr) yr[c0 + j] = oh;
                    v[j] = bf16_to_f32(oh);
                }
            }
        }
        quant_store_group_half32(v, qr, sr, grp, c0, n, hlane, q_align4 != 0);
    }
}

/* ================================================================== 4. gate_quant_fp8 */

/* Two-operand gate + x -> bf16(bf16(act(gate)) * x) (+ opt out_bf16) -> E4M3 group=128.
 * ACT: 0 = silu, 1 = sigmoid (default for gated attention). Matches halo_gate_quant_fp8
 * (rounds act(gate) to bf16 before multiplying by x, matching the unfused sigmoid+mul chain). */
template <int ACT>
__global__ __launch_bounds__(kThr256) void v10_gate_quant_fp8_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x,
    uint16_t* y, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t n, uint32_t ngrp, uint32_t g_ld, uint32_t x_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld, int g_align8, int x_align8, int y_align8, int q_align4) {
    constexpr uint32_t kHalfGrps = kThr256 / 32u;

    const uint32_t row   = blockIdx.x;
    const uint32_t hgrp  = threadIdx.x / 32u;
    const uint32_t hlane = threadIdx.x & 31u;

    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t*       yr = y ? (y + (size_t)row * y_ld) : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;
    float*    __restrict__ sr = s + (size_t)row * s_ld;

    for (uint32_t grp = blockIdx.y * kHalfGrps + hgrp; grp < ngrp; grp += gridDim.y * kHalfGrps) {
        const uint32_t c0 = grp * kGroup128 + hlane * 4u;
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (c0 + 4u <= n) {
            float gv[4], xv[4];
            if (g_align8) load_elem4_aligned<0>(gr, c0, gv);
            else {
                gv[0] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 0u));
                gv[1] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 1u));
                gv[2] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 2u));
                gv[3] = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + 3u));
            }
            if (x_align8) load_elem4_aligned<0>(xr, c0, xv);
            else {
                xv[0] = bf16_to_f32((uint16_t)ldg_u16(xr + c0 + 0u));
                xv[1] = bf16_to_f32((uint16_t)ldg_u16(xr + c0 + 1u));
                xv[2] = bf16_to_f32((uint16_t)ldg_u16(xr + c0 + 2u));
                xv[3] = bf16_to_f32((uint16_t)ldg_u16(xr + c0 + 3u));
            }
            uint16_t oh[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sg = 1.0f / (1.0f + expf(-gv[j]));
                const uint16_t ab = f32_to_bf16((ACT == 0) ? (gv[j] * sg) : sg);
                oh[j] = f32_to_bf16(bf16_to_f32(ab) * xv[j]);
                v[j]  = bf16_to_f32(oh[j]);
            }
            if (yr) store_bf16x4(yr + c0, oh, y_align8 != 0);
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                if (c0 + j < n) {
                    const float gt = bf16_to_f32((uint16_t)ldg_u16(gr + c0 + j));
                    const float xv = bf16_to_f32((uint16_t)ldg_u16(xr + c0 + j));
                    const float sg = 1.0f / (1.0f + expf(-gt));
                    const uint16_t ab = f32_to_bf16((ACT == 0) ? (gt * sg) : sg);
                    const uint16_t oh = f32_to_bf16(bf16_to_f32(ab) * xv);
                    if (yr) yr[c0 + j] = oh;
                    v[j] = bf16_to_f32(oh);
                }
            }
        }
        quant_store_group_half32(v, qr, sr, grp, c0, n, hlane, q_align4 != 0);
    }
}

/* ================================================================== host helpers */

static int parse_act_mode(const RadArgs* a, int dflt, bool allow_gelu_tanh = false) {
    const char* s = v10_gets(a, "act");
    if (s && s[0]) {
        if (std::strcmp(s, "silu") == 0)      return 0;
        if (std::strcmp(s, "sigmoid") == 0)   return 1;
        if (allow_gelu_tanh && std::strcmp(s, "gelu_tanh") == 0) return 2;
        return -1;
    }
    const long long m = v10_geti_or(a, "mode", dflt);
    return (m == 0 || m == 1) ? (int)m : -1;
}

static uint32_t split_y_blocks(uint32_t M, uint32_t ngrp, uint32_t grps_per_blk) {
    const uint32_t max_y = (ngrp + grps_per_blk - 1u) / grps_per_blk;
    if (M >= 64u || max_y <= 1u) return 1u;
    uint32_t target = (128u + M - 1u) / M;
    if (target > max_y) target = max_y;
    if (target > 64u)   target = 64u;
    return target < 1u ? 1u : target;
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

/* ================================================================== extern "C" entry points */

extern "C" int v10_rad_quant_act_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* x  = v10_opt(a, 0);
    const RadTensor* q  = v10_opt(a, 1);
    const RadTensor* sc = v10_opt(a, 2);
    if (!x || !q || !sc) return V10_NO(RAD_E_INVAL);

    int in_dt = -1;
    if (x->dtype == RAD_BF16)     in_dt = 0;
    else if (x->dtype == RAD_F16) in_dt = 1;
    else if (x->dtype == RAD_F32) in_dt = 2;
    else return V10_NO(RAD_E_DTYPE);
    if (q->dtype != RAD_F8E4M3 || !v10_is_f32(sc)) return V10_NO(RAD_E_DTYPE);

    const long long n = v10_geti_or(a, "n", x->rank ? x->shape[x->rank - 1] : 0);
    const long long grp = v10_geti_or(a, "group", (long long)kGroup128);
    if (n <= 0 || n > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);
    if (grp != (long long)kGroup128 && grp != (long long)kGroup32) return V10_NO(RAD_E_SHAPE);
    const long long ngrp = (n + grp - 1) / grp;

    long long xrows = 0, qrows = 0, srows = 0;
    const long long x_ld = fp8_rows_pitch(x,  n,    &xrows);
    const long long q_ld = fp8_rows_pitch(q,  n,    &qrows);
    const long long s_ld = fp8_rows_pitch(sc, ngrp, &srows);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0) return V10_NO(RAD_E_STRIDE);
    if (xrows <= 0 || xrows > 0x7fffffffLL || qrows < xrows || srows < xrows)
        return V10_NO(RAD_E_SHAPE);
    if (x_ld > 0x7fffffffLL || q_ld > 0x7fffffffLL || s_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);

    const bool ue8m0 = (v10_geti_or(a, "ue8m0", 0) != 0);
    const unsigned elem_bytes = (in_dt == 2) ? 4u : 2u;
    const unsigned align_bytes = elem_bytes * 4u;
    const int x_al = (v10_aligned(v10_p(x), align_bytes) && ((x_ld % 4) == 0)) ? 1 : 0;
    const int q_al4 = (v10_aligned(v10_wp(q), 4u) && ((q_ld % 4) == 0)) ? 1 : 0;

    const uint32_t M = (uint32_t)xrows;
    const uint32_t gy = split_y_blocks(M, (uint32_t)ngrp, (grp == 128) ? 8u : 32u);
    const dim3 grid(M, gy);
    hipStream_t st = static_cast<hipStream_t>(stream);

#define V10_QFP8_LAUNCH(DT_, GRP_, UE_) \
    hipLaunchKernelGGL((v10_quant_act_fp8_kernel<DT_, GRP_, UE_>), grid, dim3(kThr256), 0, st, \
                       v10_p(x), static_cast<uint8_t*>(v10_wp(q)), static_cast<float*>(v10_wp(sc)), \
                       (uint32_t)n, (uint32_t)ngrp, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld, \
                       x_al, q_al4)
#define V10_QFP8_DISPATCH_UE(DT_, GRP_) \
    do { if (ue8m0) V10_QFP8_LAUNCH(DT_, GRP_, true); else V10_QFP8_LAUNCH(DT_, GRP_, false); } while (0)
#define V10_QFP8_DISPATCH_GRP(DT_) \
    do { if (grp == 128) V10_QFP8_DISPATCH_UE(DT_, kGroup128); else V10_QFP8_DISPATCH_UE(DT_, kGroup32); } while (0)

    if (in_dt == 0)      V10_QFP8_DISPATCH_GRP(0);
    else if (in_dt == 1) V10_QFP8_DISPATCH_GRP(1);
    else                 V10_QFP8_DISPATCH_GRP(2);

#undef V10_QFP8_DISPATCH_GRP
#undef V10_QFP8_DISPATCH_UE
#undef V10_QFP8_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* x   = v10_opt(a, 0);
    const RadTensor* res = v10_opt(a, 1);
    const RadTensor* w   = v10_opt(a, 2);
    const RadTensor* q   = v10_opt(a, 3);
    const RadTensor* sc  = v10_opt(a, 4);
    const RadTensor* ob  = v10_opt(a, 5);
    if (!x || !w || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (!v10_is_bf16(x) || q->dtype != RAD_F8E4M3 || !v10_is_f32(sc)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_bf16(w) && !v10_is_f32(w)) return V10_NO(RAD_E_DTYPE);
    if (res && !v10_is_bf16(res)) return V10_NO(RAD_E_DTYPE);
    if (ob  && !v10_is_bf16(ob))  return V10_NO(RAD_E_DTYPE);

    const long long n = v10_geti_or(a, "n", w->rank ? w->shape[w->rank - 1] : 0);
    const long long grp = v10_geti_or(a, "group", (long long)kGroup128);
    if (n <= 0 || n > 0x7fffffffLL || grp != (long long)kGroup128) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(w) < n || !v10_contig(w)) return V10_NO(RAD_E_SHAPE);
    const long long ngrp = (n + grp - 1) / grp;

    long long xrows = 0, rrows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long x_ld = fp8_rows_pitch(x,  n,    &xrows);
    const long long q_ld = fp8_rows_pitch(q,  n,    &qrows);
    const long long s_ld = fp8_rows_pitch(sc, ngrp, &srows);
    const long long r_ld = res ? fp8_rows_pitch(res, n, &rrows) : 0;
    const long long y_ld = ob  ? fp8_rows_pitch(ob,  n, &yrows) : 0;
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || r_ld < 0 || y_ld < 0) return V10_NO(RAD_E_STRIDE);
    if (xrows <= 0 || xrows > 0x7fffffffLL || qrows < xrows || srows < xrows)
        return V10_NO(RAD_E_SHAPE);
    if ((res && rrows < xrows) || (ob && yrows < xrows)) return V10_NO(RAD_E_SHAPE);
    if (x_ld > 0x7fffffffLL || q_ld > 0x7fffffffLL || s_ld > 0x7fffffffLL ||
        r_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);

    const float eps  = (float)v10_getf(a, "eps", 1e-6);
    const float wadd = (float)v10_getf(a, "wadd", 0.0);
    const bool wf32  = v10_is_f32(w);
    const bool has_r = (res != nullptr);
    const bool use512 = (n >= 4096);

    const int x_al8 = (v10_aligned(v10_p(x), 8u) && ((x_ld % 4) == 0)) ? 1 : 0;
    const int r_al8 = (has_r && v10_aligned(v10_wp(res), 8u) && ((r_ld % 4) == 0)) ? 1 : 0;
    const int y_al8 = (ob && v10_aligned(v10_wp(ob), 8u) && ((y_ld % 4) == 0)) ? 1 : 0;
    const int q_al4 = (v10_aligned(v10_wp(q), 4u) && ((q_ld % 4) == 0)) ? 1 : 0;

    hipStream_t st = static_cast<hipStream_t>(stream);
    const dim3 grid((uint32_t)xrows);

#define V10_RNFP8_LAUNCH(WF_, RS_, THR_) \
    hipLaunchKernelGGL((v10_rmsnorm_quant_fp8_kernel<WF_, RS_, THR_>), grid, dim3(THR_), 0, st, \
                       static_cast<const uint16_t*>(v10_p(x)), \
                       has_r ? static_cast<uint16_t*>(v10_wp(res)) : nullptr, \
                       v10_p(w), \
                       ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr, \
                       static_cast<uint8_t*>(v10_wp(q)), \
                       static_cast<float*>(v10_wp(sc)), \
                       (uint32_t)n, (uint32_t)ngrp, eps, wadd, \
                       (uint32_t)x_ld, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld, (uint32_t)s_ld, \
                       x_al8, r_al8, y_al8, q_al4)
#define V10_RNFP8_THR(WF_, RS_) \
    do { if (use512) V10_RNFP8_LAUNCH(WF_, RS_, kThr512); else V10_RNFP8_LAUNCH(WF_, RS_, kThr256); } while (0)

    if (wf32) {
        if (has_r) V10_RNFP8_THR(true,  true);
        else       V10_RNFP8_THR(true,  false);
    } else {
        if (has_r) V10_RNFP8_THR(false, true);
        else       V10_RNFP8_THR(false, false);
    }

#undef V10_RNFP8_THR
#undef V10_RNFP8_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_gated_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* gu = v10_opt(a, 0);
    const RadTensor* q  = v10_opt(a, 1);
    const RadTensor* sc = v10_opt(a, 2);
    const RadTensor* ob = v10_opt(a, 3);
    if (!gu || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (!v10_is_bf16(gu) || q->dtype != RAD_F8E4M3 || !v10_is_f32(sc)) return V10_NO(RAD_E_DTYPE);
    if (ob && !v10_is_bf16(ob)) return V10_NO(RAD_E_DTYPE);

    const int act = parse_act_mode(a, 0, true);
    if (act < 0) return V10_NO(RAD_E_UNSUPPORTED);
    if (v10_geti_or(a, "ue8m0", 0) != 0 ||
        v10_getf(a, "gate_cap", 0.0) > 0.0 ||
        v10_getf(a, "up_cap", 0.0) > 0.0)
        return V10_NO(RAD_E_UNSUPPORTED);

    const long long n = v10_geti_or(a, "n", 0);
    const long long grp = v10_geti_or(a, "group", (long long)kGroup128);
    if (n <= 0 || n > 0x3fffffffLL || grp != (long long)kGroup128) return V10_NO(RAD_E_SHAPE);
    const long long ngrp = (n + grp - 1) / grp;

    long long gurows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long gu_ld = fp8_rows_pitch(gu, 2 * n, &gurows);
    const long long q_ld  = fp8_rows_pitch(q,  n,     &qrows);
    const long long s_ld  = fp8_rows_pitch(sc, ngrp,  &srows);
    const long long y_ld  = ob ? fp8_rows_pitch(ob, n, &yrows) : 0;
    if (gu_ld < 0 || q_ld < 0 || s_ld < 0 || y_ld < 0) return V10_NO(RAD_E_STRIDE);
    if (gurows <= 0 || gurows > 0x7fffffffLL || qrows < gurows || srows < gurows)
        return V10_NO(RAD_E_SHAPE);
    if (ob && yrows < gurows) return V10_NO(RAD_E_SHAPE);
    if (gu_ld > 0x7fffffffLL || q_ld > 0x7fffffffLL || s_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);

    const int gu_al8 = (v10_aligned(v10_p(gu), 8u) && ((gu_ld % 4) == 0)) ? 1 : 0;
    const int up_al8 = (gu_al8 && ((n % 4) == 0)) ? 1 : 0;
    const int y_al8  = (ob && v10_aligned(v10_wp(ob), 8u) && ((y_ld % 4) == 0)) ? 1 : 0;
    const int q_al4  = (v10_aligned(v10_wp(q), 4u) && ((q_ld % 4) == 0)) ? 1 : 0;

    const uint32_t M = (uint32_t)gurows;
    const dim3 grid(M, split_y_blocks(M, (uint32_t)ngrp, 8u));
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (act == 0) {
        hipLaunchKernelGGL((v10_gated_quant_fp8_kernel<0>), grid, dim3(kThr256), 0, st,
                           static_cast<const uint16_t*>(v10_p(gu)),
                           ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr,
                           static_cast<uint8_t*>(v10_wp(q)), static_cast<float*>(v10_wp(sc)),
                           (uint32_t)n, (uint32_t)ngrp, (uint32_t)gu_ld, (uint32_t)y_ld,
                           (uint32_t)q_ld, (uint32_t)s_ld, gu_al8, up_al8, y_al8, q_al4);
    } else if (act == 1) {
        hipLaunchKernelGGL((v10_gated_quant_fp8_kernel<1>), grid, dim3(kThr256), 0, st,
                           static_cast<const uint16_t*>(v10_p(gu)),
                           ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr,
                           static_cast<uint8_t*>(v10_wp(q)), static_cast<float*>(v10_wp(sc)),
                           (uint32_t)n, (uint32_t)ngrp, (uint32_t)gu_ld, (uint32_t)y_ld,
                           (uint32_t)q_ld, (uint32_t)s_ld, gu_al8, up_al8, y_al8, q_al4);
    } else {
        hipLaunchKernelGGL((v10_gated_quant_fp8_kernel<2>), grid, dim3(kThr256), 0, st,
                           static_cast<const uint16_t*>(v10_p(gu)),
                           ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr,
                           static_cast<uint8_t*>(v10_wp(q)), static_cast<float*>(v10_wp(sc)),
                           (uint32_t)n, (uint32_t)ngrp, (uint32_t)gu_ld, (uint32_t)y_ld,
                           (uint32_t)q_ld, (uint32_t)s_ld, gu_al8, up_al8, y_al8, q_al4);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_gate_quant_fp8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    if (v10_geti_or(a, "x_groups", 1) != 1) return V10_NO(RAD_E_UNSUPPORTED);

    const RadTensor* g  = v10_opt(a, 0);
    const RadTensor* x  = v10_opt(a, 1);
    const RadTensor* q  = v10_opt(a, 2);
    const RadTensor* sc = v10_opt(a, 3);
    const RadTensor* ob = v10_opt(a, 4);
    if (!g || !x || !q || !sc) return V10_NO(RAD_E_INVAL);

    if (!v10_is_bf16(g) || !v10_is_bf16(x) || q->dtype != RAD_F8E4M3 || !v10_is_f32(sc))
        return V10_NO(RAD_E_DTYPE);
    if (ob && !v10_is_bf16(ob)) return V10_NO(RAD_E_DTYPE);

    const int act = parse_act_mode(a, 1); /* sigmoid default for gated attention */
    if (act < 0) return V10_NO(RAD_E_UNSUPPORTED);

    const long long n = v10_geti_or(a, "n", 0);
    const long long grp = v10_geti_or(a, "group", (long long)kGroup128);
    if (n <= 0 || n > 0x7fffffffLL || grp != (long long)kGroup128) return V10_NO(RAD_E_SHAPE);
    const long long ngrp = (n + grp - 1) / grp;

    long long grows = 0, xrows = 0, qrows = 0, srows = 0, yrows = 0;
    const long long g_ld = fp8_rows_pitch(g,  n,    &grows);
    const long long x_ld = fp8_rows_pitch(x,  n,    &xrows);
    const long long q_ld = fp8_rows_pitch(q,  n,    &qrows);
    const long long s_ld = fp8_rows_pitch(sc, ngrp, &srows);
    const long long y_ld = ob ? fp8_rows_pitch(ob, n, &yrows) : 0;
    if (g_ld < 0 || x_ld < 0 || q_ld < 0 || s_ld < 0 || y_ld < 0) return V10_NO(RAD_E_STRIDE);
    if (xrows <= 0 || xrows > 0x7fffffffLL || grows < xrows || qrows < xrows || srows < xrows)
        return V10_NO(RAD_E_SHAPE);
    if (ob && yrows < xrows) return V10_NO(RAD_E_SHAPE);
    if (g_ld > 0x7fffffffLL || x_ld > 0x7fffffffLL || q_ld > 0x7fffffffLL ||
        s_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);

    const int g_al8 = (v10_aligned(v10_p(g), 8u) && ((g_ld % 4) == 0)) ? 1 : 0;
    const int x_al8 = (v10_aligned(v10_p(x), 8u) && ((x_ld % 4) == 0)) ? 1 : 0;
    const int y_al8 = (ob && v10_aligned(v10_wp(ob), 8u) && ((y_ld % 4) == 0)) ? 1 : 0;
    const int q_al4 = (v10_aligned(v10_wp(q), 4u) && ((q_ld % 4) == 0)) ? 1 : 0;

    const uint32_t M = (uint32_t)xrows;
    const dim3 grid(M, split_y_blocks(M, (uint32_t)ngrp, 8u));
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (act == 0) {
        hipLaunchKernelGGL((v10_gate_quant_fp8_kernel<0>), grid, dim3(kThr256), 0, st,
                           static_cast<const uint16_t*>(v10_p(g)),
                           static_cast<const uint16_t*>(v10_p(x)),
                           ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr,
                           static_cast<uint8_t*>(v10_wp(q)), static_cast<float*>(v10_wp(sc)),
                           (uint32_t)n, (uint32_t)ngrp, (uint32_t)g_ld, (uint32_t)x_ld,
                           (uint32_t)y_ld, (uint32_t)q_ld, (uint32_t)s_ld,
                           g_al8, x_al8, y_al8, q_al4);
    } else {
        hipLaunchKernelGGL((v10_gate_quant_fp8_kernel<1>), grid, dim3(kThr256), 0, st,
                           static_cast<const uint16_t*>(v10_p(g)),
                           static_cast<const uint16_t*>(v10_p(x)),
                           ob ? static_cast<uint16_t*>(v10_wp(ob)) : nullptr,
                           static_cast<uint8_t*>(v10_wp(q)), static_cast<float*>(v10_wp(sc)),
                           (uint32_t)n, (uint32_t)ngrp, (uint32_t)g_ld, (uint32_t)x_ld,
                           (uint32_t)y_ld, (uint32_t)q_ld, (uint32_t)s_ld,
                           g_al8, x_al8, y_al8, q_al4);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

