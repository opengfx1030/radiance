/* Derived from libr4d/r4d_glm.hip by the libr2d rename transform (2026-10-26);
 * see libr2d/README.md. */
// r2d_router_sigmoid.h -- the sigmoid-routing row of router_sigmoid_topk_f32, shared by the
// standalone selection (r2d_router_sigmoid_topk_f32.hip) and its fused scatter form
// (r2d_router_scatter.hip), so the two rank a row bit-identically.
//
// p = sigmoid(logit); the top_k largest of (p + bias) are taken, equal ranks to the lower expert,
// as a serial scan with a strict `>` takes them; then mult = norm ? route_scale / (sum p + 1e-20) :
// route_scale and a weight is p * mult. A NaN rank is never selected.
//
// The only architectural content is in the reductions, and both are wave butterflies
// (r2d_xor_lane_u64 / readlane) whose value does not depend on the architecture. The selection is
// the same p passes of a wave maximum that libref's repeated-maximum scan makes.
#ifndef R2D_ROUTER_SIGMOID_H
#define R2D_ROUTER_SIGMOID_H

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "r2d_common.h"

namespace r2d_routersigmoid {
namespace {

constexpr int kSigmoidWave = 32;

/* The rank's order-preserving 32-bit key (-0 folded to +0); 0 iff NaN (every non-NaN float maps
 * to [0x007fffff, 0xff800000], strictly positive). */
__device__ __forceinline__ uint32_t router_rank_hi(float rank) {
    if (!(rank == rank)) return 0u;
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* The rank's order-preserving bits (-0 folded to +0) over ~expert, so equal ranks order to the
 * lower expert; 0 for a NaN. */
__device__ __forceinline__ unsigned long long router_rank_key(float rank, int e) {
    const uint32_t k = router_rank_hi(rank);
    return k ? (((unsigned long long)k << 32) | (uint32_t)~e) : 0ull;
}

__device__ __forceinline__ uint32_t router_dpp_xor32(uint32_t v, int d) {
#if defined(__HIP__) && !defined(__GFX12__)
    if (d == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    if (d == 8)  return __builtin_amdgcn_mov_dpp(v, 0x168, 0xf, 0xf, true);
    if (d == 4)  return __builtin_amdgcn_mov_dpp(v, 0x164, 0xf, 0xf, true);
    if (d == 2)  return __builtin_amdgcn_mov_dpp(v, 0x162, 0xf, 0xf, true);
    return __builtin_amdgcn_mov_dpp(v, 0x161, 0xf, 0xf, true);
#else
    return __shfl_xor(v, d, 32);
#endif
}

__device__ __forceinline__ unsigned long long router_wave_max(unsigned long long b) {
    auto x64 = [](unsigned long long v, int d) -> unsigned long long {
        const uint32_t lo = router_dpp_xor32((uint32_t)v, d);
        const uint32_t hi = router_dpp_xor32((uint32_t)(v >> 32), d);
        return ((unsigned long long)hi << 32) | lo;
    };
    unsigned long long o;
    o = x64(b, 16);
    b = b > o ? b : o;
    o = x64(b, 8);
    b = b > o ? b : o;
    o = x64(b, 4);
    b = b > o ? b : o;
    o = x64(b, 2);
    b = b > o ? b : o;
    o = x64(b, 1);
    b = b > o ? b : o;
    return b;
}

__device__ __forceinline__ uint32_t router_wave_max_u32(uint32_t b) {
    uint32_t o;
    o = router_dpp_xor32(b, 16); b = b > o ? b : o;
    o = router_dpp_xor32(b, 8);  b = b > o ? b : o;
    o = router_dpp_xor32(b, 4);  b = b > o ? b : o;
    o = router_dpp_xor32(b, 2);  b = b > o ? b : o;
    o = router_dpp_xor32(b, 1);  b = b > o ? b : o;
    return b;
}

/* Fast sigmoid for ranking (~1-2 ULP via v_exp_f32 + v_rcp_f32; +inf/-inf saturate cleanly to 0/1; output weights below use exact expf). */
__device__ __forceinline__ float router_fast_sigmoid(float x) {
    return __builtin_amdgcn_rcpf(1.0f + exp2f(-x * 1.44269504088896340736f));
}

/* One row in one wave, from any grid. A lane below `k` returns its slot's expert as written to
 * `ids`, which is also the row's return value so a fused caller can hand the slot straight to the
 * sort. Holds only 32-bit rank keys (`key_hi[OWN]`, halving VGPRs vs 64-bit keys): iterating
 * i = 0..OWN-1 with strict `>` preserves the lower-expert tie-break, and zeroing the winning
 * slot eliminates 64-bit comparisons inside the inner loop. Uses 32-bit DPP max + wave ballot
 * single-winner fast-path (with exact 64-bit fallback on ties) and coalesced float4 loads when
 * aligned at ne == 512. Bit-identical to the 64-bit scan. */
template <int OWN>
__device__ __forceinline__ int router_sigmoid_row(const float* logits, const float* bias, int* ids,
                                                 float* weights, long lp, long bp, long ip,
                                                 long wp, int r, int ne, int k, int norm,
                                                 float factor, int lane, int logit_bias = 0) {
    uint32_t key_hi[OWN];
    const float* lrow = logits + (long)r * lp;
    const bool vec4 = (OWN == 16 && ne == 512 && bp == 1 &&
                       (((uintptr_t)lrow & 15u) == 0) &&
                       (!bias || (((uintptr_t)bias & 15u) == 0)));
    if (vec4) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base = g * 128 + lane * 4;
            const float4 lv = *reinterpret_cast<const float4*>(lrow + base);
            const float4 bv = bias ? *reinterpret_cast<const float4*>(bias + base)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
            const float r0 = (logit_bias ? lv.x : router_fast_sigmoid(lv.x)) + bv.x;
            const float r1 = (logit_bias ? lv.y : router_fast_sigmoid(lv.y)) + bv.y;
            const float r2 = (logit_bias ? lv.z : router_fast_sigmoid(lv.z)) + bv.z;
            const float r3 = (logit_bias ? lv.w : router_fast_sigmoid(lv.w)) + bv.w;
            key_hi[g * 4 + 0] = router_rank_hi(r0);
            key_hi[g * 4 + 1] = router_rank_hi(r1);
            key_hi[g * 4 + 2] = router_rank_hi(r2);
            key_hi[g * 4 + 3] = router_rank_hi(r3);
        }
    } else {
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i, s = e < ne ? e : 0;
            const float x = lrow[s];
            const float b = bias ? bias[(long)s * bp] : 0.0f;
            const float rank = (logit_bias ? x : router_fast_sigmoid(x)) + b;
            key_hi[i] = e < ne ? router_rank_hi(rank) : 0u;
        }
    }
    int mine_e = 0;
    for (int j = 0; j < k; ++j) {
        uint32_t b_hi = 0u;
        int b_e = 0;
        if (vec4) {
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                const uint32_t kh = key_hi[i];
                if (kh > b_hi) {
                    b_hi = kh;
                    b_e = (i >> 2) * 128 + lane * 4 + (i & 3);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                const uint32_t kh = key_hi[i];
                if (kh > b_hi) {
                    b_hi = kh;
                    b_e = lane + 32 * i;
                }
            }
        }
        const uint32_t g_hi = router_wave_max_u32(b_hi);
        int win_e = -1;
        if (g_hi != 0u) {
            const unsigned long long mask = __ballot(b_hi == g_hi);
            if ((mask & (mask - 1ull)) == 0ull) {
                const int wl = __builtin_ctzll(mask);
                win_e = __shfl(b_e, wl);
            } else {
                const unsigned long long best =
                    b_hi ? (((unsigned long long)b_hi << 32) | (uint32_t)~b_e) : 0ull;
                const unsigned long long gbest = router_wave_max(best);
                win_e = gbest ? (int)~(uint32_t)gbest : -1;
            }
        }
        if (lane == j) mine_e = (win_e >= 0) ? win_e : 0;
        if (vec4) {
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                if ((i >> 2) * 128 + lane * 4 + (i & 3) == win_e) key_hi[i] = 0u;
            }
        } else {
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                if (lane + 32 * i == win_e) key_hi[i] = 0u;
            }
        }
    }
    const int e = mine_e;
    const float chosen =
        lane < k ? (1.0f / (1.0f + expf(-lrow[e]))) : 0.0f;
    float total = 0;
    for (int j = 0; j < k; ++j)
        total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), j));
    const float mult = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[(long)r * ip + lane] = e;
        weights[(long)r * wp + lane] = chosen * mult;
    }
    return e;
}

/* 8-wave parallel exact top-k for a single row (NW == 8, M == 1, ne <= 32 * OWN <= 512, k <= 32).
 * All 8 waves must call this collectively; `cand` is an LDS array of at least `8 * 32` u64 slots.
 * Bit-identical to router_sigmoid_row<OWN> for all inputs (NaNs, ties, ne < 512, k <= 32).
 * Wave 0 lanes < k return their selected expert id; other threads return 0. */
template <int OWN>
__device__ __forceinline__ int router_sigmoid_row_par8(
    unsigned long long* cand, const float* logits, const float* bias, int* ids, float* weights,
    long lp, long bp, long ip, long wp, int r, int ne, int k, int norm, float factor,
    int wave, int lane, int logit_bias = 0) {
    constexpr int OWN_W = (OWN + 7) / 8; /* 2 for OWN <= 16 (64 experts/wave = 512 total) */
    uint32_t key_hi[OWN_W];
    const int base_e = wave * (32 * OWN_W);
#pragma unroll
    for (int i = 0; i < OWN_W; ++i) {
        const int e = base_e + lane + 32 * i, s = e < ne ? e : 0;
        const float x = logits[(long)r * lp + s];
        const float b = bias ? bias[(long)s * bp] : 0.0f;
        const float rank = (logit_bias ? x : router_fast_sigmoid(x)) + b;
        key_hi[i] = e < ne ? router_rank_hi(rank) : 0u;
    }
    unsigned long long mine = 0ull;
    for (int j = 0; j < k; ++j) {
        uint32_t b_hi = 0u;
        int b_e = 0;
#pragma unroll
        for (int i = 0; i < OWN_W; ++i) {
            const uint32_t kh = key_hi[i];
            if (kh > b_hi) {
                b_hi = kh;
                b_e = base_e + lane + 32 * i;
            }
        }
        unsigned long long best =
            b_hi ? (((unsigned long long)b_hi << 32) | (uint32_t)~b_e) : 0ull;
        best = router_wave_max(best);
        if (lane == j) mine = best;
        const int win_e = best ? (int)~(uint32_t)best : -1;
#pragma unroll
        for (int i = 0; i < OWN_W; ++i) {
            if (base_e + lane + 32 * i == win_e) key_hi[i] = 0u;
        }
    }
    if (lane < k) cand[wave * k + lane] = mine;
    lds_barrier();

    int out_e = 0;
    if (wave == 0) {
        const int nc = 8 * k;
        unsigned long long m2 = 0ull;
        if (k <= 16) {
            unsigned long long mk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = lane + 32 * i;
                mk[i] = idx < nc ? cand[idx] : 0ull;
            }
            unsigned long long below = ~0ull;
            for (int j = 0; j < k; ++j) {
                unsigned long long best = 0ull;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned long long c = mk[i] < below ? mk[i] : 0ull;
                    best = c > best ? c : best;
                }
                best = router_wave_max(best);
                if (lane == j) m2 = best;
                below = best;
            }
        } else {
            unsigned long long mk[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = lane + 32 * i;
                mk[i] = idx < nc ? cand[idx] : 0ull;
            }
            unsigned long long below = ~0ull;
            for (int j = 0; j < k; ++j) {
                unsigned long long best = 0ull;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned long long c = mk[i] < below ? mk[i] : 0ull;
                    best = c > best ? c : best;
                }
                best = router_wave_max(best);
                if (lane == j) m2 = best;
                below = best;
            }
        }
        out_e = m2 ? (int)~(uint32_t)m2 : 0;
        const float chosen =
            lane < k ? (1.0f / (1.0f + expf(-logits[(long)r * lp + out_e]))) : 0.0f;
        float total = 0.0f;
        for (int j = 0; j < k; ++j)
            total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), j));
        const float mult = norm ? factor / (total + 1e-20f) : factor;
        if (lane < k) {
            ids[(long)r * ip + lane] = out_e;
            weights[(long)r * wp + lane] = chosen * mult;
        }
    }
    return out_e;
}

/* A wave a row, up to 32 rows a workgroup: the standalone selection's grid rule. */
constexpr int sigmoid_waves(int M) { return M <= 8 ? 8 : M <= 16 ? 16 : 32; }

}  /* namespace */
}  /* namespace r2d_routersigmoid */

#endif  /* R2D_ROUTER_SIGMOID_H */
