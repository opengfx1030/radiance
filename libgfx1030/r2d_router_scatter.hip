/* Derived from libr4d/r4d_moe.hip and libr4d/r4d_glm.hip by the libr2d rename transform
 * (2026-10-26); see libr2d/README.md. */
// r2d_router_scatter.hip -- the two fused router rows: the selection and moe_scatter's stable sort
// in one workgroup.
//
//   router_topk_scatter          softmax + exact top_k over bf16 logits, then the sort
//   router_sigmoid_topk_scatter  sigmoid routing + correction bias over f32 logits, then the sort
//                                (and, where the layer has one, the ungated shared arm's gate of 1)
//
// At decode each half is a single workgroup moving about a kilobyte, so each launch is mostly
// dispatch floor and barriers, once per MoE layer per step. Neither op is WMMA code: the selection
// is the wave-local row function of r2d_router_topk.h / r2d_router_sigmoid.h and the sort is
// r2d_moe_sort.h's, so the port is plumbing only.
//
// Byte-identical to the unfused pair (r2d_selftest asserts it on all five outputs): the selection
// and placement are the same device functions, wave-local and stable. Slots reach the sort through
// LDS, not `expert_ids`: each row's lanes write their slot's expert (relative to the slice, or -1)
// into the sort's slot list, so the one barrier between the halves orders LDS only. There is no
// barrier before the rows (each thread zeroes the histogram on its way in), since a top barrier
// would wait for the workgroup's last wave to launch.
//
// The one difference from the pair is a row with fewer live experts than top_k (NaN logits): the
// standalone sort reads its unselected slots from whatever `expert_ids` held, this one records them
// as dropped. A sigmoid row with fewer finite ranks than top_k writes expert 0 into its slot, which
// is what the standalone selection writes, so that family has no such difference.
//
// The rows are a loop, not an early return, because every thread must reach the barrier. T =
// M * top_k must fit kScatterSmall, checked here and by the architecture before declaring the op.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_moe_sort.h"
#include "r2d_router_topk.h"
#include "r2d_router_sigmoid.h"
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>

#define R2D_RS_CHK() do { hipError_t e_ = hipGetLastError();                      \
                           if (e_ != hipSuccess) return R2D_NO(RAD_E_DEVICE); } while (0)

namespace {

using r2d_moesort::kMaxExpert;
using r2d_moesort::kScatterSmall;
using r2d_moesort::Protect;
using r2d_moesort::protect_of;
using r2d_moesort::scatter_small_place;
using r2d_moesort::ScatterLds;
using r2d_moesort::sort_place;

constexpr uint32_t kWave = 32;

/* Two different expert counts: the selection runs over the whole (replicated) router, `n_expert`,
 * while the sort runs over this rank's slice, `n_local`, dropping the rest (512 against 254 at two
 * ranks here). Passing one count to both would let the sort index its histogram out of range. */
template <uint32_t MAXOWN, uint32_t NW>
__global__ __launch_bounds__(NW * kWave) void router_topk_scatter_kernel(
    const uint16_t* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld, int norm,
    int32_t base, Protect prot) {
    __shared__ ScatterLds<NW> sl;
    const uint32_t wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (uint32_t e = threadIdx.x; e < n_local; e += blockDim.x) sl.cnt[e] = 0;
    const r2d_routertopk::SlotSink snk{sl.e, base, n_local, prot};
    for (uint32_t m = wave; m < M; m += NW)
        r2d_routertopk::router_topk_row<MAXOWN>(lg, ids, w, m, n_expert, top_k, lg_ld, norm, lane,
                                                snk);
    lds_barrier();
    scatter_small_place(sorted, off, cnt, M * top_k, n_local, sl);
}

/* router_sigmoid_topk, then moe_scatter over its ids, then the `fill` of an ungated shared arm's
 * gate with 1, in one workgroup. INV also writes the inverse, as moe_scatter_inv does. */
template <int OWN, uint32_t NW, bool INV, class CH = R2dUnchained>
__global__ __launch_bounds__(NW * kWave) void
    router_sigmoid_scatter_kernel(const float* logits, const float* bias, int* ids, float* weights,
                                  int32_t* sorted, int32_t* off, int32_t* cnt, uint16_t* gate,
                                  int32_t* inv, long lp, long bp, long ip, long wp, long gp,
                                  int m, int ne, int n_local, int k, int norm, float factor,
                                  int base, Protect prot, int logit_bias) {
    if constexpr (CH::on) r2d_chain_wait();
    __shared__ ScatterLds<NW> sl;
    __shared__ unsigned long long cand[NW == 8u ? (8 * 32) : 1];
    const uint32_t lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int e = (int)threadIdx.x; e < n_local; e += (int)(NW * kWave)) sl.cnt[e] = 0;
    if constexpr (NW == 8u) {
        if (m == 1) {
            const int e = r2d_routersigmoid::router_sigmoid_row_par8<OWN>(
                              cand, logits, bias, ids, weights, lp, bp, ip, wp, 0, ne, k, norm,
                              factor, (int)wave, (int)lane, logit_bias) - base;
            if (wave == 0u) {
                if (lane < (uint32_t)k)
                    sl.e[(int)lane] =
                        e >= 0 && e < n_local ? sort_place(e, (uint32_t)n_local, prot) : -1;
                if (gate && lane == 0u) gate[0] = f32_to_bf16(1.0f);
            }
            lds_barrier();
            scatter_small_place<NW, INV>(sorted, off, cnt, (uint32_t)k, (uint32_t)n_local, sl, inv);
            if constexpr (CH::on) r2d_chain_done();
            return;
        }
    }
    /* No loop-carried barrier: a row writes only its own LDS slots and the gate, so the single
     * barrier before the sort is enough. */
    for (int r = (int)wave; r < m; r += (int)NW) {
        const int e = r2d_routersigmoid::router_sigmoid_row<OWN>(
                          logits, bias, ids, weights, lp, bp, ip, wp, r, ne, k, norm, factor,
                          (int)lane, logit_bias) - base;
        if (lane < (uint32_t)k)
            sl.e[r * k + (int)lane] =
                e >= 0 && e < n_local ? sort_place(e, (uint32_t)n_local, prot) : -1;
        if (gate && lane == 0) gate[(long)r * gp] = f32_to_bf16(1.0f);
    }
    lds_barrier();
    scatter_small_place<NW, INV>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, inv);
    if constexpr (CH::on) r2d_chain_done();
}

/* ============================================================================
 * router_sigmoid_gemm_topk_scatter_bf16:
 *   Fused BF16 router GEMM (F32 logits) + sigmoid correction-bias top-k +
 *   stable counting sort in ONE launch.
 *   - Skinny decode (M <= 8, K >= 256, K % 256 == 0): 8-wave/WG coalesced BF16 GEMV
 *     (1 expert row/wave = 8 experts/WG, grid.y=1 with BM in {1,4,8} covering M=1..8 in one pass,
 *     pre-chain_wait_vec static weight prefetch, exact BF16->FP32 FMA, DPP wave reduction,
 *     zero ds_bpermute / flat_load).
 *   - Medium-M / unaligned-K (M = 9..64 or K % 256 != 0): 16-wave/WG coalesced BF16 GEMM
 *     (1 expert col/wave, 8-row passes reusing W, exact BF16->FP32 FMA, V <= 64, PRIV = 0).
 *   - Last-arriving WG (instance-owned atomic counter) runs r2d_routersigmoid::router_sigmoid_row
 *     + scatter_small_place in static LDS (<= 16.5 KiB).
 * ============================================================================ */

constexpr long long kRsgMaxM = 64;
constexpr uint32_t kRsgCtrStride = 16;
constexpr uint32_t kRsgCtrSlots  = 4096;

struct RsgGeom {
    uint32_t M, K, n_expert, n_local, top_k;
    int32_t  norm, base, logit_bias;
    float    factor;
};

template <uint32_t NW, uint32_t MAX_T = kScatterSmall, bool PAR_M1 = false>
struct RsgSmem {
    unsigned int is_last;
    unsigned long long cand[PAR_M1 ? (8 * 32) : 1];
    ScatterLds<NW, MAX_T> sl;
};

typedef __attribute__((address_space(1))) const r2d_u32x4* rsg_gu4;

__device__ __forceinline__ r2d_u32x4 rsg_ld128(const uint8_t* p, uint32_t off) {
    return *(rsg_gu4)(p + off);
}

__device__ __forceinline__ float rsg_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ float rsg_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xffff0000u);
}

template <int OWN, uint32_t NW, bool INV, uint32_t MAX_T = kScatterSmall, bool PAR_M1 = false>
__device__ __forceinline__ void rsg_arrive_and_scatter(
    RsgSmem<NW, MAX_T, PAR_M1>& sm, const float* __restrict__ bias, float* lg, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, int32_t* __restrict__ inv, unsigned int* __restrict__ ctr,
    long lp, long bp, long ip, long wp, RsgGeom g, Protect prot,
    uint32_t tid, uint32_t wave, uint32_t lane) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0u) {
        const unsigned int total_blks = gridDim.x * gridDim.y;
        const unsigned int prev =
            __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned int last = (prev + 1u == total_blks) ? 1u : 0u;
        if (last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        sm.is_last = last;
    }
    lds_barrier();
    if (sm.is_last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (int e = (int)tid; e < (int)g.n_local; e += (int)(NW * kWave)) sm.sl.cnt[e] = 0;
        if constexpr (PAR_M1) {
            /* Launched with BM == 1 only when M == 1; loop stays generic for BM. */
            for (int r = 0; r < (int)g.M; ++r) {
                const int e = r2d_routersigmoid::router_sigmoid_row_par8<OWN>(
                                  sm.cand, lg, bias, ids, weights, lp, bp, ip, wp, r,
                                  (int)g.n_expert, (int)g.top_k, g.norm, g.factor, (int)wave,
                                  (int)lane, g.logit_bias) -
                              g.base;
                if (wave == 0u && lane < g.top_k)
                    sm.sl.e[r * (int)g.top_k + (int)lane] =
                        e >= 0 && e < (int)g.n_local ? sort_place(e, g.n_local, prot) : -1;
                if (r + 1 < (int)g.M) lds_barrier();
            }
        } else {
            for (int r = (int)wave; r < (int)g.M; r += (int)NW) {
                const int e = r2d_routersigmoid::router_sigmoid_row<OWN>(
                                  lg, bias, ids, weights, lp, bp, ip, wp, r, (int)g.n_expert,
                                  (int)g.top_k, g.norm, g.factor, (int)lane, g.logit_bias) - g.base;
                if (lane < g.top_k)
                    sm.sl.e[r * (int)g.top_k + (int)lane] =
                        e >= 0 && e < (int)g.n_local ? sort_place(e, g.n_local, prot) : -1;
            }
        }
        lds_barrier();
        scatter_small_place<NW, INV, MAX_T>(sorted, off, cnt, g.M * g.top_k, g.n_local, sm.sl, inv);
    }
}

template <int OWN, int BM, bool INV, class CH = R2dUnchained>
__global__ __launch_bounds__(8 * kWave) void router_sigmoid_gemv_scatter_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const float* __restrict__ bias, float* lg, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, int32_t* __restrict__ inv, unsigned int* __restrict__ ctr,
    long lp, long bp, long ip, long wp, RsgGeom g, Protect prot) {
    static_assert(BM == 1 || BM == 4 || BM == 8, "supported GEMV row tiles");
    constexpr uint32_t kNW = 8u;
    constexpr uint32_t kSmallT = 256u; /* M <= 8, top_k <= 32 -> T <= 256: <= 9.3 KiB LDS (4 WG/CU) */
    constexpr bool kParM1 = (BM == 1);
    __shared__ RsgSmem<kNW, kSmallT, kParM1> sm;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    const int M = (int)g.M;
    const int K = (int)g.K;
    const int N = (int)g.n_expert;
    /* 1 expert row per wave (8 experts/WG -> 64 WGs for ne=512, saturating 72-CU V620 DRAM
     * bandwidth instead of leaving 40 CUs idle at 32 WGs, while halving VGPR pressure). */
    const uint32_t row = blockIdx.x * kNW + wave;
    const int iters = K >> 8;
    constexpr size_t kStepBytes = 256u * sizeof(uint16_t);
    const uint32_t lane_off = lane * 16u;
    const uint8_t* pw = (const uint8_t*)(W + (size_t)(row < (uint32_t)N ? row : 0u) * (size_t)K);

    /* Prefetch initial static router weights before r2d_chain_wait_vec() so DRAM/MALL weight
     * fetches overlap with the preceding op's tail. Cached loads beat NT by +12% on M=1 and keep
     * the 3 MiB router weights warm in L2/MALL across the single-pass BM in {1,4,8} grid.y=1 tile. */
    r2d_u32x4 wpf0 = { 0u, 0u, 0u, 0u }, wpf1 = { 0u, 0u, 0u, 0u };
    if (row < (uint32_t)N && iters > 0) {
        wpf0 = rsg_ld128(pw, lane_off);
        if (iters >= 2) wpf1 = rsg_ld128(pw + kStepBytes, lane_off);
    }
    if constexpr (CH::on) r2d_chain_wait_vec();

    const int m0 = (int)blockIdx.y * BM;
    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (row < (uint32_t)N && iters > 0) {
        if constexpr (BM == 1) {
            const uint8_t* pa0 = (const uint8_t*)A;
            auto fma1 = [&](r2d_u32x4 w0, r2d_u32x4 a) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    acc[0] = __builtin_fmaf(rsg_bf16_lo(a[p]), rsg_bf16_lo(w0[p]), acc[0]);
                    acc[0] = __builtin_fmaf(rsg_bf16_hi(a[p]), rsg_bf16_hi(w0[p]), acc[0]);
                }
            };
            if (iters >= 2) {
                r2d_u32x4 w0 = wpf0, w1 = wpf1;
                r2d_u32x4 a0 = rsg_ld128(pa0, lane_off);
                r2d_u32x4 a1 = rsg_ld128(pa0 + kStepBytes, lane_off);
                int t = 2;
                for (; t + 1 < iters; t += 2) {
                    pw += 2u * kStepBytes;
                    pa0 += 2u * kStepBytes;
                    const r2d_u32x4 nw0 = rsg_ld128(pw, lane_off);
                    const r2d_u32x4 nw1 = rsg_ld128(pw + kStepBytes, lane_off);
                    const r2d_u32x4 na0 = rsg_ld128(pa0, lane_off);
                    const r2d_u32x4 na1 = rsg_ld128(pa0 + kStepBytes, lane_off);
                    __builtin_amdgcn_sched_barrier(0);
                    fma1(w0, a0);
                    fma1(w1, a1);
                    __builtin_amdgcn_sched_barrier(0);
                    w0 = nw0; w1 = nw1; a0 = na0; a1 = na1;
                }
                if (t < iters) {
                    pw += 2u * kStepBytes;
                    pa0 += 2u * kStepBytes;
                    const r2d_u32x4 nw0 = rsg_ld128(pw, lane_off);
                    const r2d_u32x4 na0 = rsg_ld128(pa0, lane_off);
                    __builtin_amdgcn_sched_barrier(0);
                    fma1(w0, a0);
                    fma1(w1, a1);
                    __builtin_amdgcn_sched_barrier(0);
                    fma1(nw0, na0);
                } else {
                    fma1(w0, a0);
                    fma1(w1, a1);
                }
            } else {
                const r2d_u32x4 a0 = rsg_ld128(pa0, lane_off);
                fma1(wpf0, a0);
            }
        } else {
            const uint8_t* pa[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const int rm = (m0 + m < M) ? (m0 + m) : (M - 1);
                pa[m] = (const uint8_t*)(A + (size_t)rm * (size_t)K);
            }
            auto fma_chunk = [&](r2d_u32x4 wv, const r2d_u32x4 (&ab)[BM]) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float wa = rsg_bf16_lo(wv[p]), wb = rsg_bf16_hi(wv[p]);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        acc[m] = __builtin_fmaf(rsg_bf16_lo(ab[m][p]), wa, acc[m]);
                        acc[m] = __builtin_fmaf(rsg_bf16_hi(ab[m][p]), wb, acc[m]);
                    }
                }
            };
            r2d_u32x4 wc = wpf0;
            r2d_u32x4 ab[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) ab[m] = rsg_ld128(pa[m], lane_off);
            for (int t = 1; t < iters; ++t) {
                pw += kStepBytes;
                const r2d_u32x4 wn = (t == 1) ? wpf1 : rsg_ld128(pw, lane_off);
                r2d_u32x4 an[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    pa[m] += kStepBytes;
                    an[m] = rsg_ld128(pa[m], lane_off);
                }
                __builtin_amdgcn_sched_barrier(0);
                fma_chunk(wc, ab);
                __builtin_amdgcn_sched_barrier(0);
                wc = wn;
#pragma unroll
                for (int m = 0; m < BM; ++m) ab[m] = an[m];
            }
            fma_chunk(wc, ab);
        }

        /* Wave-32 DPP sum (zero ds_bpermute_b32) + store f32 logits. */
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float s0 = r2d_wave_sum(acc[m]);
            if (lane == 0u && m0 + m < M) lg[(size_t)(m0 + m) * (size_t)lp + (size_t)row] = s0;
        }
    }

    rsg_arrive_and_scatter<OWN, kNW, INV, kSmallT, kParM1>(
        sm, bias, lg, ids, weights, sorted, off, cnt, inv, ctr, lp, bp, ip, wp, g, prot, tid, wave,
        lane);
    if constexpr (CH::on) r2d_chain_done();
}

/* Single-pass fused router GEMM + scatter for M = 9..16 (when K % 256 == 0):
 * 8 waves/WG (256 thr, 64 WGs on 72 CUs for ne=512), loads W ONCE and reuses it
 * across all M <= 16 rows with double-buffered W prefetch and exact BF16->FP32 FMA order. */
template <int OWN, bool INV, class CH = R2dUnchained>
__global__ __launch_bounds__(8 * kWave) void router_sigmoid_gemm16_scatter_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const float* __restrict__ bias, float* lg, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, int32_t* __restrict__ inv, unsigned int* __restrict__ ctr,
    long lp, long bp, long ip, long wp, RsgGeom g, Protect prot) {
    constexpr uint32_t kNW = 8u;
    constexpr uint32_t kSmallT16 = 512u; /* M <= 16, top_k <= 32 -> T <= 512 */
    constexpr int BM = 16;
    __shared__ RsgSmem<kNW, kSmallT16, false> sm;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int M = (int)g.M, K = (int)g.K, N = (int)g.n_expert;
    const uint32_t col = blockIdx.x * kNW + wave;
    const int iters = K >> 8;
    constexpr size_t kStepBytes = 256u * sizeof(uint16_t);
    const uint32_t lane_off = lane * 16u;
    const uint8_t* pw = (const uint8_t*)(W + (size_t)(col < (uint32_t)N ? col : 0u) * (size_t)K);

    r2d_u32x4 wpf0 = { 0u, 0u, 0u, 0u }, wpf1 = { 0u, 0u, 0u, 0u };
    if (col < (uint32_t)N && iters > 0) {
        wpf0 = rsg_ld128(pw, lane_off);
        if (iters >= 2) wpf1 = rsg_ld128(pw + kStepBytes, lane_off);
    }
    if constexpr (CH::on) r2d_chain_wait_vec();

    if (col < (uint32_t)N && iters > 0) {
        float acc[BM];
        const uint8_t* pa[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[m] = 0.0f;
            const int rm = (m < M) ? m : (M - 1);
            pa[m] = (const uint8_t*)(A + (size_t)rm * (size_t)K);
        }
        r2d_u32x4 wc = wpf0;
        for (int t = 0; t < iters; ++t) {
            const uint32_t k_off = (uint32_t)t * (uint32_t)kStepBytes;
            r2d_u32x4 wn{};
            if (t + 1 < iters) {
                wn = (t == 0) ? wpf1 : rsg_ld128(pw, (uint32_t)(t + 1) * (uint32_t)kStepBytes + lane_off);
            }
            __builtin_amdgcn_sched_barrier(0);
            float wf[8];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                wf[2 * p]     = rsg_bf16_lo(wc[p]);
                wf[2 * p + 1] = rsg_bf16_hi(wc[p]);
            }
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const r2d_u32x4 av = rsg_ld128(pa[m], k_off + lane_off);
                float a = acc[m];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    a = __builtin_fmaf(rsg_bf16_lo(av[p]), wf[2 * p], a);
                    a = __builtin_fmaf(rsg_bf16_hi(av[p]), wf[2 * p + 1], a);
                }
                acc[m] = a;
            }
            __builtin_amdgcn_sched_barrier(0);
            wc = wn;
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float s = r2d_wave_sum(acc[m]);
            if (lane == 0u && m < M)
                lg[(size_t)m * (size_t)lp + (size_t)col] = s;
        }
    }

    rsg_arrive_and_scatter<OWN, kNW, INV, kSmallT16>(
        sm, bias, lg, ids, weights, sorted, off, cnt, inv, ctr, lp, bp, ip, wp, g, prot, tid, wave,
        lane);
    if constexpr (CH::on) r2d_chain_done();
}

/* Medium-M (M = 9..64) and unaligned-K (K % 256 != 0, K % 16 == 0) fused router kernel:
 * 16 waves/WG (512 threads), 1 expert column per wave (gridDim.x = ceil(ne / 16)),
 * 8-row passes over M reusing each 128-bit weight load across 8 activation rows. */
template <int OWN, bool INV, class CH = R2dUnchained>
__global__ __launch_bounds__(16 * kWave) void router_sigmoid_gemm_scatter_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const float* __restrict__ bias, float* lg, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, int32_t* __restrict__ inv, unsigned int* __restrict__ ctr,
    long lp, long bp, long ip, long wp, RsgGeom g, Protect prot) {
    constexpr uint32_t kNW = 16u;
    __shared__ RsgSmem<kNW> sm;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int M = (int)g.M, K = (int)g.K, N = (int)g.n_expert;
    const uint32_t col = blockIdx.x * kNW + wave;
    const uint32_t k0 = lane * 8u;

    r2d_u32x4 w0_pf = { 0u, 0u, 0u, 0u };
    const uint8_t* const wrow = (const uint8_t*)(W + (size_t)(col < (uint32_t)N ? col : 0u) * (size_t)K);
    if (col < (uint32_t)N && k0 < (uint32_t)K) w0_pf = rsg_ld128(wrow, k0 * 2u);
    if constexpr (CH::on) r2d_chain_wait_vec();

    if (col < (uint32_t)N) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            float acc[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            const uint8_t* pa[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rm = (m0 + r < M) ? (m0 + r) : (M - 1);
                pa[r] = (const uint8_t*)(A + (size_t)rm * (size_t)K);
            }
            for (uint32_t k = k0; k < (uint32_t)K; k += 256u) {
                const r2d_u32x4 wv = (m0 == 0 && k == k0) ? w0_pf : rsg_ld128(wrow, k * 2u);
                float wf[8];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    wf[2 * p]     = rsg_bf16_lo(wv[p]);
                    wf[2 * p + 1] = rsg_bf16_hi(wv[p]);
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const r2d_u32x4 av = rsg_ld128(pa[r], k * 2u);
                    float a = acc[r];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        a = __builtin_fmaf(rsg_bf16_lo(av[p]), wf[2 * p], a);
                        a = __builtin_fmaf(rsg_bf16_hi(av[p]), wf[2 * p + 1], a);
                    }
                    acc[r] = a;
                }
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float s = r2d_wave_sum(acc[r]);
                if (lane == 0u && m0 + r < M)
                    lg[(size_t)(m0 + r) * (size_t)lp + (size_t)col] = s;
            }
        }
    }

    rsg_arrive_and_scatter<OWN, kNW, INV>(
        sm, bias, lg, ids, weights, sorted, off, cnt, inv, ctr, lp, bp, ip, wp, g, prot, tid, wave,
        lane);
    if constexpr (CH::on) r2d_chain_done();
}

struct RsgCtrBlock {
    unsigned int* base = nullptr;
    uint32_t next = 0;
    uint32_t live = 0;
    RsgCtrBlock* next_blk = nullptr;
};
struct RsgInst {
    int dev = 0;
    RsgCtrBlock* blk = nullptr;
    unsigned int* ctr = nullptr;
};
std::mutex g_rsg_mu;
std::map<int, RsgCtrBlock*> g_rsg_blocks;

}  /* namespace */

/* The pair in one launch. Operands are the two ops' own, selection first: logits -> expert_ids,
 * expert_w, sorted_tok, expert_offset, expert_count. The checks are the two shims' checks.
 *
 * It refuses, rather than falls back, when the sort would not fit one workgroup, so the op's cost
 * does not hinge on a hidden bound; the architecture checks the same before declaring it. */
extern "C" int r2d_rad_router_topk_scatter(const RadArgs* a, RadStream s) {
    const RadTensor* lg     = r2d_opt(a, 0);
    const RadTensor* ids    = r2d_opt(a, 1);
    const RadTensor* w      = r2d_opt(a, 2);
    const RadTensor* sorted = r2d_opt(a, 3);
    const RadTensor* off    = r2d_opt(a, 4);
    const RadTensor* cnt    = r2d_opt(a, 5);
    if (!lg || !ids || !w || !sorted || !off || !cnt) return R2D_NO(RAD_E_INVAL);
    if (!lg->data || !ids->data || !w->data || !sorted->data || !off->data || !cnt->data)
        return R2D_NO(RAD_E_INVAL);

    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    /* Absent means no expert parallelism: the slice is the whole router. */
    const long long n_local  = r2d_geti_or(a, "n_local", n_expert);
    const long long top_k    = r2d_geti_or(a, "top_k", 0);
    const long long norm     = r2d_geti_or(a, "norm", 0);
    const long long base     = r2d_geti_or(a, "expert_base", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || top_k > n_expert)
        return R2D_NO(RAD_E_SHAPE);
    if (top_k > (long long)kWave) return R2D_NO(RAD_E_SHAPE);
    if (n_local <= 0 || n_local > n_expert) return R2D_NO(RAD_E_SHAPE);
    if (base < 0 || base + n_local > n_expert) return R2D_NO(RAD_E_SHAPE);
    Protect prot;
    const int prc = protect_of(a, n_local, &prot);
    if (prc != RAD_OK) return prc;
    if (lg->dtype != RAD_BF16 || w->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);

    long long M = 0;
    const long long lg_ld = r2d_rows_pitch(lg, n_expert, &M);
    if (lg_ld < 0 || M <= 0) return R2D_NO(RAD_E_STRIDE);
    if (!r2d_contig(ids) || !r2d_contig(w) || !r2d_contig(sorted) || !r2d_contig(off) ||
        !r2d_contig(cnt)) return R2D_NO(RAD_E_STRIDE);

    const long long T = M * top_k;
    if (T > (long long)kScatterSmall) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(ids) < T || r2d_numel(w) < T) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(sorted) < T) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(off) < n_local + 1 || r2d_numel(cnt) < n_local) return R2D_NO(RAD_E_SHAPE);

    /* One wave per row, rounded to a power of two between 8 and 32 waves (r2d_router_topk.h). The
     * narrowest instantiation, as in the standalone selection. */
    const uint32_t nw = r2d_routertopk::scatter_waves((uint32_t)M);
#define R2D_RTS_L(OWN, NWV)                                                                     \
    R2D_EMIT(s, (router_topk_scatter_kernel<OWN, NWV>), dim3(1), dim3((NWV) * kWave), 0,        \
              (const uint16_t*)lg->data, (int32_t*)ids->data, (uint16_t*)w->data,                \
              (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data, (uint32_t)M,     \
              (uint32_t)n_expert, (uint32_t)n_local, (uint32_t)top_k, (uint32_t)lg_ld, (int)norm, \
              (int32_t)base, prot)
    int rc;
    if (n_expert <= (long long)(8 * kWave)) {
        if      (nw == 8)  rc = R2D_RTS_L(8, 8);
        else if (nw == 16) rc = R2D_RTS_L(8, 16);
        else               rc = R2D_RTS_L(8, 32);
    } else {
        if      (nw == 8)  rc = R2D_RTS_L(16, 8);
        else if (nw == 16) rc = R2D_RTS_L(16, 16);
        else               rc = R2D_RTS_L(16, 32);
    }
#undef R2D_RTS_L
    if (rc != RAD_OK) return rc;
    R2D_RS_CHK();
    return RAD_OK;
}
/* Operands: router_sigmoid_topk's four, moe_scatter's three outputs, then the optional gate and the
 * optional inverse. The sort is the single-workgroup form, so M * top_k must fit it; a larger pass
 * is refused rather than served at another cost. */
extern "C" int r2d_rad_router_sigmoid_topk_scatter(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return R2D_NO(RAD_E_INVAL);
    const RadTensor &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const RadTensor *sorted = &a->t[4], *off = &a->t[5], *cnt = &a->t[6];
    const RadTensor* gate = a->n_t > 7 ? r2d_opt(a, 7) : nullptr;
    const RadTensor* inv  = a->n_t > 8 ? r2d_opt(a, 8) : nullptr;
    const long ne = r2d_geti_or(a, "n_expert", 0), k = r2d_geti_or(a, "top_k", 0);
    const long nl = r2d_geti_or(a, "n_local", ne), base = r2d_geti_or(a, "expert_base", 0);
    const float factor = (float)r2d_getf(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 ||
        w.dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (gate && gate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32))
        return R2D_NO(RAD_E_DTYPE);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || !sorted->data || !off->data ||
        !cnt->data || lg.rank != 2 || lg.shape[0] < 1 || lg.shape[1] != ne || bias.rank != 1 ||
        bias.shape[0] != ne || ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] ||
        w.shape[0] != lg.shape[0] || ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 ||
        ids.stride[1] != 1 || w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k ||
        w.stride[0] < k || bias.stride[0] < 1)
        return R2D_NO(RAD_E_SHAPE);
    const long m = lg.shape[0], T = m * k;
    if (T > (long)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !r2d_contig(sorted) || !r2d_contig(off) || !r2d_contig(cnt) ||
        r2d_numel(sorted) < T || r2d_numel(off) < nl + 1 || r2d_numel(cnt) < nl ||
        (inv && (!r2d_contig(inv) || r2d_numel(inv) < T)))
        return R2D_NO(RAD_E_SHAPE);
    long long grows = 0;
    const long long gp = gate ? r2d_rows_pitch(gate, 1, &grows) : 0;
    if (gate && (gp < 1 || grows < m)) return R2D_NO(RAD_E_SHAPE);
    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;
    const int norm = (int)(r2d_geti_or(a, "norm", 0) != 0);
    const int logit_bias = (int)(r2d_geti_or(a, "logit_bias", 0) != 0);

    const int nw = r2d_routersigmoid::sigmoid_waves((int)m);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && m <= 64;
#define R2D_RSS_I(OWN, NW, INV)                                                                  \
    do {                                                                                          \
        rc = chain ? R2D_EMIT(s, (router_sigmoid_scatter_kernel<OWN, NW, INV, r4dchain>), dim3(1), \
                       dim3((NW) * kWave), 0, (const float*)lg.data,                              \
                       (const float*)bias.data, (int*)ids.data, (float*)w.data,                    \
                       (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,           \
                       gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,                          \
                       inv ? (int32_t*)inv->data : (int32_t*)nullptr, (long)lg.stride[0],          \
                       (long)bias.stride[0], (long)ids.stride[0], (long)w.stride[0], (long)gp,     \
                       (int)m, (int)ne, (int)nl, (int)k, norm, factor, (int)base, prot, logit_bias) \
                   : R2D_EMIT(s, (router_sigmoid_scatter_kernel<OWN, NW, INV, R2dUnchained>), dim3(1), \
                       dim3((NW) * kWave), 0, (const float*)lg.data,                              \
                       (const float*)bias.data, (int*)ids.data, (float*)w.data,                    \
                       (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,           \
                       gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,                          \
                       inv ? (int32_t*)inv->data : (int32_t*)nullptr, lg.stride[0],                \
                       bias.stride[0], ids.stride[0], w.stride[0], (long)gp, (int)m, (int)ne,      \
                       (int)nl, (int)k, norm, factor, (int)base, prot, logit_bias);                \
        if (rc != RAD_OK) return rc;                                                              \
    } while (0)
#define R2D_RSS(OWN, NW)                                                                         \
    do {                                                                                          \
        if (inv) R2D_RSS_I(OWN, NW, true);                                                       \
        else     R2D_RSS_I(OWN, NW, false);                                                      \
    } while (0)
    int rc = RAD_OK;
    if (ne <= 9 * 32) {
        if (nw == 8)       R2D_RSS(9, 8u);
        else if (nw == 16) R2D_RSS(9, 16u);
        else               R2D_RSS(9, 32u);
    } else {
        if (nw == 8)       R2D_RSS(16, 8u);
        else if (nw == 16) R2D_RSS(16, 16u);
        else               R2D_RSS(16, 32u);
    }
#undef R2D_RSS
#undef R2D_RSS_I
    if (rc != RAD_OK) return rc;
    R2D_RS_CHK();
    return RAD_OK;
}

extern "C" int r2d_rad_router_sigmoid_gemm_topk_scatter_init(const RadParam*, int, int, int,
                                                             void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_rsg_mu);
    RsgCtrBlock*& head = g_rsg_blocks[dev];
    if (!head || head->next >= kRsgCtrSlots) {
        const size_t bytes = (size_t)kRsgCtrSlots * kRsgCtrStride * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        RsgCtrBlock* nb = new RsgCtrBlock;
        nb->base = (unsigned int*)p;
        nb->next_blk = head;
        head = nb;
    }
    RsgInst* in = new RsgInst;
    in->dev = dev;
    in->blk = head;
    in->ctr = head->base + (size_t)head->next * kRsgCtrStride;
    ++head->next;
    ++head->live;
    *out = in;
    return RAD_OK;
}

extern "C" void r2d_rad_router_sigmoid_gemm_topk_scatter_fini(void* inst) {
    RsgInst* in = (RsgInst*)inst;
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_rsg_mu);
    RsgCtrBlock* blk = in->blk;
    if (blk && blk->live > 0 && --blk->live == 0) {
        int prev = 0;
        const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                           hipSetDevice(in->dev) == hipSuccess;
        (void)hipFree(blk->base);
        if (moved) (void)hipSetDevice(prev);
        auto it = g_rsg_blocks.find(in->dev);
        if (it != g_rsg_blocks.end()) {
            RsgCtrBlock** pp = &it->second;
            while (*pp && *pp != blk) pp = &(*pp)->next_blk;
            if (*pp == blk) *pp = blk->next_blk;
            if (!it->second) g_rsg_blocks.erase(it);
        }
        delete blk;
    }
    delete in;
}

extern "C" int r2d_rad_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R2D_NO(RAD_E_INVAL);
    const RadTensor* x      = r2d_opt(a, 0);
    const RadTensor* w      = r2d_opt(a, 1);
    const RadTensor* bias   = r2d_opt(a, 2);
    const RadTensor* lg     = r2d_opt(a, 3);
    const RadTensor* ids    = r2d_opt(a, 4);
    const RadTensor* ew     = r2d_opt(a, 5);
    const RadTensor* sorted = r2d_opt(a, 6);
    const RadTensor* off    = r2d_opt(a, 7);
    const RadTensor* cnt    = r2d_opt(a, 8);
    const RadTensor* inv    = a->n_t > 9 ? r2d_opt(a, 9) : nullptr;
    if (!x || !w || !lg || !ids || !ew || !sorted || !off || !cnt) return R2D_NO(RAD_E_INVAL);

    const long ne = r2d_geti_or(a, "n_expert", 0), k = r2d_geti_or(a, "top_k", 0);
    const long nl = r2d_geti_or(a, "n_local", ne), base = r2d_geti_or(a, "expert_base", 0);
    const float factor = (float)r2d_getf(a, "route_scale", 0);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || (bias && bias->dtype != RAD_F32) ||
        lg->dtype != RAD_F32 || ids->dtype != RAD_I32 || ew->dtype != RAD_F32 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32 || cnt->dtype != RAD_I32 ||
        (inv && inv->dtype != RAD_I32))
        return R2D_NO(RAD_E_DTYPE);

    long long M = 0, K = 0;
    if (r2d_rows_of(x, &M, &K) != RAD_OK) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_contig(x) || !r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);
    if (r2d_geti_or(a, "K", K) != K) return R2D_NO(RAD_E_SHAPE);
    if (M < 1 || M > kRsgMaxM || K < 16 || (K % 16) != 0) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_aligned(x->data, 16) || !r2d_aligned(w->data, 16)) return R2D_NO(RAD_E_ALIGN);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0)
        return R2D_NO(RAD_E_SHAPE);
    if ((uint64_t)ne * (uint64_t)K > UINT32_MAX || (uint64_t)M * (uint64_t)K > UINT32_MAX)
        return R2D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != ne || w->shape[1] != K) return R2D_NO(RAD_E_SHAPE);
    if (bias && (bias->rank != 1 || bias->shape[0] != ne || bias->stride[0] < 1))
        return R2D_NO(RAD_E_SHAPE);
    if (lg->rank != 2 || lg->shape[0] != M || lg->shape[1] != ne || lg->stride[1] != 1 ||
        lg->stride[0] < ne || ids->rank != 2 || ew->rank != 2 || ids->shape[0] != M ||
        ew->shape[0] != M || ids->shape[1] != k || ew->shape[1] != k || ids->stride[1] != 1 ||
        ew->stride[1] != 1 || ids->stride[0] < k || ew->stride[0] < k)
        return R2D_NO(RAD_E_SHAPE);
    const long long T = M * k;
    if (T > (long long)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !r2d_contig(sorted) || !r2d_contig(off) || !r2d_contig(cnt) || r2d_numel(sorted) < T ||
        r2d_numel(off) < nl + 1 || r2d_numel(cnt) < nl ||
        (inv && (!r2d_contig(inv) || r2d_numel(inv) < T)))
        return R2D_NO(RAD_E_SHAPE);

    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;

    const RsgInst* const inst = (const RsgInst*)a->instance;
    if (!inst || !inst->ctr) return R2D_NO(RAD_E_STATE);
    unsigned int* const ctr = inst->ctr;

    const int norm = (int)(r2d_geti_or(a, "norm", 0) != 0);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0;
    const long bp = bias ? bias->stride[0] : 0;

    RsgGeom g{};
    g.M = (uint32_t)M;
    g.K = (uint32_t)K;
    g.n_expert = (uint32_t)ne;
    g.n_local = (uint32_t)nl;
    g.top_k = (uint32_t)k;
    g.norm = (int32_t)norm;
    g.base = (int32_t)base;
    g.logit_bias = (int32_t)(r2d_geti_or(a, "logit_bias", 0) != 0);
    g.factor = factor;

    if (M <= 8 && K >= 256 && (K % 256) == 0) {
        const dim3 grid_v((uint32_t)((ne + 7) / 8), 1u);
#define R2D_RSGV_I(OWN, BM_, INV)                                                                  \
    return R2D_EMIT(                                                                               \
        stream,                                                                                    \
        (chain ? router_sigmoid_gemv_scatter_kernel<OWN, BM_, INV, r4dchain>                       \
               : router_sigmoid_gemv_scatter_kernel<OWN, BM_, INV, R2dUnchained>),                 \
        grid_v, dim3(8u * kWave), 0, (const uint16_t*)x->data, (const uint16_t*)w->data,           \
        bias ? (const float*)bias->data : (const float*)0, (float*)lg->data, (int*)ids->data,      \
        (float*)ew->data, (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,        \
        inv ? (int32_t*)inv->data : (int32_t*)nullptr, ctr, (long)lg->stride[0], bp,               \
        (long)ids->stride[0], (long)ew->stride[0], g, prot)
#define R2D_RSGV(OWN, BM_)                                                                         \
    do {                                                                                           \
        if (inv) R2D_RSGV_I(OWN, BM_, true);                                                       \
        R2D_RSGV_I(OWN, BM_, false);                                                               \
    } while (0)
#define R2D_RSGV_OWN(OWN)                                                                          \
    do {                                                                                           \
        if (M == 1)      R2D_RSGV(OWN, 1);                                                         \
        else if (M <= 4) R2D_RSGV(OWN, 4);                                                         \
        else             R2D_RSGV(OWN, 8);                                                         \
    } while (0)
        if (ne <= 9 * 32) R2D_RSGV_OWN(9);
        R2D_RSGV_OWN(16);
#undef R2D_RSGV_OWN
#undef R2D_RSGV
#undef R2D_RSGV_I
    }

    if (M > 8 && M <= 16 && K >= 256 && (K % 256) == 0) {
        const dim3 grid16((uint32_t)((ne + 7) / 8), 1u);
#define R2D_RSG16_I(OWN, INV)                                                                      \
    return R2D_EMIT(                                                                               \
        stream,                                                                                    \
        (chain ? router_sigmoid_gemm16_scatter_kernel<OWN, INV, r4dchain>                          \
               : router_sigmoid_gemm16_scatter_kernel<OWN, INV, R2dUnchained>),                    \
        grid16, dim3(8u * kWave), 0, (const uint16_t*)x->data, (const uint16_t*)w->data,           \
        bias ? (const float*)bias->data : (const float*)0, (float*)lg->data, (int*)ids->data,      \
        (float*)ew->data, (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,        \
        inv ? (int32_t*)inv->data : (int32_t*)nullptr, ctr, (long)lg->stride[0], bp,               \
        (long)ids->stride[0], (long)ew->stride[0], g, prot)
#define R2D_RSG16(OWN)                                                                             \
    do {                                                                                           \
        if (inv) R2D_RSG16_I(OWN, true);                                                           \
        R2D_RSG16_I(OWN, false);                                                                   \
    } while (0)
        if (ne <= 9 * 32) R2D_RSG16(9);
        R2D_RSG16(16);
#undef R2D_RSG16
#undef R2D_RSG16_I
    }

    const dim3 grid((uint32_t)((ne + 15) / 16));

#define R2D_RSGM_I(OWN, INV)                                                                       \
    return R2D_EMIT(                                                                               \
        stream,                                                                                    \
        (chain ? router_sigmoid_gemm_scatter_kernel<OWN, INV, r4dchain>                            \
               : router_sigmoid_gemm_scatter_kernel<OWN, INV, R2dUnchained>),                      \
        grid, dim3(16u * kWave), 0, (const uint16_t*)x->data, (const uint16_t*)w->data,            \
        bias ? (const float*)bias->data : (const float*)0, (float*)lg->data, (int*)ids->data,      \
        (float*)ew->data, (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,        \
        inv ? (int32_t*)inv->data : (int32_t*)nullptr, ctr, (long)lg->stride[0], bp,               \
        (long)ids->stride[0], (long)ew->stride[0], g, prot)
#define R2D_RSGM(OWN)                                                                              \
    do {                                                                                           \
        if (inv) R2D_RSGM_I(OWN, true);                                                            \
        R2D_RSGM_I(OWN, false);                                                                    \
    } while (0)
    if (ne <= 9 * 32) R2D_RSGM(9);
    R2D_RSGM(16);
#undef R2D_RSGM
#undef R2D_RSGM_I
}
