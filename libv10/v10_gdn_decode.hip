/* v10_gdn_decode.hip -- Gated Delta Net (Qwen3.8-27B / Qwen3.5) decode kernels for
 * Vega 10 (MI25, gfx900, strictly wave64, 0 VGPR spills, -ffp-contract=off).
 *
 * Exports four plugin ABI entry points:
 *   v10_rad_gdn_conv_update                -- rolling-window width-4 causal conv + SiLU
 *   v10_rad_gdn_recurrent_update           -- recurrent delta-rule update + optional fused
 *                                             gated RMSNorm + optional i8/fp8 quant epilogue
 *   v10_rad_gdn_conv_recurrent_update      -- fused conv_update + recurrent_update + gated RMSNorm
 *   v10_rad_gdn_conv_recurrent_update_had  -- hot decode kernel: fused conv + recurrent + gated
 *                                             RMSNorm + bf16 round + FWHT-128 + row-major i8
 *                                             quant (group=128 and wide group=256)
 *
 * Architectural notes (gfx900 / wave64):
 *   - Hot recurrent kernel runs 512 threads (8 wave64s) per (seq, V-head): 4 threads per V-row,
 *     32 K-elements/thread striped in 8-element contiguous blocks (64 B in f16 / 128 B in f32 ->
 *     100% coalesced HBM2 cache-line loads/stores).
 *   - State S[128, 128] takes only 32 VGPRs/thread (vs 64+128 in wave32 designs), keeping total
 *     VGPRs well under MI25's 256 VGPR/SIMD limit -> 0 VGPR spills, high occupancy.
 *   - Per-V-row dot products close in 2 DPP instructions (v10_xor_sum<4>) with zero LDS.
 *   - Supports both RAD_F32 and RAD_F16 state caches, both "per_candidate" and "anchor" state
 *     forms (bit-compatible with libref & libr4d), 1D/2D state_idx, padded strides, and cu[0] > 0.
 *   - Race-free conv_state writeback for shared K-head Q/K channels uses a lazily-allocated
 *     zeroed device counter block per (device, stream, out) (just like libr4d; cannot live in
 *     a->scratch because other ops overwrite scratch), so no RadScratchFn hook is required.
 */
#include "v10_common.h"
#include "v10_fwht.h"
#include "v10_args.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>

namespace {

constexpr int kGdnK     = 128;
constexpr int kGdnV     = 128;
constexpr int kGdnConvW = 4;
constexpr int kGdnConvS = kGdnConvW - 1;
constexpr int kCuMaxT   = 8;

/* Anchor state layout matching abi/rad_gdn_anchor.h, libref, and libr4d:
 *   groups = 4 (32-row groups of V=128)
 *   fstr   = 4 * 128 + 128 + 8 = 648 elements per token record
 *   tmax   = 16 records, shift marker at 16 * 648 = 10368. */
constexpr int kRuTmax    = 16;
constexpr int kRuFstr    = 4 * kGdnK + kGdnV + 8;
constexpr int kRuMarkOff = kRuTmax * kRuFstr;

/* Arrival counters per (device, stream, out):
 *   [0 .. kRuPairCtr)        : (seq, kh) conv_state writeback arrival counters
 *   [kRuPairCtr .. kMaxCtr)  : (seq, hv/2) wide group=256 FWHT pair arrival counters */
constexpr uint32_t kRuPairCtr  = 2048u;
constexpr uint32_t kMaxConvCtr = 4096u;

typedef float    v10_f32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 v10_f16x8 __attribute__((ext_vector_type(8)));

/* ================================================================== arrival counter pool */

struct CtrKey {
    int         dev;
    const void* stream;
    const void* out;
    bool operator<(const CtrKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        if (stream != o.stream) return stream < o.stream;
        return out < o.out;
    }
};

static uint32_t* get_conv_ctr(RadStream stream, const void* out) {
    static std::mutex mu;
    static std::map<CtrKey, uint32_t*> pool;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    const CtrKey key{ dev, stream, out };

    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = pool.find(key);
        if (it != pool.end()) return it->second;
    }

    /* Allocate and zero synchronously off-stream so one-time init never injects an extra
     * dispatch into a recorded AQL command stream (which must see identical dispatch counts
     * on first record and every subsequent replay). */
    const size_t bytes = (size_t)kMaxConvCtr * sizeof(uint32_t);
    uint32_t* p = nullptr;
    if (hipMalloc((void**)&p, bytes) != hipSuccess || !p) return nullptr;
    if (hipMemset(p, 0, bytes) != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(mu);
    auto res = pool.emplace(key, p);
    if (!res.second) {
        (void)hipFree(p);
        return res.first->second;
    }
    return p;
}


/* ================================================================== device helpers */

__device__ __forceinline__ int32_t ldg_i32(const int32_t* p) {
    return *(const __attribute__((address_space(1))) int32_t*)p;
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_act(float z, int kind) {
    const float s = 1.0f / (1.0f + expf(-z));
    return kind ? s : z * s;
}

__device__ __forceinline__ float gdn_softplus(float x, float thr) {
    if (x > thr) return x;
    return (x > 0.0f) ? (x + logf(1.0f + expf(-x))) : logf(1.0f + expf(x));
}

/* IEEE-754 E4M3FN (OCP FP8, bias 7, max 448.0, RTNE) for optional fp8 epilogue. */
__device__ __forceinline__ uint8_t f32_to_e4m3_rtne(float f) {
    if (!(f == f)) return 0x7Fu;
    if (f >  448.0f) f =  448.0f;
    if (f < -448.0f) f = -448.0f;
    const uint32_t u = bits_of(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a < 0x3a800000u) return (uint8_t)s;  /* < 2^-10 rounds to 0 */
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        uint32_t q = m >> sh;
        const uint32_t rem  = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (uint8_t)(s | q);
    }
    uint32_t fe = (uint32_t)(e + 7);
    uint32_t q  = m >> 20;
    const uint32_t rem = m & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
    if (q == 8u) { q = 0u; ++fe; }
    if (fe > 15u || (fe == 15u && q > 6u)) { fe = 15u; q = 6u; }
    return (uint8_t)(s | (fe << 3) | q);
}

template <int ABF16>
__device__ __forceinline__ float gdn_load_ab(const void* p, size_t idx) {
    if constexpr (ABF16) {
        return bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)p + idx));
    } else {
        return ldg_f32((const float*)p + idx);
    }
}

template <typename WT>
__device__ __forceinline__ float gdn_load_tap(const WT* p, size_t idx);

template <>
__device__ __forceinline__ float gdn_load_tap<uint16_t>(const uint16_t* p, size_t idx) {
    return bf16_to_f32((uint16_t)ldg_u16(p + idx));
}

template <>
__device__ __forceinline__ float gdn_load_tap<float>(const float* p, size_t idx) {
    return ldg_f32(p + idx);
}

__device__ __forceinline__ float gdn_load_bias(const void* b, int b_f32, size_t idx) {
    if (!b) return 0.0f;
    return b_f32 ? ldg_f32((const float*)b + idx)
                 : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)b + idx));
}

template <int SDT> struct RuStateType { using T = float; };
template <>        struct RuStateType<1> { using T = _Float16; };

template <int SDT>
__device__ __forceinline__ void ru_load8(float* d, const typename RuStateType<SDT>::T* p) {
    if constexpr (SDT) {
        const v10_f16x8 v = *(const __attribute__((address_space(1))) v10_f16x8*)p;
#pragma unroll
        for (int e = 0; e < 8; ++e) d[e] = (float)v[e];
    } else {
        const v10_f32x4* q = (const v10_f32x4*)p;
        const v10_f32x4 a = *(const __attribute__((address_space(1))) v10_f32x4*)q;
        const v10_f32x4 b = *(const __attribute__((address_space(1))) v10_f32x4*)(q + 1);
        d[0] = a[0]; d[1] = a[1]; d[2] = a[2]; d[3] = a[3];
        d[4] = b[0]; d[5] = b[1]; d[6] = b[2]; d[7] = b[3];
    }
}

template <int SDT>
__device__ __forceinline__ void ru_store8(typename RuStateType<SDT>::T* p, const float* d) {
    if constexpr (SDT) {
        v10_f16x8 v;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (_Float16)d[e];
        *(v10_f16x8*)p = v;
    } else {
        v10_f32x4* q = (v10_f32x4*)p;
        q[0] = v10_f32x4{ d[0], d[1], d[2], d[3] };
        q[1] = v10_f32x4{ d[4], d[5], d[6], d[7] };
    }
}

/* ================================================================== host helpers */

static inline int gdn_seqs_of(const RadTensor* cu, int* out) {
    if (!cu || cu->rank != 1 || cu->shape[0] < 2) return RAD_E_SHAPE;
    if (cu->dtype != RAD_I32 && cu->dtype != RAD_U32) return RAD_E_DTYPE;
    if (!v10_contig(cu)) return RAD_E_STRIDE;
    *out = (int)(cu->shape[0] - 1);
    return RAD_OK;
}

static inline int gdn_act_code(const RadArgs* a, const char* key, const char* alt, int dflt) {
    if (const char* s = v10_gets(a, key)) {
        if (!std::strcmp(s, "silu") || !std::strcmp(s, "swish")) return 0;
        if (!std::strcmp(s, "sigmoid")) return 1;
        return -1;
    }
    long long v = 0;
    if (alt && v10_geti(a, alt, &v)) return (v == 0 || v == 1) ? (int)v : -1;
    return dflt;
}

static inline int gdn_state_form(const RadArgs* a) {
    const char* sf = v10_gets(a, "state_form");
    if (!sf || std::strcmp(sf, "per_candidate") == 0) return 0;
    return std::strcmp(sf, "anchor") == 0 ? 1 : -1;
}

/* Row pitch between consecutive tokens for a [T, width] or [T, H, V] (possibly pitched) view. */
static inline long long gdn_token_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1 || width <= 0) return -1;
    if (t->rank == 2 && t->shape[1] == width && t->stride[1] == 1) return t->stride[0];
    if (t->rank >= 2) {
        long long trail = 1;
        for (uint32_t i = 1; i < t->rank; ++i) trail *= t->shape[i];
        if (trail == width) return v10_row_pitch(t);
    }
    return v10_contig(t) ? width : -1;
}

/* ================================================================== 2-4. recurrent & fused conv+rec
 *
 * 512 threads (8 wave64s) per (seq n, V-head hv):
 *   - row = tid >> 2 (0..127), seg = tid & 3 (0..3), grp = row >> 5 (0..3, wave-uniform).
 *   - State S[128, 128] held in float h[32] per thread:
 *     h[g * 8 + e] = S[row, g * 32 + seg * 8 + e] for g in 0..3, e in 0..7.
 *   - Normalized q and k staged in LDS s.sq[128], s.sk[128] (bank-conflict-free!).
 *   - CV == 0: unfused gdn_recurrent_update (reads q, k, v from global memory).
 *   - CV == 1 (bf16 conv_w) / CV == 2 (f32 conv_w): fused conv_update in prologue:
 *       tid in [0, 128)   -> Q channels of hk
 *       tid in [128, 256) -> K channels of hk
 *       tid in [256, 384) -> V channels of hv (exclusively owned -> immediate rewrite)
 *       tid in [384, 512) -> stages a, b, and z gate rows
 *     Q/K conv_state rewrite is executed by the last arriving V-head of (n, hk).
 *   - NORM:
 *       0 = no norm, no quant (bf16 o only)
 *       1 = gated RMSNorm + optional FP8 E4M3 quant (group=128)
 *       2 = gated RMSNorm + optional int8 quant (group=128)
 *       3 = gated RMSNorm + bf16 round + FWHT-128 + row-major int8 quant (group=128)
 *       4 = gated RMSNorm + bf16 round + paired FWHT-128 + row-major int8 quant (group=256)
 */
constexpr int kRuThr   = 512;
constexpr int kRuWaves = kRuThr / kWave;  /* 8 */
constexpr int kRuKpt   = 32;              /* K elements per thread */
constexpr int kRotB    = 8;               /* tokens batched per FWHT-128 flush */

struct RuConvArgs {
    const uint16_t* x;
    int64_t         xpitch;
    const void*     w;
    const void*     b;
    int             b_f32;
    uint16_t*       cs;
    int64_t         cs_seq;
    int64_t         cs_dim;
    int64_t         cs_tok;
    int             state_len_max;
    const int32_t*  cidx;
    int64_t         ci_stride;
    uint32_t*       ctr;
    const int32_t*  par;
};

__device__ __forceinline__ int ru_tree_parent(const int32_t* par, int bos, int t) {
    if (t <= 0) return -1;
    const int p = par ? ldg_i32(par + bos + t) : -2;
    return (p < -1 || p >= t) ? (t - 1) : p;
}

template <int CV, int NORM, int TREE = 0>
struct alignas(16) RuSmem {
    static constexpr int kTmax = (TREE == 8) ? 8 : kRuTmax;
    static constexpr int kCvt  = (TREE == 8) ? 8 : (TREE ? kRuTmax : kCuMaxT);
    float    sq[kGdnK];
    float    sk[kGdnK];
    float    sg_cur;
    float    seg_cur;
    float    sbt_cur;
    float    wsum[kRuWaves];
    float    wmax[kRuWaves];
    uint32_t pair;
    int      cvlast;
    alignas(16) uint16_t srot[(NORM == 3 && !TREE) ? kRotB : 1][(NORM == 3 && !TREE) ? kGdnV : 1];
    alignas(16) uint16_t cvq[CV ? kCvt * kGdnK : 1];
    alignas(16) uint16_t cvk[CV ? kCvt * kGdnK : 1];
    alignas(16) uint16_t cvv[CV ? kCvt * kGdnV : 1];
    alignas(16) uint16_t cvh[CV ? (kGdnConvS - 1 + kCvt) * 256 : 1];
    alignas(16) float    sab[CV ? 2 * kCvt : 1];
    alignas(16) uint16_t szg[CV ? kCvt * kGdnV : 1];
    /* Tree-verify low-rank Gram & ancestor workspace (1 element when TREE == 0). */
    int32_t  spar[TREE ? kTmax : 1];
    float    sgkk[TREE ? kTmax * kTmax : 1];
    float    sgkq[TREE ? kTmax * kTmax : 1];
    float    sks[TREE ? kTmax : 1];
    float    sqs[TREE ? kTmax : 1];
    float    sg[TREE ? kTmax : 1];
    float    sbt[TREE ? kTmax : 1];
    float    seg[TREE ? kTmax : 1];
    float    scp[TREE ? kTmax : 1];
    float    su[TREE ? kTmax * kGdnV : 1];
    float    son[TREE ? kTmax * kGdnV : 1];
    float    swq[TREE ? kTmax * kRuWaves : 1];
    float    swm[TREE ? kTmax * kRuWaves : 1];
};

using RuSmemT8  = RuSmem<1, 1, 8>;
using RuSmemT16 = RuSmem<1, 1, 16>;
static_assert(offsetof(RuSmemT8,  cvq) % 16 == 0, "RuSmem<TREE=8>::cvq must be 16B aligned");
static_assert(offsetof(RuSmemT8,  cvk) % 16 == 0, "RuSmem<TREE=8>::cvk must be 16B aligned");
static_assert(offsetof(RuSmemT16, cvq) % 16 == 0, "RuSmem<TREE=16>::cvq must be 16B aligned");
static_assert(offsetof(RuSmemT16, cvk) % 16 == 0, "RuSmem<TREE=16>::cvk must be 16B aligned");

template <int ABF16, int NORM, int ANC, int SDT, int CV, int TREE = 0>
__global__ __launch_bounds__(kRuThr) void gdn_recurrent_update_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const void* __restrict__ av, int64_t a_stride,
    const void* __restrict__ bv, int64_t b_stride,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    typename RuStateType<SDT>::T* __restrict__ state,
    int64_t st_slot, int64_t st_head,
    uint16_t* __restrict__ o,
    uint8_t* __restrict__ oq,
    float* __restrict__ os,
    int64_t oq_pitch, int64_t os_ld,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ sidx, int64_t sidx_stride, int sidx_cols,
    const int32_t* __restrict__ naccept,
    const uint16_t* __restrict__ zg, int64_t zg_pitch,
    const float* __restrict__ nw, float neps, int nact,
    int H, int Hg, float scale, float l2_eps, float sp_thr,
    RuConvArgs cv) {
    static_assert(!TREE || (CV != 0 && ANC != 0), "TREE requires fused conv (CV) and anchor state");
    constexpr int kTmax = (TREE == 8) ? 8 : kRuTmax;
    constexpr int kCvt  = (TREE == 8) ? 8 : (TREE ? kRuTmax : kCuMaxT);
    using ST = typename RuStateType<SDT>::T;
    __shared__ RuSmem<CV, NORM, TREE> s;

    const int n    = (int)blockIdx.x;
    const int hv   = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int row  = tid >> 2;
    const int seg  = tid & 3;
    const int grp  = __builtin_amdgcn_readfirstlane(row >> 5);
    const int G    = H / Hg;
    const int hk   = hv / G;

    const int bos   = ldg_i32(cu + n);
    const int T     = ldg_i32(cu + n + 1) - bos;
    const bool empty = (T <= 0);

    /* Uniform early exits BEFORE any state/conv_state writes or arrival counters. */
    if (empty && !ANC) return;
    if constexpr (CV != 0) {
        if (!empty && T > kCvt) return;
    }

    const int nacc = naccept ? ldg_i32(naccept + n) : 1;
    if constexpr (ANC) {
        if ((!empty && T > kRuTmax) || nacc < 0 || nacc > kRuTmax) return;
    }

    int sa0 = 0, sa1 = 0, sa2 = 0, sf0 = 0, sf = 0, sf2 = 0;
    int si  = 0;
    if constexpr (ANC) {
        sa0 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 0);
        sa1 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 1);
        sa2 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 2);
        sf0 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 3);
        sf  = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 4);
        sf2 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 5);
        if (sa0 < 0 || sa1 < 0 || sa2 < 0 || sf0 < 0 || sf < 0 || sf2 < 0) return;
    } else {
        const int rd  = (nacc > 0) ? (nacc - 1) : 0;
        const int col = (rd < sidx_cols) ? rd : (sidx_cols - 1);
        si = sidx ? ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)col) : n;
        if (si < 0) return;
    }

    int cslot = 0;
    if constexpr (CV != 0) {
        if (!empty) {
            cslot = cv.cidx ? ldg_i32(cv.cidx + (size_t)n * (size_t)cv.ci_stride) : n;
            if (cslot < 0) return;
        }
    }

    const float a_log_h = ldg_f32(A_log + hv);
    const float dtb     = ldg_f32(dt_bias + hv);
    const float nwr     = (NORM >= 1 && nw) ? ldg_f32(nw + row) : 1.0f;

    /* ---- Anchor resolution & state load ---- */
    ST* fb  = nullptr;
    ST* fb0 = nullptr;
    ST* fb2 = nullptr;
    bool dup_f = false;
    if constexpr (ANC) {
        fb    = state + (size_t)sf  * (size_t)st_slot + (size_t)hv * (size_t)st_head;
        fb0   = state + (size_t)sf0 * (size_t)st_slot + (size_t)hv * (size_t)st_head;
        fb2   = state + (size_t)sf2 * (size_t)st_slot + (size_t)hv * (size_t)st_head;
        dup_f = (sf0 != sf || sf2 != sf);
        const int m    = (int)((float)fb[kRuMarkOff] + 0.5f) - 1;
        const int mrk  = (m >= 0 && m <= 2) ? m : 1;
        const int acol = 3 - mrk;
        si = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)acol);
    }

    float h[kRuKpt];
    {
        const ST* hp = state + (size_t)si * (size_t)st_slot + (size_t)hv * (size_t)st_head
                     + (size_t)row * (size_t)kGdnK;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            ru_load8<SDT>(&h[g_ * 8], hp + g_ * 32 + seg * 8);
        }
    }

    /* ---- Anchor replay of accepted tokens & anchor publication ---- */
    if constexpr (ANC) {
        for (int t = 0; t < nacc; ++t) {
            const ST* f = fb + (size_t)t * (size_t)kRuFstr;
            const float vv = (float)f[4 * kGdnK + row];
            const float eg = expf((float)f[4 * kGdnK + kGdnV + 2 * grp]);
            const float bt = (float)f[4 * kGdnK + kGdnV + 2 * grp + 1];
            float kk[kRuKpt];
            float dot = 0.0f;
#pragma unroll
            for (int g_ = 0; g_ < 4; ++g_) {
                const int kb = g_ * 32 + seg * 8;
                ru_load8<SDT>(&kk[g_ * 8], f + (size_t)grp * (size_t)kGdnK + (size_t)kb);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float hj = h[g_ * 8 + e] * eg;
                    h[g_ * 8 + e] = hj;
                    dot += hj * kk[g_ * 8 + e];
                }
            }
            dot = v10_xor_sum<4>(dot);
            const float u = (vv - dot) * bt;
#pragma unroll
            for (int j = 0; j < kRuKpt; ++j) h[j] += u * kk[j];
        }
        ST* dst = state + (size_t)sa2 * (size_t)st_slot + (size_t)hv * (size_t)st_head
                + (size_t)row * (size_t)kGdnK;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            ru_store8<SDT>(dst + g_ * 32 + seg * 8, &h[g_ * 8]);
        }
        if constexpr (TREE) {
            if (!empty && tid == 0) {
#pragma unroll
                for (int t = 0; t < kTmax; ++t) {
                    if (t < T) s.spar[t] = ru_tree_parent(cv.par, bos, t);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            fb0[kRuMarkOff] = (ST)1.0f;
            fb[kRuMarkOff]  = (ST)2.0f;
            fb2[kRuMarkOff] = (ST)3.0f;
        }
    }
    if (empty) return;

    /* ---- Fused decode convolution prologue (CV != 0) ----
     *   tid in [0, 128)   : Q channel of hk  (stored to s.cvq, history parked in s.cvh)
     *   tid in [128, 256) : K channel of hk  (stored to s.cvk, history parked in s.cvh)
     *   tid in [256, 384) : V channel of hv  (stored to s.cvv, conv_state rewritten immediately)
     *   tid in [384, 512) : stages a, b -> s.sab and z gate -> s.szg
     */
    uint16_t* spa = nullptr;
    uint32_t arrived = 0u;
    if constexpr (CV != 0) {
        using CWT = typename std::conditional<CV == 2, float, uint16_t>::type;
        const CWT* const cw = (const CWT*)cv.w;
        const int off = (naccept && nacc > 0) ? (nacc - 1) : 0;
        const uint16_t* const xr = cv.x + (size_t)bos * (size_t)cv.xpitch;

        if (tid < 384) {
            int ch;
            uint16_t* cv_dst;
            if (tid < 128) {
                ch = hk * kGdnK + tid;
                cv_dst = s.cvq + tid;
            } else if (tid < 256) {
                ch = (Hg + hk) * kGdnK + (tid - 128);
                cv_dst = s.cvk + (tid - 128);
            } else {
                ch = (2 * Hg + hv) * kGdnV + (tid - 256);
                cv_dst = s.cvv + (tid - 256);
            }

            float wt[kGdnConvW];
#pragma unroll
            for (int i = 0; i < kGdnConvW; ++i) {
                wt[i] = gdn_load_tap<CWT>(cw, (size_t)ch * (size_t)kGdnConvW + (size_t)i);
            }
            const float bs = gdn_load_bias(cv.b, cv.b_f32, (size_t)ch);

            uint16_t* sp = cv.cs + (size_t)cslot * (size_t)cv.cs_seq + (size_t)ch * (size_t)cv.cs_dim;
            if (tid < 256) spa = sp;

            uint16_t chist[kGdnConvS];
            float win[kGdnConvW];
#pragma unroll
            for (int i = 0; i < kGdnConvS; ++i) {
                const uint16_t raw = (uint16_t)ldg_u16(sp + (size_t)(off + i) * (size_t)cv.cs_tok);
                chist[i] = raw;
                win[i]   = bf16_to_f32(raw);
            }

            if constexpr (TREE) {
                float hw[kGdnConvS];
#pragma unroll
                for (int i = 0; i < kGdnConvS; ++i) hw[i] = win[i];
#pragma unroll 1
                for (int t = 0; t < T; ++t) {
                    const uint16_t cxt = (uint16_t)ldg_u16(xr + (size_t)t * (size_t)cv.xpitch + (size_t)ch);
                    win[kGdnConvW - 1] = bf16_to_f32(cxt);
                    int anc_t = s.spar[t], used_h = 0;
#pragma unroll
                    for (int i = 1; i <= kGdnConvS; ++i) {
                        const uint16_t raw = (anc_t >= 0)
                            ? (uint16_t)ldg_u16(xr + (size_t)anc_t * (size_t)cv.xpitch + (size_t)ch)
                            : 0u;
                        float hv_ = hw[kGdnConvS - 1];
#pragma unroll
                        for (int j = 1; j < kGdnConvS; ++j) hv_ = (used_h == j) ? hw[kGdnConvS - 1 - j] : hv_;
                        win[kGdnConvW - 1 - i] = (anc_t >= 0) ? bf16_to_f32(raw) : hv_;
                        if (anc_t >= 0) anc_t = s.spar[anc_t]; else ++used_h;
                    }
                    float acc = bs;
#pragma unroll
                    for (int i = 0; i < kGdnConvW; ++i) acc += wt[i] * win[i];
                    cv_dst[t * kGdnK] = f32_to_bf16(gdn_silu(acc));
                }
                if (tid < 256) {
#pragma unroll
                    for (int i = 1; i < kGdnConvS; ++i) s.cvh[(i - 1) * 256 + tid] = chist[i];
#pragma unroll 1
                    for (int t = 0; t < T; ++t) {
                        s.cvh[(kGdnConvS - 1 + t) * 256 + tid] =
                            (uint16_t)ldg_u16(xr + (size_t)t * (size_t)cv.xpitch + (size_t)ch);
                    }
                } else {
                    constexpr int kNh = kGdnConvW - 2;
#pragma unroll
                    for (int i = 0; i < kNh; ++i) {
                        if (i < cv.state_len_max) sp[(size_t)i * (size_t)cv.cs_tok] = chist[i + 1];
                    }
#pragma unroll 1
                    for (int t = 0; t < T; ++t) {
                        const int idx = t + kNh;
                        if (idx < cv.state_len_max) {
                            sp[(size_t)idx * (size_t)cv.cs_tok] =
                                (uint16_t)ldg_u16(xr + (size_t)t * (size_t)cv.xpitch + (size_t)ch);
                        }
                    }
                }
            } else {
                uint16_t cx[kCvt];
#pragma unroll
                for (int t = 0; t < kCvt; ++t) {
                    cx[t] = (t < T) ? (uint16_t)ldg_u16(xr + (size_t)t * (size_t)cv.xpitch + (size_t)ch)
                                    : 0u;
                }
#pragma unroll
                for (int t = 0; t < kCvt; ++t) {
                    if (t < T) {
                        win[kGdnConvW - 1] = bf16_to_f32(cx[t]);
                        float acc = bs;
#pragma unroll
                        for (int i = 0; i < kGdnConvW; ++i) acc += wt[i] * win[i];
                        cv_dst[t * kGdnK] = f32_to_bf16(gdn_silu(acc));
#pragma unroll
                        for (int i = 0; i < kGdnConvW - 1; ++i) win[i] = win[i + 1];
                    }
                }
                if (tid < 256) {
#pragma unroll
                    for (int i = 1; i < kGdnConvS; ++i) s.cvh[(i - 1) * 256 + tid] = chist[i];
#pragma unroll
                    for (int t = 0; t < kCvt; ++t) {
                        if (t < T) s.cvh[(kGdnConvS - 1 + t) * 256 + tid] = cx[t];
                    }
                } else {
                    /* V channels are exclusively owned by this V-head -> rewrite immediately. */
                    constexpr int kNh = kGdnConvW - 2;
#pragma unroll
                    for (int i = 0; i < kNh; ++i) {
                        if (i < cv.state_len_max) sp[(size_t)i * (size_t)cv.cs_tok] = chist[i + 1];
                    }
#pragma unroll
                    for (int t = 0; t < kCvt; ++t) {
                        const int idx = t + kNh;
                        if (t < T && idx < cv.state_len_max) sp[(size_t)idx * (size_t)cv.cs_tok] = cx[t];
                    }
                }
            }
        } else {
            const int lt = tid - 384;  /* 0..127 */
            if (lt < 2 * T) {
                s.sab[lt] = (lt < T)
                    ? gdn_load_ab<ABF16>(av, (size_t)(bos + lt) * (size_t)a_stride + (size_t)hv)
                    : gdn_load_ab<ABF16>(bv, (size_t)(bos + lt - T) * (size_t)b_stride + (size_t)hv);
            }
            if (zg) {
#pragma unroll
                for (int t = 0; t < kCvt; ++t) {
                    if (t < T) {
                        s.szg[t * kGdnV + lt] = (uint16_t)ldg_u16(
                            zg + (size_t)(bos + t) * (size_t)zg_pitch + (size_t)hv * (size_t)kGdnV + (size_t)lt);
                    }
                }
            }
        }

        __syncthreads();
        if (G > 1 && tid == 0) {
            arrived = __hip_atomic_fetch_add(cv.ctr + (size_t)n * (size_t)Hg + (size_t)hk,
                                             1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    const float alog = expf(a_log_h);

    /* ---- Tree-verify low-rank path (TREE != 0) ---- */
    if constexpr (TREE) {
        /* Gram pass:
         *   - kTmax == 8 : 4 threads per (gi, gj) pair (tid in [0, 256)) -> 4x faster dot_lds!
         *   - kTmax == 16: 1 thread  per (gi, gj) pair (tid in [0, 256)).
         *   - tid in [256, 256+T) computes gates in parallel. */
        constexpr int kTshift = (kTmax == 8) ? 3 : 4;
        const int gidx  = (kTmax == 8) ? (tid >> 2) : tid;
        const int gseg  = (kTmax == 8) ? (tid & 3)  : 0;
        const int gi    = gidx >> kTshift;
        const int gj    = gidx & (kTmax - 1);
        const bool gpair = (tid < 256) && (gidx < kTmax * kTmax) && (gi < T) && (gj < T);
        bool g_anc = false;
        if (gpair) {
            if (gi == gj) {
                g_anc = true;
            } else if (gi < gj) {
                for (int b = s.spar[gj], n_ = 0; b >= 0 && n_ < kTmax; b = s.spar[b], ++n_) {
                    if (b == gi) { g_anc = true; break; }
                }
            }
        }
        auto dot_lds_part = [](const uint16_t* a_, const uint16_t* b_, int e0, int e1) -> float {
            float acc = 0.0f;
#pragma unroll
            for (int e = e0; e < e1; e += 8) {
                const uint4 wa = *(const uint4*)(a_ + e);
                const uint4 wb = *(const uint4*)(b_ + e);
                const uint16_t* pa = (const uint16_t*)&wa;
                const uint16_t* pb = (const uint16_t*)&wb;
#pragma unroll
                for (int d = 0; d < 8; ++d) acc += bf16_to_f32(pa[d]) * bf16_to_f32(pb[d]);
            }
            return acc;
        };
        if constexpr (kTmax == 8) {
            const int e0 = gseg * 32;
            const int e1 = e0 + 32;
            float akk = 0.0f, akq = 0.0f, aqq = 0.0f;
            if (g_anc) {
                akk = dot_lds_part(s.cvk + gi * kGdnK, s.cvk + gj * kGdnK, e0, e1);
                akq = dot_lds_part(s.cvk + gi * kGdnK, s.cvq + gj * kGdnK, e0, e1);
                if (gi == gj) aqq = dot_lds_part(s.cvq + gj * kGdnK, s.cvq + gj * kGdnK, e0, e1);
            }
            akk = v10_xor_sum<4>(akk);
            akq = v10_xor_sum<4>(akq);
            aqq = v10_xor_sum<4>(aqq);
            if (gseg == 0 && gpair) {
                if (g_anc) {
                    s.sgkk[gidx] = akk;
                    s.sgkq[gidx] = akq;
                    if (gi == gj) {
                        s.sks[gi] = 1.0f / sqrtf(akk + l2_eps);
                        s.sqs[gi] = (1.0f / sqrtf(aqq + l2_eps)) * scale;
                    }
                } else {
                    s.sgkk[gidx] = 0.0f;
                    s.sgkq[gidx] = 0.0f;
                }
            }
        } else {
            if (g_anc) {
                const float akk = dot_lds_part(s.cvk + gi * kGdnK, s.cvk + gj * kGdnK, 0, kGdnK);
                s.sgkk[gidx] = akk;
                s.sgkq[gidx] = dot_lds_part(s.cvk + gi * kGdnK, s.cvq + gj * kGdnK, 0, kGdnK);
                if (gi == gj) {
                    s.sks[gi] = 1.0f / sqrtf(akk + l2_eps);
                    s.sqs[gi] = (1.0f / sqrtf(dot_lds_part(s.cvq + gj * kGdnK, s.cvq + gj * kGdnK, 0, kGdnK) + l2_eps)) * scale;
                }
            } else if (gpair) {
                s.sgkk[gidx] = 0.0f;
                s.sgkq[gidx] = 0.0f;
            }
        }
        if (tid >= 256 && tid < 256 + T) {
            const int gt = tid - 256;
            const float gv = -alog * gdn_softplus(s.sab[gt] + dtb, sp_thr);
            s.sg[gt]  = gv;
            s.seg[gt] = expf(gv);
            s.sbt[gt] = gdn_sigmoid(s.sab[T + gt]);
        }
        __syncthreads();

        if (g_anc && gseg == 0) {
            float acc = 0.0f;
            for (int b = s.spar[gj], n_ = 0; b >= 0 && n_ < kTmax; b = s.spar[b], ++n_) {
                if (b == gi) break;
                acc += s.sg[b];
            }
            if (gi == gj) {
                s.scp[gj] = expf(acc);
                s.sgkq[gidx] = s.sgkq[gidx] * s.sks[gj] * s.sqs[gj];
            } else {
                const float c = expf(acc) * s.sks[gi];
                s.sgkk[gidx] = c * s.sgkk[gidx] * s.sks[gj];
                s.sgkq[gidx] = c * s.sgkq[gidx] * s.sqs[gj];
            }
        }
        __syncthreads();

        /* Pass 1: every row's u, anchor replay factors, pre-norm output, and wave sum-of-squares. */
        for (int t = 0; t < T; ++t) {
            float s0k = 0.0f, s0q = 0.0f;
#pragma unroll
            for (int g_ = 0; g_ < 4; ++g_) {
                const int kb = g_ * 32 + seg * 8;
                const uint4 wk = *(const uint4*)(s.cvk + t * kGdnK + kb);
                const uint4 wq = *(const uint4*)(s.cvq + t * kGdnK + kb);
                const uint16_t* pk = (const uint16_t*)&wk;
                const uint16_t* pq = (const uint16_t*)&wq;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float hj = h[g_ * 8 + e];
                    s0k = fmaf(hj, bf16_to_f32(pk[e]), s0k);
                    s0q = fmaf(hj, bf16_to_f32(pq[e]), s0q);
                }
            }
            s0k = v10_xor_sum<4>(s0k);
            s0q = v10_xor_sum<4>(s0q);

            const float ks = s.sks[t], qs = s.sqs[t];
            const float gv = s.sg[t],  bt = s.sbt[t], eg = s.seg[t], cp = s.scp[t];
            float spk = cp * (s0k * ks);
            float spq = cp * (s0q * qs);
            for (int a = s.spar[t], n_ = 0; a >= 0 && n_ < kTmax; a = s.spar[a], ++n_) {
                const float ua = s.su[a * kGdnV + row];
                spk += ua * s.sgkk[a * kTmax + t];
                spq += ua * s.sgkq[a * kTmax + t];
            }
            const float vraw = bf16_to_f32(s.cvv[t * kGdnV + row]);
            const float u    = (vraw - eg * spk) * bt;
            const float on   = eg * spq + u * s.sgkq[t * (kTmax + 1)];
            if (seg == 0) {
                s.su[t * kGdnV + row]  = u;
                s.son[t * kGdnV + row] = on;
            }

            ST* f  = fb  + (size_t)t * (size_t)kRuFstr;
            ST* f0 = fb0 + (size_t)t * (size_t)kRuFstr;
            ST* f2 = fb2 + (size_t)t * (size_t)kRuFstr;
            if ((row & 31) == 0) {
#pragma unroll
                for (int g_ = 0; g_ < 4; ++g_) {
                    const int kb = g_ * 32 + seg * 8;
                    float kn[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) kn[e] = bf16_to_f32(s.cvk[t * kGdnK + kb + e]) * ks;
                    const size_t koff = (size_t)grp * (size_t)kGdnK + (size_t)kb;
                    ru_store8<SDT>(f + koff, kn);
                    if (dup_f) {
                        ru_store8<SDT>(f0 + koff, kn);
                        ru_store8<SDT>(f2 + koff, kn);
                    }
                }
                if (seg == 0) {
                    const size_t goff = (size_t)(4 * kGdnK + kGdnV + 2 * grp);
                    f[goff]     = (ST)gv;
                    f[goff + 1] = (ST)bt;
                    if (dup_f) {
                        f0[goff]     = (ST)gv;
                        f0[goff + 1] = (ST)bt;
                        f2[goff]     = (ST)gv;
                        f2[goff + 1] = (ST)bt;
                    }
                }
            }
            if (seg == 0) {
                const size_t voff = (size_t)(4 * kGdnK + row);
                f[voff] = (ST)vraw;
                if (dup_f) {
                    f0[voff] = (ST)vraw;
                    f2[voff] = (ST)vraw;
                }
            }

            float ss = (seg == 0) ? (on * on) : 0.0f;
            ss = wave_sum(ss);
            if (lane == 0) s.swq[t * kRuWaves + wave] = ss;
        }
        __syncthreads();

        /* Pass 2: gated RMSNorm + bf16 store (+ 4x parallel across seg=0..3 when NORM >= 3). */
        if constexpr (NORM >= 3) {
            for (int t = seg; t < T; t += 4) {
                const int tok = bos + t;
                float tot = s.swq[t * kRuWaves + 0] + s.swq[t * kRuWaves + 1]
                          + s.swq[t * kRuWaves + 2] + s.swq[t * kRuWaves + 3]
                          + s.swq[t * kRuWaves + 4] + s.swq[t * kRuWaves + 5]
                          + s.swq[t * kRuWaves + 6] + s.swq[t * kRuWaves + 7];
                const float sc = 1.0f / sqrtf(tot * (1.0f / (float)kGdnV) + neps);
                float on = s.son[t * kGdnV + row] * sc * nwr;
                if (zg) on *= gdn_act(bf16_to_f32(s.szg[t * kGdnV + row]), nact);
                const uint16_t ob = f32_to_bf16(on);
                o[((size_t)tok * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)row] = ob;
                s.son[t * kGdnV + row] = bf16_to_f32(ob);
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const int tok = bos + t;
                float tot = s.swq[t * kRuWaves + 0] + s.swq[t * kRuWaves + 1]
                          + s.swq[t * kRuWaves + 2] + s.swq[t * kRuWaves + 3]
                          + s.swq[t * kRuWaves + 4] + s.swq[t * kRuWaves + 5]
                          + s.swq[t * kRuWaves + 6] + s.swq[t * kRuWaves + 7];
                const float sc = 1.0f / sqrtf(tot * (1.0f / (float)kGdnV) + neps);
                float on = s.son[t * kGdnV + row] * sc * nwr;
                if (zg) on *= gdn_act(bf16_to_f32(s.szg[t * kGdnV + row]), nact);
                const uint16_t ob = f32_to_bf16(on);
                const float ov    = bf16_to_f32(ob);
                if (seg == 0) {
                    o[((size_t)tok * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)row] = ob;
                    s.son[t * kGdnV + row] = ov;
                }
                if (oq) {
                    float mv = (seg == 0) ? fabsf(ov) : 0.0f;
                    mv = wave_max(mv);
                    if (lane == 0) s.swm[t * kRuWaves + wave] = mv;
                }
            }
        }

        /* Pass 3: quant epilogue (NORM 3 FWHT-128 i8, or NORM 1/2; NORM 4 runs shared tail). */
        if constexpr (NORM != 4) {
            if (oq) {
                __syncthreads();
                if constexpr (NORM == 3) {
                    for (int t = wave; t < T; t += kRuWaves) {
                        const int tok = bos + t;
                        float rv[2] = {
                            s.son[t * kGdnV + 2 * lane + 0],
                            s.son[t * kGdnV + 2 * lane + 1]
                        };
                        v10_fwht128_wave64(rv, lane);
                        float m = wave_max(fmaxf(fabsf(rv[0]), fabsf(rv[1])));
                        const float qs = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
                        if (lane == 0) os[(size_t)tok * (size_t)os_ld + (size_t)hv] = qs;
                        const float inv = 1.0f / qs;
                        int8_t* dst = (int8_t*)oq + (size_t)tok * (size_t)oq_pitch
                                    + (size_t)hv * (size_t)kGdnV + (size_t)(2 * lane);
                        dst[0] = f32_to_i8_sym_rtne(rv[0] * inv);
                        dst[1] = f32_to_i8_sym_rtne(rv[1] * inv);
                    }
                } else if constexpr (NORM == 1 || NORM == 2) {
                    for (int t = 0; t < T; ++t) {
                        const int tok = bos + t;
                        const float m01 = fmaxf(fmaxf(s.swm[t * kRuWaves + 0], s.swm[t * kRuWaves + 1]),
                                                fmaxf(s.swm[t * kRuWaves + 2], s.swm[t * kRuWaves + 3]));
                        const float m23 = fmaxf(fmaxf(s.swm[t * kRuWaves + 4], s.swm[t * kRuWaves + 5]),
                                                fmaxf(s.swm[t * kRuWaves + 6], s.swm[t * kRuWaves + 7]));
                        const float amax = fmaxf(m01, m23);
                        const float top  = (NORM == 2) ? 127.0f : 448.0f;
                        const float qs   = (amax > 0.0f) ? (amax * (1.0f / top)) : 1.0f;
                        if (tid == 0) os[(size_t)tok * (size_t)os_ld + (size_t)hv] = qs;
                        if (seg == 0) {
                            const float ov  = s.son[t * kGdnV + row];
                            const float inv = 1.0f / qs;
                            const size_t qoff = (size_t)tok * (size_t)oq_pitch
                                              + (size_t)hv * (size_t)kGdnV + (size_t)row;
                            if constexpr (NORM == 2) {
                                ((int8_t*)oq)[qoff] = f32_to_i8_sym_rtne(ov * inv);
                            } else {
                                oq[qoff] = f32_to_e4m3_rtne(ov * inv);
                            }
                        }
                    }
                }
            }
        }
    }

    /* ---- Main recurrent token loop (chain path) ---- */
    for (int t = 0; t < (TREE ? 0 : T); ++t) {
        const int tok = bos + t;

        /* Step 1: Wave 0 L2-norms q (* scale), Wave 1 L2-norms k, thread 128 computes g/eg/bt. */
        if (wave == 0) {
            const uint16_t* qp = CV
                ? (s.cvq + t * kGdnK + lane * 2)
                : (q + ((size_t)tok * (size_t)Hg + (size_t)hk) * (size_t)kGdnK + (size_t)(lane * 2));
            const float q0 = bf16_to_f32(CV ? qp[0] : (uint16_t)ldg_u16(qp));
            const float q1 = bf16_to_f32(CV ? qp[1] : (uint16_t)ldg_u16(qp + 1));
            const float sq = wave_sum(q0 * q0 + q1 * q1);
            const float qs = (1.0f / sqrtf(sq + l2_eps)) * scale;
            s.sq[lane * 2 + 0] = q0 * qs;
            s.sq[lane * 2 + 1] = q1 * qs;
        } else if (wave == 1) {
            const uint16_t* kp = CV
                ? (s.cvk + t * kGdnK + lane * 2)
                : (k + ((size_t)tok * (size_t)Hg + (size_t)hk) * (size_t)kGdnK + (size_t)(lane * 2));
            const float k0 = bf16_to_f32(CV ? kp[0] : (uint16_t)ldg_u16(kp));
            const float k1 = bf16_to_f32(CV ? kp[1] : (uint16_t)ldg_u16(kp + 1));
            const float sk = wave_sum(k0 * k0 + k1 * k1);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            s.sk[lane * 2 + 0] = k0 * ks;
            s.sk[lane * 2 + 1] = k1 * ks;
        } else if (tid == 128) {
            const float ra = CV ? s.sab[t]     : gdn_load_ab<ABF16>(av, (size_t)tok * (size_t)a_stride + (size_t)hv);
            const float rb = CV ? s.sab[T + t] : gdn_load_ab<ABF16>(bv, (size_t)tok * (size_t)b_stride + (size_t)hv);
            const float g_ = -alog * gdn_softplus(ra + dtb, sp_thr);
            s.sg_cur  = g_;
            s.seg_cur = expf(g_);
            s.sbt_cur = gdn_sigmoid(rb);
        }
        __syncthreads();

        /* Step 2: Decay state and compute dot = (exp(g) * S) k. */
        const float eg = s.seg_cur;
        const float bt = s.sbt_cur;
        float dot = 0.0f;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            const int kb = g_ * 32 + seg * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float hj = h[g_ * 8 + e] * eg;
                h[g_ * 8 + e] = hj;
                dot += hj * s.sk[kb + e];
            }
        }
        dot = v10_xor_sum<4>(dot);

        const float vraw = bf16_to_f32(CV
            ? s.cvv[t * kGdnV + row]
            : (uint16_t)ldg_u16(v + ((size_t)tok * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)row));
        const float u = (vraw - dot) * bt;

        /* Step 3: Under anchor state, record token t's replay factors. */
        if constexpr (ANC) {
            ST* f  = fb  + (size_t)t * (size_t)kRuFstr;
            ST* f0 = fb0 + (size_t)t * (size_t)kRuFstr;
            ST* f2 = fb2 + (size_t)t * (size_t)kRuFstr;
            if ((row & 31) == 0) {
#pragma unroll
                for (int g_ = 0; g_ < 4; ++g_) {
                    const int kb = g_ * 32 + seg * 8;
                    float kn[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) kn[e] = s.sk[kb + e];
                    const size_t koff = (size_t)grp * (size_t)kGdnK + (size_t)kb;
                    ru_store8<SDT>(f + koff, kn);
                    if (dup_f) {
                        ru_store8<SDT>(f0 + koff, kn);
                        ru_store8<SDT>(f2 + koff, kn);
                    }
                }
                if (seg == 0) {
                    const float gv = s.sg_cur;
                    const size_t goff = (size_t)(4 * kGdnK + kGdnV + 2 * grp);
                    f[goff]     = (ST)gv;
                    f[goff + 1] = (ST)bt;
                    if (dup_f) {
                        f0[goff]     = (ST)gv;
                        f0[goff + 1] = (ST)bt;
                        f2[goff]     = (ST)gv;
                        f2[goff + 1] = (ST)bt;
                    }
                }
            }
            if (seg == 0) {
                const size_t voff = (size_t)(4 * kGdnK + row);
                f[voff] = (ST)vraw;
                if (dup_f) {
                    f0[voff] = (ST)vraw;
                    f2[voff] = (ST)vraw;
                }
            }
        }

        /* Step 4: Rank-1 state update S += u k^T and output projection on = S q. */
        float on = 0.0f;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            const int kb = g_ * 32 + seg * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float hj = h[g_ * 8 + e] + u * s.sk[kb + e];
                h[g_ * 8 + e] = hj;
                on += hj * s.sq[kb + e];
            }
        }
        on = v10_xor_sum<4>(on);

        /* Step 5: Optional fused gated RMSNorm (plain w, no +1) + bf16 store + quant epilogue. */
        if constexpr (NORM >= 1) {
            float sq = (seg == 0) ? (on * on) : 0.0f;
            sq = wave_sum(sq);
            if (lane == 0) s.wsum[wave] = sq;
            __syncthreads();
            float tot = s.wsum[0] + s.wsum[1] + s.wsum[2] + s.wsum[3]
                      + s.wsum[4] + s.wsum[5] + s.wsum[6] + s.wsum[7];
            const float sc = 1.0f / sqrtf(tot * (1.0f / (float)kGdnV) + neps);
            if (seg == 0) {
                float r = on * sc * nwr;
                if (zg) {
                    const uint16_t zr = CV
                        ? s.szg[t * kGdnV + row]
                        : (uint16_t)ldg_u16(zg + (size_t)tok * (size_t)zg_pitch
                                            + (size_t)hv * (size_t)kGdnV + (size_t)row);
                    r *= gdn_act(bf16_to_f32(zr), nact);
                }
                on = r;
            }
        }

        const uint16_t ob = f32_to_bf16(on);
        if (seg == 0) o[((size_t)tok * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)row] = ob;

        if constexpr (NORM == 3) {
            /* Round gated RMSNorm output to bf16 FIRST, then FWHT-128 -> amax/127 -> i8 RTNE. */
            if (oq) {
                const int tb = t & (kRotB - 1);
                if (seg == 0) s.srot[tb][row] = ob;
                if (tb == kRotB - 1 || t == T - 1) {
                    __syncthreads();
                    if (wave <= tb) {
                        const int rtok = tok - tb + wave;
                        float rv[2] = {
                            bf16_to_f32(s.srot[wave][2 * lane + 0]),
                            bf16_to_f32(s.srot[wave][2 * lane + 1])
                        };
                        v10_fwht128_wave64(rv, lane);
                        float m = fmaxf(fabsf(rv[0]), fabsf(rv[1]));
                        m = wave_max(m);
                        const float qs = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
                        if (lane == 0) os[(size_t)rtok * (size_t)os_ld + (size_t)hv] = qs;
                        const float inv = 1.0f / qs;
                        int8_t* dst = (int8_t*)oq + (size_t)rtok * (size_t)oq_pitch
                                    + (size_t)hv * (size_t)kGdnV + (size_t)(2 * lane);
                        dst[0] = f32_to_i8_sym_rtne(rv[0] * inv);
                        dst[1] = f32_to_i8_sym_rtne(rv[1] * inv);
                    }
                    __syncthreads();
                }
            }
        } else if constexpr (NORM == 1 || NORM == 2) {
            if (oq) {
                const float ov = bf16_to_f32(ob);
                float mv = (seg == 0) ? fabsf(ov) : 0.0f;
                mv = wave_max(mv);
                if (lane == 0) s.wmax[wave] = mv;
                __syncthreads();
                const float m01 = fmaxf(fmaxf(s.wmax[0], s.wmax[1]), fmaxf(s.wmax[2], s.wmax[3]));
                const float m23 = fmaxf(fmaxf(s.wmax[4], s.wmax[5]), fmaxf(s.wmax[6], s.wmax[7]));
                const float amax = fmaxf(m01, m23);
                const float top  = (NORM == 2) ? 127.0f : 448.0f;
                const float qs   = (amax > 0.0f) ? (amax * (1.0f / top)) : 1.0f;
                if (tid == 0) os[(size_t)tok * (size_t)os_ld + (size_t)hv] = qs;
                if (seg == 0) {
                    const float inv = 1.0f / qs;
                    const size_t qoff = (size_t)tok * (size_t)oq_pitch
                                      + (size_t)hv * (size_t)kGdnV + (size_t)row;
                    if constexpr (NORM == 2) {
                        ((int8_t*)oq)[qoff] = f32_to_i8_sym_rtne(ov * inv);
                    } else {
                        oq[qoff] = f32_to_e4m3_rtne(ov * inv);
                    }
                }
                __syncthreads();
            }
        }

        if constexpr (NORM == 0) {
            if (t + 1 < T) __syncthreads();
        } else if constexpr (NORM == 4) {
            if (t + 1 < T) __syncthreads();
        } else {
            /* NORM 1/2 with !oq, or NORM 3 mid-batch: ensure all threads read s.wsum before
             * next iteration writes s.sq/s.sk/s.wsum. */
            if (!oq && t + 1 < T) __syncthreads();
        }

        /* Step 6: Under per_candidate, write this candidate token's updated state slot. */
        if constexpr (!ANC) {
            const int col = (t < sidx_cols) ? t : (sidx_cols - 1);
            const int so  = sidx ? ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)col) : n;
            if (so >= 0) {
                ST* dst = state + (size_t)so * (size_t)st_slot + (size_t)hv * (size_t)st_head
                        + (size_t)row * (size_t)kGdnK;
#pragma unroll
                for (int g_ = 0; g_ < 4; ++g_) {
                    ru_store8<SDT>(dst + g_ * 32 + seg * 8, &h[g_ * 8]);
                }
            }
        }
    }

    /* ---- Wide group=256 paired FWHT-128 epilogue (NORM == 4) ---- */
    if constexpr (NORM == 4) {
        if (oq) {
            __syncthreads();
            __threadfence();
            uint32_t* const pc = cv.ctr + kRuPairCtr + (size_t)n * (size_t)(H / 2) + (size_t)(hv >> 1);
            if (tid == 0) {
                s.pair = __hip_atomic_fetch_add(pc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            if (s.pair == 1u) {
                if (tid == 0) {
                    __hip_atomic_store(pc, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                __threadfence();
                const int hp = hv & ~1;
                for (int t = 0; t < T; ++t) {
                    const int tok = bos + t;
                    float rv[2] = { 0.0f, 0.0f };
                    if (wave < 2) {
                        /* Volatile global loads emit GLC on gfx900, bypassing L1 to read partner
                         * workgroup's flushed bf16 output from coherent L2. */
                        const volatile uint16_t* src =
                            o + ((size_t)tok * (size_t)H + (size_t)(hp + wave)) * (size_t)kGdnV
                              + (size_t)(2 * lane);
                        rv[0] = bf16_to_f32(src[0]);
                        rv[1] = bf16_to_f32(src[1]);
                        v10_fwht128_wave64(rv, lane);
                        float m = wave_max(fmaxf(fabsf(rv[0]), fabsf(rv[1])));
                        if (lane == 0) s.wmax[wave] = m;
                    }
                    __syncthreads();
                    if (wave < 2) {
                        const float m  = fmaxf(s.wmax[0], s.wmax[1]);
                        const float qs = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
                        if (tid == 0) os[(size_t)tok * (size_t)os_ld + (size_t)(hp >> 1)] = qs;
                        const float inv = 1.0f / qs;
                        int8_t* dst = (int8_t*)oq + (size_t)tok * (size_t)oq_pitch
                                    + (size_t)(hp + wave) * (size_t)kGdnV + (size_t)(2 * lane);
                        dst[0] = f32_to_i8_sym_rtne(rv[0] * inv);
                        dst[1] = f32_to_i8_sym_rtne(rv[1] * inv);
                    }
                    __syncthreads();
                }
            }
        }
    }

    /* ---- Fused conv_state writeback for shared K-head Q and K channels (CV != 0) ---- */
    if constexpr (CV != 0) {
        if (G > 1) {
            if (tid == 0) {
                s.cvlast = (arrived == (uint32_t)(G - 1)) ? 1 : 0;
                if (s.cvlast) {
                    __hip_atomic_store(cv.ctr + (size_t)n * (size_t)Hg + (size_t)hk,
                                       0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (!s.cvlast) return;
        }
        if (tid < 256) {
            constexpr int kNh = kGdnConvW - 2;  /* 2 */
#pragma unroll
            for (int i = 0; i < kNh; ++i) {
                if (i < cv.state_len_max) {
                    spa[(size_t)i * (size_t)cv.cs_tok] = s.cvh[i * 256 + tid];
                }
            }
#pragma unroll
            for (int t = 0; t < kCvt; ++t) {
                const int idx = t + kNh;
                if (t < T && idx < cv.state_len_max) {
                    spa[(size_t)idx * (size_t)cv.cs_tok] = s.cvh[(kNh + t) * 256 + tid];
                }
            }
        }
    }
}



/* Helper: pack/unpack 2 fp16 values inside one uint32_t using native gfx900 half2 ops (0 scratch). */
__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t pk) {
    union { uint32_t u; _Float16 h[2]; } x{ pk };
    return make_float2((float)x.h[0], (float)x.h[1]);
}
__device__ __forceinline__ uint32_t f32x2_to_f16x2(float a, float b) {
    union { uint32_t u; _Float16 h[2]; } x;
    x.h[0] = (_Float16)a;
    x.h[1] = (_Float16)b;
    return x.u;
}
__device__ __forceinline__ float dot_u4_sk(uint4 v, float eg, const float* sk) {
    float2 p0 = f16x2_to_f32x2(v.x);
    float2 p1 = f16x2_to_f32x2(v.y);
    float2 p2 = f16x2_to_f32x2(v.z);
    float2 p3 = f16x2_to_f32x2(v.w);
    float d = 0.0f;
    d = __builtin_fmaf(p0.x * eg, sk[0], d); d = __builtin_fmaf(p0.y * eg, sk[1], d);
    d = __builtin_fmaf(p1.x * eg, sk[2], d); d = __builtin_fmaf(p1.y * eg, sk[3], d);
    d = __builtin_fmaf(p2.x * eg, sk[4], d); d = __builtin_fmaf(p2.y * eg, sk[5], d);
    d = __builtin_fmaf(p3.x * eg, sk[6], d); d = __builtin_fmaf(p3.y * eg, sk[7], d);
    return d;
}
__device__ __forceinline__ uint4 upd_out_u4(uint4 v, float eg, float u, const float* sk, const float* sq, float& ov) {
    float2 p0 = f16x2_to_f32x2(v.x);
    float2 p1 = f16x2_to_f32x2(v.y);
    float2 p2 = f16x2_to_f32x2(v.z);
    float2 p3 = f16x2_to_f32x2(v.w);
    float h0 = __builtin_fmaf(u, sk[0], p0.x * eg), h1 = __builtin_fmaf(u, sk[1], p0.y * eg);
    float h2 = __builtin_fmaf(u, sk[2], p1.x * eg), h3 = __builtin_fmaf(u, sk[3], p1.y * eg);
    float h4 = __builtin_fmaf(u, sk[4], p2.x * eg), h5 = __builtin_fmaf(u, sk[5], p2.y * eg);
    float h6 = __builtin_fmaf(u, sk[6], p3.x * eg), h7 = __builtin_fmaf(u, sk[7], p3.y * eg);
    ov = __builtin_fmaf(h0, sq[0], ov); ov = __builtin_fmaf(h1, sq[1], ov);
    ov = __builtin_fmaf(h2, sq[2], ov); ov = __builtin_fmaf(h3, sq[3], ov);
    ov = __builtin_fmaf(h4, sq[4], ov); ov = __builtin_fmaf(h5, sq[5], ov);
    ov = __builtin_fmaf(h6, sq[6], ov); ov = __builtin_fmaf(h7, sq[7], ov);
    return make_uint4(f32x2_to_f16x2(h0, h1), f32x2_to_f16x2(h2, h3),
                      f32x2_to_f16x2(h4, h5), f32x2_to_f16x2(h6, h7));
}

/* Dedicated 0-spill V10_WAVES(2) (2 blocks/CU = 16 waves/CU on gfx900) fast kernel for the hot
 * decode path (SDT == 1 FP16 state, NORM == 3 gated RMSNorm + FWHT-128 i8, CV in {1,2}, TREE == 0). */
template <int ABF16, int CV>
__global__ __launch_bounds__(kRuThr) V10_WAVES(2) void gdn_conv_recurrent_fast_f16_kernel(
    const void* __restrict__ av, int64_t a_stride,
    const void* __restrict__ bv, int64_t b_stride,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    _Float16* __restrict__ state,
    int64_t st_slot, int64_t st_head,
    uint16_t* __restrict__ o,
    uint8_t* __restrict__ oq,
    float* __restrict__ os,
    int64_t oq_pitch, int64_t os_ld,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ sidx, int64_t sidx_stride, int sidx_cols,
    const int32_t* __restrict__ naccept,
    const uint16_t* __restrict__ zg, int64_t zg_pitch,
    const float* __restrict__ nw, float neps, int nact,
    int H, int Hg, float scale, float l2_eps, float sp_thr,
    RuConvArgs cv) {
    struct FastSmem {
        float    sq[kGdnK];
        float    sk[kGdnK];
        float    wsum[kRuWaves];
        float    sg_cur, seg_cur, sbt_cur;
        uint16_t srot[kRotB][kGdnV];
        uint16_t cvq[kCuMaxT * kGdnK];
        uint16_t cvk[kCuMaxT * kGdnK];
        uint16_t cvv[kCuMaxT * kGdnV];
        uint16_t cvh[(kGdnConvS - 1 + kCuMaxT) * 256];
        float    sab[2 * kCuMaxT];
        uint16_t szg[kCuMaxT * kGdnV];
        int      cvlast;
        uint32_t arrived;
        int      si;
    };
    __shared__ FastSmem s;

    const int n    = (int)blockIdx.x;
    const int hv   = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int row  = tid >> 2;
    const int seg  = tid & 3;
    const int G    = H / Hg;
    const int hk   = hv / G;

    const int bos   = ldg_i32(cu + n);
    const int T     = ldg_i32(cu + n + 1) - bos;
    const bool empty = (T <= 0);
    if (empty || T > kCuMaxT) return;

    const int nacc = naccept ? ldg_i32(naccept + n) : 1;

    if (tid == 0) {
        s.arrived = 0u;
        const int rd  = (nacc > 0) ? (nacc - 1) : 0;
        const int col = (rd < sidx_cols) ? rd : (sidx_cols - 1);
        s.si = sidx ? ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)col) : n;
    }
    __syncthreads();
    if (s.si < 0) return;

    int cslot = 0;
    if (!empty) {
        cslot = cv.cidx ? ldg_i32(cv.cidx + (size_t)n * (size_t)cv.ci_stride) : n;
        if (cslot < 0) return;
    }

    /* 1. Conv prologue FIRST (zero state VGPRs live!) */
    if (!empty) {
        using CWT = typename std::conditional<CV == 2, float, uint16_t>::type;
        const CWT* const cw = (const CWT*)cv.w;
        const int off = (naccept && nacc > 0) ? (nacc - 1) : 0;
        const uint16_t* const xr = cv.x + (size_t)bos * (size_t)cv.xpitch;

        if (tid < 384) {
            int ch;
            uint16_t* cv_dst;
            if (tid < 128)      { ch = hk * kGdnK + tid;                 cv_dst = s.cvq + tid; }
            else if (tid < 256) { ch = (Hg + hk) * kGdnK + (tid - 128);  cv_dst = s.cvk + (tid - 128); }
            else                { ch = 2 * Hg * kGdnK + hv * kGdnV + (tid - 256); cv_dst = s.cvv + (tid - 256); }

            const float wt0 = gdn_load_tap<CWT>(cw, (size_t)ch * 4 + 0);
            const float wt1 = gdn_load_tap<CWT>(cw, (size_t)ch * 4 + 1);
            const float wt2 = gdn_load_tap<CWT>(cw, (size_t)ch * 4 + 2);
            const float wt3 = gdn_load_tap<CWT>(cw, (size_t)ch * 4 + 3);
            const float bs  = gdn_load_bias(cv.b, cv.b_f32, (size_t)ch);

            uint16_t* sp = cv.cs + (size_t)cslot * (size_t)cv.cs_seq + (size_t)ch * (size_t)cv.cs_dim;
            const uint16_t h0 = (uint16_t)ldg_u16(sp + (size_t)(off + 0) * (size_t)cv.cs_tok);
            const uint16_t h1 = (uint16_t)ldg_u16(sp + (size_t)(off + 1) * (size_t)cv.cs_tok);
            const uint16_t h2 = (uint16_t)ldg_u16(sp + (size_t)(off + 2) * (size_t)cv.cs_tok);
            float w0 = bf16_to_f32(h0), w1 = bf16_to_f32(h1), w2 = bf16_to_f32(h2);

            if (tid < 256) {
                s.cvh[0 * 256 + tid] = h1;
                s.cvh[1 * 256 + tid] = h2;
            } else {
                if (0 < cv.state_len_max) sp[(size_t)0 * (size_t)cv.cs_tok] = h1;
                if (1 < cv.state_len_max) sp[(size_t)1 * (size_t)cv.cs_tok] = h2;
            }
#pragma unroll 1
            for (int t = 0; t < T; ++t) {
                const uint16_t cxt = (uint16_t)ldg_u16(xr + (size_t)t * (size_t)cv.xpitch + (size_t)ch);
                const float w3 = bf16_to_f32(cxt);
                const float acc = bs + wt0 * w0 + wt1 * w1 + wt2 * w2 + wt3 * w3;
                cv_dst[t * kGdnK] = f32_to_bf16(gdn_silu(acc));
                w0 = w1; w1 = w2; w2 = w3;
                if (tid < 256) s.cvh[(2 + t) * 256 + tid] = cxt;
                else if (2 + t < cv.state_len_max) sp[(size_t)(2 + t) * (size_t)cv.cs_tok] = cxt;
            }
        } else {
            const int lt = tid - 384;
            if (lt < 2 * T) {
                s.sab[lt] = (lt < T)
                    ? gdn_load_ab<ABF16>(av, (size_t)(bos + lt) * (size_t)a_stride + (size_t)hv)
                    : gdn_load_ab<ABF16>(bv, (size_t)(bos + lt - T) * (size_t)b_stride + (size_t)hv);
            }
            if (zg) {
#pragma unroll 1
                for (int t = 0; t < T; ++t) {
                    s.szg[t * kGdnV + lt] = (uint16_t)ldg_u16(
                        zg + (size_t)(bos + t) * (size_t)zg_pitch + (size_t)hv * (size_t)kGdnV + (size_t)lt);
                }
            }
        }
    }

    /* 2. Issue HBM2 state loads into 4 scalar uint4s (16 VGPRs, 0 scratch!) BEFORE barrier! */
    uint4 hr0, hr1, hr2, hr3;
    {
        const _Float16* hp = state + (size_t)s.si * (size_t)st_slot + (size_t)hv * (size_t)st_head
                           + (size_t)row * (size_t)kGdnK + (size_t)(seg * 8);
        hr0 = *(const uint4*)(hp + 0);
        hr1 = *(const uint4*)(hp + 32);
        hr2 = *(const uint4*)(hp + 64);
        hr3 = *(const uint4*)(hp + 96);
    }
    __syncthreads();
    /* Signal arrival AFTER __syncthreads() so all 4 waves (tid 0..255) have finished reading old
     * Q/K conv history from cv.cs before any sibling V-head can overwrite cv.cs. */
    if (!empty && G > 1 && tid == 0) {
        s.arrived = __hip_atomic_fetch_add(cv.ctr + (size_t)n * (size_t)Hg + (size_t)hk,
                                           1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }

    const float alog = expf(ldg_f32(A_log + hv));
    const float dtb  = ldg_f32(dt_bias + hv);
    const float nwr  = nw ? ldg_f32(nw + row) : 1.0f;

    /* 4. Main recurrent token loop */
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int tok = bos + t;
        if (wave == 0) {
            const uint16_t* qp = s.cvq + t * kGdnK + lane * 2;
            const float q0 = bf16_to_f32(qp[0]);
            const float q1 = bf16_to_f32(qp[1]);
            const float sq = wave_sum(q0 * q0 + q1 * q1);
            const float qs = (1.0f / sqrtf(sq + l2_eps)) * scale;
            s.sq[lane * 2 + 0] = q0 * qs;
            s.sq[lane * 2 + 1] = q1 * qs;
        } else if (wave == 1) {
            const uint16_t* kp = s.cvk + t * kGdnK + lane * 2;
            const float k0 = bf16_to_f32(kp[0]);
            const float k1 = bf16_to_f32(kp[1]);
            const float sk = wave_sum(k0 * k0 + k1 * k1);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            s.sk[lane * 2 + 0] = k0 * ks;
            s.sk[lane * 2 + 1] = k1 * ks;
        } else if (tid == 128) {
            const float ra = s.sab[t];
            const float rb = s.sab[T + t];
            const float g_ = -alog * gdn_softplus(ra + dtb, sp_thr);
            s.sg_cur  = g_;
            s.seg_cur = expf(g_);
            s.sbt_cur = gdn_sigmoid(rb);
        }
        __syncthreads();

        const float eg = s.seg_cur;
        const float bt = s.sbt_cur;
        const float* skp = s.sk + seg * 8;
        const float* sqp = s.sq + seg * 8;
        float dot = dot_u4_sk(hr0, eg, skp + 0)  + dot_u4_sk(hr1, eg, skp + 32)
                  + dot_u4_sk(hr2, eg, skp + 64) + dot_u4_sk(hr3, eg, skp + 96);
        dot = v10_xor_sum<4>(dot);
        const float vraw = bf16_to_f32(s.cvv[t * kGdnV + row]);
        const float u = (vraw - dot) * bt;

        float ov = 0.0f;
        hr0 = upd_out_u4(hr0, eg, u, skp + 0,  sqp + 0,  ov);
        hr1 = upd_out_u4(hr1, eg, u, skp + 32, sqp + 32, ov);
        hr2 = upd_out_u4(hr2, eg, u, skp + 64, sqp + 64, ov);
        hr3 = upd_out_u4(hr3, eg, u, skp + 96, sqp + 96, ov);
        ov = v10_xor_sum<4>(ov);

        {
            const int col = (t < sidx_cols) ? t : (sidx_cols - 1);
            const int so  = sidx ? ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)col) : n;
            if (so >= 0) {
                _Float16* dst = state + (size_t)so * (size_t)st_slot + (size_t)hv * (size_t)st_head
                              + (size_t)row * (size_t)kGdnK + (size_t)(seg * 8);
                *(uint4*)(dst + 0)  = hr0;
                *(uint4*)(dst + 32) = hr1;
                *(uint4*)(dst + 64) = hr2;
                *(uint4*)(dst + 96) = hr3;
            }
        }

        const float sq_o = wave_sum((seg == 0) ? (ov * ov) : 0.0f);
        if (lane == 0) s.wsum[wave] = sq_o;
        __syncthreads();
        const float tot = s.wsum[0] + s.wsum[1] + s.wsum[2] + s.wsum[3]
                        + s.wsum[4] + s.wsum[5] + s.wsum[6] + s.wsum[7];
        float on = ov * rsqrtf(tot * (1.0f / (float)kGdnV) + neps) * nwr;
        if (zg) on *= gdn_act(bf16_to_f32(s.szg[t * kGdnV + row]), nact);
        const uint16_t ob = f32_to_bf16(on);
        if (seg == 0) o[((size_t)tok * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)row] = ob;

        if (oq) {
            const int tb = t & (kRotB - 1);
            if (seg == 0) s.srot[tb][row] = ob;
            if (tb == kRotB - 1 || t == T - 1) {
                __syncthreads();
                if (wave <= tb) {
                    const int rtok = tok - tb + wave;
                    float rv[2] = {
                        bf16_to_f32(s.srot[wave][2 * lane + 0]),
                        bf16_to_f32(s.srot[wave][2 * lane + 1])
                    };
                    v10_fwht128_wave64(rv, lane);
                    float m = wave_max(fmaxf(fabsf(rv[0]), fabsf(rv[1])));
                    const float qs = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
                    if (lane == 0) os[(size_t)rtok * (size_t)os_ld + (size_t)hv] = qs;
                    const float inv = 1.0f / qs;
                    int8_t* dst = (int8_t*)oq + (size_t)rtok * (size_t)oq_pitch
                                + (size_t)hv * (size_t)kGdnV + (size_t)(2 * lane);
                    dst[0] = f32_to_i8_sym_rtne(rv[0] * inv);
                    dst[1] = f32_to_i8_sym_rtne(rv[1] * inv);
                }
                if (t + 1 < T) __syncthreads();
            }
        } else if (t + 1 < T) {
            __syncthreads();
        }
    }

    if (G > 1) {
        if (tid == 0) {
            s.cvlast = (s.arrived == (uint32_t)(G - 1)) ? 1 : 0;
            if (s.cvlast) {
                __hip_atomic_store(cv.ctr + (size_t)n * (size_t)Hg + (size_t)hk,
                                   0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        __syncthreads();
        if (!s.cvlast) return;
    }
    if (tid < 256) {
        const int ch = (tid < 128) ? (hk * kGdnK + tid) : ((Hg + hk) * kGdnK + (tid - 128));
        uint16_t* spa = cv.cs + (size_t)cslot * (size_t)cv.cs_seq + (size_t)ch * (size_t)cv.cs_dim;
        if (0 < cv.state_len_max) spa[(size_t)0 * (size_t)cv.cs_tok] = s.cvh[0 * 256 + tid];
        if (1 < cv.state_len_max) spa[(size_t)1 * (size_t)cv.cs_tok] = s.cvh[1 * 256 + tid];
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            if (2 + t < cv.state_len_max) spa[(size_t)(2 + t) * (size_t)cv.cs_tok] = s.cvh[(2 + t) * 256 + tid];
        }
    }
}

/* ================================================================== launch dispatchers */

static int launch_recurrent_unfused(
    const void* q, const void* k, const void* v,
    const void* av, int64_t a_stride, const void* bv, int64_t b_stride, int ab_is_bf16,
    const void* alog, const void* dtb,
    void* state, int64_t st_slot, int64_t st_head,
    void* o, void* oq, void* os, int64_t oq_pitch, int64_t os_ld,
    const void* cu, const void* sidx, int64_t sidx_stride, int sidx_cols,
    const void* nacc, const void* zg, int64_t zg_pitch, const void* nw,
    float neps, int nact, int N, int H, int Hg,
    float scale, float l2_eps, float sp_thr, int state_fp16, int norm_mode, bool anc,
    hipStream_t hs) {
    const dim3 grid((uint32_t)N, (uint32_t)H);
    const dim3 blk((uint32_t)kRuThr);
    const RuConvArgs empty_cv{};

#define V10_RU_LAUNCH(AB, NM, ANCC, SDTC)                                                          \
    hipLaunchKernelGGL((gdn_recurrent_update_kernel<AB, NM, ANCC, SDTC, 0>), grid, blk, 0, hs,     \
                       (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)v,                 \
                       av, a_stride, bv, b_stride,                                                 \
                       (const float*)alog, (const float*)dtb,                                      \
                       (RuStateType<SDTC>::T*)state, st_slot, st_head,                             \
                       (uint16_t*)o, (uint8_t*)oq, (float*)os, oq_pitch, os_ld,                    \
                       (const int32_t*)cu, (const int32_t*)sidx, sidx_stride, sidx_cols,           \
                       (const int32_t*)nacc, (const uint16_t*)zg, zg_pitch,                        \
                       (const float*)nw, neps, nact, H, Hg, scale, l2_eps, sp_thr, empty_cv)
#define V10_RU_NM(AB, ANCC, SDTC)                                                                  \
    do {                                                                                           \
        if (norm_mode == 2)      V10_RU_LAUNCH(AB, 2, ANCC, SDTC);                                 \
        else if (norm_mode == 1) V10_RU_LAUNCH(AB, 1, ANCC, SDTC);                                 \
        else                     V10_RU_LAUNCH(AB, 0, ANCC, SDTC);                                 \
    } while (0)
#define V10_RU_AB(ANCC, SDTC)                                                                      \
    do {                                                                                           \
        if (ab_is_bf16) V10_RU_NM(1, ANCC, SDTC);                                                  \
        else            V10_RU_NM(0, ANCC, SDTC);                                                  \
    } while (0)
#define V10_RU_ANC(SDTC)                                                                           \
    do {                                                                                           \
        if (anc) V10_RU_AB(1, SDTC);                                                               \
        else     V10_RU_AB(0, SDTC);                                                               \
    } while (0)

    if (state_fp16) V10_RU_ANC(1);
    else            V10_RU_ANC(0);

#undef V10_RU_ANC
#undef V10_RU_AB
#undef V10_RU_NM
#undef V10_RU_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

static int launch_conv_recurrent(
    const RuConvArgs& cv, bool w_f32,
    const void* av, int64_t a_stride, const void* bv, int64_t b_stride, int ab_is_bf16,
    const void* alog, const void* dtb,
    void* state, int64_t st_slot, int64_t st_head,
    void* o, void* oq, void* os, int64_t oq_pitch, int64_t os_ld,
    const void* cu, const void* sidx, int64_t sidx_stride, int sidx_cols,
    const void* nacc, const void* zg, int64_t zg_pitch, const void* nw,
    float neps, int nact, int N, int H, int Hg,
    float scale, float l2_eps, float sp_thr, int state_fp16, int norm_mode, bool anc,
    hipStream_t hs) {
    const dim3 grid((uint32_t)N, (uint32_t)H);
    const dim3 blk((uint32_t)kRuThr);

    if (state_fp16 && norm_mode == 3 && !anc) {
#define V10_CRF_LAUNCH(AB, CVC)                                                                    \
        hipLaunchKernelGGL((gdn_conv_recurrent_fast_f16_kernel<AB, CVC>), grid, blk, 0, hs,        \
                           av, a_stride, bv, b_stride,                                             \
                           (const float*)alog, (const float*)dtb,                                  \
                           (_Float16*)state, st_slot, st_head,                                     \
                           (uint16_t*)o, (uint8_t*)oq, (float*)os, oq_pitch, os_ld,                \
                           (const int32_t*)cu, (const int32_t*)sidx, sidx_stride, sidx_cols,       \
                           (const int32_t*)nacc, (const uint16_t*)zg, zg_pitch,                    \
                           (const float*)nw, neps, nact, H, Hg, scale, l2_eps, sp_thr, cv)
#define V10_CRF_AB(CVC) do { if (ab_is_bf16) V10_CRF_LAUNCH(1, CVC); else V10_CRF_LAUNCH(0, CVC); } while (0)
        if (w_f32) V10_CRF_AB(2);
        else       V10_CRF_AB(1);
#undef V10_CRF_AB
#undef V10_CRF_LAUNCH
        return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
    }

#define V10_CR_LAUNCH(AB, NM, ANCC, SDTC, CVC)                                                     \
    hipLaunchKernelGGL((gdn_recurrent_update_kernel<AB, NM, ANCC, SDTC, CVC>), grid, blk, 0, hs,   \
                       nullptr, nullptr, nullptr,                                                  \
                       av, a_stride, bv, b_stride,                                                 \
                       (const float*)alog, (const float*)dtb,                                      \
                       (RuStateType<SDTC>::T*)state, st_slot, st_head,                             \
                       (uint16_t*)o, (uint8_t*)oq, (float*)os, oq_pitch, os_ld,                    \
                       (const int32_t*)cu, (const int32_t*)sidx, sidx_stride, sidx_cols,           \
                       (const int32_t*)nacc, (const uint16_t*)zg, zg_pitch,                        \
                       (const float*)nw, neps, nact, H, Hg, scale, l2_eps, sp_thr, cv)
#define V10_CR_NM(AB, ANCC, SDTC, CVC)                                                             \
    do {                                                                                           \
        if (norm_mode == 4)      V10_CR_LAUNCH(AB, 4, ANCC, SDTC, CVC);                            \
        else if (norm_mode == 3) V10_CR_LAUNCH(AB, 3, ANCC, SDTC, CVC);                            \
        else if (norm_mode == 2) V10_CR_LAUNCH(AB, 2, ANCC, SDTC, CVC);                            \
        else                     V10_CR_LAUNCH(AB, 1, ANCC, SDTC, CVC);                            \
    } while (0)
#define V10_CR_AB(ANCC, SDTC, CVC)                                                                 \
    do {                                                                                           \
        if (ab_is_bf16) V10_CR_NM(1, ANCC, SDTC, CVC);                                             \
        else            V10_CR_NM(0, ANCC, SDTC, CVC);                                             \
    } while (0)
#define V10_CR_ANC(SDTC, CVC)                                                                      \
    do {                                                                                           \
        if (anc) V10_CR_AB(1, SDTC, CVC);                                                          \
        else     V10_CR_AB(0, SDTC, CVC);                                                          \
    } while (0)
#define V10_CR_SDT(CVC)                                                                            \
    do {                                                                                           \
        if (state_fp16) V10_CR_ANC(1, CVC);                                                        \
        else            V10_CR_ANC(0, CVC);                                                        \
    } while (0)

    if (w_f32) V10_CR_SDT(2);
    else       V10_CR_SDT(1);

#undef V10_CR_SDT
#undef V10_CR_ANC
#undef V10_CR_AB
#undef V10_CR_NM
#undef V10_CR_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

static int launch_conv_recurrent_tree(
    const RuConvArgs& cv, bool w_f32,
    const void* av, int64_t a_stride, const void* bv, int64_t b_stride, int ab_is_bf16,
    const void* alog, const void* dtb,
    void* state, int64_t st_slot, int64_t st_head,
    void* o, void* oq, void* os, int64_t oq_pitch, int64_t os_ld,
    const void* cu, const void* sidx, int64_t sidx_stride, int sidx_cols,
    const void* nacc, const void* zg, int64_t zg_pitch, const void* nw,
    float neps, int nact, int N, int H, int Hg,
    float scale, float l2_eps, float sp_thr, int state_fp16, int norm_mode, bool tree_t8,
    hipStream_t hs) {
    const dim3 grid((uint32_t)N, (uint32_t)H);
    const dim3 blk((uint32_t)kRuThr);

#define V10_CRT_LAUNCH(AB, NM, SDTC, CVC, TT)                                                          hipLaunchKernelGGL((gdn_recurrent_update_kernel<AB, NM, 1, SDTC, CVC, TT>), grid, blk, 0, hs,                         nullptr, nullptr, nullptr,                                                                         av, a_stride, bv, b_stride,                                                                        (const float*)alog, (const float*)dtb,                                                             (RuStateType<SDTC>::T*)state, st_slot, st_head,                                                    (uint16_t*)o, (uint8_t*)oq, (float*)os, oq_pitch, os_ld,                                           (const int32_t*)cu, (const int32_t*)sidx, sidx_stride, sidx_cols,                                  (const int32_t*)nacc, (const uint16_t*)zg, zg_pitch,                                               (const float*)nw, neps, nact, H, Hg, scale, l2_eps, sp_thr, cv)
#define V10_CRT_TT(AB, NM, SDTC, CVC)                                                                  do {                                                                                                   if (tree_t8) V10_CRT_LAUNCH(AB, NM, SDTC, CVC, 8);                                                 else         V10_CRT_LAUNCH(AB, NM, SDTC, CVC, 16);                                            } while (0)
#define V10_CRT_NM(AB, SDTC, CVC)                                                                      do {                                                                                                   if (norm_mode == 4)      V10_CRT_TT(AB, 4, SDTC, CVC);                                             else if (norm_mode == 3) V10_CRT_TT(AB, 3, SDTC, CVC);                                             else if (norm_mode == 2) V10_CRT_TT(AB, 2, SDTC, CVC);                                             else                     V10_CRT_TT(AB, 1, SDTC, CVC);                                         } while (0)
#define V10_CRT_AB(SDTC, CVC)                                                                          do {                                                                                                   if (ab_is_bf16) V10_CRT_NM(1, SDTC, CVC);                                                          else            V10_CRT_NM(0, SDTC, CVC);                                                      } while (0)
#define V10_CRT_SDT(CVC)                                                                               do {                                                                                                   if (state_fp16) V10_CRT_AB(1, CVC);                                                                else            V10_CRT_AB(0, CVC);                                                            } while (0)

    if (w_f32) V10_CRT_SDT(2);
    else       V10_CRT_SDT(1);

#undef V10_CRT_SDT
#undef V10_CRT_AB
#undef V10_CRT_NM
#undef V10_CRT_TT
#undef V10_CRT_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* Shared ABI entry point for gdn_conv_recurrent_update[_had][_tree]. */
enum {
    OPD_CR_X = 0, OPD_CR_CW, OPD_CR_CB, OPD_CR_CSTATE, OPD_CR_CIDX, OPD_CR_A, OPD_CR_B,
    OPD_CR_ALOG, OPD_CR_DTB, OPD_CR_STATE, OPD_CR_SIDX, OPD_CR_NACC, OPD_CR_CU, OPD_CR_Z,
    OPD_CR_NORMW, OPD_CR_O, OPD_CR_OQ, OPD_CR_OS, OPD_CR_PAR
};

static int gdn_conv_recurrent_entry(const RadArgs* a, RadStream stream, bool had, bool tree) {
    const RadTensor* x     = v10_opt(a, OPD_CR_X);
    const RadTensor* cw    = v10_opt(a, OPD_CR_CW);
    const RadTensor* cb    = v10_opt(a, OPD_CR_CB);
    const RadTensor* cst   = v10_opt(a, OPD_CR_CSTATE);
    const RadTensor* cidx  = v10_opt(a, OPD_CR_CIDX);
    const RadTensor* ta    = v10_opt(a, OPD_CR_A);
    const RadTensor* tb    = v10_opt(a, OPD_CR_B);
    const RadTensor* alog  = v10_opt(a, OPD_CR_ALOG);
    const RadTensor* dtb   = v10_opt(a, OPD_CR_DTB);
    const RadTensor* state = v10_opt(a, OPD_CR_STATE);
    const RadTensor* sidx  = v10_opt(a, OPD_CR_SIDX);
    const RadTensor* nacc  = v10_opt(a, OPD_CR_NACC);
    const RadTensor* cu    = v10_opt(a, OPD_CR_CU);
    const RadTensor* z     = v10_opt(a, OPD_CR_Z);
    const RadTensor* nw    = v10_opt(a, OPD_CR_NORMW);
    const RadTensor* o     = v10_opt(a, OPD_CR_O);
    const RadTensor* oq    = v10_opt(a, OPD_CR_OQ);
    const RadTensor* os    = v10_opt(a, OPD_CR_OS);

    if (!x || !cw || !cst || !cidx || !ta || !tb || !alog || !dtb || !state || !sidx || !cu ||
        !z || !nw || !o)
        return V10_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return V10_NO(RAD_E_INVAL);
    if (had && (!oq || !v10_is_i8(oq))) return V10_NO(RAD_E_INVAL);

    if (x->rank < 2 || cst->rank != 3 || o->rank != 3 || ta->rank != 2 || tb->rank != 2)
        return V10_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || cidx->rank < 1) return V10_NO(RAD_E_SHAPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return V10_NO(rc);
    if (sidx->shape[0] < N || cidx->shape[0] < N) return V10_NO(RAD_E_SHAPE);

    const long long T = o->shape[0];
    const long long H = o->shape[1];
    const long long V = o->shape[2];
    const long long K = v10_geti_or(a, "head_k", kGdnK);
    if (T <= 0 || K != kGdnK || V != kGdnV || v10_geti_or(a, "head_v", kGdnV) != kGdnV)
        return V10_NO(RAD_E_UNSUPPORTED);
    if (x->shape[0] < T) return V10_NO(RAD_E_SHAPE);

    const long long conv_dim = x->shape[x->rank - 1];
    if (H <= 0 || conv_dim <= H * V || (conv_dim - H * V) % (2 * K) != 0)
        return V10_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - H * V) / (2 * K);
    if (Hg <= 0 || H % Hg != 0) return V10_NO(RAD_E_SHAPE);
    const long long nhv = v10_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return V10_NO(RAD_E_SHAPE);

    if ((long long)N * Hg > (long long)kRuPairCtr) return V10_NO(RAD_E_UNSUPPORTED);
    const long long qgrp = v10_geti_or(a, "group", kGdnV);
    const bool wide = had && (qgrp == 2 * kGdnV);
    if (qgrp != kGdnV && !wide) return V10_NO(RAD_E_UNSUPPORTED);
    if (wide && ((H & 1) != 0 || (long long)N * (H / 2) > (long long)kRuPairCtr))
        return V10_NO(RAD_E_UNSUPPORTED);

    if (v10_geti_or(a, "conv_width", kGdnConvW) != kGdnConvW) return V10_NO(RAD_E_UNSUPPORTED);
    const long long mql = cst->shape[2] - (kGdnConvW - 2);
    if (mql < 1) return V10_NO(RAD_E_SHAPE);
    if (mql > (tree ? kRuTmax : kCuMaxT)) return V10_NO(RAD_E_UNSUPPORTED);

    const long long xpitch = v10_row_pitch(x);
    if (xpitch < 0) return V10_NO(RAD_E_STRIDE);
    if (!v10_contig(cw) || !v10_contig(o) || !v10_contig(alog) || !v10_contig(dtb) ||
        !v10_contig(nw))
        return V10_NO(RAD_E_STRIDE);
    if (cb && !v10_contig(cb)) return V10_NO(RAD_E_STRIDE);

    const long long a_stride = v10_row_pitch(ta);
    const long long b_stride = v10_row_pitch(tb);
    if (a_stride < 0 || b_stride < 0) return V10_NO(RAD_E_STRIDE);
    if (ta->dtype != tb->dtype) return V10_NO(RAD_E_DTYPE);
    int ab_is_bf16 = 1;
    if (v10_is_bf16(ta)) ab_is_bf16 = 1;
    else if (v10_is_f32(ta)) ab_is_bf16 = 0;
    else return V10_NO(RAD_E_DTYPE);

    if (!v10_is_bf16(x) || !v10_is_bf16(cst) || !v10_is_bf16(o) || !v10_is_bf16(z))
        return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(alog) || !v10_is_f32(dtb) || !v10_is_f32(nw)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_bf16(cw) && !v10_is_f32(cw)) return V10_NO(RAD_E_DTYPE);
    if (cb && !v10_is_bf16(cb) && !v10_is_f32(cb)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(state) && !v10_is_f16(state)) return V10_NO(RAD_E_DTYPE);
    if (sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return V10_NO(RAD_E_DTYPE);
    if (cidx->dtype != RAD_I32 && cidx->dtype != RAD_U32) return V10_NO(RAD_E_DTYPE);
    if (nacc && nacc->dtype != RAD_I32 && nacc->dtype != RAD_U32) return V10_NO(RAD_E_DTYPE);
    if (sidx->stride[sidx->rank - 1] != 1) return V10_NO(RAD_E_STRIDE);

    const long long st_slot = state->stride[0];
    const long long st_head = state->stride[1];
    if (state->rank >= 4 && (state->stride[state->rank - 1] != 1 ||
                             state->stride[state->rank - 2] != K))
        return V10_NO(RAD_E_STRIDE);
    if (!v10_aligned(state->data, 16) || (st_slot & 7) != 0 || (st_head & 7) != 0)
        return V10_NO(RAD_E_ALIGN);

    const int anc = gdn_state_form(a);
    if (anc < 0) return V10_NO(RAD_E_UNSUPPORTED);
    const int sidx_cols = (sidx->rank >= 2) ? (int)sidx->shape[1] : 1;
    if (anc && sidx_cols < 6) return V10_NO(RAD_E_SHAPE);
    if (anc && (long long)kRuMarkOff + 1 > st_head) return V10_NO(RAD_E_SHAPE);

    long long oq_pitch = 0, os_ld = 0;
    if (oq) {
        if (oq->dtype != RAD_I8 && oq->dtype != RAD_F8E4M3) return V10_NO(RAD_E_DTYPE);
        if (!v10_is_f32(os)) return V10_NO(RAD_E_DTYPE);
        oq_pitch = gdn_token_pitch(oq, H * V);
        os_ld    = gdn_token_pitch(os, wide ? (H / 2) : H);
        if (oq_pitch < 0 || os_ld < 0) return V10_NO(RAD_E_STRIDE);
    }

    const long long z_pitch = gdn_token_pitch(z, H * V);
    if (z_pitch < 0) return V10_NO(RAD_E_STRIDE);

    const float scale  = (float)v10_getf(a, "scale", 1.0);
    const float thr    = (float)v10_getf(a, "softplus_thr", 20.0);
    const float neps   = (float)v10_getf(a, "eps", 1e-6);
    const float l2_eps = (float)v10_getf(a, "l2_eps", 1e-6);
    const int nact     = gdn_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return V10_NO(RAD_E_INVAL);

    uint32_t* ctr = get_conv_ctr(stream, o->data);
    if (!ctr) return V10_NO(RAD_E_NOMEM);

    RuConvArgs cv{};
    cv.x             = (const uint16_t*)x->data;
    cv.xpitch        = (int64_t)xpitch;
    cv.w             = cw->data;
    cv.b             = cb ? cb->data : nullptr;
    cv.b_f32         = (cb && v10_is_f32(cb)) ? 1 : 0;
    cv.cs            = (uint16_t*)cst->data;
    cv.cs_seq        = (int64_t)cst->stride[0];
    cv.cs_dim        = (int64_t)cst->stride[1];
    cv.cs_tok        = (int64_t)cst->stride[2];
    cv.state_len_max = (int)cst->shape[2];
    const RadTensor* par = tree ? v10_opt(a, OPD_CR_PAR) : nullptr;
    if (tree) {
        if (!anc) return V10_NO(RAD_E_UNSUPPORTED);
        if (!par) return V10_NO(RAD_E_INVAL);
        if (par->dtype != RAD_I32 || !v10_contig(par)) return V10_NO(RAD_E_DTYPE);
        if (v10_numel(par) < x->shape[0]) return V10_NO(RAD_E_SHAPE);
    }

    cv.cidx          = (const int32_t*)cidx->data;
    cv.ci_stride     = (int64_t)cidx->stride[0];
    cv.ctr           = ctr;
    cv.par           = par ? (const int32_t*)par->data : nullptr;

    const int norm_mode = wide ? 4 : (had ? 3 : ((oq && v10_is_i8(oq)) ? 2 : 1));
    if (tree) {
        return launch_conv_recurrent_tree(
            cv, v10_is_f32(cw) != 0,
            ta->data, (int64_t)a_stride, tb->data, (int64_t)b_stride, ab_is_bf16,
            alog->data, dtb->data,
            state->data, (int64_t)st_slot, (int64_t)st_head,
            o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
            (int64_t)oq_pitch, (int64_t)os_ld,
            cu->data, sidx->data, (int64_t)sidx->stride[0], sidx_cols,
            nacc ? nacc->data : nullptr, z->data, (int64_t)z_pitch, nw->data,
            neps, nact, N, (int)H, (int)Hg, scale, l2_eps, thr,
            v10_is_f16(state) ? 1 : 0, norm_mode, (mql <= 8 || x->shape[0] <= 8), (hipStream_t)stream);
    }
    return launch_conv_recurrent(
        cv, v10_is_f32(cw) != 0,
        ta->data, (int64_t)a_stride, tb->data, (int64_t)b_stride, ab_is_bf16,
        alog->data, dtb->data,
        state->data, (int64_t)st_slot, (int64_t)st_head,
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        (int64_t)oq_pitch, (int64_t)os_ld,
        cu->data, sidx->data, (int64_t)sidx->stride[0], sidx_cols,
        nacc ? nacc->data : nullptr, z->data, (int64_t)z_pitch, nw->data,
        neps, nact, N, (int)H, (int)Hg, scale, l2_eps, thr,
        v10_is_f16(state) ? 1 : 0, norm_mode, anc != 0, (hipStream_t)stream);
}

}  /* namespace */

/* ================================================================== plugin ABI entry points */

/* ------------------------------------------------------------------ recurrent update */

enum {
    OPD_RU_Q = 0, OPD_RU_K, OPD_RU_V, OPD_RU_A, OPD_RU_B, OPD_RU_ALOG, OPD_RU_DTB,
    OPD_RU_STATE, OPD_RU_SIDX, OPD_RU_NACC, OPD_RU_CU, OPD_RU_Z, OPD_RU_NORMW,
    OPD_RU_O, OPD_RU_OQ, OPD_RU_OS
};

extern "C" int v10_rad_gdn_recurrent_update(const RadArgs* a, RadStream stream) {
    const RadTensor* q     = v10_opt(a, OPD_RU_Q);
    const RadTensor* k     = v10_opt(a, OPD_RU_K);
    const RadTensor* v     = v10_opt(a, OPD_RU_V);
    const RadTensor* ta    = v10_opt(a, OPD_RU_A);
    const RadTensor* tb    = v10_opt(a, OPD_RU_B);
    const RadTensor* alog  = v10_opt(a, OPD_RU_ALOG);
    const RadTensor* dtb   = v10_opt(a, OPD_RU_DTB);
    const RadTensor* state = v10_opt(a, OPD_RU_STATE);
    const RadTensor* sidx  = v10_opt(a, OPD_RU_SIDX);
    const RadTensor* nacc  = v10_opt(a, OPD_RU_NACC);
    const RadTensor* cu    = v10_opt(a, OPD_RU_CU);
    const RadTensor* z     = v10_opt(a, OPD_RU_Z);
    const RadTensor* nw    = v10_opt(a, OPD_RU_NORMW);
    const RadTensor* o     = v10_opt(a, OPD_RU_O);
    const RadTensor* oq    = v10_opt(a, OPD_RU_OQ);
    const RadTensor* os    = v10_opt(a, OPD_RU_OS);

    if (!q || !k || !v || !ta || !tb || !alog || !dtb || !state || !cu || !o)
        return V10_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return V10_NO(RAD_E_SHAPE);
    if (state->rank < 2 || ta->rank != 2 || tb->rank != 2) return V10_NO(RAD_E_SHAPE);
    if (sidx && sidx->rank < 1) return V10_NO(RAD_E_SHAPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return V10_NO(rc);
    if (sidx && sidx->shape[0] < N) return V10_NO(RAD_E_SHAPE);

    const long long a_stride = v10_row_pitch(ta);
    const long long b_stride = v10_row_pitch(tb);
    if (a_stride < 0 || b_stride < 0) return V10_NO(RAD_E_STRIDE);
    if (!v10_contig(q) || !v10_contig(k) || !v10_contig(v) || !v10_contig(o) ||
        !v10_contig(alog) || !v10_contig(dtb))
        return V10_NO(RAD_E_STRIDE);
    if (nw && !v10_contig(nw)) return V10_NO(RAD_E_STRIDE);

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (T <= 0 || K != kGdnK || V != kGdnV) return V10_NO(RAD_E_UNSUPPORTED);
    if (H <= 0 || Hg <= 0 || H % Hg != 0) return V10_NO(RAD_E_SHAPE);
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K) return V10_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || o->shape[0] != T || o->shape[1] != H || o->shape[2] != V)
        return V10_NO(RAD_E_SHAPE);
    const long long nhv = v10_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return V10_NO(RAD_E_SHAPE);

    if (!v10_is_bf16(q) || !v10_is_bf16(k) || !v10_is_bf16(v) || !v10_is_bf16(o))
        return V10_NO(RAD_E_DTYPE);
    if (z && !v10_is_bf16(z)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(state) && !v10_is_f16(state)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_f32(alog) || !v10_is_f32(dtb)) return V10_NO(RAD_E_DTYPE);
    if (nw && !v10_is_f32(nw)) return V10_NO(RAD_E_DTYPE);
    if (ta->dtype != tb->dtype) return V10_NO(RAD_E_DTYPE);
    int ab_is_bf16 = 1;
    if (v10_is_bf16(ta)) ab_is_bf16 = 1;
    else if (v10_is_f32(ta)) ab_is_bf16 = 0;
    else return V10_NO(RAD_E_DTYPE);
    if (sidx && sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return V10_NO(RAD_E_DTYPE);
    if (sidx && sidx->stride[sidx->rank - 1] != 1) return V10_NO(RAD_E_STRIDE);
    if (nacc && nacc->dtype != RAD_I32 && nacc->dtype != RAD_U32) return V10_NO(RAD_E_DTYPE);

    const long long st_slot = state->stride[0];
    const long long st_head = state->stride[1];
    if (state->rank >= 4 && (state->stride[state->rank - 1] != 1 ||
                             state->stride[state->rank - 2] != K))
        return V10_NO(RAD_E_STRIDE);
    if (!v10_aligned(state->data, 16) || (st_slot & 7) != 0 || (st_head & 7) != 0)
        return V10_NO(RAD_E_ALIGN);

    const int anc = gdn_state_form(a);
    if (anc < 0) return V10_NO(RAD_E_UNSUPPORTED);
    const int sidx_cols = sidx ? ((sidx->rank >= 2) ? (int)sidx->shape[1] : 1) : 1;
    if (anc && (!sidx || sidx_cols < 6)) return V10_NO(RAD_E_SHAPE);
    if (anc && (long long)kRuMarkOff + 1 > st_head) return V10_NO(RAD_E_SHAPE);

    if ((oq != nullptr) != (os != nullptr)) return V10_NO(RAD_E_INVAL);
    const bool has_norm = (z != nullptr || nw != nullptr);
    long long oq_pitch = 0, os_ld = 0;
    if (oq) {
        if (!has_norm) return V10_NO(RAD_E_UNSUPPORTED);
        if (oq->dtype != RAD_I8 && oq->dtype != RAD_F8E4M3) return V10_NO(RAD_E_DTYPE);
        if (!v10_is_f32(os)) return V10_NO(RAD_E_DTYPE);
        oq_pitch = gdn_token_pitch(oq, H * V);
        os_ld    = gdn_token_pitch(os, H);
        if (oq_pitch < 0 || os_ld < 0) return V10_NO(RAD_E_STRIDE);
    }

    const long long z_pitch = z ? gdn_token_pitch(z, H * V) : 0;
    if (z && z_pitch < 0) return V10_NO(RAD_E_STRIDE);

    const float scale  = (float)v10_getf(a, "scale", 1.0);
    const float thr    = (float)v10_getf(a, "softplus_thr", 20.0);
    const float neps   = (float)v10_getf(a, "eps", 1e-6);
    const float l2_eps = (float)v10_getf(a, "l2_eps", 1e-6);
    const int nact     = gdn_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return V10_NO(RAD_E_INVAL);

    const int norm_mode = has_norm ? ((oq && v10_is_i8(oq)) ? 2 : 1) : 0;

    return launch_recurrent_unfused(
        q->data, k->data, v->data,
        ta->data, (int64_t)a_stride, tb->data, (int64_t)b_stride, ab_is_bf16,
        alog->data, dtb->data,
        state->data, (int64_t)st_slot, (int64_t)st_head,
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        (int64_t)oq_pitch, (int64_t)os_ld,
        cu->data, sidx ? sidx->data : nullptr,
        sidx ? (int64_t)sidx->stride[0] : 1, sidx_cols,
        nacc ? nacc->data : nullptr, z ? z->data : nullptr, (int64_t)z_pitch,
        nw ? nw->data : nullptr,
        neps, nact, N, (int)H, (int)Hg, scale, l2_eps, thr,
        v10_is_f16(state) ? 1 : 0, norm_mode, anc != 0, (hipStream_t)stream);
}

/* ------------------------------------------------------------------ fused conv + recurrent */

extern "C" int v10_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream stream) {
    return gdn_conv_recurrent_entry(a, stream, false, false);
}

extern "C" int v10_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream stream) {
    return gdn_conv_recurrent_entry(a, stream, true, false);
}

extern "C" int v10_rad_gdn_conv_recurrent_update_tree(const RadArgs* a, RadStream stream) {
    return gdn_conv_recurrent_entry(a, stream, false, true);
}

extern "C" int v10_rad_gdn_conv_recurrent_update_had_tree(const RadArgs* a, RadStream stream) {
    return gdn_conv_recurrent_entry(a, stream, true, true);
}
