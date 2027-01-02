/* r2d_attn_mqa_sparse_h256.hip -- mqa_attn_sparse at head_dim 256: NemoChonk's sparse MQA core
 * (libref/ref_sdsa.cpp, nemochonk-ref/spec/attention.md §3, §5.1, §7).
 *
 * Every query row r attends, in each of its heads, to the slots slots[r, 0 .. length[r]) of a
 * cache with one K/V head: bf16 [K 256 | V 256] (kv_store at n_head_kv 1) or the 528-byte FP8 row
 * of kv_store_fp8ds (`kv_dtype` fp8_ds). No positions; a negative or out-of-range slot is skipped
 * and a row with no live slot is zero.
 *
 * Layout. One workgroup (4 waves, 128 threads) takes a row, a group of up to 16 heads and a chunk
 * of its slot list. Wave sl owns dims 64 sl .. + 63 of D for both S^T = K Q^T and O^T = V^T P^T
 * on wave32 v_wmma_f32_16x16x16_bf16 (lane L: head L % 16, keys or dims 8 (L / 16) .. + 7).
 *
 * Fetch and LDS staging. Each wave fetches 8 consecutive keys (`sl * 8 + 0..7` for fp8_ds,
 * `sl * 4 + 0..3` for bf16) with one coalesced lane-0..7/0..3 vector slot load (zero non-karg
 * scalar loads, enabling r2d_chain_wait_vec), one lane-0..7 float4 scale load (32-bit byte offsets
 * on flat caches under 4 GiB), and coalesced 512-byte global_load_b128 row reads (32 lanes x 16 B).
 * For fp8_ds, a 32-key tile keeps separate K (8192 B, 16-byte XOR-swizzled for conflict-free
 * ds_store_b128 / ds_load_b128 with contiguous 64-dim Q relabelling within each wave's 128-dim
 * scale group) and half-major V^T (8192 B, 32-lane transposed via permlanex16 + v_perm_b32 into
 * conflict-free ds_store_b32 / ds_load_b128), plus separate sK/sV scale buffers (sK double-buffered
 * for H <= 8 so K scale multiplies fold into the half-wave score reduction) and double-buffered
 * valid masks (32 B). Register V^T transposition runs ahead of the first barrier so next-tile KV
 * fetches launch before the barrier and stay in flight across V^T staging, QK, softmax, and PV
 * WMMA. Total LDS is 21280 B for heads <= 8 (<= 21504 B, 6 WGs/WGP in 128 KiB) and 25120 B for
 * > 8 heads (<= 25600 B, 5 WGs/WGP); the dead s_k buffer is reused for fused FWHT-128 epilogue
 * staging. For bf16 caches, a 16-key tile shares an 8448 B K/V^T union (10512 B at heads <= 8,
 * 12560 B at > 8 heads), issuing all K loads ahead of all V loads so V stays in flight across K
 * staging and QK WMMA.
 *
 * Numerics, as libref and the reference Triton kernels: f32 logits q.K * scale (Q and K bf16, the
 * products exact in the f32 WMMA sum), an exact base-2 online softmax (skipping rescaling when no
 * lane's tile max exceeds m), P rounded to bf16 (q's dtype) before the PV product while the
 * denominator sums the unrounded f32 P. Each wave's 64 dims lie inside one 128-wide FP8 scale
 * group, so its partial score folds `sK * scale * log2(e)` at staging and its probabilities fold
 * the V group scale before bf16 rounding.
 *
 * Split. A launch of at most kSplitRows rows (decode, a short verify) cuts each slot list into
 * chunks of `chunk` slots, one workgroup a chunk, and merges the chunks' (m, l, O) partials in a
 * second kernel in chunk order; `chunk` depends on the slot list's width alone, so a row's bits do
 * not depend on M within that band. Up to kSplitRowsWide rows (a decode batch) the chunks are
 * kWideFactor times longer, the same partial count; past that (prefill), one workgroup a row and no
 * scratch. The scratch hook sizes the partials; a launch handed too little runs unsplit.
 */
#include "r2d_common.h"
#include "r2d_dt16.h"
#include "r2d_fp8_wmma.h"
#include "r2d_gfx12_wmma_emu.h"
#include "r2d_kv_i4r.h"
#include "r2d_q8.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_plugin.h"
#include "r2d_emit.h"
#include "rad_kv_i4r.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kD             = 256;          /* head_dim: K and V */
constexpr int kWaves         = 4;
constexpr int kThreads       = kWaves * 32;
constexpr int kDW            = kD / kWaves;  /* dims a wave: 64 */
constexpr int kVtGrpBf16     = 528;          /* 16 dims x 16 bf16 keys + 16 B pad (bank spread) */
constexpr int kSplitRows     = 16;           /* rows a launch may have and split finely */
constexpr int kSplitRowsWide = 64;           /* ... and split at all */
constexpr int kWideFactor    = 4;            /* chunk length past kSplitRows, in fine chunks */
constexpr int kMaxSplits     = 32;
constexpr int kMinChunk      = 64;
constexpr int kPart          = kD + 4;       /* floats a partial: O[256], m, l, pad */
constexpr int kMergeThreads  = 32;           /* one wave per (row, head), one split per lane */

static_assert(kMaxSplits <= kMergeThreads, "merge kernel maps one split per lane");

typedef short        v8s_t   __attribute__((ext_vector_type(8)));
typedef float        v8f_t   __attribute__((ext_vector_type(8)));
typedef float        v4f_t   __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2_t __attribute__((ext_vector_type(2)));

typedef __attribute__((address_space(1))) const r2d_u32x4* g_cu32x4;
typedef __attribute__((address_space(1)))       r2d_u32x4* g_u32x4;
typedef __attribute__((address_space(1)))       u32x2_t*   g_u32x2;
typedef __attribute__((address_space(1))) const uint32_t*  g_cu32;
typedef __attribute__((address_space(1)))       uint32_t*  g_u32;
typedef __attribute__((address_space(1))) const v4f_t*     g_cf32x4;
typedef __attribute__((address_space(1)))       v4f_t*     g_f32x4;
typedef __attribute__((address_space(1))) const v2f*       g_cf32x2;
typedef __attribute__((address_space(1)))       v2f*       g_f32x2;
typedef __attribute__((address_space(1)))       float*     g_f32;
typedef __attribute__((address_space(1))) const int32_t*   g_ci32;

/* Vector-cache loads with an opaque VGPR zero offset so LLVM emits global_load_b32 rather
 * than a scalar load behind r2d_chain_wait / r2d_chain_wait_vec(). */
__device__ __forceinline__ int32_t mqa_vldg_i32(const int32_t* p) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    return *(const __attribute__((address_space(1))) int32_t*)((const uint8_t*)p + zv);
}

__device__ __forceinline__ uint32_t mqa_vldg_u32(const uint8_t* p) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    return *(const __attribute__((address_space(1))) uint32_t*)(p + zv);
}

struct Meta {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  slots;
    const int32_t*  len;
    uint16_t*       out;
    float*          part;
    int8_t*         oq;
    float*          os;
    long q_r, q_h, o_r, o_h, oq_r, os_r, kv_p, kv_t, sl_r, sl_c, ln_s;
    int  rows, heads, bs, max_sel, max_slots, splits, chunk, oq_g;
    float sscale;                            /* scale * log2(e) */
    int  align_flags;                        /* b0: q 16B, b1: out 16B, b2: part 16B, b3: flat kv,
                                              * b4: sl_c == 1, b5: flat kv with 32-bit byte off */
    int  rot;                                /* RAD_KV_I4R_ROT_K / _V mask (0 for bf16 / fp8_ds) */
};
static_assert(sizeof(Meta) <= RAD_CHAIN_KARG_OFF, "Meta overlaps chain record");

typedef const __attribute__((address_space(4))) Meta MetaKarg;
__device__ __forceinline__ MetaKarg* meta_karg() {
    MetaKarg* p = (MetaKarg*)__builtin_amdgcn_kernarg_segment_ptr();
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(p));
#endif
    return p;
}

union alignas(16) KvTileBf16 {
    unsigned char k[16 * (kD * 2)];          /* 8192 B: 16 keys x 512 B bf16, 16B-swizzled by k & 7 */
    unsigned char vt[16 * kVtGrpBf16];       /* 8448 B: 16 dim-groups x (16 x 32 B + 16 B pad) */
    uint16_t      out[16 * kD];              /* 8192 B: unsplit epilogue bf16 staging for FWHT-128 */
};

static_assert(sizeof(KvTileBf16) == 8448, "unexpected bf16 KV LDS union size");

__device__ __forceinline__ v8f_t wmma_bf16(v8s_t a, v8s_t b, v8f_t c) {
    return r2d_gfx12::wmma_bf16(a, b, c);
}
__device__ __forceinline__ v16bf wmma_gather(v8s_t a) {
    return r2d_gfx12::gather_k16(a);
}
__device__ __forceinline__ v8f_t wmma_bf16_raw(v8s_t a, v16bf b16, v8f_t c_r2d) {
    return r2d_gfx12::wmma_bf16_raw(a, b16, c_r2d);
}
__device__ __forceinline__ v8f_t wmma_bf16_raw(v8s_t a, v8s_t b, v8f_t c_r2d) {
    return r2d_gfx12::wmma_bf16_raw(a, b, c_r2d);
}
__device__ __forceinline__ v8f_t wmma_to_gfx12(v8f_t d_r2d) {
    return r2d_gfx12::r2d_to_gfx12(d_r2d);
}

/* Immediate sign-word select intended to avoid .rodata/scalar loads behind r2d_chain_wait /
 * r2d_chain_wait_vec() (verified by tests/chain_scalar_audit.py on gfx1030). */
__device__ __forceinline__ uint32_t ksigns_word(int idx) {
    switch (idx) {
    case 0: return r2d_i4r::kSigns[0];
    case 1: return r2d_i4r::kSigns[1];
    case 2: return r2d_i4r::kSigns[2];
    case 3: return r2d_i4r::kSigns[3];
    case 4: return r2d_i4r::kSigns[4];
    case 5: return r2d_i4r::kSigns[5];
    case 6: return r2d_i4r::kSigns[6];
    default: return r2d_i4r::kSigns[7];
    }
}
__device__ __forceinline__ uint32_t ksigns_bits(int e0, int n) {
    const uint32_t w = ksigns_word(e0 >> 5) >> (e0 & 31);
    return n >= 32 ? w : (w & ((1u << n) - 1u));
}

/* Forward signed WHT-256 (R = H D / 16) in-wave, lane holds dims lane*8..+7, zero scalar loads. */
__device__ __forceinline__ void mqa_rot_wave256(float (&v)[8], int lane) {
    r2d_i4r::flip<8>(v, ksigns_bits(lane * 8, 8));
    r2d_fwht_wave<256>(v, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
}

/* Inverse signed WHT-256 (R^T = D H / 16) in-wave, lane holds dims lane*8..+7, zero scalar loads. */
__device__ __forceinline__ void mqa_unrot_wave256(float (&v)[8], int lane) {
    r2d_fwht_wave<256>(v, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
    r2d_i4r::flip<8>(v, ksigns_bits(lane * 8, 8));
}

/* Inverse signed WHT-256 on one wave's merge output: lane holds dims lane*4..+3 (acc0) and
 * 128 + lane*4..+3 (acc1). Zero LDS, zero scalar loads. */
__device__ __forceinline__ void unrot_merge8(v4f_t& acc0, v4f_t& acc1, int lane) {
    float v0[4] = { acc0[0], acc0[1], acc0[2], acc0[3] };
    float v1[4] = { acc1[0], acc1[1], acc1[2], acc1[3] };
    r2d_fwht_wave<128>(v0, lane);
    r2d_fwht_wave<128>(v1, lane);
    constexpr float kNrm = 0.0625f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v0[j], b = v1[j];
        v0[j] = (a + b) * kNrm;
        v1[j] = (a - b) * kNrm;
    }
    r2d_i4r::flip<4>(v0, ksigns_bits(lane * 4, 4));
    r2d_i4r::flip<4>(v1, ksigns_bits(128 + lane * 4, 4));
    acc0 = (v4f_t){ v0[0], v0[1], v0[2], v0[3] };
    acc1 = (v4f_t){ v1[0], v1[1], v1[2], v1[3] };
}

/* Unscaled midrise codes (c + 0.5) as 4 packed FP16 pairs (exact in FP16 for 4-bit [-7.5..7.5]
 * and 6-bit [-31.5..31.5]), letting K fold its single head scale in FP32 after wave reduction. */
template <int BITS>
__device__ __forceinline__ void rq_x8_to_f16x4w_unit(uint32_t lo, uint32_t hb, int half,
                                                     uint32_t* w4) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    uint32_t ev, od;
    h2 bias;
    if constexpr (BITS == 6) {
        ev = ((lo & 0x0F0F0F0Fu) | ((half ? hb : hb << 4) & 0x30303030u)) ^ 0x20202020u;
        od = (((lo >> 4) & 0x0F0F0F0Fu) | ((half ? hb >> 2 : hb << 2) & 0x30303030u)) ^ 0x20202020u;
        bias = { (_Float16)544.0f, (_Float16)544.0f };
    } else {
        const uint32_t u = lo ^ 0x88888888u;
        ev = u & 0x0F0F0F0Fu;
        od = (u >> 4) & 0x0F0F0F0Fu;
        bias = { (_Float16)520.0f, (_Float16)520.0f };
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t sel = (uint32_t)b | 0x0c00u | ((uint32_t)(4 + b) << 16) | 0x0c000000u;
        const uint32_t x = (__builtin_amdgcn_perm(od, ev, sel) << 1) | 0x60016001u;
        w4[b] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, x) - bias);
    }
}

/* Eight E4M3 codes (a little-endian dword pair) as eight bf16 in a WMMA fragment. Every finite
 * E4M3 value is exact in bf16, so taking the high half of each f32 via v_perm_b32 is exact.
 * Interleaving cvt and pack keeps temporary live values to 2 VGPRs instead of 8. */
__device__ __forceinline__ v8s_t fp8x8_to_v8s(u32x2_t w) {
    const v2f a = r2d_fp8::e4m3_pk<false>(w[0]);
    const uint32_t p0 = bf16_pack_hi(__float_as_uint(a[0]), __float_as_uint(a[1]));
    const v2f b = r2d_fp8::e4m3_pk<true>(w[0]);
    const uint32_t p1 = bf16_pack_hi(__float_as_uint(b[0]), __float_as_uint(b[1]));
    const v2f c = r2d_fp8::e4m3_pk<false>(w[1]);
    const uint32_t p2 = bf16_pack_hi(__float_as_uint(c[0]), __float_as_uint(c[1]));
    const v2f d = r2d_fp8::e4m3_pk<true>(w[1]);
    const uint32_t p3 = bf16_pack_hi(__float_as_uint(d[0]), __float_as_uint(d[1]));
    return __builtin_bit_cast(v8s_t, (r2d_u32x4){ p0, p1, p2, p3 });
}

/* Value selects to avoid lvalue-array ternary lowering. */
__device__ __forceinline__ const uint8_t* pick_ptr(bool c, const uint8_t* a, const uint8_t* b) {
    return c ? a : b;
}
__device__ __forceinline__ uint32_t pick_u32(bool c, uint32_t a, uint32_t b) {
    return c ? a : b;
}

/* Cross-half lane swap (lane ^ 16) with fetch-inactive enabled so an active half can pull from an
 * inactive partner half without a separate select. */
__device__ __forceinline__ uint32_t swap16_fi_u32(uint32_t old_v, uint32_t src_v) {
    return (uint32_t)__builtin_amdgcn_permlanex16((int)old_v, (int)src_v,
                                                  0x76543210u, 0xFEDCBA98u, true, false);
}

/* Balanced fmaxf reductions so gfx12 lowers them to v_max3_f32. */
__device__ __forceinline__ float max8_f32(const float (&v)[8]) {
    const float a = fmaxf(fmaxf(v[0], v[1]), v[2]);
    const float b = fmaxf(fmaxf(v[3], v[4]), v[5]);
    const float c = fmaxf(fmaxf(v[6], v[7]), a);
    return fmaxf(b, c);
}
__device__ __forceinline__ float max4_f32(const float (&v)[4]) {
    return fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
}

/* Cache row pointer for slot index `sl`, or null when negative or out of range. */
__device__ __forceinline__ const uint8_t* slot_to_row(const uint8_t* kv, long kv_p, long kv_t,
                                                      int bs, int max_slots, int align_flags,
                                                      int sl) {
    if ((uint32_t)sl >= (uint32_t)max_slots) return nullptr;
    if (align_flags & 8) return kv + (long)sl * kv_t;
    if (bs == 16)
        return kv + (long)(sl >> 4) * kv_p + (long)(sl & 15) * kv_t;
    if (bs == 64)
        return kv + (long)(sl >> 6) * kv_p + (long)(sl & 63) * kv_t;
    return kv + (long)(sl / bs) * kv_p + (long)(sl % bs) * kv_t;
}

/* Q^T fragment for wave `sl` (dims 64 sl .. + 63). When ContigQ is true (fp8_ds), each lane half
 * owns 32 contiguous dims (4 x 8 bf16) matching the 16-byte K fragment loads from LDS; the 64 dims
 * stay inside one 128-wide FP8 scale group and contract identically. */
template <bool ContigQ>
__device__ __forceinline__ void load_q(const uint16_t* q, long q_r, long q_h, int align_flags,
                                       int r, int head, int sl, int hh, bool hv,
                                       v8s_t (&qf)[kDW / 16]) {
    if (!hv) {
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
            qf[c] = (v8s_t){ 0, 0, 0, 0, 0, 0, 0, 0 };
        return;
    }
    const uint16_t* qp = q + (long)r * q_r + (long)head * q_h + sl * kDW
                       + (ContigQ ? 32 * hh : 8 * hh);
    constexpr int kStep = ContigQ ? 8 : 16;
    if (align_flags & 1) {
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
            qf[c] = __builtin_bit_cast(v8s_t, *(g_cu32x4)(qp + c * kStep));
    } else {
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) qf[c][e] = (short)qp[c * kStep + e];
    }
}

/* Rotate both 128-wide bf16-rounded halves of one D=256 head (each held 4 consecutive dims per
 * lane) and write symmetric int8 codes and f32 scale(s) at group 128 or 256, matching
 * had_quant_act_i8g bit for bit. */
__device__ __forceinline__ void emit_had_i8g_head(float v0[4], float v1[4], int lane, int head,
                                                  int8_t* q_row, float* s_row, int oq_g) {
    r2d_fwht_wave<128>(v0, lane);
    r2d_fwht_wave<128>(v1, lane);
    int8_t* qp = q_row + (long)head * kD;
    const float m0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
    const float m1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
    if (oq_g == 256) {
        const float m = r2d_wave_max(fmaxf(m0, m1));
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) *(g_f32)(s_row + head) = sc;
        const float inv = 1.0f / sc;
        *(g_u32)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], inv);
        *(g_u32)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], inv);
    } else {
        const float wm0 = r2d_wave_max(m0);
        const float wm1 = r2d_wave_max(m1);
        const float sc0 = wm0 > 0.0f ? wm0 * (1.0f / q8_top<true>()) : 1.0f;
        const float sc1 = wm1 > 0.0f ? wm1 * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) {
            *(g_f32)(s_row + head * 2 + 0) = sc0;
            *(g_f32)(s_row + head * 2 + 1) = sc1;
        }
        *(g_u32)(qp + lane * 4)       = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], 1.0f / sc0);
        *(g_u32)(qp + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], 1.0f / sc1);
    }
}

__device__ __forceinline__ void store_output(int r, int sp, int hg, int n, int head, int sl,
                                             int lane, int hh, bool hv,
                                             const v8f_t (&o)[kDW / 16], float m, float lt,
                                             uint16_t* s_out) {
    MetaKarg* M = meta_karg();
    float* const part = M->part;
    const int align_flags = M->align_flags;
    if (part) {
        if (!hv) return;
        float* pp = part + (((long)r * M->heads + head) * M->splits + sp) * kPart;
        if (sl == 0 && hh == 0) {
            if (align_flags & 4) *(g_f32x2)(pp + kD) = (v2f){ m, lt };
            else { pp[kD] = m; pp[kD + 1] = lt; }
        }
        /* The merge kernel skips partials with m == -inf and never reads their O[256] vector. */
        if (m == -__builtin_inff()) return;
        float* dp = pp + sl * kDW + 8 * hh;
        if (align_flags & 4) {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                *(g_f32x4)(dp + c * 16 + 0) = (v4f_t){ o[c][0], o[c][1], o[c][2], o[c][3] };
                *(g_f32x4)(dp + c * 16 + 4) = (v4f_t){ o[c][4], o[c][5], o[c][6], o[c][7] };
            }
        } else {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
                for (int e = 0; e < 8; ++e) dp[c * 16 + e] = o[c][e];
        }
        return;
    }
    r2d_u32x4 pk[kDW / 16];
    if (hv) {
        const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) {
            pk[c] = (r2d_u32x4){
                bf16x2_rne(o[c][0] * inv, o[c][1] * inv),
                bf16x2_rne(o[c][2] * inv, o[c][3] * inv),
                bf16x2_rne(o[c][4] * inv, o[c][5] * inv),
                bf16x2_rne(o[c][6] * inv, o[c][7] * inv),
            };
        }
        uint16_t* op = M->out + (long)r * M->o_r + (long)head * M->o_h + sl * kDW + 8 * hh;
        if (align_flags & 2) {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) *(g_u32x4)(op + c * 16) = pk[c];
        } else {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                op[c * 16 + 0] = (uint16_t)(pk[c][0] & 0xFFFFu);
                op[c * 16 + 1] = (uint16_t)(pk[c][0] >> 16);
                op[c * 16 + 2] = (uint16_t)(pk[c][1] & 0xFFFFu);
                op[c * 16 + 3] = (uint16_t)(pk[c][1] >> 16);
                op[c * 16 + 4] = (uint16_t)(pk[c][2] & 0xFFFFu);
                op[c * 16 + 5] = (uint16_t)(pk[c][2] >> 16);
                op[c * 16 + 6] = (uint16_t)(pk[c][3] & 0xFFFFu);
                op[c * 16 + 7] = (uint16_t)(pk[c][3] >> 16);
            }
        }
    }
    int8_t* const oq = M->oq;
    if (!oq) return;
    /* Reuse the dead K LDS buffer to stage bf16 outputs across waves for wave-wise FWHT-128. */
    lds_barrier();
    if (hv) {
        uint16_t* dst = s_out + n * kD + sl * kDW + 8 * hh;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) *(r2d_u32x4*)(dst + c * 16) = pk[c];
    }
    lds_barrier();
    const int head_base = hg * 16;
    const int block_heads = min(16, M->heads - head_base);
    int8_t* const oq_row = oq + (long)r * M->oq_r;
    float* const os_row = M->os + (long)r * M->os_r;
    const int oq_g = M->oq_g;
    for (int lh = sl; lh < block_heads; lh += kWaves) {
        const uint16_t* rb = s_out + lh * kD;
        const u32x2_t w0 = *(const u32x2_t*)(rb + lane * 4);
        const u32x2_t w1 = *(const u32x2_t*)(rb + 128 + lane * 4);
        float v0[4] = { bf16w_lo(w0[0]), bf16w_hi(w0[0]), bf16w_lo(w0[1]), bf16w_hi(w0[1]) };
        float v1[4] = { bf16w_lo(w1[0]), bf16w_hi(w1[0]), bf16w_lo(w1[1]), bf16w_hi(w1[1]) };
        emit_had_i8g_head(v0, v1, lane, head_base + lh, oq_row, os_row, oq_g);
    }
}

/* ====================================================================== fp8_ds path (KT = 32) */

template <bool H8>
__device__ __forceinline__ void mqa_sparse_h256_fp8_body() {
    /* Separate s_k (8192 B) and s_vt (8192 B) decouple QK from PV: 2 barriers per 32 keys and
     * full-tile KV prefetch overlap across Barrier A + V^T store + QK + softmax + PV.
     * Double-buffering s_sc_k on H8 lets K-scale multiplies fold into the half-wave score sum.
     * Total LDS: 21280 B (H8, <= 21504 B -> 6 WGs/WGP) or 25120 B (!H8, <= 25600 B -> 5 WGs/WGP). */
    __shared__ __align__(16) unsigned char s_k[32 * kD];
    __shared__ __align__(16) unsigned char s_vt[16 * 512];
    __shared__ __align__(16) float4 s_x[H8 ? (kWaves * 4 * 16) : (kWaves * 4 * 32)];
    __shared__ __align__(16) float  s_sc_k[H8 ? 2 : 1][2 * 32]; /* [buf][group 0..1][key 0..31] */
    __shared__ __align__(16) float  s_sc_v[2 * 32];   /* [group 0..1][key 0..31]: sV */
    __shared__ __align__(8)  uint32_t s_ok[2][kWaves];/* double-buffered wave valid masks */

    static_assert(sizeof(s_k) + sizeof(s_vt) + sizeof(s_x) + sizeof(s_sc_k) + sizeof(s_sc_v) +
                  sizeof(s_ok) <= (H8 ? 21504 : 25600),
                  "fp8_ds LDS budget exceeded WGs/WGP target");

    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int sl = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r = (int)blockIdx.x, sp = (int)blockIdx.y, hg = (int)blockIdx.z;
    const int n = lane & 15, hh = lane >> 4;
    const int head = hg * 16 + n;

    /* Load only loop-needed fields from kernargs so epilogue pointers/strides hold 0 SGPRs. */
    const uint8_t* kv;
    const int32_t* srow;
    long kv_p, kv_t, sl_c;
    int  heads, bs, max_slots, align_flags, k0, k1, nkt;
    float sscale;
    bool hv;
    v8s_t qf[kDW / 16];
    {
        MetaKarg* M = meta_karg();
        if (r >= M->rows) return;
        heads = M->heads;
        hv = head < heads;
        const int live = __builtin_amdgcn_readfirstlane(
            min(max(mqa_vldg_i32(M->len + (long)r * M->ln_s), 0), M->max_sel));
        k0 = sp * M->chunk;
        k1 = min(live, k0 + M->chunk);
        const int total = max(0, k1 - k0);
        nkt = (total + 31) / 32;
        align_flags = M->align_flags;
        if (nkt == 0 && M->part) {
            if (hv && sl == 0 && hh == 0) {
                float* pp = M->part + (((long)r * heads + head) * M->splits + sp) * kPart;
                if (align_flags & 4) *(g_f32x2)(pp + kD) = (v2f){ -__builtin_inff(), 0.0f };
                else { pp[kD] = -__builtin_inff(); pp[kD + 1] = 0.0f; }
            }
            return;
        }
        if (nkt > 0) load_q<true>(M->q, M->q_r, M->q_h, align_flags, r, head, sl, hh, hv, qf);
        kv = M->kv;
        kv_p = M->kv_p;
        kv_t = M->kv_t;
        srow = M->slots + (long)r * M->sl_r;
        sl_c = M->sl_c;
        bs = M->bs;
        max_slots = M->max_slots;
        sscale = M->sscale;
    }

    v8f_t o[kDW / 16];
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f;

    /* Each wave owns 8 consecutive keys (`sl * 8 + 0..7`): one coalesced lane-0..7 vector slot
     * load (in flight from the previous tile's QK), one lane-0..7 float4 scale load, and 8
     * coalesced 512 B global_load_b128 reads launched before Barrier A right after in-register
     * V^T transposition releases raw[0..7]. */
    r2d_u32x4 raw[8];
    uint32_t ok_bits = 0u;
    v4f_t sc_lane = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t s_lane = -1;

    auto fetch_slots = [&](int kt) __attribute__((always_inline)) {
        const int base_k = k0 + kt * 32;
        if (lane < 8) {
            const int k = base_k + sl * 8 + lane;
            if (base_k + 32 <= k1) {
                s_lane = (align_flags & 16)
                    ? *(g_ci32)(srow + k)
                    : *(g_ci32)(srow + (long)k * sl_c);
            } else {
                s_lane = (k < k1)
                    ? *(g_ci32)(srow + (long)k * sl_c)
                    : -1;
            }
        }
    };

    auto fetch_kv = [&]() __attribute__((always_inline)) {
        ok_bits = 0u;
        const bool b0 = (lane & 1) != 0, b1 = (lane & 2) != 0, b2 = (lane & 4) != 0;
        if (align_flags & 32) {
            uint32_t off[8];
            const uint32_t kv_t32 = (uint32_t)kv_t;
            const uint32_t max_sl = (uint32_t)max_slots;
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) {
                const uint32_t s = (uint32_t)__builtin_amdgcn_readlane(s_lane, idx);
                off[idx] = s * kv_t32;
                if (s < max_sl) ok_bits |= (1u << idx);
            }
            /* 32-bit offset mux tree (7 v_cndmask instead of 14 for 64-bit pointers). */
            const uint32_t off_sc = pick_u32(
                b2,
                pick_u32(b1, pick_u32(b0, off[7], off[6]), pick_u32(b0, off[5], off[4])),
                pick_u32(b1, pick_u32(b0, off[3], off[2]), pick_u32(b0, off[1], off[0])));
            if (ok_bits == 0xffu) {
                if (lane < 8) sc_lane = *(g_cf32x4)(kv + (size_t)off_sc + 2 * kD);
#pragma unroll
                for (int idx = 0; idx < 8; ++idx)
                    raw[idx] = *(g_cu32x4)((kv + (size_t)off[idx]) + lane * 16);
            } else {
                if (lane < 8) {
                    if ((ok_bits >> lane) & 1u) sc_lane = *(g_cf32x4)(kv + (size_t)off_sc + 2 * kD);
                    else                        sc_lane = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                }
#pragma unroll
                for (int idx = 0; idx < 8; ++idx) {
                    if ((ok_bits >> idx) & 1u)
                        raw[idx] = *(g_cu32x4)((kv + (size_t)off[idx]) + lane * 16);
                    else
                        raw[idx] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        } else {
            const uint8_t* rp[8];
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) {
                const int s = __builtin_amdgcn_readlane(s_lane, idx);
                rp[idx] = slot_to_row(kv, kv_p, kv_t, bs, max_slots, align_flags, s);
                if (rp[idx]) ok_bits |= (1u << idx);
            }
            const uint8_t* const rp_sc = pick_ptr(
                b2,
                pick_ptr(b1, pick_ptr(b0, rp[7], rp[6]), pick_ptr(b0, rp[5], rp[4])),
                pick_ptr(b1, pick_ptr(b0, rp[3], rp[2]), pick_ptr(b0, rp[1], rp[0])));
            if (ok_bits == 0xffu) {
                if (lane < 8) sc_lane = *(g_cf32x4)(rp_sc + 2 * kD);
#pragma unroll
                for (int idx = 0; idx < 8; ++idx)
                    raw[idx] = *(g_cu32x4)(rp[idx] + lane * 16);
            } else {
                if (lane < 8) {
                    if (rp_sc) sc_lane = *(g_cf32x4)(rp_sc + 2 * kD);
                    else       sc_lane = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                }
#pragma unroll
                for (int idx = 0; idx < 8; ++idx) {
                    if (rp[idx]) raw[idx] = *(g_cu32x4)(rp[idx] + lane * 16);
                    else         raw[idx] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        }
    };

    auto stage_k = [&](int kt) __attribute__((always_inline)) {
        const int sb = H8 ? (kt & 1) : 0;
        if (lane == 0) s_ok[kt & 1][sl] = ok_bits;
        if (lane < 8) {
            const int kl = sl * 8 + lane;
            /* Fold scale * log2(e) into the per-group K scale (power-of-two sK is exact in f32). */
            s_sc_k[sb][0 * 32 + kl] = sc_lane[0] * sscale;
            s_sc_k[sb][1 * 32 + kl] = sc_lane[1] * sscale;
        }
        if (lane < 16) {
            /* 16-byte XOR swizzle by key mod 8 (= idx): 8 aligned conflict-free ds_store_b128. */
            unsigned char* k_wave = s_k + (sl * 8) * kD;
#pragma unroll
            for (int idx = 0; idx < 8; ++idx)
                *(r2d_u32x4*)(k_wave + idx * kD + (lane ^ idx) * 16) = raw[idx];
        }
    };

    auto transpose_v = [&](unsigned (&vt_w)[16], float& sc_v0, float& sc_v1)
        __attribute__((always_inline)) {
        sc_v0 = sc_lane[2];
        sc_v1 = sc_lane[3];
        /* Transfer keys 4..7 from lanes 16..31 into lanes 0..15 so all 32 lanes transpose 4 keys
         * each into 16 registers (32 v_perm_b32), freeing raw[0..7] for early next-tile fetch_kv. */
        if (lane < 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                raw[i][0] = swap16_fi_u32(raw[i][0], raw[4 + i][0]);
                raw[i][1] = swap16_fi_u32(raw[i][1], raw[4 + i][1]);
                raw[i][2] = swap16_fi_u32(raw[i][2], raw[4 + i][2]);
                raw[i][3] = swap16_fi_u32(raw[i][3], raw[4 + i][3]);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned a = raw[0][q];
            const unsigned b = raw[1][q];
            const unsigned c = raw[2][q];
            const unsigned d = raw[3][q];
            const unsigned t0 = __builtin_amdgcn_perm(b, a, 0x05010400u);
            const unsigned t1 = __builtin_amdgcn_perm(d, c, 0x05010400u);
            const unsigned t2 = __builtin_amdgcn_perm(b, a, 0x07030602u);
            const unsigned t3 = __builtin_amdgcn_perm(d, c, 0x07030602u);
            vt_w[q * 4 + 0] = __builtin_amdgcn_perm(t1, t0, 0x05040100u);
            vt_w[q * 4 + 1] = __builtin_amdgcn_perm(t1, t0, 0x07060302u);
            vt_w[q * 4 + 2] = __builtin_amdgcn_perm(t3, t2, 0x05040100u);
            vt_w[q * 4 + 3] = __builtin_amdgcn_perm(t3, t2, 0x07060302u);
        }
    };

    const int g = n;
    const int g_hi = g >> 2;
    const int sub_st = (sl >> 1) ^ (g & 1);
    const int hh_w0 = (sl & 1) ^ ((g >> 1) & 1);
    const int col0 = hh_w0 * 4 + sub_st * 2 + (1 - hh);
    const int col1 = (hh_w0 ^ 1) * 4 + sub_st * 2 + (1 - hh);
    const int r0 = 0 ^ g_hi, r1 = 1 ^ g_hi, r2 = 2 ^ g_hi, r3 = 3 ^ g_hi;
    unsigned* const dst_g = (unsigned*)(s_vt + g * 512);
    unsigned* const dst_e0 = dst_g + r0 * 8 + col0;
    unsigned* const dst_e1 = dst_g + r1 * 8 + col0;
    unsigned* const dst_e2 = dst_g + r2 * 8 + col0;
    unsigned* const dst_e3 = dst_g + r3 * 8 + col0;
    unsigned* const dst_o0 = dst_g + r0 * 8 + col1;
    unsigned* const dst_o1 = dst_g + r1 * 8 + col1;
    unsigned* const dst_o2 = dst_g + r2 * 8 + col1;
    unsigned* const dst_o3 = dst_g + r3 * 8 + col1;

    auto store_v = [&](const unsigned (&vt_w)[16], float sc_v0, float sc_v1)
        __attribute__((always_inline)) {
        if (lane < 8) {
            const int kl = sl * 8 + lane;
            s_sc_v[0 * 32 + kl] = sc_v0;
            s_sc_v[1 * 32 + kl] = sc_v1;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int q_off = q * 32;
            if ((q & 1) == 0) {
                dst_e0[q_off] = vt_w[q * 4 + 0];
                dst_e1[q_off] = vt_w[q * 4 + 1];
                dst_e2[q_off] = vt_w[q * 4 + 2];
                dst_e3[q_off] = vt_w[q * 4 + 3];
            } else {
                dst_o0[q_off] = vt_w[q * 4 + 0];
                dst_o1[q_off] = vt_w[q * 4 + 1];
                dst_o2[q_off] = vt_w[q * 4 + 2];
                dst_o3[q_off] = vt_w[q * 4 + 3];
            }
        }
    };

    const int ch0 = sl * 4 + hh * 2;
    const unsigned char* const kp0 = s_k + n * kD + ((ch0 ^ (n & 7)) * 16);
    const unsigned char* const kp1 = s_k + n * kD + (((ch0 + 1) ^ (n & 7)) * 16);
    const int vr_st = n ^ sl;
    const int vh_base = hh ^ ((n >> 2) & 1);
    const unsigned char* const v_base0 = s_vt + (4 * sl) * 512 + vr_st * 32 + vh_base * 16;
    const unsigned char* const v_base1 = s_vt + (4 * sl) * 512 + vr_st * 32 + (vh_base ^ 1) * 16;
    const bool all_hv = (hg * 16 + (H8 ? 8 : 16)) <= heads;

    if (nkt > 0) {
        fetch_slots(0);
        fetch_kv();
        if (nkt > 1) fetch_slots(1);
    }
    for (int kt = 0; kt < nkt; ++kt) {
        /* Phase 1: stage K, transpose V^T in registers, and launch next tile's KV loads before
         * Barrier A so VMEM latency hides behind Barrier A, V^T LDS stores, QK, softmax, and PV. */
        stage_k(kt);
        unsigned vt_w[16];
        float sc_v0, sc_v1;
        transpose_v(vt_w, sc_v0, sc_v1);
        if (kt + 1 < nkt) fetch_kv();
        lds_barrier();                           /* s_k, sK, s_ok ready; prev PV/s_x/s_vt done */

        /* Phase 2: store V^T, prefetch kt+2 slots, and run QK WMMA. */
        store_v(vt_w, sc_v0, sc_v1);
        if (kt + 2 < nkt) fetch_slots(kt + 2);

        v8f_t sacc0, sacc1;
#pragma unroll
        for (int e = 0; e < 8; ++e) { sacc0[e] = 0.0f; sacc1[e] = 0.0f; }
        const r2d_u32x4 k0_a = *(const r2d_u32x4*)(kp0);
        const r2d_u32x4 k0_b = *(const r2d_u32x4*)(kp1);
        const r2d_u32x4 k1_a = *(const r2d_u32x4*)(kp0 + 16 * kD);
        const r2d_u32x4 k1_b = *(const r2d_u32x4*)(kp1 + 16 * kD);
        sched_barrier();

        {
            const v16bf q0 = wmma_gather(qf[0]);
            sacc0 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k0_a[0], k0_a[1] }), q0, sacc0);
            sacc1 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k1_a[0], k1_a[1] }), q0, sacc1);
            const v16bf q1 = wmma_gather(qf[1]);
            sacc0 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k0_a[2], k0_a[3] }), q1, sacc0);
            sacc1 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k1_a[2], k1_a[3] }), q1, sacc1);
        }

        if constexpr (H8) {
            {
                const v16bf q2 = wmma_gather(qf[2]);
                sacc0 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k0_b[0], k0_b[1] }), q2, sacc0);
                sacc1 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k1_b[0], k1_b[1] }), q2, sacc1);
                const v16bf q3 = wmma_gather(qf[3]);
                sacc0 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k0_b[2], k0_b[3] }), q3, sacc0);
                sacc1 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k1_b[2], k1_b[3] }), q3, sacc1);
            }
            sacc0 = wmma_to_gfx12(sacc0);
            sacc1 = wmma_to_gfx12(sacc1);

            /* Keep all QK WMMAs convergent under full EXEC=0xffffffff: LLVM does not treat the
             * gfx12 WMMA builtin as convergent and can sink it into `if (n < 8)`, masking out
             * half the wave's K rows during the cross-lane matrix multiply. */
            asm volatile("" : "+v"(sacc0), "+v"(sacc1));
            if (n < 8) {
                const int lid = hh * 8 + n;
                s_x[(sl * 4 + 0) * 16 + lid] = make_float4(sacc0[0], sacc0[1], sacc0[2], sacc0[3]);
                s_x[(sl * 4 + 1) * 16 + lid] = make_float4(sacc0[4], sacc0[5], sacc0[6], sacc0[7]);
                s_x[(sl * 4 + 2) * 16 + lid] = make_float4(sacc1[0], sacc1[1], sacc1[2], sacc1[3]);
                s_x[(sl * 4 + 3) * 16 + lid] = make_float4(sacc1[4], sacc1[5], sacc1[6], sacc1[7]);
            }
        } else {
            /* Load K group scales across the second half of QK so LDS latency hides behind WMMAs. */
            const float* const sk_ptr = s_sc_k[0] + (sl >> 1) * 32 + 8 * hh;
            const v4f_t sk0a = *(const v4f_t*)(sk_ptr);
            const v4f_t sk0b = *(const v4f_t*)(sk_ptr + 4);
            const v4f_t sk1a = *(const v4f_t*)(sk_ptr + 16);
            const v4f_t sk1b = *(const v4f_t*)(sk_ptr + 20);
            sched_barrier();

            {
                const v16bf q2 = wmma_gather(qf[2]);
                sacc0 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k0_b[0], k0_b[1] }), q2, sacc0);
                sacc1 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k1_b[0], k1_b[1] }), q2, sacc1);
                const v16bf q3 = wmma_gather(qf[3]);
                sacc0 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k0_b[2], k0_b[3] }), q3, sacc0);
                sacc1 = wmma_bf16_raw(fp8x8_to_v8s((u32x2_t){ k1_b[2], k1_b[3] }), q3, sacc1);
            }
            sacc0 = wmma_to_gfx12(sacc0);
            sacc1 = wmma_to_gfx12(sacc1);

            sacc0[0] *= sk0a[0]; sacc0[1] *= sk0a[1]; sacc0[2] *= sk0a[2]; sacc0[3] *= sk0a[3];
            sacc0[4] *= sk0b[0]; sacc0[5] *= sk0b[1]; sacc0[6] *= sk0b[2]; sacc0[7] *= sk0b[3];
            sacc1[0] *= sk1a[0]; sacc1[1] *= sk1a[1]; sacc1[2] *= sk1a[2]; sacc1[3] *= sk1a[3];
            sacc1[4] *= sk1b[0]; sacc1[5] *= sk1b[1]; sacc1[6] *= sk1b[2]; sacc1[7] *= sk1b[3];

            s_x[(sl * 4 + 0) * 32 + lane] = make_float4(sacc0[0], sacc0[1], sacc0[2], sacc0[3]);
            s_x[(sl * 4 + 1) * 32 + lane] = make_float4(sacc0[4], sacc0[5], sacc0[6], sacc0[7]);
            s_x[(sl * 4 + 2) * 32 + lane] = make_float4(sacc1[0], sacc1[1], sacc1[2], sacc1[3]);
            s_x[(sl * 4 + 3) * 32 + lane] = make_float4(sacc1[4], sacc1[5], sacc1[6], sacc1[7]);
        }
        lds_barrier();                           /* s_x, s_vt, sV ready; s_k consumed */

        /* Phase 3: reduce s_x, online softmax (lazy rescale), and PV WMMA. */
        if constexpr (H8) {
            /* Half-wave lane-split reduction & softmax: n < 8 owns sub 0, n >= 8 owns sub 1 for
             * head n8 = n & 7. Fold K-group scales after summing waves (0,1) and (2,3). */
            const int n8 = n & 7;
            const int sub_me = n >> 3;
            const bool hv8 = (hg * 16 + n8) < heads;
            const int x_base = sub_me * 32 + hh * 8 + n8;
            const float* sk_k = s_sc_k[kt & 1] + sub_me * 16 + 8 * hh;
            const float4 w0a = s_x[0 * 64 + x_base];
            const float4 w0b = s_x[0 * 64 + x_base + 16];
            const float4 w1a = s_x[1 * 64 + x_base];
            const float4 w1b = s_x[1 * 64 + x_base + 16];
            const v4f_t sk0a = *(const v4f_t*)(sk_k);
            const v4f_t sk0b = *(const v4f_t*)(sk_k + 4);
            const float g0[8] = {
                (w0a.x + w1a.x) * sk0a[0], (w0a.y + w1a.y) * sk0a[1],
                (w0a.z + w1a.z) * sk0a[2], (w0a.w + w1a.w) * sk0a[3],
                (w0b.x + w1b.x) * sk0b[0], (w0b.y + w1b.y) * sk0b[1],
                (w0b.z + w1b.z) * sk0b[2], (w0b.w + w1b.w) * sk0b[3],
            };
            const float4 w2a = s_x[2 * 64 + x_base];
            const float4 w2b = s_x[2 * 64 + x_base + 16];
            const float4 w3a = s_x[3 * 64 + x_base];
            const float4 w3b = s_x[3 * 64 + x_base + 16];
            const v4f_t sk1a = *(const v4f_t*)(sk_k + 32);
            const v4f_t sk1b = *(const v4f_t*)(sk_k + 36);
            const uint32_t ok_me = s_ok[kt & 1][sub_me * 2 + hh];
            const float* sv_base = s_sc_v + (sl >> 1) * 32 + sub_me * 16 + 8 * hh;
            const v4f_t sva = *(const v4f_t*)(sv_base);
            const v4f_t svb = *(const v4f_t*)(sv_base + 4);
            const float tot[8] = {
                fmaf(w2a.x + w3a.x, sk1a[0], g0[0]),
                fmaf(w2a.y + w3a.y, sk1a[1], g0[1]),
                fmaf(w2a.z + w3a.z, sk1a[2], g0[2]),
                fmaf(w2a.w + w3a.w, sk1a[3], g0[3]),
                fmaf(w2b.x + w3b.x, sk1b[0], g0[4]),
                fmaf(w2b.y + w3b.y, sk1b[1], g0[5]),
                fmaf(w2b.z + w3b.z, sk1b[2], g0[6]),
                fmaf(w2b.w + w3b.w, sk1b[3], g0[7]),
            };

            float sv[8];
            if (__builtin_amdgcn_ballot_w32(ok_me != 0xffu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = tot[e];
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = hv8 ? tot[e] : -__builtin_inff();
                }
            } else {
                const uint32_t m_me = hv8 ? ok_me : 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sv[e] = ((m_me >> e) & 1u) ? tot[e] : -__builtin_inff();
            }
            float mx = max8_f32(sv);
            mx = fmaxf(mx, r2d_xor_lane<8>(mx));
            mx = fmaxf(mx, swap16(mx));
            const bool grow = (mx > m);
            const float mn = grow ? mx : m;
            /* Replacing mn == -inf with 0 keeps sv - mn_safe == -inf -> ex2(-inf) == 0.0f. */
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;

            /* Issue all 4 aligned ds_load_b128 for both V^T sub-tiles ahead of exp2/bf16 pack. */
            r2d_u32x4 rv01[kDW / 16];
            rv01[0] = *(const r2d_u32x4*)(v_base0 + 0);
            rv01[1] = *(const r2d_u32x4*)(v_base0 + 512);
            rv01[2] = *(const r2d_u32x4*)(v_base1 + 1024);
            rv01[3] = *(const r2d_u32x4*)(v_base1 + 1536);
            sched_barrier();

            const float s_v[8] = { sva[0], sva[1], sva[2], sva[3], svb[0], svb[1], svb[2], svb[3] };
            float ps0 = 0.0f, ps1 = 0.0f;
            r2d_u32x4 pf_me;
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const float pa = ex2(sv[e]     - mn_safe);
                const float pb = ex2(sv[e + 1] - mn_safe);
                ps0 += pa;
                ps1 += pb;
                pf_me[e >> 1] = bf16x2_rne(pa * s_v[e], pb * s_v[e + 1]);
            }
            const float ps_me = ps0 + ps1;
            const float ps = ps_me + r2d_xor_lane<8>(ps_me);
            if (kt == 0) {
                l = ps;
                m = mn;
            } else if (__builtin_amdgcn_ballot_w32(grow) == 0u) {
                l += ps;
            } else {
                const float corr = grow ? ex2(m - mn) : 1.0f;
                l = l * corr + ps;
                m = mn;
#pragma unroll
                for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
            }

            /* For live heads (n < 8, sub_me == 0), pf_me is sub 0 and lane^8's pf_me is sub 1;
             * unused columns n >= 8 hold finite bf16 values and their o[c] is never stored. */
            const v16bf pf0 = wmma_gather(__builtin_bit_cast(v8s_t, pf_me));
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                const u32x2_t rv0 = (c & 1) ? (u32x2_t){ rv01[c][2], rv01[c][3] }
                                            : (u32x2_t){ rv01[c][0], rv01[c][1] };
                o[c] = wmma_bf16_raw(fp8x8_to_v8s(rv0), pf0, o[c]);
            }
            r2d_u32x4 pf_other;
#pragma unroll
            for (int i = 0; i < 4; ++i) pf_other[i] = r2d_xor_lane_u32<8>(pf_me[i]);
            const v16bf pf1 = wmma_gather(__builtin_bit_cast(v8s_t, pf_other));
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) {
                const u32x2_t rv1 = (c & 1) ? (u32x2_t){ rv01[c][0], rv01[c][1] }
                                            : (u32x2_t){ rv01[c][2], rv01[c][3] };
                o[c] = wmma_bf16_raw(fp8x8_to_v8s(rv1), pf1, o[c]);
            }
        } else {
            float tot0[8], tot1[8];
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const float4 a0 = s_x[(w * 4 + 0) * 32 + lane];
                const float4 b0 = s_x[(w * 4 + 1) * 32 + lane];
                const float4 a1 = s_x[(w * 4 + 2) * 32 + lane];
                const float4 b1 = s_x[(w * 4 + 3) * 32 + lane];
                const float v0[8] = { a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w };
                const float v1[8] = { a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    tot0[e] = w == 0 ? v0[e] : tot0[e] + v0[e];
                    tot1[e] = w == 0 ? v1[e] : tot1[e] + v1[e];
                }
            }
            const uint32_t ok0 = s_ok[kt & 1][0 * 2 + hh];
            const uint32_t ok1 = s_ok[kt & 1][1 * 2 + hh];
            const float* sv_base = s_sc_v + (sl >> 1) * 32 + 8 * hh;
            const v4f_t sv0a = *(const v4f_t*)(sv_base);
            const v4f_t sv0b = *(const v4f_t*)(sv_base + 4);
            const v4f_t sv1a = *(const v4f_t*)(sv_base + 16);
            const v4f_t sv1b = *(const v4f_t*)(sv_base + 20);

            float sv0[8], sv1[8];
            if (__builtin_amdgcn_ballot_w32((ok0 & ok1) != 0xffu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { sv0[e] = tot0[e]; sv1[e] = tot1[e]; }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sv0[e] = hv ? tot0[e] : -__builtin_inff();
                        sv1[e] = hv ? tot1[e] : -__builtin_inff();
                    }
                }
            } else {
                const uint32_t m0 = hv ? ok0 : 0u;
                const uint32_t m1 = hv ? ok1 : 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sv0[e] = ((m0 >> e) & 1u) ? tot0[e] : -__builtin_inff();
                    sv1[e] = ((m1 >> e) & 1u) ? tot1[e] : -__builtin_inff();
                }
            }
            float mx = fmaxf(max8_f32(sv0), max8_f32(sv1));
            mx = fmaxf(mx, swap16(mx));
            const bool grow = (mx > m);
            const float mn = grow ? mx : m;
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;

            r2d_u32x4 rv01[kDW / 16];
            rv01[0] = *(const r2d_u32x4*)(v_base0 + 0);
            rv01[1] = *(const r2d_u32x4*)(v_base0 + 512);
            rv01[2] = *(const r2d_u32x4*)(v_base1 + 1024);
            rv01[3] = *(const r2d_u32x4*)(v_base1 + 1536);
            sched_barrier();

            const float s_v0[8] = { sv0a[0], sv0a[1], sv0a[2], sv0a[3], sv0b[0], sv0b[1], sv0b[2], sv0b[3] };
            const float s_v1[8] = { sv1a[0], sv1a[1], sv1a[2], sv1a[3], sv1b[0], sv1b[1], sv1b[2], sv1b[3] };

            float ps0 = 0.0f, ps1 = 0.0f;
            r2d_u32x4 pf0_w, pf1_w;
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const float p0a = ex2(sv0[e]     - mn_safe);
                const float p0b = ex2(sv0[e + 1] - mn_safe);
                const float p1a = ex2(sv1[e]     - mn_safe);
                const float p1b = ex2(sv1[e + 1] - mn_safe);
                ps0 += p0a + p0b;
                ps1 += p1a + p1b;
                pf0_w[e >> 1] = bf16x2_rne(p0a * s_v0[e], p0b * s_v0[e + 1]);
                pf1_w[e >> 1] = bf16x2_rne(p1a * s_v1[e], p1b * s_v1[e + 1]);
            }
            const float ps = ps0 + ps1;
            const v8s_t pf0 = __builtin_bit_cast(v8s_t, pf0_w);
            const v8s_t pf1 = __builtin_bit_cast(v8s_t, pf1_w);
            if (kt == 0) {
                l = ps;
                m = mn;
            } else if (__builtin_amdgcn_ballot_w32(grow) == 0u) {
                l += ps;
            } else {
                const float corr = grow ? ex2(m - mn) : 1.0f;
                l = l * corr + ps;
                m = mn;
#pragma unroll
                for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
            }

            {
                const v16bf pf0_16 = wmma_gather(pf0);
#pragma unroll
                for (int c = 0; c < kDW / 16; ++c) {
                    const u32x2_t rv0 = (c & 1) ? (u32x2_t){ rv01[c][2], rv01[c][3] }
                                                : (u32x2_t){ rv01[c][0], rv01[c][1] };
                    o[c] = wmma_bf16_raw(fp8x8_to_v8s(rv0), pf0_16, o[c]);
                }
                const v16bf pf1_16 = wmma_gather(pf1);
#pragma unroll
                for (int c = 0; c < kDW / 16; ++c) {
                    const u32x2_t rv1 = (c & 1) ? (u32x2_t){ rv01[c][0], rv01[c][1] }
                                                : (u32x2_t){ rv01[c][2], rv01[c][3] };
                    o[c] = wmma_bf16_raw(fp8x8_to_v8s(rv1), pf1_16, o[c]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < kDW / 16; ++c) o[c] = wmma_to_gfx12(o[c]);
    const float lt = l + swap16(l);
    store_output(r, sp, hg, n, head, sl, lane, hh, hv, o, m, lt, (uint16_t*)s_k);
}

/* ====================================================================== bf16 path (KT = 16) */

template <bool H8>
__device__ __forceinline__ void mqa_sparse_h256_bf16_body() {
    /* Total LDS: 8448 (s_kv) + (2048 or 4096) (s_x) + 16 (s_ok) = 10512 B (H8) or 12560 B (H16). */
    __shared__ KvTileBf16 s_kv;
    __shared__ __align__(16) float4 s_x[H8 ? (kWaves * 2 * 16) : (kWaves * 2 * 32)];
    __shared__ __align__(8)  uint32_t s_ok[kWaves]; /* wave sl's 4-bit valid mask */

    static_assert(sizeof(s_kv) + sizeof(s_x) + sizeof(s_ok) <= 12800,
                  "bf16 LDS budget exceeded 10 WGs/WGP target");

    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int sl = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r = (int)blockIdx.x, sp = (int)blockIdx.y, hg = (int)blockIdx.z;
    const int n = lane & 15, hh = lane >> 4;
    const int head = hg * 16 + n;

    const uint8_t* kv;
    const int32_t* srow;
    long kv_p, kv_t, sl_c;
    int  heads, bs, max_slots, align_flags, k0, k1, nkt;
    float sscale;
    bool hv;
    v8s_t qf[kDW / 16];
    {
        MetaKarg* M = meta_karg();
        if (r >= M->rows) return;
        heads = M->heads;
        hv = head < heads;
        const int live = __builtin_amdgcn_readfirstlane(
            min(max(mqa_vldg_i32(M->len + (long)r * M->ln_s), 0), M->max_sel));
        k0 = sp * M->chunk;
        k1 = min(live, k0 + M->chunk);
        const int total = max(0, k1 - k0);
        nkt = (total + 15) / 16;
        align_flags = M->align_flags;
        if (nkt == 0 && M->part) {
            if (hv && sl == 0 && hh == 0) {
                float* pp = M->part + (((long)r * heads + head) * M->splits + sp) * kPart;
                if (align_flags & 4) *(g_f32x2)(pp + kD) = (v2f){ -__builtin_inff(), 0.0f };
                else { pp[kD] = -__builtin_inff(); pp[kD + 1] = 0.0f; }
            }
            return;
        }
        if (nkt > 0) load_q<false>(M->q, M->q_r, M->q_h, align_flags, r, head, sl, hh, hv, qf);
        kv = M->kv;
        kv_p = M->kv_p;
        kv_t = M->kv_t;
        srow = M->slots + (long)r * M->sl_r;
        sl_c = M->sl_c;
        bs = M->bs;
        max_slots = M->max_slots;
        sscale = M->sscale;
    }

    v8f_t o[kDW / 16];
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f;

    /* Each wave fetches 4 keys (sl * 4 + 0..3): all 4 K loads are issued before all 4 V loads so
     * V stays in flight across K staging and QK WMMA under FIFO VMEM completion. */
    r2d_u32x4 raw_k[4], raw_v[4];
    uint32_t ok_bits = 0u;
    int32_t s_lane = -1;

    auto fetch_slots = [&](int kt) __attribute__((always_inline)) {
        const int base_k = k0 + kt * 16;
        if (lane < 4) {
            const int k = base_k + sl * 4 + lane;
            if (base_k + 16 <= k1) {
                s_lane = (align_flags & 16)
                    ? *(g_ci32)(srow + k)
                    : *(g_ci32)(srow + (long)k * sl_c);
            } else {
                s_lane = (k < k1)
                    ? *(g_ci32)(srow + (long)k * sl_c)
                    : -1;
            }
        }
    };

    auto fetch_kv = [&]() __attribute__((always_inline)) {
        ok_bits = 0u;
        if (align_flags & 32) {
            uint32_t off[4];
            const uint32_t kv_t32 = (uint32_t)kv_t;
            const uint32_t max_sl = (uint32_t)max_slots;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t s = (uint32_t)__builtin_amdgcn_readlane(s_lane, j);
                off[j] = s * kv_t32;
                if (s < max_sl) ok_bits |= (1u << j);
            }
            if (ok_bits == 0xfu) {
#pragma unroll
                for (int j = 0; j < 4; ++j) raw_k[j] = *(g_cu32x4)((kv + (size_t)off[j]) + lane * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    raw_v[j] = *(g_cu32x4)((kv + (size_t)off[j]) + kD * 2 + lane * 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((ok_bits >> j) & 1u) raw_k[j] = *(g_cu32x4)((kv + (size_t)off[j]) + lane * 16);
                    else                     raw_k[j] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((ok_bits >> j) & 1u)
                        raw_v[j] = *(g_cu32x4)((kv + (size_t)off[j]) + kD * 2 + lane * 16);
                    else
                        raw_v[j] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        } else {
            const uint8_t* rp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s = __builtin_amdgcn_readlane(s_lane, j);
                rp[j] = slot_to_row(kv, kv_p, kv_t, bs, max_slots, align_flags, s);
                if (rp[j]) ok_bits |= (1u << j);
            }
            if (ok_bits == 0xfu) {
#pragma unroll
                for (int j = 0; j < 4; ++j) raw_k[j] = *(g_cu32x4)(rp[j] + lane * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) raw_v[j] = *(g_cu32x4)(rp[j] + kD * 2 + lane * 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (rp[j]) raw_k[j] = *(g_cu32x4)(rp[j] + lane * 16);
                    else       raw_k[j] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (rp[j]) raw_v[j] = *(g_cu32x4)(rp[j] + kD * 2 + lane * 16);
                    else       raw_v[j] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }
            }
        }
    };

    const bool all_hv = (hg * 16 + (H8 ? 8 : 16)) <= heads;
    if (nkt > 0) {
        fetch_slots(0);
        fetch_kv();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        if (kt != 0) lds_barrier();              /* previous PV done reading s_kv.vt */
        if (lane == 0) s_ok[sl] = ok_bits;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = sl * 4 + j;
            *(r2d_u32x4*)(s_kv.k + k * (kD * 2) + (lane ^ (k & 7)) * 16) = raw_k[j];
        }
        lds_barrier();                           /* s_kv.k and s_ok ready */
        if (kt + 1 < nkt) fetch_slots(kt + 1);   /* overlap next tile's slot loads with QK */

        v8f_t sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        const unsigned char* krow = s_kv.k + n * (kD * 2);
        r2d_u32x4 rk[kDW / 16];
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c) {
            const int c16 = sl * 8 + c * 2 + hh;
            rk[c] = *(const r2d_u32x4*)(krow + (c16 ^ (n & 7)) * 16);
        }
        sched_barrier();
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
            sacc = wmma_bf16_raw(__builtin_bit_cast(v8s_t, rk[c]), qf[c], sacc);
        sacc = wmma_to_gfx12(sacc);
        if constexpr (H8) {
            /* Keep all QK WMMAs convergent under full EXEC=0xffffffff (see fp8_ds H8 comment). */
            asm volatile("" : "+v"(sacc));
            if (n < 8) {
                const int lid = hh * 8 + n;
                s_x[(sl * 2 + 0) * 16 + lid] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
                s_x[(sl * 2 + 1) * 16 + lid] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
            }
        } else {
            s_x[(sl * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
            s_x[(sl * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        }
        lds_barrier();                           /* s_x ready, s_kv.k consumed */

        /* Stage V^T into s_kv.vt and launch next tile's KV loads before reducing s_x. */
        {
            const int g = lane >> 1;
            const int r0 = (lane & 1) * 8;
            const int hh_w = sl >> 1, sh_w = sl & 1;
            unsigned char* dst_g = s_kv.vt + g * kVtGrpBf16;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int dr = r0 + 2 * q;
                const int sw_hh = hh_w ^ ((dr >> 2) & 1);
                const int col_off = sw_hh * 16 + sh_w * 8;
                const unsigned lo0 = __builtin_amdgcn_perm(raw_v[1][q], raw_v[0][q], 0x05040100u);
                const unsigned hi0 = __builtin_amdgcn_perm(raw_v[3][q], raw_v[2][q], 0x05040100u);
                const unsigned lo1 = __builtin_amdgcn_perm(raw_v[1][q], raw_v[0][q], 0x07060302u);
                const unsigned hi1 = __builtin_amdgcn_perm(raw_v[3][q], raw_v[2][q], 0x07060302u);
                *(u32x2_t*)(dst_g + (dr + 0) * 32 + col_off) = (u32x2_t){ lo0, hi0 };
                *(u32x2_t*)(dst_g + (dr + 1) * 32 + col_off) = (u32x2_t){ lo1, hi1 };
            }
        }
        if (kt + 1 < nkt) fetch_kv();

        /* ---- online softmax, log2 domain (lazy rescale) */
        r2d_u32x4 pf_w;
        float ps, mn;
        bool grow;
        if constexpr (H8) {
            const int n8 = n & 7;
            const int half_me = n >> 3;
            const bool hv8 = (hg * 16 + n8) < heads;
            const int x_base = half_me * 16 + hh * 8 + n8;
            float tot[4];
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const float4 a = s_x[w * 32 + x_base];
                const float v[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) tot[e] = w == 0 ? v[e] : tot[e] + v[e];
            }
            const uint32_t ok_me = s_ok[hh * 2 + half_me];
            float sv[4];
            if (__builtin_amdgcn_ballot_w32(ok_me != 0xfu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) sv[e] = tot[e] * sscale;
                } else {
#pragma unroll
                    for (int e = 0; e < 4; ++e) sv[e] = hv8 ? tot[e] * sscale : -__builtin_inff();
                }
            } else {
                const uint32_t m_me = hv8 ? ok_me : 0u;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    sv[e] = ((m_me >> e) & 1u) ? tot[e] * sscale : -__builtin_inff();
            }
            float mx = max4_f32(sv);
            mx = fmaxf(mx, r2d_xor_lane<8>(mx));
            mx = fmaxf(mx, swap16(mx));
            grow = (mx > m);
            mn = grow ? mx : m;
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;
            const float p0 = ex2(sv[0] - mn_safe);
            const float p1 = ex2(sv[1] - mn_safe);
            const float p2 = ex2(sv[2] - mn_safe);
            const float p3 = ex2(sv[3] - mn_safe);
            const float ps_me = (p0 + p1) + (p2 + p3);
            ps = ps_me + r2d_xor_lane<8>(ps_me);
            const uint32_t pf_me0 = bf16x2_rne(p0, p1);
            const uint32_t pf_me1 = bf16x2_rne(p2, p3);
            pf_w = (r2d_u32x4){
                pf_me0, pf_me1,
                r2d_xor_lane_u32<8>(pf_me0), r2d_xor_lane_u32<8>(pf_me1),
            };
        } else {
            float tot[8];
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const float4 a = s_x[(w * 2 + 0) * 32 + lane];
                const float4 b = s_x[(w * 2 + 1) * 32 + lane];
                const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
                for (int e = 0; e < 8; ++e) tot[e] = w == 0 ? v[e] : tot[e] + v[e];
            }
            const u32x2_t ok_pair = *(const u32x2_t*)(s_ok + hh * 2);
            const uint32_t ok = (ok_pair[0] & 0xfu) | ((ok_pair[1] & 0xfu) << 4);
            float sv[8];
            if (__builtin_amdgcn_ballot_w32(ok != 0xffu) == 0u) {
                if (all_hv) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = tot[e] * sscale;
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = hv ? tot[e] * sscale : -__builtin_inff();
                }
            } else {
                const uint32_t m0 = hv ? ok : 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sv[e] = ((m0 >> e) & 1u) ? tot[e] * sscale : -__builtin_inff();
            }
            float mx = max8_f32(sv);
            mx = fmaxf(mx, swap16(mx));
            grow = (mx > m);
            mn = grow ? mx : m;
            const float mn_safe = mn == -__builtin_inff() ? 0.0f : mn;
            float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const float pa = ex2(sv[e]     - mn_safe);
                const float pb = ex2(sv[e + 1] - mn_safe);
                ps0 += pa;
                ps1 += pb;
                pf_w[e >> 1] = bf16x2_rne(pa, pb);
            }
            ps = ps0 + ps1;
        }
        const v8s_t pf = __builtin_bit_cast(v8s_t, pf_w);
        if (kt == 0) {
            l = ps;
            m = mn;
        } else if (__builtin_amdgcn_ballot_w32(grow) == 0u) {
            l += ps;
        } else {
            const float corr = grow ? ex2(m - mn) : 1.0f;
            l = l * corr + ps;
            m = mn;
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
        }

        lds_barrier();                           /* s_kv.vt ready, s_x consumed */

        const unsigned char* v_base = s_kv.vt + (4 * sl) * kVtGrpBf16 + n * 32
                                    + (hh ^ ((n >> 2) & 1)) * 16;
        r2d_u32x4 rv[kDW / 16];
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
            rv[c] = *(const r2d_u32x4*)(v_base + c * kVtGrpBf16);
        sched_barrier();
        {
            const v16bf pf16 = wmma_gather(pf);
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c)
                o[c] = wmma_bf16_raw(__builtin_bit_cast(v8s_t, rv[c]), pf16, o[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < kDW / 16; ++c) o[c] = wmma_to_gfx12(o[c]);
    const float lt = l + swap16(l);
    store_output(r, sp, hg, n, head, sl, lane, hh, hv, o, m, lt, s_kv.out);
}

template <bool FP8, bool H8, class CH>
__global__ __launch_bounds__(kThreads) R2D_WAVES(H8 ? 6 : 5)
void mqa_sparse_h256_kernel(Meta M) {
    /* mqa_karg() reloads Meta fields from a copied kernarg base register after the wait, so
     * keep r2d_chain_wait() here to satisfy chain_scalar_audit. */
    if (CH::on) r2d_chain_wait_vec();
    (void)M;
    if constexpr (FP8) mqa_sparse_h256_fp8_body<H8>();
    else               mqa_sparse_h256_bf16_body<H8>();
    if (CH::on) r2d_chain_done();
}

/* The split partials of a (row, head) merged in chunk order: one wave (32 lanes), each lane
 * owning 8 dims (two contiguous float4 chunks covering dims 0..127 and 128..255). */
__device__ __forceinline__ void mqa_sparse_h256_merge_body(Meta M) {
    const int r = (int)blockIdx.x, head = (int)blockIdx.y, lane = (int)threadIdx.x;
    if (r >= M.rows) return;
    const float* pp = M.part + ((long)r * M.heads + head) * M.splits * kPart;

    float ms = -__builtin_inff(), ls = 0.0f;
    if (lane < M.splits) {
        if (M.align_flags & 4) {
            const v2f ml = *(g_cf32x2)(pp + (long)lane * kPart + kD);
            ms = ml[0];
            ls = ml[1];
        } else {
            ms = pp[(long)lane * kPart + kD];
            ls = pp[(long)lane * kPart + kD + 1];
        }
    }
    const float mx = r2d_wave_max(ms);
    const bool live_s = (lane < M.splits) && (ms != -__builtin_inff());
    const float w = live_s ? ex2(ms - mx) : 0.0f;
    uint32_t mask = __builtin_amdgcn_ballot_w32(live_s);

    v4f_t acc0 = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
    v4f_t acc1 = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
    const float den = r2d_wave_sum(live_s ? ls * w : 0.0f);

    if (mask != 0u) {
        auto load_pair = [&](int s, v4f_t& a, v4f_t& b) __attribute__((always_inline)) {
            const float* ps = pp + (long)s * kPart;
            if (M.align_flags & 4) {
                a = *(g_cf32x4)(ps + lane * 4);
                b = *(g_cf32x4)(ps + 128 + lane * 4);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a[e] = ps[lane * 4 + e];
                    b[e] = ps[128 + lane * 4 + e];
                }
            }
        };
        auto accum_one = [&](int s, const v4f_t& a, const v4f_t& b) __attribute__((always_inline)) {
            const float ws = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(w), s));
            acc0 += a * ws;
            acc1 += b * ws;
        };
        /* Stream 4 splits ahead (up to 16 global_load_b128 in flight) in exact ascending chunk
         * order to hide L2 latency across 8..32 decode splits. */
        if (__builtin_popcount(mask) >= 4) {
            int sc0 = __builtin_ctz(mask); mask &= mask - 1u;
            int sc1 = __builtin_ctz(mask); mask &= mask - 1u;
            int sc2 = __builtin_ctz(mask); mask &= mask - 1u;
            int sc3 = __builtin_ctz(mask); mask &= mask - 1u;
            v4f_t ac0, bc0, ac1, bc1, ac2, bc2, ac3, bc3;
            load_pair(sc0, ac0, bc0);
            load_pair(sc1, ac1, bc1);
            load_pair(sc2, ac2, bc2);
            load_pair(sc3, ac3, bc3);

            while (__builtin_popcount(mask) >= 4) {
                const int sn0 = __builtin_ctz(mask); mask &= mask - 1u;
                const int sn1 = __builtin_ctz(mask); mask &= mask - 1u;
                const int sn2 = __builtin_ctz(mask); mask &= mask - 1u;
                const int sn3 = __builtin_ctz(mask); mask &= mask - 1u;
                v4f_t an0, bn0, an1, bn1, an2, bn2, an3, bn3;
                load_pair(sn0, an0, bn0);
                load_pair(sn1, an1, bn1);
                load_pair(sn2, an2, bn2);
                load_pair(sn3, an3, bn3);

                accum_one(sc0, ac0, bc0);
                accum_one(sc1, ac1, bc1);
                accum_one(sc2, ac2, bc2);
                accum_one(sc3, ac3, bc3);

                sc0 = sn0; sc1 = sn1; sc2 = sn2; sc3 = sn3;
                ac0 = an0; bc0 = bn0; ac1 = an1; bc1 = bn1;
                ac2 = an2; bc2 = bn2; ac3 = an3; bc3 = bn3;
            }
            int tn = 0, st0 = 0, st1 = 0, st2 = 0;
            v4f_t at0{}, bt0{}, at1{}, bt1{}, at2{}, bt2{};
            if (mask != 0u) { st0 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st0, at0, bt0); tn = 1; }
            if (mask != 0u) { st1 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st1, at1, bt1); tn = 2; }
            if (mask != 0u) { st2 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st2, at2, bt2); tn = 3; }

            accum_one(sc0, ac0, bc0);
            accum_one(sc1, ac1, bc1);
            accum_one(sc2, ac2, bc2);
            accum_one(sc3, ac3, bc3);
            if (tn >= 1) accum_one(st0, at0, bt0);
            if (tn >= 2) accum_one(st1, at1, bt1);
            if (tn >= 3) accum_one(st2, at2, bt2);
        } else {
            int tn = 0, st0 = 0, st1 = 0, st2 = 0;
            v4f_t at0{}, bt0{}, at1{}, bt1{}, at2{}, bt2{};
            if (mask != 0u) { st0 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st0, at0, bt0); tn = 1; }
            if (mask != 0u) { st1 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st1, at1, bt1); tn = 2; }
            if (mask != 0u) { st2 = __builtin_ctz(mask); mask &= mask - 1u; load_pair(st2, at2, bt2); tn = 3; }
            if (tn >= 1) accum_one(st0, at0, bt0);
            if (tn >= 2) accum_one(st1, at1, bt1);
            if (tn >= 3) accum_one(st2, at2, bt2);
        }
    }

    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    acc0 *= inv;
    acc1 *= inv;
    if (den > 0.0f && (M.rot & RAD_KV_I4R_ROT_V)) unrot_merge8(acc0, acc1, lane);
    uint16_t* op = M.out + (long)r * M.o_r + (long)head * M.o_h;
    const uint32_t pk0a = bf16x2_rne(acc0[0], acc0[1]);
    const uint32_t pk0b = bf16x2_rne(acc0[2], acc0[3]);
    const uint32_t pk1a = bf16x2_rne(acc1[0], acc1[1]);
    const uint32_t pk1b = bf16x2_rne(acc1[2], acc1[3]);
    if (M.align_flags & 2) {
        *(g_u32x2)(op + lane * 4)       = (u32x2_t){ pk0a, pk0b };
        *(g_u32x2)(op + 128 + lane * 4) = (u32x2_t){ pk1a, pk1b };
    } else {
        op[lane * 4 + 0]       = (uint16_t)(pk0a & 0xFFFFu);
        op[lane * 4 + 1]       = (uint16_t)(pk0a >> 16);
        op[lane * 4 + 2]       = (uint16_t)(pk0b & 0xFFFFu);
        op[lane * 4 + 3]       = (uint16_t)(pk0b >> 16);
        op[128 + lane * 4 + 0] = (uint16_t)(pk1a & 0xFFFFu);
        op[128 + lane * 4 + 1] = (uint16_t)(pk1a >> 16);
        op[128 + lane * 4 + 2] = (uint16_t)(pk1b & 0xFFFFu);
        op[128 + lane * 4 + 3] = (uint16_t)(pk1b >> 16);
    }
    if (M.oq) {
        float v0[4] = { bf16w_lo(pk0a), bf16w_hi(pk0a), bf16w_lo(pk0b), bf16w_hi(pk0b) };
        float v1[4] = { bf16w_lo(pk1a), bf16w_hi(pk1a), bf16w_lo(pk1b), bf16w_hi(pk1b) };
        emit_had_i8g_head(v0, v1, lane, head, M.oq + (long)r * M.oq_r, M.os + (long)r * M.os_r,
                          M.oq_g);
    }
}

/* ====================================================================== fp8_ds h<=4 exact path */

typedef _Float16 mqa_f16x2 __attribute__((ext_vector_type(2)));

/* Branchless E4M3 -> FP16 (verified 0/256 mismatches vs rad_fp8e4m3_to_f32; every finite E4M3
 * value is 100% bit-exact in FP16, so FP16->FP32 yields exact E4M3 FP32 values). */
__device__ __forceinline__ uint16_t mqa_e4m3_to_f16(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 8;
    const uint32_t a = b & 0x7Fu;
    const uint32_t norm = (a << 7) + 0x2000u;
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, a & 7u) << 8;
#else
    const uint32_t tbl = (a < 4u) ? 0x1e1c1800u : 0x23222120u;
    const uint32_t sub = ((tbl >> ((a & 3u) << 3)) & 0xFFu) << 8;
#endif
    const uint32_t m = (a < 8u) ? sub : norm;
    return (uint16_t)(s | ((a == 0x7Fu) ? 0x7e00u : m));
}

__device__ __forceinline__ float mqa_bf16_round_f32(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float mqa_fdot2(float acc, uint32_t a, uint32_t b) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(mqa_f16x2, a),
                                  __builtin_bit_cast(mqa_f16x2, b), acc, false);
}

__device__ __forceinline__ uint32_t mqa_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    (void)hi; (void)lo; (void)sel;
    return 0u;
#endif
}

__device__ __forceinline__ float mqa_rfl_f32(float x) {
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(x)));
}

/* Batch 4x E4M3->FP16 pair lookups using gfx1030 ds_read_u16 + ds_read_u16_d16_hi:
 * issues all 4 low-half LDS reads, waits lgkmcnt(0), issues all 4 high-half d16_hi
 * reads, waits lgkmcnt(0). Explicit s_waitcnt lgkmcnt(0) is REQUIRED because LLVM's
 * SIInsertWaitcnts pass does not track DS reads inside inline asm blocks, and separating
 * lo/hi prevents any gfx1030 d16 merge hazard on back-to-back writes to the same VGPR. */
__device__ __forceinline__ void mqa_lut_4pairs_d16(
    const uint16_t* lut, uint32_t w0, uint32_t w1, uint32_t out[4]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
    const uint32_t base = (uint32_t)(uintptr_t)(const __attribute__((address_space(3))) uint16_t*)lut;
    const uint32_t o0 = base + ((w0 & 255u) << 1);
    const uint32_t o1 = base + (((w0 >> 8) & 255u) << 1);
    const uint32_t o2 = base + (((w0 >> 16) & 255u) << 1);
    const uint32_t o3 = base + ((w0 >> 24) << 1);
    const uint32_t o4 = base + ((w1 & 255u) << 1);
    const uint32_t o5 = base + (((w1 >> 8) & 255u) << 1);
    const uint32_t o6 = base + (((w1 >> 16) & 255u) << 1);
    const uint32_t o7 = base + ((w1 >> 24) << 1);
    uint32_t r0, r1, r2, r3;
    asm volatile(
        "ds_read_u16 %0, %4\n\t"
        "ds_read_u16 %1, %6\n\t"
        "ds_read_u16 %2, %8\n\t"
        "ds_read_u16 %3, %10\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "ds_read_u16_d16_hi %0, %5\n\t"
        "ds_read_u16_d16_hi %1, %7\n\t"
        "ds_read_u16_d16_hi %2, %9\n\t"
        "ds_read_u16_d16_hi %3, %11\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
        : "v"(o0), "v"(o1), "v"(o2), "v"(o3),
          "v"(o4), "v"(o5), "v"(o6), "v"(o7)
        : "memory");
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
#else
    out[0] = (uint32_t)lut[w0 & 255u] | ((uint32_t)lut[(w0 >> 8) & 255u] << 16);
    out[1] = (uint32_t)lut[(w0 >> 16) & 255u] | ((uint32_t)lut[w0 >> 24] << 16);
    out[2] = (uint32_t)lut[w1 & 255u] | ((uint32_t)lut[(w1 >> 8) & 255u] << 16);
    out[3] = (uint32_t)lut[(w1 >> 16) & 255u] | ((uint32_t)lut[w1 >> 24] << 16);
#endif
}

/* Exact BF16-Q / E4M3-KV / BF16-P kernel for fp8_ds mqa_attn_sparse when heads <= 4.
 * Replaces 16-head software-emulated r2d::mma (75% wasted dummy heads + V^T LDS transpose)
 * with a zero-barrier KV loop: each of 4 waves owns contiguous 8-key chunks with coalesced
 * 32B slot loads prefetched ahead, processes 2 batches of 4 keys in flight (4x VMEM MLP,
 * 4x fewer online-softmax rescales), keeps power-of-2-normalized bit-exact FP16 Q in
 * registers, decodes E4M3 KV via a 512B sh_e4m3_h LUT, runs pure v_dot2c_f32_f16 on BOTH
 * QK and paired-key PV (no FP32 fallback branch), and rounds P*s_v to BF16 to match
 * reference numerics. Vector loads only (chain_scalar_audit). */
template <class CH>
__global__ __launch_bounds__(kThreads)
void mqa_sparse_h256_fp8_h4_kernel(Meta M) {
    if (CH::on) r2d_chain_wait_vec();
    (void)M;

    union __align__(16) MqaSh {
        float    o[2][4][kD];
        uint16_t e4m3_h[256];
        struct {
            float m[4][4];
            float l[4][4];
        } ml;
    };
    __shared__ MqaSh sh;
    uint16_t* const sh_e4m3_h = sh.e4m3_h;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int sl   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r    = (int)blockIdx.x;
    const int sp   = (int)blockIdx.y;
    const int grp  = lane >> 4;   /* 0: dims 0..127, 1: dims 128..255 */
    const int d0   = lane * 8;

    const uint8_t* kv;
    const int32_t* srow;
    long kv_p, kv_t, sl_c;
    int  heads, bs, max_slots, align_flags, k0, k1, splits;
    float sscale_h[4];
    float* part;
    uint32_t qh[4][4];
    {
        MetaKarg* mk = meta_karg();
        if (r >= mk->rows) {
            if (CH::on) r2d_chain_done();
            return;
        }
        heads = mk->heads;
        const int live = __builtin_amdgcn_readfirstlane(
            min(max(mqa_vldg_i32(mk->len + (long)r * mk->ln_s), 0), mk->max_sel));
        k0 = sp * mk->chunk;
        k1 = min(live, k0 + mk->chunk);
        align_flags = mk->align_flags;
        splits = mk->splits;
        part = mk->part;
        kv = mk->kv;
        kv_p = mk->kv_p;
        kv_t = mk->kv_t;
        srow = mk->slots + (long)r * mk->sl_r;
        sl_c = mk->sl_c;
        bs = mk->bs;
        max_slots = mk->max_slots;
        const float sscale = mk->sscale;

        if (k1 <= k0) {
            if (part) {
                if (sl < heads) {
                    float* pp = part + (((long)r * heads + sl) * splits + sp) * kPart;
                    if (align_flags & 4) {
                        *(g_f32x4)(pp + d0)     = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                        *(g_f32x4)(pp + d0 + 4) = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                        if (lane == 0) *(g_f32x2)(pp + kD) = (v2f){ -__builtin_inff(), 0.0f };
                    } else {
#pragma unroll
                        for (int d = 0; d < 8; ++d) pp[d0 + d] = 0.0f;
                        if (lane == 0) { pp[kD] = -__builtin_inff(); pp[kD + 1] = 0.0f; }
                    }
                }
            } else if (sl < heads) {
                uint16_t* op = mk->out + (long)r * mk->o_r + (long)sl * mk->o_h;
                if (align_flags & 2) {
                    *(g_u32x4)(op + d0) = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                } else {
#pragma unroll
                    for (int d = 0; d < 8; ++d) op[d0 + d] = 0u;
                }
                if (mk->oq) {
                    float z0[4] = { 0.f, 0.f, 0.f, 0.f };
                    float z1[4] = { 0.f, 0.f, 0.f, 0.f };
                    emit_had_i8g_head(z0, z1, lane, sl, mk->oq + (long)r * mk->oq_r,
                                      mk->os + (long)r * mk->os_r, mk->oq_g);
                }
            }
            if (CH::on) r2d_chain_done();
            return;
        }

        const uint16_t* q_row = mk->q + (long)r * mk->q_r;
        const long q_h = mk->q_h;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < heads) {
                const uint16_t* qp = q_row + (long)h * q_h + d0;
                uint32_t qw[4];
                if (align_flags & 1) {
                    const r2d_u32x4 qv = *(g_cu32x4)qp;
                    qw[0] = qv[0]; qw[1] = qv[1]; qw[2] = qv[2]; qw[3] = qv[3];
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        qw[i] = (uint32_t)qp[2 * i] | ((uint32_t)qp[2 * i + 1] << 16);
                }
                float qtmp[8];
                float qmax_l = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qtmp[2 * i + 0] = bf16w_lo(qw[i]);
                    qtmp[2 * i + 1] = bf16w_hi(qw[i]);
                    qmax_l = fmaxf(qmax_l, fmaxf(fabsf(qtmp[2 * i + 0]), fabsf(qtmp[2 * i + 1])));
                }
                const float qmax = r2d_wave_max(qmax_l);
                const uint32_t mu = __float_as_uint(qmax);
                const int mexp = (int)((mu >> 23) & 0xFFu) - 127;
                float qsc = 1.0f;
                float qi = 1.0f;
                if (mexp != -127 && mexp != 128) {
                    const int sh = max(-120, min(120, -mexp));
                    qsc = __uint_as_float((uint32_t)(127 + sh) << 23);
                    qi = __uint_as_float((uint32_t)(127 - sh) << 23);
                }
                sscale_h[h] = mqa_rfl_f32(sscale * qi);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const mqa_f16x2 pq = (mqa_f16x2)__builtin_amdgcn_cvt_pkrtz(
                        qtmp[2 * i + 0] * qsc, qtmp[2 * i + 1] * qsc);
                    qh[h][i] = __builtin_bit_cast(uint32_t, pq);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) qh[h][i] = 0u;
                sscale_h[h] = sscale;
            }
        }
        sh_e4m3_h[tid]       = mqa_e4m3_to_f16((uint32_t)tid);
        sh_e4m3_h[tid + 128] = mqa_e4m3_to_f16((uint32_t)(tid + 128));
        lds_barrier();
    }

    float m_h[4], l_h[4], o_h[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        m_h[h] = -__builtin_inff();
        l_h[h] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) o_h[h][d] = 0.0f;
    }

    const bool flat32 = (align_flags & 32) != 0;
    const bool sl_contig = (align_flags & 16) != 0;
    const uint32_t kv_t32 = (uint32_t)kv_t;
    const uint32_t max_sl32 = (uint32_t)max_slots;
    const int k_wave0 = k0 + sl * 8;
    const int n_chunks = (k_wave0 < k1) ? (int)(((long)(k1 - k_wave0) + 31L) >> 5) : 0;

    auto fetch_slots8 = [&](int k_base) -> int32_t {
        if (lane < 8) {
            const int k = k_base + lane;
            if (k < k1)
                return sl_contig ? *(g_ci32)(srow + k) : mqa_vldg_i32(srow + (long)k * sl_c);
        }
        return -1;
    };

    if (n_chunks > 0) {
        int32_t sl_cur = fetch_slots8(k_wave0);
        for (int it = 0; it < n_chunks; ++it) {
            const int k_base_nxt = k_wave0 + (it + 1) * 32;
            const int32_t sl_nxt = (it + 1 < n_chunks) ? fetch_slots8(k_base_nxt) : -1;

#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                u32x2_t k8[4], v8[4];
                float sck[4], scv[4];
                uint32_t ok_mask = 0u;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int32_t sv = __builtin_amdgcn_readlane(sl_cur, half * 4 + b);
                    const uint8_t* rp = nullptr;
                    bool ok = false;
                    if (flat32) {
                        const uint32_t su = (uint32_t)sv;
                        ok = (su < max_sl32);
                        if (ok) rp = kv + (size_t)(su * kv_t32);
                    } else {
                        rp = slot_to_row(kv, kv_p, kv_t, bs, max_slots, align_flags, sv);
                        ok = (rp != nullptr);
                    }
                    if (ok) {
                        ok_mask |= (1u << b);
                        k8[b]  = *(const __attribute__((address_space(1))) u32x2_t*)(rp + d0);
                        v8[b]  = *(const __attribute__((address_space(1))) u32x2_t*)(rp + kD + d0);
                        sck[b] = *(const __attribute__((address_space(1))) float*)(rp + 2 * kD + 4 * grp);
                        scv[b] = *(const __attribute__((address_space(1))) float*)(rp + 2 * kD + 8 + 4 * grp);
                    } else {
                        k8[b] = (u32x2_t){ 0u, 0u };
                        v8[b] = (u32x2_t){ 0u, 0u };
                        sck[b] = 0.0f;
                        scv[b] = 0.0f;
                    }
                }
                if (ok_mask == 0u) continue;

                float scores[4][4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if ((ok_mask >> b) & 1u) {
                        uint32_t kh[4];
                        mqa_lut_4pairs_d16(sh_e4m3_h, k8[b][0], k8[b][1], kh);
                        const float sckb = sck[b];
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            if (h < heads) {
                                float dot = mqa_fdot2(0.0f, qh[h][0], kh[0]);
                                dot = mqa_fdot2(dot, qh[h][1], kh[1]);
                                dot = mqa_fdot2(dot, qh[h][2], kh[2]);
                                dot = mqa_fdot2(dot, qh[h][3], kh[3]);
                                scores[h][b] = mqa_rfl_f32(r2d_wave_sum(dot * (sckb * sscale_h[h])));
                            } else {
                                scores[h][b] = -__builtin_inff();
                            }
                        }
                    } else {
#pragma unroll
                        for (int h = 0; h < 4; ++h) scores[h][b] = -__builtin_inff();
                    }
                }

#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    if (h >= heads) continue;
                    const float m4 = max4_f32(scores[h]);
                    if (m4 > m_h[h]) {
                        const float corr = (m_h[h] == -__builtin_inff()) ? 0.0f : ex2(m_h[h] - m4);
                        l_h[h] = mqa_rfl_f32(l_h[h] * corr);
                        m_h[h] = mqa_rfl_f32(m4);
#pragma unroll
                        for (int d = 0; d < 8; ++d) o_h[h][d] *= corr;
                    }
                }

                float lp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int b0 = 2 * p, b1 = 2 * p + 1;
                    const bool ok0 = ((ok_mask >> b0) & 1u) != 0u;
                    const bool ok1 = ((ok_mask >> b1) & 1u) != 0u;
                    if (!(ok0 || ok1)) continue;
                    uint32_t vh0[4] = { 0u, 0u, 0u, 0u };
                    uint32_t vh1[4] = { 0u, 0u, 0u, 0u };
                    if (ok0) mqa_lut_4pairs_d16(sh_e4m3_h, v8[b0][0], v8[b0][1], vh0);
                    if (ok1) mqa_lut_4pairs_d16(sh_e4m3_h, v8[b1][0], v8[b1][1], vh1);
                    uint32_t vp_ev[4], vp_od[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        vp_ev[i] = mqa_perm(vh1[i], vh0[i], 0x05040100u);
                        vp_od[i] = mqa_perm(vh1[i], vh0[i], 0x07060302u);
                    }
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        if (h >= heads) continue;
                        const float mh = m_h[h];
                        const float w0 = ok0 ? ex2(scores[h][b0] - mh) : 0.0f;
                        const float w1 = ok1 ? ex2(scores[h][b1] - mh) : 0.0f;
                        lp[h] = mqa_rfl_f32(lp[h] + (w0 + w1));
                        const float p0 = ok0 ? mqa_bf16_round_f32(w0 * scv[b0]) : 0.0f;
                        const float p1 = ok1 ? mqa_bf16_round_f32(w1 * scv[b1]) : 0.0f;
                        const uint32_t pp = __builtin_bit_cast(
                            uint32_t, (mqa_f16x2)__builtin_amdgcn_cvt_pkrtz(p0, p1));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            o_h[h][2 * i + 0] = mqa_fdot2(o_h[h][2 * i + 0], pp, vp_ev[i]);
                            o_h[h][2 * i + 1] = mqa_fdot2(o_h[h][2 * i + 1], pp, vp_od[i]);
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    if (h < heads) l_h[h] = mqa_rfl_f32(l_h[h] + lp[h]);
                }
            }
            sl_cur = sl_nxt;
        }
    }

    /* LDS-union 4-wave merge (8,192 B total -> allows up to 8 WGs/CU in LDS):
     * 1) Wait for all waves to finish reading sh_e4m3_h, write sh.ml, sync, read into VGPRs.
     * 2) Reduce 2 heads at a time using sh.o[2][4][kD] with identical FP32 op order. */
    lds_barrier();
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < heads) {
                sh.ml.m[h][sl] = m_h[h];
                sh.ml.l[h][sl] = l_h[h];
            }
        }
    }
    lds_barrier();

    float mx = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, l_tot = 0.0f;
    if (sl < heads) {
        const float m0 = sh.ml.m[sl][0], m1 = sh.ml.m[sl][1];
        const float m2 = sh.ml.m[sl][2], m3 = sh.ml.m[sl][3];
        mx = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        w0 = (m0 != -__builtin_inff()) ? ex2(m0 - mx) : 0.0f;
        w1 = (m1 != -__builtin_inff()) ? ex2(m1 - mx) : 0.0f;
        w2 = (m2 != -__builtin_inff()) ? ex2(m2 - mx) : 0.0f;
        w3 = (m3 != -__builtin_inff()) ? ex2(m3 - mx) : 0.0f;
        l_tot = sh.ml.l[sl][0] * w0 + sh.ml.l[sl][1] * w1 +
                sh.ml.l[sl][2] * w2 + sh.ml.l[sl][3] * w3;
    }

    MetaKarg* mk = meta_karg();
    int8_t* const oq = mk->oq;
    const int oq_g = mk->oq_g;
    int8_t* const oq_row = oq ? (oq + (long)r * mk->oq_r) : nullptr;
    float*  const os_row = oq ? (mk->os + (long)r * mk->os_r) : nullptr;

    for (int h_base = 0; h_base < heads; h_base += 2) {
        lds_barrier();
#pragma unroll
        for (int hj = 0; hj < 2; ++hj) {
            const int h = h_base + hj;
            if (h < heads) {
                *(float4*)(&sh.o[hj][sl][d0])     = make_float4(o_h[h][0], o_h[h][1], o_h[h][2], o_h[h][3]);
                *(float4*)(&sh.o[hj][sl][d0 + 4]) = make_float4(o_h[h][4], o_h[h][5], o_h[h][6], o_h[h][7]);
            }
        }
        lds_barrier();

        const int hj = sl - h_base;
        if (hj >= 0 && hj < 2 && sl < heads) {
            float ot[8];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const float4 a = *(const float4*)(&sh.o[hj][0][d0 + 4 * q]);
                const float4 b = *(const float4*)(&sh.o[hj][1][d0 + 4 * q]);
                const float4 c = *(const float4*)(&sh.o[hj][2][d0 + 4 * q]);
                const float4 d = *(const float4*)(&sh.o[hj][3][d0 + 4 * q]);
                ot[4 * q + 0] = a.x * w0 + b.x * w1 + c.x * w2 + d.x * w3;
                ot[4 * q + 1] = a.y * w0 + b.y * w1 + c.y * w2 + d.y * w3;
                ot[4 * q + 2] = a.z * w0 + b.z * w1 + c.z * w2 + d.z * w3;
                ot[4 * q + 3] = a.w * w0 + b.w * w1 + c.w * w2 + d.w * w3;
            }

            if (part) {
                float* pp = part + (((long)r * heads + sl) * splits + sp) * kPart;
                if (align_flags & 4) {
                    *(g_f32x4)(pp + d0)     = (v4f_t){ ot[0], ot[1], ot[2], ot[3] };
                    *(g_f32x4)(pp + d0 + 4) = (v4f_t){ ot[4], ot[5], ot[6], ot[7] };
                    if (lane == 0) *(g_f32x2)(pp + kD) = (v2f){ mx, l_tot };
                } else {
#pragma unroll
                    for (int d = 0; d < 8; ++d) pp[d0 + d] = ot[d];
                    if (lane == 0) { pp[kD] = mx; pp[kD + 1] = l_tot; }
                }
            } else {
                const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                r2d_u32x4 pk;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    pk[i] = bf16x2_rne(ot[2 * i] * inv, ot[2 * i + 1] * inv);
                uint16_t* op = mk->out + (long)r * mk->o_r + (long)sl * mk->o_h;
                if (align_flags & 2) {
                    *(g_u32x4)(op + d0) = pk;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        op[d0 + 2 * i + 0] = (uint16_t)(pk[i] & 0xFFFFu);
                        op[d0 + 2 * i + 1] = (uint16_t)(pk[i] >> 16);
                    }
                }
                if (oq) {
                    float bf[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        bf[2 * i + 0] = bf16w_lo(pk[i]);
                        bf[2 * i + 1] = bf16w_hi(pk[i]);
                    }
                    *(float4*)(&sh.o[hj][0][d0])     = make_float4(bf[0], bf[1], bf[2], bf[3]);
                    *(float4*)(&sh.o[hj][0][d0 + 4]) = make_float4(bf[4], bf[5], bf[6], bf[7]);
                }
            }
        }
        if (!part && oq) {
            lds_barrier();
            if (hj >= 0 && hj < 2 && sl < heads) {
                const float4 a = *(const float4*)(&sh.o[hj][0][lane * 4]);
                const float4 b = *(const float4*)(&sh.o[hj][0][128 + lane * 4]);
                float v0[4] = { a.x, a.y, a.z, a.w };
                float v1[4] = { b.x, b.y, b.z, b.w };
                emit_had_i8g_head(v0, v1, lane, sl, oq_row, os_row, oq_g);
            }
        }
    }
    if (CH::on) r2d_chain_done();
}

/* Exact FP32-Q / BF16-KV / FP32-P kernel for bf16 mqa_attn_sparse when heads <= 4.
 * Mirrors mqa_sparse_h256_fp8_h4_kernel's zero-barrier 4-wave KV loop (8 keys/wave,
 * 2 batches of 4 keys in flight with coalesced 32B slot prefetch and single-barrier
 * 4-wave LDS merge) without the E4M3 LUT or scale loads. Vector loads only. */
template <class CH>
__global__ __launch_bounds__(kThreads)
void mqa_sparse_h256_bf16_h4_kernel(Meta M) {
    if (CH::on) r2d_chain_wait_vec();
    (void)M;

    __shared__ __align__(16) float sh_o[4][4][kD];
    __shared__ __align__(16) float sh_m[4][4];
    __shared__ __align__(16) float sh_l[4][4];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int sl   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r    = (int)blockIdx.x;
    const int sp   = (int)blockIdx.y;
    const int d0   = lane * 8;

    const uint8_t* kv;
    const int32_t* srow;
    long kv_p, kv_t, sl_c;
    int  heads, bs, max_slots, align_flags, k0, k1, splits;
    float sscale;
    float* part;
    float qf[4][8];
    {
        MetaKarg* mk = meta_karg();
        if (r >= mk->rows) {
            if (CH::on) r2d_chain_done();
            return;
        }
        heads = mk->heads;
        const int live = __builtin_amdgcn_readfirstlane(
            min(max(mqa_vldg_i32(mk->len + (long)r * mk->ln_s), 0), mk->max_sel));
        k0 = sp * mk->chunk;
        k1 = min(live, k0 + mk->chunk);
        align_flags = mk->align_flags;
        splits = mk->splits;
        part = mk->part;
        kv = mk->kv;
        kv_p = mk->kv_p;
        kv_t = mk->kv_t;
        srow = mk->slots + (long)r * mk->sl_r;
        sl_c = mk->sl_c;
        bs = mk->bs;
        max_slots = mk->max_slots;
        sscale = mk->sscale;

        if (k1 <= k0) {
            if (part) {
                if (sl < heads) {
                    float* pp = part + (((long)r * heads + sl) * splits + sp) * kPart;
                    if (align_flags & 4) {
                        *(g_f32x4)(pp + d0)     = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                        *(g_f32x4)(pp + d0 + 4) = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                        if (lane == 0) *(g_f32x2)(pp + kD) = (v2f){ -__builtin_inff(), 0.0f };
                    } else {
#pragma unroll
                        for (int d = 0; d < 8; ++d) pp[d0 + d] = 0.0f;
                        if (lane == 0) { pp[kD] = -__builtin_inff(); pp[kD + 1] = 0.0f; }
                    }
                }
            } else if (sl < heads) {
                uint16_t* op = mk->out + (long)r * mk->o_r + (long)sl * mk->o_h;
                if (align_flags & 2) {
                    *(g_u32x4)(op + d0) = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                } else {
#pragma unroll
                    for (int d = 0; d < 8; ++d) op[d0 + d] = 0u;
                }
                if (mk->oq) {
                    float z0[4] = { 0.f, 0.f, 0.f, 0.f };
                    float z1[4] = { 0.f, 0.f, 0.f, 0.f };
                    emit_had_i8g_head(z0, z1, lane, sl, mk->oq + (long)r * mk->oq_r,
                                      mk->os + (long)r * mk->os_r, mk->oq_g);
                }
            }
            if (CH::on) r2d_chain_done();
            return;
        }

        const uint16_t* q_row = mk->q + (long)r * mk->q_r;
        const long q_h = mk->q_h;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < heads) {
                const uint16_t* qp = q_row + (long)h * q_h + d0;
                uint32_t qw[4];
                if (align_flags & 1) {
                    const r2d_u32x4 qv = *(g_cu32x4)qp;
                    qw[0] = qv[0]; qw[1] = qv[1]; qw[2] = qv[2]; qw[3] = qv[3];
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        qw[i] = (uint32_t)qp[2 * i] | ((uint32_t)qp[2 * i + 1] << 16);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qf[h][2 * i + 0] = bf16w_lo(qw[i]) * sscale;
                    qf[h][2 * i + 1] = bf16w_hi(qw[i]) * sscale;
                }
            } else {
#pragma unroll
                for (int d = 0; d < 8; ++d) qf[h][d] = 0.0f;
            }
        }
    }

    float m_h[4], l_h[4], o_h[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        m_h[h] = -__builtin_inff();
        l_h[h] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) o_h[h][d] = 0.0f;
    }

    const bool flat32 = (align_flags & 32) != 0;
    const bool sl_contig = (align_flags & 16) != 0;
    const uint32_t kv_t32 = (uint32_t)kv_t;
    const uint32_t max_sl32 = (uint32_t)max_slots;
    const int k_wave0 = k0 + sl * 8;
    const int n_chunks = (k_wave0 < k1) ? (int)(((long)(k1 - k_wave0) + 31L) >> 5) : 0;

    auto fetch_slots8 = [&](int k_base) -> int32_t {
        if (lane < 8) {
            const int k = k_base + lane;
            if (k < k1)
                return sl_contig ? *(g_ci32)(srow + k) : mqa_vldg_i32(srow + (long)k * sl_c);
        }
        return -1;
    };

    if (n_chunks > 0) {
        int32_t sl_cur = fetch_slots8(k_wave0);
        for (int it = 0; it < n_chunks; ++it) {
            const int k_base_nxt = k_wave0 + (it + 1) * 32;
            const int32_t sl_nxt = (it + 1 < n_chunks) ? fetch_slots8(k_base_nxt) : -1;

#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                r2d_u32x4 k8[4], v8[4];
                uint32_t ok_mask = 0u;
                const uint8_t* rp[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int32_t sv = __builtin_amdgcn_readlane(sl_cur, half * 4 + b);
                    rp[b] = nullptr;
                    bool ok = false;
                    if (flat32) {
                        const uint32_t su = (uint32_t)sv;
                        ok = (su < max_sl32);
                        if (ok) rp[b] = kv + (size_t)(su * kv_t32);
                    } else {
                        rp[b] = slot_to_row(kv, kv_p, kv_t, bs, max_slots, align_flags, sv);
                        ok = (rp[b] != nullptr);
                    }
                    if (ok) ok_mask |= (1u << b);
                }
                if (ok_mask == 0u) continue;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if ((ok_mask >> b) & 1u) k8[b] = *(g_cu32x4)(rp[b] + d0 * 2);
                    else                     k8[b] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if ((ok_mask >> b) & 1u) v8[b] = *(g_cu32x4)(rp[b] + kD * 2 + d0 * 2);
                    else                     v8[b] = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                }

                float scores[4][4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if ((ok_mask >> b) & 1u) {
                        float kf[8];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            kf[2 * i + 0] = bf16w_lo(k8[b][i]);
                            kf[2 * i + 1] = bf16w_hi(k8[b][i]);
                        }
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            if (h < heads) {
                                float dot = 0.0f;
#pragma unroll
                                for (int d = 0; d < 8; ++d)
                                    dot = __builtin_fmaf(qf[h][d], kf[d], dot);
                                scores[h][b] = r2d_wave_sum(dot);
                            } else {
                                scores[h][b] = -__builtin_inff();
                            }
                        }
                    } else {
#pragma unroll
                        for (int h = 0; h < 4; ++h) scores[h][b] = -__builtin_inff();
                    }
                }

                float w_hb[4][4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    if (h >= heads) continue;
                    const float m4 = max4_f32(scores[h]);
                    if (m4 > m_h[h]) {
                        const float corr = (m_h[h] == -__builtin_inff()) ? 0.0f : ex2(m_h[h] - m4);
                        l_h[h] *= corr;
                        m_h[h] = m4;
#pragma unroll
                        for (int d = 0; d < 8; ++d) o_h[h][d] *= corr;
                    }
                    const float mh = m_h[h];
                    float lp = 0.0f;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const bool ok = ((ok_mask >> b) & 1u) != 0u;
                        const float wb = ok ? ex2(scores[h][b] - mh) : 0.0f;
                        w_hb[h][b] = wb;
                        lp += wb;
                    }
                    l_h[h] += lp;
                }

#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if ((ok_mask >> b) & 1u) {
                        float vf[8];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            vf[2 * i + 0] = bf16w_lo(v8[b][i]);
                            vf[2 * i + 1] = bf16w_hi(v8[b][i]);
                        }
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            if (h < heads) {
                                /* Round numerator weight to bf16 to match mqa_sparse_h256_bf16_body
                                 * and fp8_h4 (denominator lp remains unrounded f32). */
                                const float wb = mqa_bf16_round_f32(w_hb[h][b]);
#pragma unroll
                                for (int d = 0; d < 8; ++d)
                                    o_h[h][d] = __builtin_fmaf(wb, vf[d], o_h[h][d]);
                            }
                        }
                    }
                }
            }
            sl_cur = sl_nxt;
        }
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h < heads) {
            *(float4*)(&sh_o[h][sl][d0])     = make_float4(o_h[h][0], o_h[h][1], o_h[h][2], o_h[h][3]);
            *(float4*)(&sh_o[h][sl][d0 + 4]) = make_float4(o_h[h][4], o_h[h][5], o_h[h][6], o_h[h][7]);
            if (lane == 0) { sh_m[h][sl] = m_h[h]; sh_l[h][sl] = l_h[h]; }
        }
    }
    lds_barrier();

    MetaKarg* mk = meta_karg();
    int8_t* const oq = mk->oq;
    const int oq_g = mk->oq_g;
    int8_t* const oq_row = oq ? (oq + (long)r * mk->oq_r) : nullptr;
    float*  const os_row = oq ? (mk->os + (long)r * mk->os_r) : nullptr;

    if (sl < heads) {
        const float m0 = sh_m[sl][0], m1 = sh_m[sl][1], m2 = sh_m[sl][2], m3 = sh_m[sl][3];
        const float mx = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        const float w0 = (m0 != -__builtin_inff()) ? ex2(m0 - mx) : 0.0f;
        const float w1 = (m1 != -__builtin_inff()) ? ex2(m1 - mx) : 0.0f;
        const float w2 = (m2 != -__builtin_inff()) ? ex2(m2 - mx) : 0.0f;
        const float w3 = (m3 != -__builtin_inff()) ? ex2(m3 - mx) : 0.0f;
        const float l_tot = sh_l[sl][0] * w0 + sh_l[sl][1] * w1 + sh_l[sl][2] * w2 + sh_l[sl][3] * w3;

        float ot[8];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float4 a = *(const float4*)(&sh_o[sl][0][d0 + 4 * q]);
            const float4 b = *(const float4*)(&sh_o[sl][1][d0 + 4 * q]);
            const float4 c = *(const float4*)(&sh_o[sl][2][d0 + 4 * q]);
            const float4 d = *(const float4*)(&sh_o[sl][3][d0 + 4 * q]);
            ot[4 * q + 0] = a.x * w0 + b.x * w1 + c.x * w2 + d.x * w3;
            ot[4 * q + 1] = a.y * w0 + b.y * w1 + c.y * w2 + d.y * w3;
            ot[4 * q + 2] = a.z * w0 + b.z * w1 + c.z * w2 + d.z * w3;
            ot[4 * q + 3] = a.w * w0 + b.w * w1 + c.w * w2 + d.w * w3;
        }

        if (part) {
            float* pp = part + (((long)r * heads + sl) * splits + sp) * kPart;
            if (align_flags & 4) {
                *(g_f32x4)(pp + d0)     = (v4f_t){ ot[0], ot[1], ot[2], ot[3] };
                *(g_f32x4)(pp + d0 + 4) = (v4f_t){ ot[4], ot[5], ot[6], ot[7] };
                if (lane == 0) *(g_f32x2)(pp + kD) = (v2f){ mx, l_tot };
            } else {
#pragma unroll
                for (int d = 0; d < 8; ++d) pp[d0 + d] = ot[d];
                if (lane == 0) { pp[kD] = mx; pp[kD + 1] = l_tot; }
            }
        } else {
            const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            r2d_u32x4 pk;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                pk[i] = bf16x2_rne(ot[2 * i] * inv, ot[2 * i + 1] * inv);
            uint16_t* op = mk->out + (long)r * mk->o_r + (long)sl * mk->o_h;
            if (align_flags & 2) {
                *(g_u32x4)(op + d0) = pk;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    op[d0 + 2 * i + 0] = (uint16_t)(pk[i] & 0xFFFFu);
                    op[d0 + 2 * i + 1] = (uint16_t)(pk[i] >> 16);
                }
            }
            if (oq) {
                float bf[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bf[2 * i + 0] = bf16w_lo(pk[i]);
                    bf[2 * i + 1] = bf16w_hi(pk[i]);
                }
                *(float4*)(&sh_o[sl][0][d0])     = make_float4(bf[0], bf[1], bf[2], bf[3]);
                *(float4*)(&sh_o[sl][0][d0 + 4]) = make_float4(bf[4], bf[5], bf[6], bf[7]);
            }
        }
    }
    if (!part && oq) {
        lds_barrier();
        if (sl < heads) {
            const float4 a = *(const float4*)(&sh_o[sl][0][lane * 4]);
            const float4 b = *(const float4*)(&sh_o[sl][0][128 + lane * 4]);
            float v0[4] = { a.x, a.y, a.z, a.w };
            float v1[4] = { b.x, b.y, b.z, b.w };
            emit_had_i8g_head(v0, v1, lane, sl, oq_row, os_row, oq_g);
        }
    }
    if (CH::on) r2d_chain_done();
}

/* Rotated low-bit KV (i4r: 260 B/tok, i6r: 388 B/tok, abi/rad_kv_i4r.h) kernel for mqa_attn_sparse
 * at head_dim=256 over arbitrary heads 1..64 via gridDim.z = ceil(heads / 4) (covering Nano and
 * Flash across TP1/2/4/8). Zero-barrier 4-wave KV loop with 4-key VMEM MLP, in-wave WHT-256 on Q
 * and O (zero LDS/scalar loads), exact unscaled FP16 K midrise decode + rq_x8_to_f16x4w_mr V
 * decode, v_dot2c_f32_f16 QK & paired-key PV, and split-K merge inverse WHT-256.
 * Adapted from bernardolsp/rx-9070-xt-local-ai (MIT-0 OR Apache-2.0) and Pearcenator/RadianceTP4-Lab#53. */
template <int BITS, class CH>
__global__ __launch_bounds__(kThreads)
void mqa_sparse_h256_i4r_kernel(Meta M) {
    static_assert(BITS == 4 || BITS == 6, "i4r / i6r code widths");
    if (CH::on) r2d_chain_wait_vec();
    (void)M;

    union __align__(16) MqaI4rSh {
        float o[4][4][kD];
        struct {
            float m[4][4];
            float l[4][4];
        } ml;
    };
    __shared__ MqaI4rSh sh;

    constexpr int kScaleOff = (BITS == 6) ? 384 : 256;
    const int tid       = (int)threadIdx.x;
    const int lane      = tid & 31;
    const int sl        = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r         = (int)blockIdx.x;
    const int sp        = (int)blockIdx.y;
    const int head_base = (int)blockIdx.z * 4;
    const int d0        = lane * 8;

    const uint8_t* kv;
    const int32_t* srow;
    long kv_p, kv_t, sl_c;
    int  heads, h_cnt, bs, max_slots, align_flags, k0, k1, splits;
    float sscale_h[4];
    float* part;
    uint32_t qh[4][4];
    {
        MetaKarg* mk = meta_karg();
        if (r >= mk->rows) {
            if (CH::on) r2d_chain_done();
            return;
        }
        heads = mk->heads;
        h_cnt = min(4, heads - head_base);
        const int live = __builtin_amdgcn_readfirstlane(
            min(max(mqa_vldg_i32(mk->len + (long)r * mk->ln_s), 0), mk->max_sel));
        k0 = sp * mk->chunk;
        k1 = min(live, k0 + mk->chunk);
        align_flags = mk->align_flags;
        splits = mk->splits;
        part = mk->part;
        kv = mk->kv;
        kv_p = mk->kv_p;
        kv_t = mk->kv_t;
        srow = mk->slots + (long)r * mk->sl_r;
        sl_c = mk->sl_c;
        bs = mk->bs;
        max_slots = mk->max_slots;
        const float sscale = mk->sscale;
        const int rot = mk->rot;

        if (k1 <= k0) {
            const int ghead = head_base + sl;
            if (part) {
                if (sl < h_cnt) {
                    float* pp = part + (((long)r * heads + ghead) * splits + sp) * kPart;
                    if (align_flags & 4) {
                        *(g_f32x4)(pp + d0)     = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                        *(g_f32x4)(pp + d0 + 4) = (v4f_t){ 0.0f, 0.0f, 0.0f, 0.0f };
                        if (lane == 0) *(g_f32x2)(pp + kD) = (v2f){ -__builtin_inff(), 0.0f };
                    } else {
#pragma unroll
                        for (int d = 0; d < 8; ++d) pp[d0 + d] = 0.0f;
                        if (lane == 0) { pp[kD] = -__builtin_inff(); pp[kD + 1] = 0.0f; }
                    }
                }
            } else if (sl < h_cnt) {
                uint16_t* op = mk->out + (long)r * mk->o_r + (long)ghead * mk->o_h;
                if (align_flags & 2) {
                    *(g_u32x4)(op + d0) = (r2d_u32x4){ 0u, 0u, 0u, 0u };
                } else {
#pragma unroll
                    for (int d = 0; d < 8; ++d) op[d0 + d] = 0u;
                }
                if (mk->oq) {
                    float z0[4] = { 0.f, 0.f, 0.f, 0.f };
                    float z1[4] = { 0.f, 0.f, 0.f, 0.f };
                    emit_had_i8g_head(z0, z1, lane, ghead, mk->oq + (long)r * mk->oq_r,
                                      mk->os + (long)r * mk->os_r, mk->oq_g);
                }
            }
            if (CH::on) r2d_chain_done();
            return;
        }

        const uint16_t* q_row = mk->q + (long)r * mk->q_r;
        const long q_h = mk->q_h;
#pragma unroll
        for (int lh = 0; lh < 4; ++lh) {
            if (lh < h_cnt) {
                const uint16_t* qp = q_row + (long)(head_base + lh) * q_h + d0;
                uint32_t qw[4];
                if (align_flags & 1) {
                    const r2d_u32x4 qv = *(g_cu32x4)qp;
                    qw[0] = qv[0]; qw[1] = qv[1]; qw[2] = qv[2]; qw[3] = qv[3];
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        qw[i] = (uint32_t)qp[2 * i] | ((uint32_t)qp[2 * i + 1] << 16);
                }
                float qtmp[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qtmp[2 * i + 0] = bf16w_lo(qw[i]);
                    qtmp[2 * i + 1] = bf16w_hi(qw[i]);
                }
                if (rot & RAD_KV_I4R_ROT_K) mqa_rot_wave256(qtmp, lane);
                float qmax_l = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) qmax_l = fmaxf(qmax_l, fabsf(qtmp[i]));
                const float qmax = r2d_wave_max(qmax_l);
                const uint32_t mu = __float_as_uint(qmax);
                const int mexp = (int)((mu >> 23) & 0xFFu) - 127;
                float qsc = 1.0f;
                float qi = 1.0f;
                if (mexp != -127 && mexp != 128) {
                    const int sh_e = max(-120, min(120, -mexp));
                    qsc = __uint_as_float((uint32_t)(127 + sh_e) << 23);
                    qi  = __uint_as_float((uint32_t)(127 - sh_e) << 23);
                }
                sscale_h[lh] = sscale * qi;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const mqa_f16x2 pq = { (_Float16)(qtmp[2 * i + 0] * qsc),
                                           (_Float16)(qtmp[2 * i + 1] * qsc) };
                    qh[lh][i] = __builtin_bit_cast(uint32_t, pq);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) qh[lh][i] = 0u;
                sscale_h[lh] = sscale;
            }
        }
    }

    float m_h[4], l_h[4], o_h[4][8];
#pragma unroll
    for (int lh = 0; lh < 4; ++lh) {
        m_h[lh] = -__builtin_inff();
        l_h[lh] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) o_h[lh][d] = 0.0f;
    }

    const bool flat32 = (align_flags & 32) != 0;
    const bool sl_contig = (align_flags & 16) != 0;
    const uint32_t kv_t32 = (uint32_t)kv_t;
    const uint32_t max_sl32 = (uint32_t)max_slots;
    const int k_wave0 = k0 + sl * 8;
    const int n_chunks = (k_wave0 < k1) ? (int)(((long)(k1 - k_wave0) + 31L) >> 5) : 0;

    auto fetch_slots8 = [&](int k_base) -> int32_t {
        if (lane < 8) {
            const int k = k_base + lane;
            if (k < k1)
                return sl_contig ? *(g_ci32)(srow + k) : mqa_vldg_i32(srow + (long)k * sl_c);
        }
        return -1;
    };

    if (n_chunks > 0) {
        int32_t sl_cur = fetch_slots8(k_wave0);
        for (int it = 0; it < n_chunks; ++it) {
            const int k_base_nxt = k_wave0 + (it + 1) * 32;
            const int32_t sl_nxt = (it + 1 < n_chunks) ? fetch_slots8(k_base_nxt) : -1;

#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                uint32_t klo[4], vlo[4], sckv[4];
                uint32_t khi[4], vhi[4];
                uint32_t ok_mask = 0u;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int32_t sv = __builtin_amdgcn_readlane(sl_cur, half * 4 + b);
                    const uint8_t* rp = nullptr;
                    bool ok = false;
                    if (flat32) {
                        const uint32_t su = (uint32_t)sv;
                        ok = (su < max_sl32);
                        if (ok) rp = kv + (size_t)(su * kv_t32);
                    } else {
                        rp = slot_to_row(kv, kv_p, kv_t, bs, max_slots, align_flags, sv);
                        ok = (rp != nullptr);
                    }
                    if (ok) {
                        ok_mask |= (1u << b);
                        klo[b]  = *(g_cu32)(rp + (size_t)lane * 4);
                        vlo[b]  = *(g_cu32)(rp + 128 + (size_t)lane * 4);
                        if constexpr (BITS == 6) {
                            khi[b] = *(g_cu32)(rp + 256 + (size_t)(lane >> 1) * 4);
                            vhi[b] = *(g_cu32)(rp + 320 + (size_t)(lane >> 1) * 4);
                        } else {
                            khi[b] = 0u;
                            vhi[b] = 0u;
                        }
                        sckv[b] = mqa_vldg_u32(rp + kScaleOff);
                    } else {
                        klo[b] = 0u; vlo[b] = 0u; khi[b] = 0u; vhi[b] = 0u; sckv[b] = 0u;
                    }
                }
                if (ok_mask == 0u) continue;

                float scores[4][4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if ((ok_mask >> b) & 1u) {
                        uint32_t kh[4];
                        rq_x8_to_f16x4w_unit<BITS>(klo[b], khi[b], lane & 1, kh);
                        const float sckb =
                            (float)__builtin_bit_cast(_Float16, (uint16_t)(sckv[b] & 0xFFFFu));
#pragma unroll
                        for (int lh = 0; lh < 4; ++lh) {
                            if (lh < h_cnt) {
                                float dot = mqa_fdot2(0.0f, qh[lh][0], kh[0]);
                                dot = mqa_fdot2(dot, qh[lh][1], kh[1]);
                                dot = mqa_fdot2(dot, qh[lh][2], kh[2]);
                                dot = mqa_fdot2(dot, qh[lh][3], kh[3]);
                                scores[lh][b] = r2d_wave_sum(dot) * (sckb * sscale_h[lh]);
                            } else {
                                scores[lh][b] = -__builtin_inff();
                            }
                        }
                    } else {
#pragma unroll
                        for (int lh = 0; lh < 4; ++lh) scores[lh][b] = -__builtin_inff();
                    }
                }

                uint32_t pp[4][2];
#pragma unroll
                for (int lh = 0; lh < 4; ++lh) {
                    if (lh < h_cnt) {
                        const float m4 = max4_f32(scores[lh]);
                        if (m4 > m_h[lh]) {
                            const float corr =
                                (m_h[lh] == -__builtin_inff()) ? 0.0f : ex2(m_h[lh] - m4);
                            l_h[lh] *= corr;
                            m_h[lh] = m4;
#pragma unroll
                            for (int d = 0; d < 8; ++d) o_h[lh][d] *= corr;
                        }
                        const float mh = m_h[lh];
                        float lp = 0.0f;
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const bool ok0 = ((ok_mask >> (2 * p)) & 1u) != 0u;
                            const bool ok1 = ((ok_mask >> (2 * p + 1)) & 1u) != 0u;
                            const float w0 = (ok0 && mh != -__builtin_inff())
                                                 ? ex2(scores[lh][2 * p] - mh)
                                                 : 0.0f;
                            const float w1 = (ok1 && mh != -__builtin_inff())
                                                 ? ex2(scores[lh][2 * p + 1] - mh)
                                                 : 0.0f;
                            lp += w0 + w1;
                            const float p0 = ok0 ? mqa_bf16_round_f32(w0) : 0.0f;
                            const float p1 = ok1 ? mqa_bf16_round_f32(w1) : 0.0f;
                            pp[lh][p] = __builtin_bit_cast(
                                uint32_t, (mqa_f16x2)__builtin_amdgcn_cvt_pkrtz(p0, p1));
                        }
                        l_h[lh] += lp;
                    } else {
                        pp[lh][0] = 0u;
                        pp[lh][1] = 0u;
                    }
                }

#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int b0 = 2 * p, b1 = 2 * p + 1;
                    const bool ok0 = ((ok_mask >> b0) & 1u) != 0u;
                    const bool ok1 = ((ok_mask >> b1) & 1u) != 0u;
                    if (!ok0 && !ok1) continue;
                    uint32_t vh0[4] = { 0u, 0u, 0u, 0u };
                    uint32_t vh1[4] = { 0u, 0u, 0u, 0u };
                    if (ok0) {
                        const uint32_t vs2 = (sckv[b0] >> 16) | (sckv[b0] & 0xFFFF0000u);
                        rq_x8_to_f16x4w_mr<BITS>(vlo[b0], vhi[b0], lane & 1, vs2, vh0);
                    }
                    if (ok1) {
                        const uint32_t vs2 = (sckv[b1] >> 16) | (sckv[b1] & 0xFFFF0000u);
                        rq_x8_to_f16x4w_mr<BITS>(vlo[b1], vhi[b1], lane & 1, vs2, vh1);
                    }
                    uint32_t vp_ev[4], vp_od[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        vp_ev[i] = mqa_perm(vh1[i], vh0[i], 0x05040100u);
                        vp_od[i] = mqa_perm(vh1[i], vh0[i], 0x07060302u);
                    }
#pragma unroll
                    for (int lh = 0; lh < 4; ++lh) {
                        if (lh >= h_cnt) continue;
                        const uint32_t ppl = pp[lh][p];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            o_h[lh][2 * i + 0] = mqa_fdot2(o_h[lh][2 * i + 0], ppl, vp_ev[i]);
                            o_h[lh][2 * i + 1] = mqa_fdot2(o_h[lh][2 * i + 1], ppl, vp_od[i]);
                        }
                    }
                }
            }
            sl_cur = sl_nxt;
        }
    }

    /* LDS-union 4-wave merge (16,384 B total -> 4 WGs/CU). */
    if (lane == 0) {
#pragma unroll
        for (int lh = 0; lh < 4; ++lh) {
            if (lh < h_cnt) {
                sh.ml.m[lh][sl] = m_h[lh];
                sh.ml.l[lh][sl] = l_h[lh];
            }
        }
    }
    lds_barrier();

    float mx = 0.0f, w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, l_tot = 0.0f;
    if (sl < h_cnt) {
        const float m0 = sh.ml.m[sl][0], m1 = sh.ml.m[sl][1];
        const float m2 = sh.ml.m[sl][2], m3 = sh.ml.m[sl][3];
        mx = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        w0 = (m0 != -__builtin_inff()) ? ex2(m0 - mx) : 0.0f;
        w1 = (m1 != -__builtin_inff()) ? ex2(m1 - mx) : 0.0f;
        w2 = (m2 != -__builtin_inff()) ? ex2(m2 - mx) : 0.0f;
        w3 = (m3 != -__builtin_inff()) ? ex2(m3 - mx) : 0.0f;
        l_tot = sh.ml.l[sl][0] * w0 + sh.ml.l[sl][1] * w1 +
                sh.ml.l[sl][2] * w2 + sh.ml.l[sl][3] * w3;
    }
    lds_barrier();

#pragma unroll
    for (int lh = 0; lh < 4; ++lh) {
        if (lh < h_cnt) {
            *(float4*)(&sh.o[lh][sl][d0])     = make_float4(o_h[lh][0], o_h[lh][1], o_h[lh][2], o_h[lh][3]);
            *(float4*)(&sh.o[lh][sl][d0 + 4]) = make_float4(o_h[lh][4], o_h[lh][5], o_h[lh][6], o_h[lh][7]);
        }
    }
    lds_barrier();

    MetaKarg* mk = meta_karg();
    int8_t* const oq = mk->oq;
    const int oq_g = mk->oq_g;
    int8_t* const oq_row = oq ? (oq + (long)r * mk->oq_r) : nullptr;
    float*  const os_row = oq ? (mk->os + (long)r * mk->os_r) : nullptr;
    const int ghead = head_base + sl;

    if (sl < h_cnt) {
        float ot[8];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float4 a = *(const float4*)(&sh.o[sl][0][d0 + 4 * q]);
            const float4 b = *(const float4*)(&sh.o[sl][1][d0 + 4 * q]);
            const float4 c = *(const float4*)(&sh.o[sl][2][d0 + 4 * q]);
            const float4 d = *(const float4*)(&sh.o[sl][3][d0 + 4 * q]);
            ot[4 * q + 0] = a.x * w0 + b.x * w1 + c.x * w2 + d.x * w3;
            ot[4 * q + 1] = a.y * w0 + b.y * w1 + c.y * w2 + d.y * w3;
            ot[4 * q + 2] = a.z * w0 + b.z * w1 + c.z * w2 + d.z * w3;
            ot[4 * q + 3] = a.w * w0 + b.w * w1 + c.w * w2 + d.w * w3;
        }

        if (part) {
            float* pp_out = part + (((long)r * heads + ghead) * splits + sp) * kPart;
            if (align_flags & 4) {
                *(g_f32x4)(pp_out + d0)     = (v4f_t){ ot[0], ot[1], ot[2], ot[3] };
                *(g_f32x4)(pp_out + d0 + 4) = (v4f_t){ ot[4], ot[5], ot[6], ot[7] };
                if (lane == 0) *(g_f32x2)(pp_out + kD) = (v2f){ mx, l_tot };
            } else {
#pragma unroll
                for (int d = 0; d < 8; ++d) pp_out[d0 + d] = ot[d];
                if (lane == 0) { pp_out[kD] = mx; pp_out[kD + 1] = l_tot; }
            }
        } else {
            const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) ot[d] *= inv;
            if (l_tot > 0.0f && (mk->rot & RAD_KV_I4R_ROT_V)) mqa_unrot_wave256(ot, lane);
            r2d_u32x4 pk;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                pk[i] = bf16x2_rne(ot[2 * i], ot[2 * i + 1]);
            uint16_t* op = mk->out + (long)r * mk->o_r + (long)ghead * mk->o_h;
            if (align_flags & 2) {
                *(g_u32x4)(op + d0) = pk;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    op[d0 + 2 * i + 0] = (uint16_t)(pk[i] & 0xFFFFu);
                    op[d0 + 2 * i + 1] = (uint16_t)(pk[i] >> 16);
                }
            }
            if (oq) {
                float bf[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bf[2 * i + 0] = bf16w_lo(pk[i]);
                    bf[2 * i + 1] = bf16w_hi(pk[i]);
                }
                *(float4*)(&sh.o[sl][0][d0])     = make_float4(bf[0], bf[1], bf[2], bf[3]);
                *(float4*)(&sh.o[sl][0][d0 + 4]) = make_float4(bf[4], bf[5], bf[6], bf[7]);
            }
        }
    }
    if (!part && oq) {
        lds_barrier();
        if (sl < h_cnt) {
            const float4 a = *(const float4*)(&sh.o[sl][0][lane * 4]);
            const float4 b = *(const float4*)(&sh.o[sl][0][128 + lane * 4]);
            float v0[4] = { a.x, a.y, a.z, a.w };
            float v1[4] = { b.x, b.y, b.z, b.w };
            emit_had_i8g_head(v0, v1, lane, ghead, oq_row, os_row, oq_g);
        }
    }
    if (CH::on) r2d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kMergeThreads) void mqa_sparse_h256_merge(Meta M) {
    /* Every global read in mqa_sparse_h256_merge_body is lane-indexed (vector loads only). */
    if (CH::on) r2d_chain_wait_vec();
    mqa_sparse_h256_merge_body(M);
    if (CH::on) r2d_chain_done();
}

/* [M, heads, D] or packed [M, heads * D] bf16, unit innermost stride (libref parse_head_mat) */
bool head_mat(const RadTensor* t, long rows, long heads, long* rs, long* hs) {
    if (!t || t->dtype != RAD_BF16 || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != kD || t->stride[2] != 1 ||
            t->stride[1] < kD || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * kD || t->stride[1] != 1 || t->stride[0] < heads * kD) return false;
        *rs = (long)t->stride[0];
        *hs = kD;
        return true;
    }
    return false;
}

/* The chunk a split launch cuts a slot list of `max_sel` into: at most kMaxSplits chunks of a
 * multiple of 32 slots, at least kMinChunk. A function of the list's width alone. */
int split_chunk(long max_sel) {
    long c = (max_sel + kMaxSplits - 1) / kMaxSplits;
    c = (c + 31) / 32 * 32;
    return (int)std::max<long>(c, kMinChunk);
}

template <bool FP8, bool H8>
int emit_mqa_main(RadStream s, bool chain_main, dim3 grid, Meta m) {
    return chain_main
        ? R2D_EMIT(s, (mqa_sparse_h256_kernel<FP8, H8, r4dchain>),     grid, dim3(kThreads), 0, m)
        : R2D_EMIT(s, (mqa_sparse_h256_kernel<FP8, H8, R2dUnchained>), grid, dim3(kThreads), 0, m);
}

} /* namespace */

extern "C" int64_t r2d_rad_mqa_attn_sparse_h256_scratch(const RadArgs* a) {
    const long heads = (long)r2d_geti_or(a, "heads", 0);
    long rows = (long)r2d_geti_or(a, "M", 0);
    if (rows <= 0 && r2d_opt(a, 0)) rows = (long)r2d_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long parts = std::max<long>(std::min<long>(rows, kSplitRows) * kMaxSplits,
                                      std::min<long>(rows, kSplitRowsWide) * (kMaxSplits / kWideFactor));
    return (int64_t)parts * heads * kPart * 4;
}

extern "C" int r2d_rad_mqa_attn_sparse_h256(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r2d_opt(a, 0);
    const RadTensor* kv    = r2d_opt(a, 1);
    const RadTensor* slots = r2d_opt(a, 2);
    const RadTensor* len   = r2d_opt(a, 3);
    const RadTensor* out   = r2d_opt(a, 4);
    const RadTensor* oq    = r2d_opt(a, 5);
    const RadTensor* os    = r2d_opt(a, 6);
    if (!q || !kv || !slots || !len || !out) return R2D_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return R2D_NO(RAD_E_INVAL);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M     = std::min<long>(M_t, (long)r2d_geti_or(a, "M", M_t));
    const long heads = (long)r2d_geti_or(a, "heads", 0);
    const long D     = (long)r2d_geti_or(a, "head_dim", 0);
    const long bs    = (long)r2d_geti_or(a, "block_size", 0);
    const float scale = (float)r2d_getf(a, "scale", 0.0);
    const char* kvd  = r2d_gets(a, "kv_dtype");
    const char* dt   = r2d_gets(a, "dtype");

    bool fp8 = false;
    int rbits = 0;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_ds")) fp8 = true;
        else if (!std::strcmp(kvd, "i4r")) rbits = 4;
        else if (!std::strcmp(kvd, "i6r")) rbits = 6;
        else if (std::strcmp(kvd, "bf16")) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    if (dt && *dt && std::strcmp(dt, "bf16")) return R2D_NO(RAD_E_UNSUPPORTED);
    const uint32_t want_kv_dt =
        fp8 ? RAD_U8 : rbits == 4 ? RAD_I4R : rbits == 6 ? RAD_I6R : RAD_BF16;
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16 || kv->dtype != want_kv_dt ||
        slots->dtype != RAD_I32 || len->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    if (M < 1 || M > 65535 || heads < 1 || heads > 64 || D != kD || bs < 1) return R2D_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R2D_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, o_r = 0, o_h = 0, oq_r = 0, os_r = 0;
    int oq_g = 0;
    if (!head_mat(q, M, heads, &q_r, &q_h) || !head_mat(out, M, heads, &o_r, &o_h))
        return R2D_NO(RAD_E_SHAPE);
    if (oq) {
        if (oq->dtype != RAD_I8 || os->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
        const long qcols = heads * kD, sc128 = heads * (kD / 128), sc256 = heads * (kD / 256);
        if (oq->rank == 2) {
            if (oq->shape[0] < M || oq->shape[1] != qcols || oq->stride[1] != 1 ||
                oq->stride[0] < qcols)
                return R2D_NO(RAD_E_SHAPE);
            oq_r = (long)oq->stride[0];
        } else if (oq->rank == 3) {
            if (oq->shape[0] < M || oq->shape[1] != heads || oq->shape[2] != kD ||
                oq->stride[2] != 1 || oq->stride[1] != kD || oq->stride[0] < qcols)
                return R2D_NO(RAD_E_SHAPE);
            oq_r = (long)oq->stride[0];
        } else {
            return R2D_NO(RAD_E_SHAPE);
        }
        if (os->rank == 2) {
            if (os->shape[0] < M || os->stride[1] != 1 || os->stride[0] < os->shape[1])
                return R2D_NO(RAD_E_SHAPE);
            if (os->shape[1] == sc128) oq_g = 128;
            else if (os->shape[1] == sc256) oq_g = 256;
            else return R2D_NO(RAD_E_SHAPE);
            os_r = (long)os->stride[0];
        } else if (os->rank == 3) {
            if (os->shape[0] < M || os->shape[1] != heads || os->stride[2] != 1)
                return R2D_NO(RAD_E_SHAPE);
            if (os->shape[2] == kD / 128) oq_g = 128;
            else if (os->shape[2] == kD / 256) oq_g = 256;
            else return R2D_NO(RAD_E_SHAPE);
            const long ngrp = kD / oq_g;
            if (os->stride[1] != ngrp || os->stride[0] < heads * ngrp) return R2D_NO(RAD_E_SHAPE);
            os_r = (long)os->stride[0];
        } else {
            return R2D_NO(RAD_E_SHAPE);
        }
        if (((uintptr_t)oq->data & 3) || (oq_r & 3)) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    const long row = rbits ? (long)rad_kvr_row_bytes(kD, rbits)
                   : fp8   ? 2 * kD + 4 * (2 * kD / 128)
                           : 2 * kD;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2] || (long)kv->shape[0] * bs > INT_MAX)
        return R2D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->shape[1] > INT_MAX || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return R2D_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return R2D_NO(RAD_E_SHAPE);
    /* bf16 and fp8_ds read 16 bytes at a time; rotated i4r/i6r rows (260 B / 388 B) read dwords. */
    const long eb = (fp8 || rbits) ? 1 : 2;
    const long al = rbits ? 4 : 16;
    if (((uintptr_t)kv->data % al) || (kv->stride[0] * eb) % al || (kv->stride[2] * eb) % al)
        return R2D_NO(RAD_E_UNSUPPORTED);

    Meta m{};
    m.q = (const uint16_t*)q->data;
    m.kv = (const uint8_t*)kv->data;
    m.slots = (const int32_t*)slots->data;
    m.len = (const int32_t*)len->data;
    m.out = (uint16_t*)out->data;
    if (oq) {
        m.oq = (int8_t*)oq->data;
        m.os = (float*)os->data;
        m.oq_r = oq_r;
        m.os_r = os_r;
        m.oq_g = oq_g;
    }
    m.q_r = q_r; m.q_h = q_h; m.o_r = o_r; m.o_h = o_h;
    m.kv_p = (long)kv->stride[0] * eb;           /* bytes */
    m.kv_t = (long)kv->stride[2] * eb;
    m.sl_r = (long)slots->stride[0]; m.sl_c = (long)slots->stride[1];
    m.ln_s = (long)len->stride[0];
    m.rows = (int)M;
    m.heads = (int)heads;
    m.bs = (int)bs;
    m.max_sel = (int)slots->shape[1];
    m.max_slots = (int)((long)kv->shape[0] * bs);
    m.sscale = scale * 1.4426950408889634f;
    m.chunk = m.max_sel;
    m.splits = 1;
    if (M <= kSplitRowsWide) {
        const long chunk = (long)split_chunk(m.max_sel) * (M > kSplitRows ? kWideFactor : 1);
        const long splits = ((long)m.max_sel + chunk - 1L) / chunk;
        const int64_t need = (int64_t)M * heads * splits * kPart * 4;
        if (splits > 1 && chunk <= INT_MAX && a->scratch && a->scratch_bytes >= need) {
            m.chunk = (int)chunk;
            m.splits = (int)splits;
            m.part = (float*)a->scratch;
        }
    }
    const bool flat_kv = (m.kv_p == (long)m.bs * m.kv_t);
    const bool kv_off32 = flat_kv && m.kv_t > 0 && m.kv_t < (1L << 20) &&
                          (uint64_t)m.max_slots * (uint64_t)m.kv_t + 1024ull < (1ull << 32);
    m.align_flags =
        ((((uintptr_t)q->data   & 15) == 0 && (q_r & 7) == 0 && (q_h & 7) == 0) ? 1 : 0) |
        ((((uintptr_t)out->data & 15) == 0 && (o_r & 7) == 0 && (o_h & 7) == 0) ? 2 : 0) |
        ((m.part != nullptr && ((uintptr_t)m.part & 15) == 0) ? 4 : 0) |
        (flat_kv ? 8 : 0) |
        ((m.sl_c == 1) ? 16 : 0) |
        (kv_off32 ? 32 : 0);
    m.rot = rbits ? rad_kv_i4r_rot_mask() : 0;

    const long hg = rbits ? (heads + 3) / 4 : (heads + 15) / 16;
    const uint32_t gx = r2d_cliff_rows((uint32_t)M, (uint32_t)((long)m.splits * hg), kWaves);
    const dim3 grid(gx, (unsigned)m.splits, (unsigned)hg);
    const bool chain_req = r2d_geti_or(a, "chain", 0) != 0 && M <= 32;
    const bool h8 = false; /* gfx1030: avoid LLVM sinking r2d::mma into n<8 */
    const int rc = rbits == 4
        ? (chain_req ? R2D_EMIT(s, (mqa_sparse_h256_i4r_kernel<4, r4dchain>),     grid, dim3(kThreads), 0, m)
                     : R2D_EMIT(s, (mqa_sparse_h256_i4r_kernel<4, R2dUnchained>), grid, dim3(kThreads), 0, m))
        : rbits == 6
        ? (chain_req ? R2D_EMIT(s, (mqa_sparse_h256_i4r_kernel<6, r4dchain>),     grid, dim3(kThreads), 0, m)
                     : R2D_EMIT(s, (mqa_sparse_h256_i4r_kernel<6, R2dUnchained>), grid, dim3(kThreads), 0, m))
        : (fp8 && heads <= 4)
        ? (chain_req ? R2D_EMIT(s, mqa_sparse_h256_fp8_h4_kernel<r4dchain>,     grid, dim3(kThreads), 0, m)
                     : R2D_EMIT(s, mqa_sparse_h256_fp8_h4_kernel<R2dUnchained>, grid, dim3(kThreads), 0, m))
        : ((!fp8 && heads <= 4)
            ? (chain_req ? R2D_EMIT(s, mqa_sparse_h256_bf16_h4_kernel<r4dchain>,     grid, dim3(kThreads), 0, m)
                         : R2D_EMIT(s, mqa_sparse_h256_bf16_h4_kernel<R2dUnchained>, grid, dim3(kThreads), 0, m))
            : (fp8
                ? (h8 ? emit_mqa_main<true,  true>(s, chain_req, grid, m)
                      : emit_mqa_main<true,  false>(s, chain_req, grid, m))
                : (h8 ? emit_mqa_main<false, true>(s, chain_req, grid, m)
                      : emit_mqa_main<false, false>(s, chain_req, grid, m))));
    if (rc != RAD_OK || !m.part) return rc;
    const uint32_t mgx = r2d_cliff_rows((uint32_t)M, (uint32_t)heads, 1u);
    const dim3 mgrid(mgx, (unsigned)heads);
    return chain_req ? R2D_EMIT(s, mqa_sparse_h256_merge<r4dchain>,     mgrid, dim3(kMergeThreads), 0, m)
                     : R2D_EMIT(s, mqa_sparse_h256_merge<R2dUnchained>, mgrid, dim3(kMergeThreads), 0, m);
}
