/* v10_gemm_iqr.hip -- IQR-V4 (MAD Trellis), signed kSigned i2/i3/i4, and plain row-major
 * i8a8/i8a8h GEMMs for Vega 10 (MI25, gfx900, strictly wave64, 0 VGPR spills, -ffp-contract=off).
 *
 * Exports:
 *   - v10_rad_gemm_iqr       : MAD Trellis (kTrellisMad, L in {15,16}, B in {2..7}, any lrun >= 4,
 *                              scale in {kRowF32, kBf16, kE4m3Tensor}) AND signed rotated integer
 *                              quants (kSigned, B in {2, 3, 4}, scale = kBf16) with i8 [M, K] +
 *                              f32 [M, K/128] activations and bf16 [M, N] output.
 *   - v10_rad_gemm_iqr_gated : M <= 16 fused gate_up GEMM + SiLU + FWHT-128 + i8g quant for all
 *                              built IQR forms (both MAD Trellis and kSigned B in {2, 3, 4}).
 *   - v10_rad_gemm_i8a8      : plain row-major i8 [N, K] + bf16 [N, K/128] weights (e.g. MTP
 *                              blk.64.*) with plain row-major i8 [M, K] + f32 [M, K/128]
 *                              activations -> bf16 [M, N].
 *
 * Hardware instructions used on gfx900:
 *   - v_mul_i32_i24_sdwa + v_add3_u32 (decode streaming sdot4_i8x4)
 *   - v_mad_i32_i16 (default bit-exact int8 tiled prefill)
 *   - v_pk_mad_i16 (2x-rate bit-exact s4/s2 tiled prefill)
 *   - v_pk_fma_f16 + v_mad_mix_f32 (opt-in RAD_V10_FAST_FP16=1 2x-rate int8 tiled prefill)
 *   - v_mul_u32_u24 (__umul24)
 *   - v_alignbit_b32 (__builtin_amdgcn_alignbit), v_perm_b32 (__builtin_amdgcn_perm)
 *   - __builtin_nontemporal_load for weight streaming at decode (M <= 4)
 */

#include <map>
#include <mutex>
#include <type_traits>
#include "v10_common.h"
#include "v10_args.h"
#include "v10_iqr.h"
#include "rad_planes.h"
#include "v10_fwht.h"

namespace {

using namespace v10_iqr;

constexpr uint32_t kBlock = V10_ACT_GROUP; /* 128 columns per scale group */

template <bool ALIGNED16, bool NT_LOAD>
__device__ __forceinline__ v10_u32x4 load_i8x16(const int8_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        if constexpr (NT_LOAD) return __builtin_nontemporal_load((const v10_u32x4*)p);
        else return *(const __attribute__((address_space(1))) v10_u32x4*)p;
    } else {
        const uint32_t* q = (const uint32_t*)p;
        if constexpr (NT_LOAD) {
            return v10_u32x4{
                __builtin_nontemporal_load(q + 0), __builtin_nontemporal_load(q + 1),
                __builtin_nontemporal_load(q + 2), __builtin_nontemporal_load(q + 3)
            };
        } else {
            return v10_u32x4{ ldg_u32(q + 0), ldg_u32(q + 1), ldg_u32(q + 2), ldg_u32(q + 3) };
        }
    }
}

/* ================================================================== bitfield & MAD helpers */

template <uint32_t KIND_, uint32_t B_, uint32_t LV_, uint32_t L_, uint32_t LRB_, uint32_t SC_>
struct IqrFormT {
    static constexpr uint32_t KIND = KIND_, B = B_, LV = LV_, L = L_, LRB = LRB_, SC = SC_;
    static constexpr uint32_t kWord =
        v10_iqr::word(Form{ KIND, B, LV, L, LRB, SC, 0, 0 });
    static constexpr Form kForm{ KIND, B, LV, L, LRB, SC, 0, 0 };
};

__device__ __forceinline__ uint32_t pack2(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x0c0c0400u);
}

__device__ __forceinline__ uint32_t pack4(uint32_t p01, uint32_t p23) {
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
}

/* Extract n <= 32 bits from bit offset o of little-endian dword array d[ND] (o, n compile-time). */
template <uint32_t ND>
__device__ __forceinline__ uint32_t field_bits(const uint32_t (&d)[ND], uint32_t o, uint32_t n) {
    const uint32_t q = o >> 5;
    const uint32_t s = o & 31u;
    const uint32_t m = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    if (s + n <= 32u) return (d[q] >> s) & m;
    const uint32_t hi = (q + 1u < ND) ? d[q + 1u] : 0u;
    return __builtin_amdgcn_alignbit(hi, d[q], s) & m;
}

/* Vectorised load of ND = 2*B dwords with strict natural alignment:
 *   - Even B (ND % 4 == 0, lane_bytes = 8*B is 16B-aligned): v10_u32x4 loads.
 *   - Odd  B (ND % 4 == 2, lane_bytes = 8*B is  8B-aligned): v10_u32x2 loads. */
template <uint32_t ND, bool NT_LOAD>
__device__ __forceinline__ void load_dw_aligned(uint32_t (&d)[ND], const uint8_t* p, bool live) {
    static_assert((ND % 2u) == 0u, "trellis lane segment is an even number of dwords");
    if (!live) {
#pragma unroll
        for (uint32_t i = 0; i < ND; ++i) d[i] = 0u;
        return;
    }
    if constexpr ((ND % 4u) == 0u) {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 4u) {
            const v10_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load((const v10_u32x4*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v10_u32x4*)(p + 4u * i);
            d[i + 0u] = v.x;
            d[i + 1u] = v.y;
            d[i + 2u] = v.z;
            d[i + 3u] = v.w;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 2u) {
            const v10_u32x2 v = NT_LOAD
                ? __builtin_nontemporal_load((const v10_u32x2*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v10_u32x2*)(p + 4u * i);
            d[i + 0u] = v.x;
            d[i + 1u] = v.y;
        }
    }
}

template <uint32_t B, uint32_t L>
struct MadDec {
    static constexpr uint32_t ND        = 2u * B;
    static constexpr uint32_t CB        = 16u * B;
    static constexpr uint32_t NC_D      = B / 2u;         /* full 16B code chunks per unit */
    static constexpr size_t   UNIT_B    = 256u * (B + 1u);

    struct Raw {
        uint32_t d[ND];
        uint32_t p[2]; /* p[0] = tail(0) | (tail(1) << 16), p[1] = tail(2) | (tail(3) << 16) */
    };

    /* Zero-LDS, zero-barrier coalesced 32-lane SOA load directly into registers. */
    template <bool NT_LOAD, bool NEED_P = true>
    __device__ __forceinline__ static Raw fetch_soa(
        const uint8_t* W, uint32_t nkb, uint32_t rt, uint32_t kb, uint32_t sub) {
        Raw r;
        const uint8_t* unit = W + ((size_t)rt * nkb + kb) * UNIT_B;
        const v10_u32x4* u4 = (const v10_u32x4*)unit;
#pragma unroll
        for (uint32_t c = 0; c < NC_D; ++c) {
            const v10_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load(u4 + c * 32u + sub)
                : *(const __attribute__((address_space(1))) v10_u32x4*)(u4 + c * 32u + sub);
            r.d[c * 4u + 0u] = v.x;
            r.d[c * 4u + 1u] = v.y;
            r.d[c * 4u + 2u] = v.z;
            r.d[c * 4u + 3u] = v.w;
        }
        if constexpr ((B & 1u) != 0u) {
            const v10_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load(u4 + NC_D * 32u + sub)
                : *(const __attribute__((address_space(1))) v10_u32x4*)(u4 + NC_D * 32u + sub);
            r.d[NC_D * 4u + 0u] = v.x;
            r.d[NC_D * 4u + 1u] = v.y;
            r.p[0] = NEED_P ? v.z : 0u;
            r.p[1] = NEED_P ? v.w : 0u;
        } else {
            if constexpr (NEED_P) {
                const v10_u32x2* u2 = (const v10_u32x2*)(unit + (size_t)NC_D * 512u);
                const v10_u32x2 pv = NT_LOAD
                    ? __builtin_nontemporal_load(u2 + sub)
                    : *(const __attribute__((address_space(1))) v10_u32x2*)(u2 + sub);
                r.p[0] = pv.x;
                r.p[1] = pv.y;
            } else {
                r.p[0] = 0u;
                r.p[1] = 0u;
            }
        }
        return r;
    }

    __device__ __forceinline__ static uint32_t state(const Raw& r, uint32_t q, uint32_t e) {
        const uint32_t pos = e * CB + q * B;
        const uint32_t own = CB - q * B;
        if (L <= own) return field_bits<ND>(r.d, pos, L);
        const uint32_t tail = (r.p[e >> 1] >> ((e & 1u) * 16u)) & ((1u << (L - own)) - 1u);
        return field_bits<ND>(r.d, pos, own) | (tail << own);
    }

    /* Decode row (15 - q)'s four columns into a packed signed int8x4 dword. */
    __device__ __forceinline__ static uint32_t row_i8x4(const Raw& r, uint32_t mA, uint32_t mB,
                                                        uint32_t q) {
        uint32_t t[4];
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            const uint32_t st = state(r, q, e);
            const uint32_t h  = (__umul24(st, mA) + mB) & 0x3F3F3F3Fu;
            t[e] = (uint32_t)sdot4_i8x4(h, 0x01010101u, -126);
        }
        return pack4(pack2(t[0], t[1]), pack2(t[2], t[3]));
    }
};

/* Scale lookup helpers matching libr4d/r4d_iqr_dec.h bit-for-bit. */
template <class F>
__device__ __forceinline__ float iqr_fold_f32(const uint8_t* S, uint32_t N, uint32_t nkb,
                                              uint32_t r, uint32_t kb) {
    if constexpr (F::SC == kRowF32) {
        (void)r;
        const float* cf = (const float*)(S + cf_off(F::kForm, N, (int64_t)nkb * kBlock));
        return ldg_f32(cf + kb);
    } else if constexpr (F::SC == kBf16) {
        const size_t idx = ((size_t)(r / 16u) * nkb + kb) * 16u + (r & 15u);
        return bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)S + idx));
    } else {
        const size_t idx = ((size_t)(r / 16u) * nkb + kb) * 16u + (r & 15u);
        const float* s2  = (const float*)(S + s2_off(F::kForm, N, (int64_t)nkb * kBlock));
        const float lv2  = ldg_f32(s2 + (F::SC == kE4m3Row ? r : 0u));
        return bf16_to_f32(f32_to_bf16(lv2 * e4m3_to_f32(S[idx])));
    }
}

template <class F>
__device__ __forceinline__ float iqr_row_scale(const uint8_t* S, uint32_t r) {
    if constexpr (F::SC == kRowF32) return ldg_f32((const float*)S + r);
    else { (void)S; (void)r; return 1.0f; }
}

/* ================================================================== IQR decode kernel (M <= 4)
 *
 * Wave64 dual-half NT streaming MAD trellis GEMV:
 *   - One block owns one 16-row tile (rt = blockIdx.x) with KW wave64s (2*KW halves across K).
 *   - Within each wave64: half = lane >> 5 (0 or 1), sub = lane & 31 (0..31 = 32 lane segments).
 *   - Two consecutive 128-K blocks are processed simultaneously per wave64 via NT vector loads.
 *   - MT == 1 uses the MAD hash-dot trick: broadcast each byte of xv with v_perm_b32 and run
 *     4 sdot4_i8x4(h, xs[e], d) directly against the masked hash (zero weight packing!).
 *   - MT in {2, 4} unpacks each row's 4 weights once into signed int8x4 and dots with all MT
 *     activations via sdot4_i8x4 (halves VALU work and keeps VGPRs well below 128 -> 0 spills).
 */
template <class F, uint32_t MT, uint32_t KW>
__global__ __launch_bounds__(KW * kWave) void iqr_decode_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t run_tiles, uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    (void)run_tiles;
    using D = MadDec<F::B, F::L>;
    __shared__ float s_red[KW][16u * MT];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;
    const uint32_t half = lane >> 5;           /* 0 or 1: two kb blocks in parallel per wave64 */
    const uint32_t sub  = lane & 31u;          /* 0..31 : lane segment (4 columns of block kb) */
    const uint32_t rt   = (uint32_t)blockIdx.x;
    const uint32_t row0 = rt * 16u;

    const uint32_t* ab = (const uint32_t*)(W + aux_off(F::kForm, N, (int64_t)nkb * kBlock));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);

    float lv2_tensor = 1.0f;
    if constexpr (F::SC == kE4m3Tensor) {
        lv2_tensor = ldg_f32((const float*)(S + s2_off(F::kForm, N, (int64_t)nkb * kBlock)));
    }

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;

    const uint32_t kb_init = wave * 2u + half;
    const uint32_t kb_step = KW * 2u;

    for (uint32_t kb = kb_init; kb < nkb; kb += kb_step) {
        const typename D::Raw cur = D::template fetch_soa<true, true>(W, nkb, rt, kb, sub);

        uint32_t xv[MT];
        float as[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr = (m < M) ? m : (M - 1u);
            xv[m] = ldg_u32((const uint32_t*)(A + (size_t)mr * a_ld + (size_t)kb * kBlock + 4u * sub));
            as[m] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        /* Vectorised tile-scale load (uniform across all 32 lanes of the half-wave). */
        float fs_shared = 1.0f;
        uint32_t sc_bf[8];
        uint32_t sc_e4[4];
        if constexpr (F::SC == kRowF32) {
            fs_shared = iqr_fold_f32<F>(S, N, nkb, row0, kb);
        } else if constexpr (F::SC == kBf16) {
            const v10_u32x4* sp = (const v10_u32x4*)(S + ((size_t)rt * nkb + kb) * 32u);
            const v10_u32x4 v0  = *(const __attribute__((address_space(1))) v10_u32x4*)(sp + 0u);
            const v10_u32x4 v1  = *(const __attribute__((address_space(1))) v10_u32x4*)(sp + 1u);
            sc_bf[0] = v0.x; sc_bf[1] = v0.y; sc_bf[2] = v0.z; sc_bf[3] = v0.w;
            sc_bf[4] = v1.x; sc_bf[5] = v1.y; sc_bf[6] = v1.z; sc_bf[7] = v1.w;
        } else {
            const v10_u32x4 v0 = *(const __attribute__((address_space(1))) v10_u32x4*)(
                S + ((size_t)rt * nkb + kb) * 16u);
            sc_e4[0] = v0.x; sc_e4[1] = v0.y; sc_e4[2] = v0.z; sc_e4[3] = v0.w;
        }

        auto tile_wscale = [&](uint32_t rq) -> float {
            if constexpr (F::SC == kRowF32) {
                return fs_shared;
            } else if constexpr (F::SC == kBf16) {
                const uint32_t dw = sc_bf[rq >> 1];
                return (rq & 1u) ? bf16w_hi(dw) : bf16w_lo(dw);
            } else {
                const uint8_t b = (uint8_t)((sc_e4[rq >> 2] >> (8u * (rq & 3u))) & 0xFFu);
                return bf16_to_f32(f32_to_bf16(lv2_tensor * e4m3_to_f32(b)));
            }
        };

        if constexpr (MT == 1u) {
            uint32_t xs[4];
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e)
                xs[e] = __builtin_amdgcn_perm(0u, xv[0], e * 0x01010101u);
            const int32_t xsum = sdot4_i8x4(xv[0], 0x7E7E7E7Eu, 0);
            const float sa_shared = fs_shared * as[0];

#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) {
                const uint32_t rq = 15u - q;
                int32_t d = -xsum;
#pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) {
                    const uint32_t st = D::state(cur, q, e);
                    const uint32_t h  = (__umul24(st, mA) + mB) & 0x3F3F3F3Fu;
                    d = sdot4_i8x4(h, xs[e], d);
                }
                const float sf = (F::SC == kRowF32) ? sa_shared : (tile_wscale(rq) * as[0]);
                acc[rq][0] = __builtin_fmaf((float)d, sf, acc[rq][0]);
            }
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) {
                const uint32_t rq  = 15u - q;
                const uint32_t wq  = D::row_i8x4(cur, mA, mB, q);
                const float wscale = tile_wscale(rq);
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    const int32_t d = sdot4_i8x4(wq, xv[m], 0);
                    acc[rq][m] = __builtin_fmaf((float)d, wscale * as[m], acc[rq][m]);
                }
            }
        }
    }

    /* Sum all 64 lanes via zero-LDS DPP reduction (both 32-lane halves = both kb streams). */
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const float s = wave_sum_dpp(acc[q][m]);
            if (lane == 0u) s_red[wave][q * MT + m] = s;
        }
    }
    __syncthreads();

    if (tid < 16u * MT) {
        const uint32_t q = tid / MT;
        const uint32_t m = tid % MT;
        if (m < M) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + s_red[w][tid];
            v = v * iqr_row_scale<F>(S, row0 + q);
            Y[(size_t)m * y_ld + row0 + q] = f32_to_bf16(v);
        }
    }
}

/* ================================================================== IQR tiled kernel (M > 4)
 *
 * 256 threads = 4 wave64s. Block tile: TM in {16, 32, 64} tokens, TN = 64 weight rows
 * (4 tiles of 16), K step = 128.
 *   - FULL-PREF: prefetches A (128-bit load_i8x16), W (MadDec::fetch_soa), and raw scales AFTER
 *     __syncthreads(), hiding global memory latency behind the 128-bit ds_read_b128 sdot4 loop.
 *   - 4x4 quarter-tile tr/tc mapping + kIqrPad16 = 36 (16B-aligned) gives zero LDS bank conflicts
 *     with ds_read_b128 (4x fewer LDS ops than ds_read_b32); TM=64 holds bf[4] to read sA once.
 *   - Cooperative LDS scales (sSA[TM], sSB[64]) + 8-wide L2 tile swizzle; 0 spills across all forms.
 */
constexpr uint32_t kIqrTileThreads = 256;
constexpr uint32_t kIqrTN          = 64;
template <class F, uint32_t TM, bool A_ALIGN16>
__global__ __launch_bounds__(kIqrTileThreads)
V10_WAVES(2)
void iqr_tiled_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t run_tiles, uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    static_assert(TM == 16u || TM == 32u || TM == 64u, "TM must be 16, 32, or 64");
    constexpr uint32_t MI = TM / 16u;
    using D = MadDec<F::B, F::L>;
    (void)run_tiles;

    /* Vega 10 (gfx900) Phase 2: bit-exact v_mad_i32_i16 (4 cycles / 4 MACs vs 6 cycles for
     * i24_sdwa). Each 128-element kb block runs as two 64-element i16x2 passes in 17 KiB
     * XOR-swizzled LDS (0 bank conflicts on ds_read_b128) while keeping global W/A prefetch
     * at once-per-kb. */
    __shared__ __align__(16) v10_u32x4 sA[TM][8];
    __shared__ __align__(16) v10_u32x4 sB[kIqrTN][8];
    __shared__ float sSA[TM];
    __shared__ float sSB[kIqrTN];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t wave = tid >> 6;             /* 0..3: which 16-row tile of sB */
    const uint32_t lane = tid & (kWave - 1u);   /* 0..63 */
    const uint32_t half = (tid >> 5) & 1u;      /* 0 -> q=0..7, 1 -> q=8..15 */
    const uint32_t sub  = tid & 31u;            /* 0..31: columns 4*sub..4*sub+3 */

    /* 4x4 quarter-tile mapping for zero LDS bank conflicts on ds_read_b128 (beats 8x8 by +0.2 TOPS on MI25). */
    uint32_t tr, tc;
    if constexpr (TM == 64u) {
        const uint32_t q  = lane >> 4;
        const uint32_t ql = lane & 15u;
        tr = (wave & 1u) * 8u + (q & 1u) * 4u + (ql >> 2);
        tc = (wave >> 1) * 8u + (q >> 1) * 4u + (ql & 3u);
    } else {
        tr = tid >> 4;
        tc = tid & 15u;
    }

    /* 8-wide L2 tile swizzle along M for large prefill. */
    uint32_t bx = (uint32_t)blockIdx.x;
    uint32_t by = (uint32_t)blockIdx.y;
    if constexpr (TM >= 32u) {
        constexpr uint32_t kSwz = 8u;
        const uint32_t gx = (uint32_t)gridDim.x;
        const uint32_t gy = (uint32_t)gridDim.y;
        const uint32_t grp = by / kSwz;
        const uint32_t gm  = ((grp + 1u) * kSwz <= gy) ? kSwz : (gy - grp * kSwz);
        const uint32_t lin = (by - grp * kSwz) * gx + bx;
        bx = lin / gm;
        by = grp * kSwz + (lin - bx * gm);
    }

    const uint32_t m0  = by * TM;
    const uint32_t n0  = bx * kIqrTN;
    const uint32_t rt0 = n0 / 16u;
    const uint32_t rt  = rt0 + wave;
    const bool tile_live = (rt * 16u < N);

    const uint32_t* ab = (const uint32_t*)(W + aux_off(F::kForm, N, (int64_t)nkb * kBlock));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            acc[i][j]   = 0.0f;
            sub_i[i][j] = 0;
        }
    }

    /* Cooperative 128-bit A loads: 256 threads = 32 rows x 8 stripes of 16B (= 128B). */
    const uint32_t a_row_base = tid >> 3;       /* 0..31 */
    const uint32_t a_stp      = tid & 7u;       /* 0..7 */
    const bool a0_ok = (a_row_base < TM) && (m0 + a_row_base < M);
    const int8_t* ap0 = A + (size_t)(a0_ok ? (m0 + a_row_base) : 0u) * a_ld + (size_t)a_stp * 16u;
    const bool a1_ok = (TM > 32u) && (a_row_base + 32u < TM) && (m0 + a_row_base + 32u < M);
    const int8_t* ap1 = A + (size_t)(a1_ok ? (m0 + a_row_base + 32u) : 0u) * a_ld + (size_t)a_stp * 16u;

    /* Cooperative scale loading: tid in [0, TM) loads AS, tid in [TM, TM+64) loads S. */
    const bool is_sa = (tid < TM);
    const bool is_sb = (tid >= TM && tid < TM + kIqrTN);
    const bool sa_ok = is_sa && (m0 + tid < M);
    const uint32_t sb_c = is_sb ? (n0 + (tid - TM)) : 0u;
    const bool sb_ok = is_sb && (sb_c < N);
    const float* as_ptr = AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld;

    auto fetch_raw = [&](uint32_t kb_i) -> typename D::Raw {
        if (!tile_live) {
            typename D::Raw z{};
            return z;
        }
        if (half == 0u) return D::template fetch_soa<false, false>(W, nkb, rt, kb_i, sub);
        else            return D::template fetch_soa<false, true>(W, nkb, rt, kb_i, sub);
    };

    typename D::Raw raw_cur{};
    v10_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v10_u32x4 ac1{ 0u, 0u, 0u, 0u };
    float sc_val = 0.0f;

    if (nkb > 0u) {
        raw_cur = fetch_raw(0u);
        if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
        if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
        if (sa_ok) sc_val = ldg_f32(as_ptr);
        else if (sb_ok) sc_val = iqr_fold_f32<F>(S, N, nkb, sb_c, 0u);
    }

    const uint32_t tr_swz = tr & 7u;
    const uint32_t tc_swz = tc & 7u;

    auto store_a_half = [&](uint32_t kh) {
        if ((a_stp >> 2) != kh) return;
        const uint32_t stp_loc = a_stp & 3u;
        auto write_row = [&](uint32_t r, const v10_u32x4& raw) {
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            i8x4_to_i16x4(raw.x, h0, h1);
            i8x4_to_i16x4(raw.y, h2, h3);
            i8x4_to_i16x4(raw.z, h4, h5);
            i8x4_to_i16x4(raw.w, h6, h7);
            const uint32_t swz = r & 7u;
            sA[r][(stp_loc * 2u + 0u) ^ swz] = v10_u32x4{ h0, h1, h2, h3 };
            sA[r][(stp_loc * 2u + 1u) ^ swz] = v10_u32x4{ h4, h5, h6, h7 };
        };
        if (a_row_base < TM) write_row(a_row_base, ac0);
        if constexpr (TM > 32u) {
            if (a_row_base + 32u < TM) write_row(a_row_base + 32u, ac1);
        }
    };

    auto store_b_half = [&](uint32_t kh, const typename D::Raw& rcur) {
        if ((sub >> 4) != kh) return;
        const uint32_t sub_loc = sub & 15u;
        const uint32_t u4_idx  = sub_loc >> 1;
        const uint32_t pair    = sub_loc & 1u;
        if (tile_live) {
            if (half == 0u) {
#pragma unroll
                for (uint32_t q = 0; q < 8u; ++q) {
                    const uint32_t row = wave * 16u + (15u - q);
                    uint32_t lo, hi;
                    i8x4_to_i16x4(D::row_i8x4(rcur, mA, mB, q), lo, hi);
                    ((v10_u32x2*)&sB[row][u4_idx ^ (row & 7u)])[pair] = v10_u32x2{ lo, hi };
                }
            } else {
#pragma unroll
                for (uint32_t q = 8u; q < 16u; ++q) {
                    const uint32_t row = wave * 16u + (15u - q);
                    uint32_t lo, hi;
                    i8x4_to_i16x4(D::row_i8x4(rcur, mA, mB, q), lo, hi);
                    ((v10_u32x2*)&sB[row][u4_idx ^ (row & 7u)])[pair] = v10_u32x2{ lo, hi };
                }
            }
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 8u; ++q) {
                const uint32_t row = wave * 16u + half * 8u + q;
                ((v10_u32x2*)&sB[row][u4_idx ^ (row & 7u)])[pair] = v10_u32x2{ 0u, 0u };
            }
        }
    };

    auto compute_lds_i16 = [&]() {
#pragma unroll 1
        for (uint32_t kc = 0; kc < 8u; ++kc) {
            const uint32_t col_b = kc ^ tc_swz;
            const uint32_t col_a = kc ^ tr_swz;
#pragma unroll
            for (uint32_t j0 = 0; j0 < 4u; j0 += 2u) {
                const v10_u32x4 b0 = sB[tc + (j0 + 0u) * 16u][col_b];
                const v10_u32x4 b1 = sB[tc + (j0 + 1u) * 16u][col_b];
#pragma unroll
                for (uint32_t i = 0; i < MI; ++i) {
                    const v10_u32x4 af = sA[tr + i * 16u][col_a];
                    sub_i[i][j0 + 0u] = dot2_i16x2(af.x, b0.x, sub_i[i][j0 + 0u]);
                    sub_i[i][j0 + 1u] = dot2_i16x2(af.x, b1.x, sub_i[i][j0 + 1u]);
                    sub_i[i][j0 + 0u] = dot2_i16x2(af.y, b0.y, sub_i[i][j0 + 0u]);
                    sub_i[i][j0 + 1u] = dot2_i16x2(af.y, b1.y, sub_i[i][j0 + 1u]);
                    sub_i[i][j0 + 0u] = dot2_i16x2(af.z, b0.z, sub_i[i][j0 + 0u]);
                    sub_i[i][j0 + 1u] = dot2_i16x2(af.z, b1.z, sub_i[i][j0 + 1u]);
                    sub_i[i][j0 + 0u] = dot2_i16x2(af.w, b0.w, sub_i[i][j0 + 0u]);
                    sub_i[i][j0 + 1u] = dot2_i16x2(af.w, b1.w, sub_i[i][j0 + 1u]);
                }
            }
        }
    };

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        /* 1. Commit scales and K-half 0 (K=0..63) as packed i16x2 into LDS. */
        if (is_sa)      sSA[tid]      = sc_val;
        else if (is_sb) sSB[tid - TM] = sc_val;
        store_a_half(0u);
        store_b_half(0u, raw_cur);
        __syncthreads();

        /* 2. Compute K-half 0 with bit-exact v_mad_i32_i16. */
        compute_lds_i16();
        __syncthreads();

        /* 3. Commit K-half 1 (K=64..127) into LDS. */
        store_a_half(1u);
        store_b_half(1u, raw_cur);
        __syncthreads();

        /* 4. Prefetch kb+1 global operands (overlapped with K-half 1 compute!). */
        if (kb + 1u < nkb) {
            ap0 += kBlock;
            if constexpr (TM > 32u) ap1 += kBlock;
            raw_cur = fetch_raw(kb + 1u);
            if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
            if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
            if (sa_ok) sc_val = ldg_f32(as_ptr + (kb + 1u));
            else if (sb_ok) sc_val = iqr_fold_f32<F>(S, N, nkb, sb_c, kb + 1u);
        }

        /* 5. Compute K-half 1 with bit-exact v_mad_i32_i16. */
        compute_lds_i16();

        /* 6. Close block kb using LDS-cached scales (exact arithmetic preserved). */
        float sa[MI], sb[4];
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) sa[i] = sSA[tr + i * 16u];
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) sb[j] = sSB[tc + j * 16u];
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = acc[i][j] + (float)sub_i[i][j] * (sb[j] * sa[i]);
                sub_i[i][j] = 0;
            }
        }
        __syncthreads();
    }

    float rs[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t n = n0 + tc + j * 16u;
        rs[j] = (n < N) ? iqr_row_scale<F>(S, n) : 0.0f;
    }

#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t m = m0 + tr + i * 16u;
        if (m >= M) continue;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t n = n0 + tc + j * 16u;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j] * rs[j]);
        }
    }
}

/* ================================================================== kSigned i2 / i3 / i4 kernels
 *
 * Non-trellis rotated integer quants (codes=i2|i3|i4, group=128, scale=bf16, transform=fwht128):
 *   - Zero +1 bpw trellis tail overhead, low-VALU bias-encoded SWAR unpack (0.875..1.156 VALU/wt)
 *     into hardware v_dot4_i32_i8 (sdot4_i8x4).
 *   - Exact scale arithmetic matching libref and v10_gemm_i8a8 (-ffp-contract=off):
 *       acc = acc + ((float)dot_i32 * a_scale[m, g]) * bf16_to_f32(b_scale[n, g])
 *   - B=4 (i4): row-major [N, K/2] packed + row-major [N, nkb] bf16 scales
 *               (M<=4 1024B/wave64 NT streaming + optional single-stage LDS A for M=2..4;
 *                5<=M<=16 KW=4 K-strided zero-loop-barrier + prefetched TM=16 TN=16/32;
 *                M>16 TM=64 TN=64 tiled).
 *   - B=2 (i2): row-major [N, K/4] packed + row-major [N, nkb] bf16 scales
 *               (M<=4 1024B/wave64 NT streaming + optional single-stage LDS A for M=2..4;
 *                5<=M<=16 TM=16 TN=64 NT tiled; M>16 TM=64 TN=64 tiled).
 *   - B=3 (i3): 16x128 tile-SOA [N/16][nkb][3][64] u32 + tile-major [N/16][nkb][16] bf16 scales
 *               (M<=4 3x256B contiguous NT loads + optional LDS A for M=2..4;
 *                5<=M<=16 KW=4 K-strided zero-loop-barrier + prefetched TM=16 TN=16/32;
 *                M>16 TM=64 KC=128).
 */

/* Unpack 8 packed 4-bit weights into two signed int8x4 dwords:
 *   - IS_TABLE == false (kSigned i4): bias-subtract + sign flip (0.875 VALU/wt, 0 perm).
 *   - IS_TABLE == true  (kTable  t4): 16-entry int8 LUT via v_perm_b32 (1.375 VALU/wt, 4 words);
 *     relies on gfx900 v_perm_b32 returning 0xFF for selector bytes >= 13 so a single AND merges
 *     [0..7] and [8..15] LUT lookups with zero branches and zero extra masks. */
template <bool IS_TABLE = false>
__device__ __forceinline__ void unpack_i4x8_packed(uint32_t w, uint32_t& b_lo, uint32_t& b_hi,
                                                   uint32_t t0 = 0u, uint32_t t1 = 0u,
                                                   uint32_t t2 = 0u, uint32_t t3 = 0u) {
    if constexpr (IS_TABLE) {
        const uint32_t s0_lo =  w        & 0x47474747u;
        const uint32_t s0_hi =  s0_lo    ^ 0x40404040u;
        b_lo = __builtin_amdgcn_perm(t1, t0, s0_lo) & __builtin_amdgcn_perm(t3, t2, s0_hi);
        const uint32_t s1_lo = (w >> 3u) & 0x17171717u;
        const uint32_t s1_hi =  s1_lo    ^ 0x10101010u;
        b_hi = __builtin_amdgcn_perm(t1, t0, s1_lo) & __builtin_amdgcn_perm(t3, t2, s1_hi);
    } else {
        (void)t0; (void)t1; (void)t2; (void)t3;
        const uint32_t u0 =  w        & 0x0F0F0F0Fu;
        const uint32_t u1 = (w >> 4u) & 0x0F0F0F0Fu;
        b_lo = (u0 + 0x78787878u) ^ 0x80808080u;
        b_hi = (u1 + 0x78787878u) ^ 0x80808080u;
    }
}

/* Unpack 16 i2_pack16-encoded signed 2-bit weights (0.9375 VALU/wt, 0 perm, 0 cross-byte carry):
 *   d0..d3 = [c0..c3], [c4..c7], [c8..c11], [c12..c15] as exact signed int8x4. */
__device__ __forceinline__ void unpack_i2x16_packed(uint32_t w, uint32_t& d0, uint32_t& d1,
                                                    uint32_t& d2, uint32_t& d3) {
    constexpr uint32_t kM2 = 0x03030303u;
    constexpr uint32_t kB2 = 0x7E7E7E7Eu;
    constexpr uint32_t kS8 = 0x80808080u;
    d0 = (( w        & kM2) + kB2) ^ kS8;
    d1 = (((w >> 2u) & kM2) + kB2) ^ kS8;
    d2 = (((w >> 4u) & kM2) + kB2) ^ kS8;
    d3 = (((w >> 6u) & kM2) + kB2) ^ kS8;
}

/* Unpack 32 planar 3-bit weights from 3 dwords into 8 consecutive signed int8x4 dwords:
 *   - IS_TABLE == false (kSigned i3): bias-subtract + sign flip (1.156 VALU/wt, 0 perm).
 *   - IS_TABLE == true  (kTable  t3): single-op v_perm_b32 LUT lookup (0.906 VALU/wt, 8 entries). */
template <bool IS_TABLE = false>
__device__ __forceinline__ void unpack_i3x32_packed(uint32_t w0, uint32_t w1, uint32_t w2,
                                                    uint32_t (&d)[8],
                                                    uint32_t tbl_lo = 0u, uint32_t tbl_hi = 0u) {
    constexpr uint32_t kM3 = 0x07070707u;
    const uint32_t u0 =  w0        & kM3;
    const uint32_t u1 = (w0 >> 3u) & kM3;
    const uint32_t u2 = ((w0 >> 6u) & 0x03030303u) | ((w1 << 2u) & 0x04040404u);
    const uint32_t u3 = (w1 >> 1u) & kM3;
    const uint32_t u4 = (w1 >> 4u) & kM3;
    const uint32_t u5 = ((w1 >> 7u) & 0x01010101u) | ((w2 << 1u) & 0x06060606u);
    const uint32_t u6 = (w2 >> 2u) & kM3;
    const uint32_t u7 = (w2 >> 5u) & kM3;
    if constexpr (IS_TABLE) {
        d[0] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u0);
        d[1] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u1);
        d[2] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u2);
        d[3] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u3);
        d[4] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u4);
        d[5] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u5);
        d[6] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u6);
        d[7] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u7);
    } else {
        constexpr uint32_t kB3 = 0x7C7C7C7Cu;
        constexpr uint32_t kS8 = 0x80808080u;
        d[0] = (u0 + kB3) ^ kS8;
        d[1] = (u1 + kB3) ^ kS8;
        d[2] = (u2 + kB3) ^ kS8;
        d[3] = (u3 + kB3) ^ kS8;
        d[4] = (u4 + kB3) ^ kS8;
        d[5] = (u5 + kB3) ^ kS8;
        d[6] = (u6 + kB3) ^ kS8;
        d[7] = (u7 + kB3) ^ kS8;
    }
}


constexpr int kSgnStreamThreads    = 256; /* 4 wave64s */
constexpr int kSgnStreamWaves      = kSgnStreamThreads / kWave;
constexpr int kSgnStreamNR         = 2;
constexpr int kSgnStreamRowsBlk    = kSgnStreamWaves * kSgnStreamNR;       /* 8 rows/block */
constexpr int kSgnLdsThreads       = 512; /* 8 wave64s (M=2..4 full LDS A) */
constexpr int kSgnLdsWaves         = kSgnLdsThreads / kWave;
constexpr int kSgnLdsNR            = 2;
constexpr int kSgnLdsRowsBlk       = kSgnLdsWaves * kSgnLdsNR;             /* 16 rows/block */
constexpr int kSgnM16Pad           = 18;  /* 16 dwords + 2 pad: 8B-aligned, 0-conflict ds_read_b64 */
constexpr int kSgnTileThreads      = 256;
constexpr int kSgnTN               = 64;

/* ---- B = 4 (kSigned i4) kernels ---- */

/* Zero-LDS, zero-barrier 2-row/wave64 NT streaming decode for kSigned i4 (M = 1, or MT*K > 32 KiB):
 * 1-step HBM2 weight prefetch + 16B load_i8x16 + linearity (zero inner-loop lane shuffles;
 * single 64-lane wave reduction at epilogue). 0 spills. */
template <int MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(kSgnStreamThreads) void iqr_s4_stream_nt_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    const uint32_t t0 = IS_TABLE ? TBL[0] : 0u;
    const uint32_t t1 = IS_TABLE ? TBL[1] : 0u;
    const uint32_t t2 = IS_TABLE ? TBL[2] : 0u;
    const uint32_t t3 = IS_TABLE ? TBL[3] : 0u;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 2; /* 0..15: 16 groups in parallel */
    const int kl   = lane & 3;  /* 0..3 : 16B = 32 i4 weights within 64B group */

    const int n0 = (int)blockIdx.x * kSgnStreamRowsBlk + wave * kSgnStreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 64u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)kl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)kl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    v10_u32x4 bq0_nxt{ 0u, 0u, 0u, 0u }, bq1_nxt{ 0u, 0u, 0u, 0u };
    if (q < G) {
        bq0_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)q * 64u));
        bq1_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)q * 64u));
    }

    for (int g = q; g < G; g += 16) {
        const v10_u32x4 bq0 = bq0_nxt;
        const v10_u32x4 bq1 = bq1_nxt;
        const int gn = g + 16;
        if (gn < G) {
            bq0_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)gn * 64u));
            bq1_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)gn * 64u));
        }
        const float sb0 = bf16_to_f32((uint16_t)ldg_u16(bs0_base + g));
        const float sb1 = bf16_to_f32((uint16_t)ldg_u16(bs1_base + g));

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };
        const size_t k_off = (size_t)g * kBlock + (size_t)kl * 32u;

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 0], w00, w01, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 1], w02, w03, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 0], w10, w11, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 1], w12, w13, t0, t1, t2, t3);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const v10_u32x4 av = load_i8x16<A_ALIGN16, false>(
                    A + (size_t)mr * a_ld + k_off + (size_t)h * 16u);
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
            acc0[m] = acc0[m] + ((float)sub0[m] * sa) * sb0;
            acc1[m] = acc1[m] + ((float)sub1[m] * sa) * sb1;
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v10_xor_lane<1>(v0);
        v0 = v0 + v10_xor_lane<2>(v0);
        v0 = v0 + v10_xor_lane<4>(v0);
        v0 = v0 + v10_xor_lane<8>(v0);
        v0 = v0 + v10_xor_lane<16>(v0);
        v0 = v0 + v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = acc1[m];
        v1 = v1 + v10_xor_lane<1>(v1);
        v1 = v1 + v10_xor_lane<2>(v1);
        v1 = v1 + v10_xor_lane<4>(v1);
        v1 = v1 + v10_xor_lane<8>(v1);
        v1 = v1 + v10_xor_lane<16>(v1);
        v1 = v1 + v10_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Single-stage LDS-cached NT streaming decode for kSigned i4 (M = 2..4, MT*K <= 32 KiB):
 * Caches A[MT, K] once per 16-row block (1 barrier), uses 16B ds_read_b128 + 1-step HBM2
 * weight prefetch + linearity (zero inner-loop lane shuffles) + <=64 VGPRs (0 spills). */
template <int MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(kSgnLdsThreads) void iqr_s4_stream_nt_lds_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    extern __shared__ __align__(16) v10_u32x4 sA4[];
    const uint32_t t0 = IS_TABLE ? TBL[0] : 0u;
    const uint32_t t1 = IS_TABLE ? TBL[1] : 0u;
    const uint32_t t2 = IS_TABLE ? TBL[2] : 0u;
    const uint32_t t3 = IS_TABLE ? TBL[3] : 0u;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 2;
    const int kl   = lane & 3;
    const int K16  = G << 3;

    const int total16 = MT * K16;
    for (int idx = tid; idx < total16; idx += kSgnLdsThreads) {
        const int r  = idx / K16;
        const int s  = idx - r * K16;
        const int rr = (r < M) ? r : (M - 1);
        sA4[idx] = load_i8x16<A_ALIGN16, false>(A + (size_t)rr * a_ld + (size_t)s * 16u);
    }
    __syncthreads();

    const int n0 = (int)blockIdx.x * kSgnLdsRowsBlk + wave * kSgnLdsNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 64u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)kl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)kl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    v10_u32x4 bq0_nxt{ 0u, 0u, 0u, 0u }, bq1_nxt{ 0u, 0u, 0u, 0u };
    if (q < G) {
        bq0_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)q * 64u));
        bq1_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)q * 64u));
    }

    for (int g = q; g < G; g += 16) {
        const v10_u32x4 bq0 = bq0_nxt;
        const v10_u32x4 bq1 = bq1_nxt;
        const int gn = g + 16;
        if (gn < G) {
            bq0_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)gn * 64u));
            bq1_nxt = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)gn * 64u));
        }
        const float sb0 = bf16_to_f32((uint16_t)ldg_u16(bs0_base + g));
        const float sb1 = bf16_to_f32((uint16_t)ldg_u16(bs1_base + g));

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };
        const int s_off = (g << 3) + (kl << 1);

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 0], w00, w01, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 1], w02, w03, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 0], w10, w11, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 1], w12, w13, t0, t1, t2, t3);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const v10_u32x4 av = sA4[m * K16 + s_off + h];
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
            acc0[m] = acc0[m] + ((float)sub0[m] * sa) * sb0;
            acc1[m] = acc1[m] + ((float)sub1[m] * sa) * sb1;
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v10_xor_lane<1>(v0);
        v0 = v0 + v10_xor_lane<2>(v0);
        v0 = v0 + v10_xor_lane<4>(v0);
        v0 = v0 + v10_xor_lane<8>(v0);
        v0 = v0 + v10_xor_lane<16>(v0);
        v0 = v0 + v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = acc1[m];
        v1 = v1 + v10_xor_lane<1>(v1);
        v1 = v1 + v10_xor_lane<2>(v1);
        v1 = v1 + v10_xor_lane<4>(v1);
        v1 = v1 + v10_xor_lane<8>(v1);
        v1 = v1 + v10_xor_lane<16>(v1);
        v1 = v1 + v10_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Multi-wave K-strided zero-loop-barrier tiled kernel for kSigned i4 (5 <= M <= 32, or M <= 64 && N <= 2048):
 * KW wave64s/block stride g = wave; g < G; g += KW with private per-wave sA/sB (zero
 * __syncthreads inside the K loop!) and software-pipelined prefetch of the next half/group
 * overlapped with the sdot4 loop. One final __syncthreads reduces across KW waves in LDS.
 *   - TN = 16, KW = 4: 9.2 KiB LDS (6 blk/CU), 52 VGPRs, fills all 60 CUs even at N = 512.
 *   - TN = 32, KW = 4: 13.8 KiB LDS (4 blk/CU = 16 waves/CU), 63 VGPRs, 0 spills. */

template <int TM, int TN, int KW, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) V10_WAVES(4) void iqr_s4_m16_kw_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 8 || TM == 16, "TM must be 8 or 16");
    static_assert(TN == 16 || TN == 32, "TN must be 16 or 32");
    static_assert(KW == 2 || KW == 4, "KW must be 2 or 4");
    const uint32_t t0 = IS_TABLE ? TBL[0] : 0u;
    const uint32_t t1 = IS_TABLE ? TBL[1] : 0u;
    const uint32_t t2 = IS_TABLE ? TBL[2] : 0u;
    const uint32_t t3 = IS_TABLE ? TBL[3] : 0u;
    constexpr int MI = TM / 4;
    constexpr int NJ = TN / 16;

    union Shared {
        struct {
            uint32_t sA[KW][TM][kSgnM16Pad];
            uint32_t sB[KW][TN][kSgnM16Pad];
        } k;
        float sRed[KW][TM][TN];
    };
    __shared__ __align__(8) Shared smem;

    const int tid    = (int)threadIdx.x;
    const int wave   = tid >> 6;
    const int lane   = tid & (kWave - 1);
    const int tr     = lane >> 4;        /* 0..3 */
    const int tc     = lane & 15;        /* 0..15 */
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * TN;
    const int a_row  = lane >> 2;        /* 0..15 (only 0..TM-1 active) */
    const int a_stp  = lane & 3;         /* 0..3 */
    const size_t b_rb = (size_t)G * 64u;

    /* B load geometry: TN=32 -> b_r0=lane>>1 (0..31), b_part=lane&1 (16B/lane);
     *                  TN=16 -> b_r0=lane>>2 (0..15), b_part=lane&3 (8B/lane). */
    const int b_r0   = (TN == 32) ? (lane >> 1) : (lane >> 2);
    const int b_part = (TN == 32) ? (lane & 1)  : (lane & 3);
    const int bn     = n0 + b_r0;
    const bool bn_ok = (bn < N);
    const bool a_in  = (a_row < TM);
    const bool a_ok  = a_in && (m0 + a_row < M);
    const int8_t*  a_row_p = A + (size_t)(m0 + a_row) * a_ld + (size_t)a_stp * 16u;
    const uint8_t* b_row_p = W + (size_t)bn * b_rb + (size_t)b_part * ((TN == 32) ? 16u : 8u);

    float acc[MI][NJ];
    int32_t sub[MI][NJ];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    auto load_a = [&](int g, int half) -> v10_u32x4 {
        if (!a_ok) return v10_u32x4{ 0u, 0u, 0u, 0u };
        const size_t k_base = (size_t)g * kBlock + (size_t)half * 64u;
        return load_i8x16<A_ALIGN16, false>(a_row_p + k_base);
    };
    auto load_b32 = [&](int g, int half) -> v10_u32x4 {
        if (!bn_ok) return v10_u32x4{ 0u, 0u, 0u, 0u };
        const size_t kb = (size_t)g * 64u + (size_t)half * 32u;
        return __builtin_nontemporal_load((const v10_u32x4*)(b_row_p + kb));
    };
    auto load_b16 = [&](int g, int half) -> v10_u32x2 {
        if (!bn_ok) return v10_u32x2{ 0u, 0u };
        const size_t kb = (size_t)g * 64u + (size_t)half * 32u;
        return __builtin_nontemporal_load((const v10_u32x2*)(b_row_p + kb));
    };

    v10_u32x4 av_cur{ 0u, 0u, 0u, 0u };
    v10_u32x4 b32_cur{ 0u, 0u, 0u, 0u };
    v10_u32x2 b16_cur{ 0u, 0u };
    if (wave < G) {
        av_cur = load_a(wave, 0);
        if constexpr (TN == 32) b32_cur = load_b32(wave, 0);
        else                    b16_cur = load_b16(wave, 0);
    }

    for (int g = wave; g < G; g += KW) {
        const int gn = g + KW;
        /* --- half 0 --- */
        if (a_in) {
            *(v10_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 0]) = v10_u32x2{ av_cur.x, av_cur.y };
            *(v10_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 2]) = v10_u32x2{ av_cur.z, av_cur.w };
        }
        if constexpr (TN == 32) {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b32_cur.x, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 0]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.y, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 2]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.z, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 4]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.w, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 6]) = v10_u32x2{ lo, hi };
        } else {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b16_cur.x, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 0]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b16_cur.y, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 2]) = v10_u32x2{ lo, hi };
        }
        /* Prefetch half 1 while waiting/computing half 0 */
        av_cur = load_a(g, 1);
        if constexpr (TN == 32) b32_cur = load_b32(g, 1);
        else                    b16_cur = load_b16(g, 1);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            v10_u32x2 bf[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                bf[j] = *(const v10_u32x2*)(&smem.k.sB[wave][tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const v10_u32x2 af = *(const v10_u32x2*)(&smem.k.sA[wave][tr + i * 4][kc]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        /* --- half 1 --- */
        if (a_in) {
            *(v10_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 0]) = v10_u32x2{ av_cur.x, av_cur.y };
            *(v10_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 2]) = v10_u32x2{ av_cur.z, av_cur.w };
        }
        if constexpr (TN == 32) {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b32_cur.x, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 0]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.y, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 2]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.z, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 4]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.w, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 6]) = v10_u32x2{ lo, hi };
        } else {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b16_cur.x, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 0]) = v10_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b16_cur.y, lo, hi, t0, t1, t2, t3);
            *(v10_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 2]) = v10_u32x2{ lo, hi };
        }
        /* Prefetch next group (g + KW, half 0) before half 1 compute */
        if (gn < G) {
            av_cur = load_a(gn, 0);
            if constexpr (TN == 32) b32_cur = load_b32(gn, 0);
            else                    b16_cur = load_b16(gn, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            v10_u32x2 bf[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                bf[j] = *(const v10_u32x2*)(&smem.k.sB[wave][tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const v10_u32x2 af = *(const v10_u32x2*)(&smem.k.sA[wave][tr + i * 4][kc]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        float sa[MI], sb[NJ];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 4;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + g) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * G + g)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            smem.sRed[wave][tr + i * 4][tc + j * 16] = acc[i][j];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < TM * TN; idx += KW * kWave) {
        const int ml = idx / TN;
        const int nl = idx - ml * TN;
        const int m  = m0 + ml;
        const int n  = n0 + nl;
        if (m < M && n < N) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < KW; ++w) v = v + smem.sRed[w][ml][nl];
            Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
        }
    }
}

/* Prefill tiled kernel for kSigned i4 & kTable t4 (M > 32):
 *   - Double-buffered KC=64 zero-bank-conflict ds_read_b64 (kPad=18, 19.4 KiB LDS -> 3 blocks/CU
 *     = 12 waves/CU at V10_WAVES(3), VGPR=78, 0 spills, 0 B private memory).
 *   - 1 __syncthreads() per KC=64 step (2 per K=128 group, halved from 4).
 *   - Cooperative LDS scale staging (sSA[2][64], sSB[2][64]) + 8-wide L2 tile swizzle.
 */
template <bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(kSgnTileThreads) V10_WAVES(2) void iqr_s4_tiled_m64_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G, int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    /* Vega 10 (gfx900) Phase 2:
     *   - kSigned s4 (IS_TABLE=false, |w| <= 8, |w*a| <= 1024): 2x-rate v_pk_mad_i16
     *     (21.9 TOPS peak!), accumulating 16 pairs (32 K-elements, max 16384 << 32767)
     *     in int16x2 before folding into int32 via v_mad_i32_i16 (100% bit-exact!).
     *   - kTable t4 (IS_TABLE=true, |w| <= 128): bit-exact v_mad_i32_i16 (10.5 TOPS).
     * 17 KiB XOR-swizzled LDS (0 bank conflicts on ds_read_b128). */
    __shared__ __align__(16) v10_u32x4 sA[64][8];
    __shared__ __align__(16) v10_u32x4 sB[kSgnTN][8];
    __shared__ float sSA[2][64];
    __shared__ float sSB[2][kSgnTN];

    uint32_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
    if constexpr (IS_TABLE) { t0 = TBL[0]; t1 = TBL[1]; t2 = TBL[2]; t3 = TBL[3]; }

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int tr_swz = tr & 7;
    const int tc_swz = tc & 7;
    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const int st_swz = st_row & 7;
    const int st_c0  = (st_stp * 2 + 0) ^ st_swz;
    const int st_c1  = (st_stp * 2 + 1) ^ st_swz;

    /* 8-wide L2 tile swizzle along M. */
    constexpr int kSwz = 8;
    const int gx  = (int)gridDim.x;
    const int gy  = (int)gridDim.y;
    const int grp = (int)blockIdx.y / kSwz;
    const int gm  = ((grp + 1) * kSwz <= gy) ? kSwz : (gy - grp * kSwz);
    const int lin = ((int)blockIdx.y - grp * kSwz) * gx + (int)blockIdx.x;
    const int bx  = lin / gm;
    const int by  = grp * kSwz + (lin - bx * gm);

    const int m0     = by * 64;
    const int n0     = bx * kSgnTN;
    const int am     = m0 + st_row;
    const int bn     = n0 + st_row;
    const bool am_ok = (am < M);
    const bool bn_ok = (bn < N);
    const size_t b_rb = (size_t)G * 64u;

    const int8_t*  a_ptr = A + (size_t)(am_ok ? am : 0) * a_ld + (size_t)st_stp * 16u;
    const uint8_t* b_ptr = W + (size_t)(bn_ok ? bn : 0) * b_rb + (size_t)st_stp * 8u;

    const bool is_sa = (tid < 64);
    const bool is_sb = (tid >= 64 && tid < 128);
    const bool sa_ok = is_sa && (m0 + tid < M);
    const bool sb_ok = is_sb && (n0 + (tid - 64) < N);
    const float*    as_ptr = AS + (size_t)(sa_ok ? (m0 + tid) : 0) * sa_ld;
    const uint16_t* bs_ptr = BS + (size_t)(sb_ok ? (n0 + (tid - 64)) : 0) * G;

    float   acc[4][4];
    int32_t sub[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    auto load_a = [&](int step) -> v10_u32x4 {
        if (!am_ok) return v10_u32x4{ 0u, 0u, 0u, 0u };
        return load_i8x16<A_ALIGN16, false>(a_ptr + (size_t)step * 64u);
    };
    auto load_b = [&](int step) -> v10_u32x2 {
        if (!bn_ok) return v10_u32x2{ 0u, 0u };
        return *(const __attribute__((address_space(1))) v10_u32x2*)(b_ptr + (size_t)step * 32u);
    };
    auto store_i8x16_lds = [&](v10_u32x4 dst[8], v10_u32x4 raw) {
        uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
        i8x4_to_i16x4(raw.x, h0, h1);
        i8x4_to_i16x4(raw.y, h2, h3);
        i8x4_to_i16x4(raw.z, h4, h5);
        i8x4_to_i16x4(raw.w, h6, h7);
        dst[st_c0] = v10_u32x4{ h0, h1, h2, h3 };
        dst[st_c1] = v10_u32x4{ h4, h5, h6, h7 };
    };
    auto store_ab = [&](const v10_u32x4& av, const v10_u32x2& bw) {
        store_i8x16_lds(sA[st_row], av);
        uint32_t b0, b1, b2, b3;
        unpack_i4x8_packed<IS_TABLE>(bw.x, b0, b1, t0, t1, t2, t3);
        unpack_i4x8_packed<IS_TABLE>(bw.y, b2, b3, t0, t1, t2, t3);
        store_i8x16_lds(sB[st_row], v10_u32x4{ b0, b1, b2, b3 });
    };
    auto mma_lds = [&]() {
        if constexpr (!IS_TABLE) {
            /* 2x-rate v_pk_mad_i16: two 32-element (16-pair) chunks, max 16*1024 = 16384 << 32767. */
#pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t p[4][4];
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kc    = kh * 4 + ks;
                    const int col_b = kc ^ tc_swz;
                    const int col_a = kc ^ tr_swz;
                    const v10_u32x4 b0 = sB[tc +  0][col_b];
                    const v10_u32x4 b1 = sB[tc + 16][col_b];
                    const v10_u32x4 b2 = sB[tc + 32][col_b];
                    const v10_u32x4 b3 = sB[tc + 48][col_b];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const v10_u32x4 a = sA[tr + i * 16][col_a];
                        if (ks == 0) {
                            p[i][0] = pk_mul_i16(a.x, b0.x);
                            p[i][1] = pk_mul_i16(a.x, b1.x);
                            p[i][2] = pk_mul_i16(a.x, b2.x);
                            p[i][3] = pk_mul_i16(a.x, b3.x);
                        } else {
                            p[i][0] = pk_mad_i16(a.x, b0.x, p[i][0]);
                            p[i][1] = pk_mad_i16(a.x, b1.x, p[i][1]);
                            p[i][2] = pk_mad_i16(a.x, b2.x, p[i][2]);
                            p[i][3] = pk_mad_i16(a.x, b3.x, p[i][3]);
                        }
                        p[i][0] = pk_mad_i16(a.y, b0.y, p[i][0]);
                        p[i][1] = pk_mad_i16(a.y, b1.y, p[i][1]);
                        p[i][2] = pk_mad_i16(a.y, b2.y, p[i][2]);
                        p[i][3] = pk_mad_i16(a.y, b3.y, p[i][3]);
                        p[i][0] = pk_mad_i16(a.z, b0.z, p[i][0]);
                        p[i][1] = pk_mad_i16(a.z, b1.z, p[i][1]);
                        p[i][2] = pk_mad_i16(a.z, b2.z, p[i][2]);
                        p[i][3] = pk_mad_i16(a.z, b3.z, p[i][3]);
                        p[i][0] = pk_mad_i16(a.w, b0.w, p[i][0]);
                        p[i][1] = pk_mad_i16(a.w, b1.w, p[i][1]);
                        p[i][2] = pk_mad_i16(a.w, b2.w, p[i][2]);
                        p[i][3] = pk_mad_i16(a.w, b3.w, p[i][3]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        sub[i][j] = mad_i32_i16_h2_add(p[i][j], sub[i][j]);
                }
            }
        } else {
#pragma unroll 1
            for (int kc = 0; kc < 8; ++kc) {
                const int col_b = kc ^ tc_swz;
                const int col_a = kc ^ tr_swz;
                const v10_u32x4 b0 = sB[tc +  0][col_b];
                const v10_u32x4 b1 = sB[tc + 16][col_b];
                const v10_u32x4 b2 = sB[tc + 32][col_b];
                const v10_u32x4 b3 = sB[tc + 48][col_b];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const v10_u32x4 a = sA[tr + i * 16][col_a];
                    sub[i][0] = dot2_i16x2(a.x, b0.x, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.x, b1.x, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.x, b2.x, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.x, b3.x, sub[i][3]);
                    sub[i][0] = dot2_i16x2(a.y, b0.y, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.y, b1.y, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.y, b2.y, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.y, b3.y, sub[i][3]);
                    sub[i][0] = dot2_i16x2(a.z, b0.z, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.z, b1.z, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.z, b2.z, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.z, b3.z, sub[i][3]);
                    sub[i][0] = dot2_i16x2(a.w, b0.w, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.w, b1.w, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.w, b2.w, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.w, b3.w, sub[i][3]);
                }
            }
        }
    };

    if (G > 0) {
        const v10_u32x4 av0 = load_a(0);
        const v10_u32x2 bw0 = load_b(0);
        store_ab(av0, bw0);
        if (is_sa)      sSA[0][tid]      = sa_ok ? ldg_f32(as_ptr) : 0.0f;
        else if (is_sb) sSB[0][tid - 64] = sb_ok ? bf16_to_f32((uint16_t)ldg_u16(bs_ptr)) : 0.0f;
        __syncthreads();
    }

    for (int g = 0; g < G; ++g) {
        const int sbuf = g & 1;
        const v10_u32x4 av1 = load_a(2 * g + 1);
        const v10_u32x2 bw1 = load_b(2 * g + 1);
        mma_lds();
        if (g + 1 < G) {
            if (is_sa)      sSA[sbuf ^ 1][tid]      = sa_ok ? ldg_f32(as_ptr + (g + 1)) : 0.0f;
            else if (is_sb) sSB[sbuf ^ 1][tid - 64] = sb_ok ? bf16_to_f32((uint16_t)ldg_u16(bs_ptr + (g + 1))) : 0.0f;
        }
        __syncthreads();
        store_ab(av1, bw1);
        __syncthreads();

        v10_u32x4 av_nxt{ 0u, 0u, 0u, 0u };
        v10_u32x2 bw_nxt{ 0u, 0u };
        if (g + 1 < G) {
            av_nxt = load_a(2 * g + 2);
            bw_nxt = load_b(2 * g + 2);
        }
        mma_lds();

        const float sa0 = sSA[sbuf][tr +  0], sa1 = sSA[sbuf][tr + 16];
        const float sa2 = sSA[sbuf][tr + 32], sa3 = sSA[sbuf][tr + 48];
        const float sb0 = sSB[sbuf][tc +  0], sb1 = sSB[sbuf][tc + 16];
        const float sb2 = sSB[sbuf][tc + 32], sb3 = sSB[sbuf][tc + 48];
        acc[0][0] = acc[0][0] + ((float)sub[0][0] * sa0) * sb0; sub[0][0] = 0;
        acc[0][1] = acc[0][1] + ((float)sub[0][1] * sa0) * sb1; sub[0][1] = 0;
        acc[0][2] = acc[0][2] + ((float)sub[0][2] * sa0) * sb2; sub[0][2] = 0;
        acc[0][3] = acc[0][3] + ((float)sub[0][3] * sa0) * sb3; sub[0][3] = 0;
        acc[1][0] = acc[1][0] + ((float)sub[1][0] * sa1) * sb0; sub[1][0] = 0;
        acc[1][1] = acc[1][1] + ((float)sub[1][1] * sa1) * sb1; sub[1][1] = 0;
        acc[1][2] = acc[1][2] + ((float)sub[1][2] * sa1) * sb2; sub[1][2] = 0;
        acc[1][3] = acc[1][3] + ((float)sub[1][3] * sa1) * sb3; sub[1][3] = 0;
        acc[2][0] = acc[2][0] + ((float)sub[2][0] * sa2) * sb0; sub[2][0] = 0;
        acc[2][1] = acc[2][1] + ((float)sub[2][1] * sa2) * sb1; sub[2][1] = 0;
        acc[2][2] = acc[2][2] + ((float)sub[2][2] * sa2) * sb2; sub[2][2] = 0;
        acc[2][3] = acc[2][3] + ((float)sub[2][3] * sa2) * sb3; sub[2][3] = 0;
        acc[3][0] = acc[3][0] + ((float)sub[3][0] * sa3) * sb0; sub[3][0] = 0;
        acc[3][1] = acc[3][1] + ((float)sub[3][1] * sa3) * sb1; sub[3][1] = 0;
        acc[3][2] = acc[3][2] + ((float)sub[3][2] * sa3) * sb2; sub[3][2] = 0;
        acc[3][3] = acc[3][3] + ((float)sub[3][3] * sa3) * sb3; sub[3][3] = 0;

        if (g + 1 < G) {
            __syncthreads();
            store_ab(av_nxt, bw_nxt);
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

/* Zero-LDS, zero-barrier 2-row/wave64 NT streaming decode for kSigned i2 (M <= 4):
 * 2 lanes/group x 32 groups/wave64 x 16B/lane = 1024B contiguous NT load per wave64. */
template <int MT, bool A_ALIGN16>
__global__ __launch_bounds__(kSgnStreamThreads) void iqr_s2_stream_nt_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld) {
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & (kWave - 1);
    const int wave   = tid >> 6;
    const int g_lane = lane >> 1; /* 0..31: 32 groups in parallel */
    const int hl     = lane & 1;  /* 0..1 : first/second 16B (64 weights) */

    const int n0 = (int)blockIdx.x * kSgnStreamRowsBlk + wave * kSgnStreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 32u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)hl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)hl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    for (int g = g_lane; g < G; g += 32) {
        const v10_u32x4 bq0 = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)g * 32u));
        const v10_u32x4 bq1 = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)g * 32u));
        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };

        const float sb0 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const size_t k_off = (size_t)g * kBlock + (size_t)hl * 64u;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i2x16_packed(bw0[u], w00, w01, w02, w03);
            unpack_i2x16_packed(bw1[u], w10, w11, w12, w13);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const v10_u32x4 av = load_i8x16<A_ALIGN16, false>(
                    A + (size_t)mr * a_ld + k_off + (size_t)u * 16u);
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const int32_t tot0 = v10_xor_sum_i32<2>(sub0[m]);
            const int32_t tot1 = v10_xor_sum_i32<2>(sub1[m]);
            if (hl == 0) {
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
                acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa) * sb1;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (hl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v10_xor_lane<2>(v0);
        v0 = v0 + v10_xor_lane<4>(v0);
        v0 = v0 + v10_xor_lane<8>(v0);
        v0 = v0 + v10_xor_lane<16>(v0);
        v0 = v0 + v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (hl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v10_xor_lane<2>(v1);
        v1 = v1 + v10_xor_lane<4>(v1);
        v1 = v1 + v10_xor_lane<8>(v1);
        v1 = v1 + v10_xor_lane<16>(v1);
        v1 = v1 + v10_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Single-stage LDS-cached NT streaming decode for kSigned i2 (M = 2..4, MT*K <= 32 KiB). */
template <int MT, bool A_ALIGN16>
__global__ __launch_bounds__(kSgnLdsThreads) void iqr_s2_stream_nt_lds_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld) {
    extern __shared__ __align__(16) v10_u32x4 sA4[];
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & (kWave - 1);
    const int wave   = tid >> 6;
    const int g_lane = lane >> 1;
    const int hl     = lane & 1;
    const int K16    = G << 3;

    const int total16 = MT * K16;
    for (int idx = tid; idx < total16; idx += kSgnLdsThreads) {
        const int r  = idx / K16;
        const int s  = idx - r * K16;
        const int rr = (r < M) ? r : (M - 1);
        sA4[idx] = load_i8x16<A_ALIGN16, false>(A + (size_t)rr * a_ld + (size_t)s * 16u);
    }
    __syncthreads();

    const int n0 = (int)blockIdx.x * kSgnLdsRowsBlk + wave * kSgnLdsNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 32u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)hl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)hl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    for (int g = g_lane; g < G; g += 32) {
        const v10_u32x4 bq0 = __builtin_nontemporal_load((const v10_u32x4*)(b0_base + (size_t)g * 32u));
        const v10_u32x4 bq1 = __builtin_nontemporal_load((const v10_u32x4*)(b1_base + (size_t)g * 32u));
        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };

        const float sb0 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const int s_off = (g << 3) + (hl << 2);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i2x16_packed(bw0[u], w00, w01, w02, w03);
            unpack_i2x16_packed(bw1[u], w10, w11, w12, w13);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const v10_u32x4 av = sA4[m * K16 + s_off + u];
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const int32_t tot0 = v10_xor_sum_i32<2>(sub0[m]);
            const int32_t tot1 = v10_xor_sum_i32<2>(sub1[m]);
            if (hl == 0) {
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
                acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa) * sb1;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (hl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v10_xor_lane<2>(v0);
        v0 = v0 + v10_xor_lane<4>(v0);
        v0 = v0 + v10_xor_lane<8>(v0);
        v0 = v0 + v10_xor_lane<16>(v0);
        v0 = v0 + v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (hl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v10_xor_lane<2>(v1);
        v1 = v1 + v10_xor_lane<4>(v1);
        v1 = v1 + v10_xor_lane<8>(v1);
        v1 = v1 + v10_xor_lane<16>(v1);
        v1 = v1 + v10_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Tiled kernel for kSigned i2 (M > 4): TM in {16, 64}, TN=64, KC=64, V10_WAVES(2), 0 spills. */
template <int TM, bool A_ALIGN16, bool B_NT>
__global__ __launch_bounds__(kSgnTileThreads) V10_WAVES(2) void iqr_s2_tiled_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld) {
    static_assert(TM == 16 || TM == 64, "TM must be 16 or 64");
    constexpr int MI = TM / 16;

    /* Vega 10 (gfx900) Phase 2: 2x-rate v_pk_mad_i16 (21.9 TOPS peak, 100% bit-exact!).
     * For s2 weights [-2, 1] * i8 [-128, 127], |w*a| <= 256, so all 32 pairs (64 K-elements)
     * sum to <= 8192 << 32767 in int16x2 with a single int32 fold per 64-element half! */
    __shared__ __align__(16) v10_u32x4 sA[TM][8];
    __shared__ __align__(16) v10_u32x4 sB[kSgnTN][8];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int tr_swz = tr & 7;
    const int tc_swz = tc & 7;
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kSgnTN;
    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const int st_swz = st_row & 7;
    const int st_c0  = (st_stp * 2 + 0) ^ st_swz;
    const int st_c1  = (st_stp * 2 + 1) ^ st_swz;
    const size_t b_rb = (size_t)G * 32u;

    float acc[MI][4];
    int32_t sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    auto store_i8x16_lds = [&](v10_u32x4 dst[8], v10_u32x4 raw) {
        uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
        i8x4_to_i16x4(raw.x, h0, h1);
        i8x4_to_i16x4(raw.y, h2, h3);
        i8x4_to_i16x4(raw.z, h4, h5);
        i8x4_to_i16x4(raw.w, h6, h7);
        dst[st_c0] = v10_u32x4{ h0, h1, h2, h3 };
        dst[st_c1] = v10_u32x4{ h4, h5, h6, h7 };
    };

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kBlock + (size_t)half * 64u;

            if (st_row < TM) {
                const int am = m0 + st_row;
                if (am < M) {
                    const v10_u32x4 av = load_i8x16<A_ALIGN16, false>(
                        A + (size_t)am * a_ld + k_base + (size_t)st_stp * 16u);
                    store_i8x16_lds(sA[st_row], av);
                } else {
                    sA[st_row][st_c0] = v10_u32x4{ 0u, 0u, 0u, 0u };
                    sA[st_row][st_c1] = v10_u32x4{ 0u, 0u, 0u, 0u };
                }
            }

            const int bn = n0 + st_row;
            if (bn < N) {
                const uint32_t* bp = (const uint32_t*)(W + (size_t)bn * b_rb + (k_base >> 2) +
                                                       (size_t)st_stp * 4u);
                const uint32_t w = B_NT ? __builtin_nontemporal_load(bp) : ldg_u32(bp);
                uint32_t b0, b1, b2, b3;
                unpack_i2x16_packed(w, b0, b1, b2, b3);
                store_i8x16_lds(sB[st_row], v10_u32x4{ b0, b1, b2, b3 });
            } else {
                sB[st_row][st_c0] = v10_u32x4{ 0u, 0u, 0u, 0u };
                sB[st_row][st_c1] = v10_u32x4{ 0u, 0u, 0u, 0u };
            }
            __syncthreads();

            uint32_t p[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = 0u;
            }
#pragma unroll 1
            for (int kc = 0; kc < 8; ++kc) {
                const int col_b = kc ^ tc_swz;
                const int col_a = kc ^ tr_swz;
                const v10_u32x4 b0 = sB[tc +  0][col_b];
                const v10_u32x4 b1 = sB[tc + 16][col_b];
                const v10_u32x4 b2 = sB[tc + 32][col_b];
                const v10_u32x4 b3 = sB[tc + 48][col_b];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v10_u32x4 a = sA[tr + i * 16][col_a];
                    p[i][0] = pk_mad_i16(a.x, b0.x, p[i][0]);
                    p[i][1] = pk_mad_i16(a.x, b1.x, p[i][1]);
                    p[i][2] = pk_mad_i16(a.x, b2.x, p[i][2]);
                    p[i][3] = pk_mad_i16(a.x, b3.x, p[i][3]);
                    p[i][0] = pk_mad_i16(a.y, b0.y, p[i][0]);
                    p[i][1] = pk_mad_i16(a.y, b1.y, p[i][1]);
                    p[i][2] = pk_mad_i16(a.y, b2.y, p[i][2]);
                    p[i][3] = pk_mad_i16(a.y, b3.y, p[i][3]);
                    p[i][0] = pk_mad_i16(a.z, b0.z, p[i][0]);
                    p[i][1] = pk_mad_i16(a.z, b1.z, p[i][1]);
                    p[i][2] = pk_mad_i16(a.z, b2.z, p[i][2]);
                    p[i][3] = pk_mad_i16(a.z, b3.z, p[i][3]);
                    p[i][0] = pk_mad_i16(a.w, b0.w, p[i][0]);
                    p[i][1] = pk_mad_i16(a.w, b1.w, p[i][1]);
                    p[i][2] = pk_mad_i16(a.w, b2.w, p[i][2]);
                    p[i][3] = pk_mad_i16(a.w, b3.w, p[i][3]);
                }
            }
#pragma unroll
            for (int i = 0; i < MI; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    sub[i][j] = mad_i32_i16_h2_add(p[i][j], sub[i][j]);
            }
            __syncthreads();
        }

        float sa[MI], sb[4];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 16;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + g) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * G + g)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

/* ---- B = 3 (kSigned i3, 16x128 tile-SOA) kernels ---- */

/* Tile-SOA NT streaming decode for kSigned i3 (M <= 4):
 * One block owns one 16-row tile (rt = blockIdx.x) with KW wave64s striding across kb.
 * Every weight load is a 100% contiguous 256B (4 exact 64B cache lines) NT transaction,
 * with 1-step software prefetch across kb + KW. */
template <uint32_t MT, uint32_t KW, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) void iqr_s3_decode_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    __shared__ float s_red[KW][16u * MT];
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;
    const uint32_t r    = lane >> 2;  /* 0..15: row within 16-row tile */
    const uint32_t kl   = lane & 3u;  /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t rt   = (uint32_t)blockIdx.x;
    const uint32_t row0 = rt * 16u;

    float acc[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) acc[m] = 0.0f;

    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    if (wave < nkb) {
        const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt * nkb + wave) * 768u);
        w0 = __builtin_nontemporal_load(t0 +   0u + lane);
        w1 = __builtin_nontemporal_load(t0 +  64u + lane);
        w2 = __builtin_nontemporal_load(t0 + 128u + lane);
    }

    for (uint32_t kb = wave; kb < nkb; kb += KW) {
        const uint32_t cw0 = w0, cw1 = w1, cw2 = w2;
        const uint32_t kbn = kb + KW;
        if (kbn < nkb) {
            const uint32_t* tn = (const uint32_t*)(W + ((size_t)rt * nkb + kbn) * 768u);
            w0 = __builtin_nontemporal_load(tn +   0u + lane);
            w1 = __builtin_nontemporal_load(tn +  64u + lane);
            w2 = __builtin_nontemporal_load(tn + 128u + lane);
        }

        uint32_t wd[8];
        unpack_i3x32_packed<IS_TABLE>(cw0, cw1, cw2, wd, tbl_lo, tbl_hi);

        const float sb = (kl == 0u)
            ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)rt * nkb + kb) * 16u + r))
            : 0.0f;
        const size_t k_off = (size_t)kb * kBlock + (size_t)kl * 32u;

#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr  = (m < M) ? m : (M - 1u);
            const int8_t* ap   = A + (size_t)mr * a_ld + k_off;
            const v10_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v10_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);

            int32_t sub = 0;
            sub = sdot4_i8x4(a0.x, wd[0], sub);
            sub = sdot4_i8x4(a0.y, wd[1], sub);
            sub = sdot4_i8x4(a0.z, wd[2], sub);
            sub = sdot4_i8x4(a0.w, wd[3], sub);
            sub = sdot4_i8x4(a1.x, wd[4], sub);
            sub = sdot4_i8x4(a1.y, wd[5], sub);
            sub = sdot4_i8x4(a1.z, wd[6], sub);
            sub = sdot4_i8x4(a1.w, wd[7], sub);

            const int32_t tot = v10_xor_sum_i32<4>(sub);
            if (kl == 0u) {
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + kb);
                acc[m] = acc[m] + ((float)tot * sa) * sb;
            }
        }
    }

    if (kl == 0u) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) s_red[wave][r * MT + m] = acc[m];
    }
    __syncthreads();

    if (tid < 16u * MT) {
        const uint32_t q = tid / MT;
        const uint32_t m = tid % MT;
        if (m < M) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + s_red[w][tid];
            Y[(size_t)m * y_ld + row0 + q] = f32_to_bf16(v);
        }
    }
}

/* Zero-dynamic-LDS 2-tile/wave64 (32-row) decode for kSigned i3 (M = 2..4):
 * Each wave64 loads A[MT, 32] once from L1 (broadcast across 16 rows/tile x 2 tiles = 32-way
 * A reuse!), 1-step prefetches both 768B tiles, and eliminates inner-loop xor_sum via linearity. */
template <uint32_t MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(256) V10_WAVES(4) void iqr_s3_decode_nr2_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    __shared__ float s_red[4][32u * MT];
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;          /* 0..3: K-stride wave */
    const uint32_t r     = lane >> 2;         /* 0..15: row within 16-row tile */
    const uint32_t kl    = lane & 3u;         /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t rt0   = (uint32_t)blockIdx.x * 2u;
    const uint32_t rt1   = rt0 + 1u;
    const bool ok0       = (rt0 * 16u < N);
    const bool ok1       = (rt1 * 16u < N);

    float acc0[MT], acc1[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t w0a = 0u, w1a = 0u, w2a = 0u;
    uint32_t w0b = 0u, w1b = 0u, w2b = 0u;
    if (kw < nkb) {
        if (ok0) {
            const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kw) * 768u);
            w0a = __builtin_nontemporal_load(t0 +   0u + lane);
            w1a = __builtin_nontemporal_load(t0 +  64u + lane);
            w2a = __builtin_nontemporal_load(t0 + 128u + lane);
        }
        if (ok1) {
            const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kw) * 768u);
            w0b = __builtin_nontemporal_load(t1 +   0u + lane);
            w1b = __builtin_nontemporal_load(t1 +  64u + lane);
            w2b = __builtin_nontemporal_load(t1 + 128u + lane);
        }
    }

    for (uint32_t kb = kw; kb < nkb; kb += 4u) {
        const uint32_t cw0a = w0a, cw1a = w1a, cw2a = w2a;
        const uint32_t cw0b = w0b, cw1b = w1b, cw2b = w2b;
        const uint32_t kbn = kb + 4u;
        if (kbn < nkb) {
            if (ok0) {
                const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kbn) * 768u);
                w0a = __builtin_nontemporal_load(t0 +   0u + lane);
                w1a = __builtin_nontemporal_load(t0 +  64u + lane);
                w2a = __builtin_nontemporal_load(t0 + 128u + lane);
            }
            if (ok1) {
                const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kbn) * 768u);
                w0b = __builtin_nontemporal_load(t1 +   0u + lane);
                w1b = __builtin_nontemporal_load(t1 +  64u + lane);
                w2b = __builtin_nontemporal_load(t1 + 128u + lane);
            }
        }

        uint32_t wda[8], wdb[8];
        if constexpr (IS_TABLE) {
            uint32_t vlo = tbl_lo;
            asm volatile("" : "+v"(vlo));
            unpack_i3x32_packed<true>(cw0a, cw1a, cw2a, wda, vlo, tbl_hi);
            unpack_i3x32_packed<true>(cw0b, cw1b, cw2b, wdb, vlo, tbl_hi);
        } else {
            unpack_i3x32_packed<false>(cw0a, cw1a, cw2a, wda, 0u, 0u);
            unpack_i3x32_packed<false>(cw0b, cw1b, cw2b, wdb, 0u, 0u);
        }

        const float sb0 = ok0 ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kb) * 16u + r)) : 0.0f;
        const float sb1 = ok1 ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kb) * 16u + r)) : 0.0f;
        const size_t k_off = (size_t)kb * kBlock + (size_t)kl * 32u;

#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr = (m < M) ? m : (M - 1u);
            const int8_t* ap  = A + (size_t)mr * a_ld + k_off;
            const v10_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v10_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            const float sa = ldg_f32(AS + (size_t)mr * sa_ld + kb);

            int32_t s0 = 0, s1 = 0;
            s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
            s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
            s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
            s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
            s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
            s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
            s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
            s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);

            if constexpr (MT == 8u) {
                acc0[m] = acc0[m] + ((float)s0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)s1 * sa) * sb1;
            } else {
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
            }
        }
    }

#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v10_xor_lane<1>(v0);
        v0 = v0 + v10_xor_lane<2>(v0);
        float v1 = acc1[m];
        v1 = v1 + v10_xor_lane<1>(v1);
        v1 = v1 + v10_xor_lane<2>(v1);
        if (kl == 0u) {
            s_red[kw][r * MT + m]          = v0;
            s_red[kw][(16u + r) * MT + m]  = v1;
        }
    }
    __syncthreads();

    if (tid < 32u * MT) {
        const uint32_t q  = tid / MT;
        const uint32_t m  = tid - q * MT;
        const uint32_t out_n = rt0 * 16u + q;
        if (m < M && out_n < N) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) v = v + s_red[w][tid];
            Y[(size_t)m * y_ld + out_n] = f32_to_bf16(v);
        }
    }
}

/* Wave-private LDS-cached A + register-streaming 2-tile/wave64 (32-row) decode for kSigned i3 (M = 5..8):
 *   - Solves BOTH bottlenecks of M=5..8 on MI25:
 *     (1) Caches A[MT, 128] + AS[MT] ONCE per 32 N-rows in 4.7 KiB wave-private LDS (zero L1 thrashing!).
 *     (2) Unpacks W directly in registers (zero sB LDS round-trip, zero __syncthreads inside K-loop!).
 *   - ds_read_b128 from sA[kw][m][kl*8] is 100% broadcast across 16 rows with 0 bank conflicts.
 *   - ~64 VGPRs, 4.7 KiB LDS -> V10_WAVES(3), 0 VGPR spills. */
template <uint32_t MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(256) V10_WAVES(3) void iqr_s3_decode_nr2_sa_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(MT == 8u || MT == 16u, "MT must be 8 or 16");
    const uint32_t m_base = (uint32_t)blockIdx.y * MT;
    if (m_base >= M) return;
    const uint32_t m_rem = (M - m_base < MT) ? (M - m_base) : MT;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }
    union Shared {
        struct {
            __align__(16) uint32_t sA[4][MT][36];
            __align__(16) float    sSA[4][MT];
        } k;
        float sRed[4][32u * MT];
    };
    __shared__ Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;          /* 0..3: K-stride wave */
    const uint32_t r     = lane >> 2;         /* 0..15: row within 16-row tile */
    const uint32_t kl    = lane & 3u;         /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t rt0   = (uint32_t)blockIdx.x * 2u;
    const uint32_t rt1   = rt0 + 1u;
    const bool ok0       = (rt0 * 16u < N);
    const bool ok1       = (rt1 * 16u < N);

    float acc0[MT], acc1[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t w0a = 0u, w1a = 0u, w2a = 0u;
    uint32_t w0b = 0u, w1b = 0u, w2b = 0u;
    uint16_t s0p = 0u, s1p = 0u;
    if (kw < nkb) {
        if (ok0) {
            const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kw) * 768u);
            w0a = __builtin_nontemporal_load(t0 +   0u + lane);
            w1a = __builtin_nontemporal_load(t0 +  64u + lane);
            w2a = __builtin_nontemporal_load(t0 + 128u + lane);
            if constexpr (MT <= 8u) s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kw) * 16u + r);
        }
        if (ok1) {
            const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kw) * 768u);
            w0b = __builtin_nontemporal_load(t1 +   0u + lane);
            w1b = __builtin_nontemporal_load(t1 +  64u + lane);
            w2b = __builtin_nontemporal_load(t1 + 128u + lane);
            if constexpr (MT <= 8u) s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kw) * 16u + r);
        }
    }

    for (uint32_t kb = kw; kb < nkb; kb += 4u) {
        const uint32_t cw0a = w0a, cw1a = w1a, cw2a = w2a;
        const uint32_t cw0b = w0b, cw1b = w1b, cw2b = w2b;
        const uint16_t cs0  = s0p, cs1  = s1p;
        const uint32_t kbn = kb + 4u;

        /* 1. Stage current-kb A into wave-private LDS FIRST (before next-kb HBM2 prefetch!). */
        if (r < MT) {
            const uint32_t mr = m_base + ((r < m_rem) ? r : (m_rem - 1u));
            const int8_t* ap  = A + (size_t)mr * a_ld + (size_t)kb * kBlock + (size_t)kl * 32u;
            const v10_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v10_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            *(v10_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 0u]) = a0;
            *(v10_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 4u]) = a1;
            if (kl == 0u) smem.k.sSA[kw][r] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        const float sb0 = ok0 ? bf16_to_f32((MT <= 8u) ? cs0 : (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kb) * 16u + r)) : 0.0f;
        const float sb1 = ok1 ? bf16_to_f32((MT <= 8u) ? cs1 : (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kb) * 16u + r)) : 0.0f;

        uint32_t wda[8], wdb[8];
        if constexpr (IS_TABLE) {
            uint32_t vlo = tbl_lo;
            asm volatile("" : "+v"(vlo));
            unpack_i3x32_packed<true>(cw0a, cw1a, cw2a, wda, vlo, tbl_hi);
            unpack_i3x32_packed<true>(cw0b, cw1b, cw2b, wdb, vlo, tbl_hi);
        } else {
            unpack_i3x32_packed<false>(cw0a, cw1a, cw2a, wda, 0u, 0u);
            unpack_i3x32_packed<false>(cw0b, cw1b, cw2b, wdb, 0u, 0u);
        }

        /* Wave64 lockstep barrier (orders sA writes before sA reads). */
        __builtin_amdgcn_wave_barrier();

        /* 2. Issue next-kb W + S prefetch RIGHT BEFORE sdot4 loop -> 0 vmcnt stalls during MACs! */
        if (kbn < nkb) {
            if (ok0) {
                const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kbn) * 768u);
                w0a = __builtin_nontemporal_load(t0 +   0u + lane);
                w1a = __builtin_nontemporal_load(t0 +  64u + lane);
                w2a = __builtin_nontemporal_load(t0 + 128u + lane);
                if constexpr (MT <= 8u) s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kbn) * 16u + r);
            }
            if (ok1) {
                const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kbn) * 768u);
                w0b = __builtin_nontemporal_load(t1 +   0u + lane);
                w1b = __builtin_nontemporal_load(t1 +  64u + lane);
                w2b = __builtin_nontemporal_load(t1 + 128u + lane);
                if constexpr (MT <= 8u) s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kbn) * 16u + r);
            }
        }

        if constexpr (MT <= 8u) {
            v10_u32x4 a0 = *(const v10_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 0u]);
            v10_u32x4 a1 = *(const v10_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 4u]);
            float sa = smem.k.sSA[kw][0];
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                v10_u32x4 a0n, a1n;
                float san = 0.0f;
                if (m + 1u < MT) {
                    a0n = *(const v10_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 0u]);
                    a1n = *(const v10_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 4u]);
                    san = smem.k.sSA[kw][m + 1u];
                }
                int32_t s0 = 0, s1 = 0;
                s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
                s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
                s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
                s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
                s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
                s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
                s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
                s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
                if (m + 1u < MT) { a0 = a0n; a1 = a1n; sa = san; }
            }
        } else {
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                const v10_u32x4 a0 = *(const v10_u32x4*)(&smem.k.sA[kw][m][kl * 8u + 0u]);
                int32_t s0 = 0, s1 = 0;
                s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
                s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
                s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
                s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
                const v10_u32x4 a1 = *(const v10_u32x4*)(&smem.k.sA[kw][m][kl * 8u + 4u]);
                const float sa = smem.k.sSA[kw][m];
                s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
                s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
                s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
                s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
            }
        }
        __builtin_amdgcn_wave_barrier();
    }

    __syncthreads();
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v10_xor_lane<1>(v0);
        v0 = v0 + v10_xor_lane<2>(v0);
        float v1 = acc1[m];
        v1 = v1 + v10_xor_lane<1>(v1);
        v1 = v1 + v10_xor_lane<2>(v1);
        if (kl == 0u) {
            smem.sRed[kw][r * MT + m]          = v0;
            smem.sRed[kw][(16u + r) * MT + m]  = v1;
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 32u * MT; idx += 256u) {
        const uint32_t q  = idx / MT;
        const uint32_t m  = idx - q * MT;
        const uint32_t out_n = rt0 * 16u + q;
        if (m < m_rem && out_n < N) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) v = v + smem.sRed[w][idx];
            Y[(size_t)(m_base + m) * y_ld + out_n] = f32_to_bf16(v);
        }
    }
}

/* Multi-wave K-strided zero-loop-barrier tiled kernel for kSigned i3 (5 <= M <= 16):
 * Operates directly on 16x128 Tile-SOA weights (768 B/tile), KC=128 (full scale group per step),
 * zero __syncthreads inside the K loop, 1-step software prefetch of (A, W, scales) overlapped
 * with sdot4 compute, and one final LDS reduction across KW waves.
 *   - TN=16, KW=4: 17.4 KiB LDS (3 blk/CU = 12 waves/CU), V10_WAVES(4), fills 60 CUs at N=512.
 *   - TN=32, KW=4: 26.1 KiB LDS (2 blk/CU = 8 waves/CU),  V10_WAVES(2), half the A traffic. */
constexpr uint32_t kS3M16Pad = 34u; /* 32 dwords + 2 pad: 8B-aligned, 0-conflict ds_read_b64 */

template <uint32_t TM, uint32_t TN, uint32_t KW, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) V10_WAVES((TM == 8u && TN == 16u) ? 4 : (TN == 16u ? 3 : 2)) void iqr_s3_m16_kw_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 8u || TM == 16u, "TM must be 8 or 16");
    static_assert(TN == 16u || TN == 32u, "TN must be 16 or 32");
    static_assert(KW == 2u || KW == 4u, "KW must be 2 or 4");
    constexpr uint32_t MI = TM / 4u;
    constexpr uint32_t NJ = TN / 16u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    union Shared {
        struct {
            uint32_t sA[KW][TM][kS3M16Pad];
            uint32_t sB[KW][TN][kS3M16Pad];
        } k;
        float sRed[KW][TM][TN];
    };
    __shared__ __align__(8) Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t wave  = tid >> 6;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t tr    = lane >> 4;          /* 0..3 */
    const uint32_t tc    = lane & 15u;         /* 0..15 */
    const uint32_t br    = lane >> 2;          /* 0..15: row within tile & A row */
    const uint32_t kl    = lane & 3u;          /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t m0    = (uint32_t)blockIdx.y * TM;
    const uint32_t n0    = (uint32_t)blockIdx.x * TN;
    const uint32_t rt0   = n0 >> 4;
    const bool a_in      = (br < TM);
    const bool a_ok      = a_in && (m0 + br < M);
    const int8_t* a_row_p = A + (size_t)(m0 + br) * a_ld + (size_t)kl * 32u;

    float acc[MI][NJ];
    int32_t sub[MI][NJ];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    v10_u32x4 a0_cur{ 0u, 0u, 0u, 0u }, a1_cur{ 0u, 0u, 0u, 0u };
    uint32_t w0_cur[NJ], w1_cur[NJ], w2_cur[NJ];
#pragma unroll
    for (uint32_t j = 0; j < NJ; ++j) { w0_cur[j] = 0u; w1_cur[j] = 0u; w2_cur[j] = 0u; }

    if (wave < nkb) {
        if (a_ok) {
            const int8_t* ap = a_row_p + (size_t)wave * kBlock;
            a0_cur = load_i8x16<A_ALIGN16, false>(ap);
            a1_cur = load_i8x16<A_ALIGN16, false>(ap + 16);
        }
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            if (n0 + j * 16u < N) {
                const uint32_t* t0 = (const uint32_t*)(W + ((size_t)(rt0 + j) * nkb + wave) * 768u);
                w0_cur[j] = __builtin_nontemporal_load(t0 +   0u + lane);
                w1_cur[j] = __builtin_nontemporal_load(t0 +  64u + lane);
                w2_cur[j] = __builtin_nontemporal_load(t0 + 128u + lane);
            }
        }
    }

    for (uint32_t kb = wave; kb < nkb; kb += KW) {
        const uint32_t kbn = kb + KW;
        if (a_in) {
            *(v10_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 0u]) = v10_u32x2{ a0_cur.x, a0_cur.y };
            *(v10_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 2u]) = v10_u32x2{ a0_cur.z, a0_cur.w };
            *(v10_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 4u]) = v10_u32x2{ a1_cur.x, a1_cur.y };
            *(v10_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 6u]) = v10_u32x2{ a1_cur.z, a1_cur.w };
        }
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur[j], w1_cur[j], w2_cur[j], wd, tbl_lo, tbl_hi);
            *(v10_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 0u]) = v10_u32x2{ wd[0], wd[1] };
            *(v10_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 2u]) = v10_u32x2{ wd[2], wd[3] };
            *(v10_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 4u]) = v10_u32x2{ wd[4], wd[5] };
            *(v10_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 6u]) = v10_u32x2{ wd[6], wd[7] };
        }

        /* Prefetch next group (kb + KW) + scales for kb while waiting/computing */
        if (kbn < nkb) {
            if (a_ok) {
                const int8_t* ap = a_row_p + (size_t)kbn * kBlock;
                a0_cur = load_i8x16<A_ALIGN16, false>(ap);
                a1_cur = load_i8x16<A_ALIGN16, false>(ap + 16);
            }
#pragma unroll
            for (uint32_t j = 0; j < NJ; ++j) {
                if (n0 + j * 16u < N) {
                    const uint32_t* tn = (const uint32_t*)(W + ((size_t)(rt0 + j) * nkb + kbn) * 768u);
                    w0_cur[j] = __builtin_nontemporal_load(tn +   0u + lane);
                    w1_cur[j] = __builtin_nontemporal_load(tn +  64u + lane);
                    w2_cur[j] = __builtin_nontemporal_load(tn + 128u + lane);
                }
            }
        }
        float sa[MI], sb[NJ];
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t m = m0 + tr + i * 4u;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + kb) : 0.0f;
        }
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            sb[j] = (n0 + j * 16u + tc < N)
                ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)(rt0 + j) * nkb + kb) * 16u + tc))
                : 0.0f;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (uint32_t kc = 0; kc < 32u; kc += 2u) {
            v10_u32x2 bf[NJ];
#pragma unroll
            for (uint32_t j = 0; j < NJ; ++j)
                bf[j] = *(const v10_u32x2*)(&smem.k.sB[wave][tc + j * 16u][kc]);
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) {
                const v10_u32x2 af = *(const v10_u32x2*)(&smem.k.sA[wave][tr + i * 4u][kc]);
#pragma unroll
                for (uint32_t j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < NJ; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            smem.sRed[wave][tr + i * 4u][tc + j * 16u] = acc[i][j];
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < TM * TN; idx += KW * kWave) {
        const uint32_t ml = idx / TN;
        const uint32_t nl = idx - ml * TN;
        const uint32_t m  = m0 + ml;
        const uint32_t n  = n0 + nl;
        if (m < M && n < N) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + smem.sRed[w][ml][nl];
            Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
        }
    }
}

/* Tiled kernel for kSigned i3 (M >= 9): TM in {16, 32, 64}, TN=64, KC=128.
 *   - FULL-PREF: prefetches W + A + AS + raw uint16_t S AFTER __syncthreads() (deferred bf16->f32
 *     at commit time eliminates vmcnt(0) barrier stalls inside the prefetch block).
 *   - Cooperative LDS scales (sSA[TM], sSB[64]) + pointer-increment addressing cut VGPRs to
 *     <= 62 (V10_WAVES(4), Occupancy=4, 0 spills!) for TM in {16, 32} (27.0 TOPS at M=32) and
 *     102 (V10_WAVES(2), Occupancy=2, 0 spills!) with 4x4 quarter-tile for TM=64 (29.0 TOPS). */
template <uint32_t TM, bool A_ALIGN16, bool B_NT, bool IS_TABLE = false>
__global__ __launch_bounds__(kIqrTileThreads) V10_WAVES((TM == 16u) ? 4 : ((TM <= 48u) ? 3 : 2)) void iqr_s3_tiled_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 16u || TM == 32u || TM == 48u || TM == 64u, "TM must be 16, 32, 48, or 64");
    constexpr uint32_t MI = TM / 16u;
    constexpr uint32_t kS3Pad16 = 36u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    __shared__ __align__(16) uint32_t sA[TM][kS3Pad16];
    __shared__ __align__(16) uint32_t sB[kIqrTN][kS3Pad16];
    __shared__ float sSA[TM];
    __shared__ float sSB[kIqrTN];

    const uint32_t tid        = (uint32_t)threadIdx.x;
    const uint32_t wave       = tid >> 6;
    const uint32_t lane       = tid & (kWave - 1u);
    uint32_t tr, tc;
    if constexpr (TM == 64u) {
        const uint32_t q  = lane >> 4;
        const uint32_t ql = lane & 15u;
        tr = (wave & 1u) * 8u + (q & 1u) * 4u + (ql >> 2);
        tc = (wave >> 1) * 8u + (q >> 1) * 4u + (ql & 3u);
    } else {
        tr = tid >> 4;
        tc = tid & 15u;
    }
    const uint32_t br         = lane >> 2;
    const uint32_t kl         = lane & 3u;
    const uint32_t a_row_base = tid >> 3;
    const uint32_t a_stp      = tid & 7u;

    const uint32_t m0        = (uint32_t)blockIdx.y * TM;
    const uint32_t n0        = (uint32_t)blockIdx.x * kIqrTN;
    const uint32_t rt        = (n0 / 16u) + wave;
    const bool     tile_live = (rt * 16u < N);

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) { acc[i][j] = 0.0f; sub_i[i][j] = 0; }
    }

    const uint32_t* wp  = (const uint32_t*)(W + ((size_t)rt * nkb) * 768u) + lane;
    const bool a0_ok    = (a_row_base < TM) && (m0 + a_row_base < M);
    const int8_t* ap0   = A + (size_t)(a0_ok ? (m0 + a_row_base) : 0u) * a_ld + (size_t)a_stp * 16u;
    const bool a1_ok    = (TM > 32u) && (a_row_base + 32u < TM) && (m0 + a_row_base + 32u < M);
    const int8_t* ap1   = A + (size_t)(a1_ok ? (m0 + a_row_base + 32u) : 0u) * a_ld + (size_t)a_stp * 16u;
    const bool is_sa    = (tid < TM);
    const bool is_sb    = (tid >= TM && tid < TM + kIqrTN);
    const bool sa_ok    = is_sa && (m0 + tid < M);
    const uint32_t sb_c = is_sb ? (n0 + (tid - TM)) : 0u;
    const bool sb_ok    = is_sb && (sb_c < N);
    /* Unified scale pointer (1 VGPR pair + 1 raw VGPR instead of 2 pairs + 2 regs -> 0 spills at W4!) */
    const uintptr_t sc_ptr0 = is_sa
        ? (uintptr_t)(AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld)
        : (uintptr_t)(S + ((size_t)(sb_ok ? (sb_c / 16u) : 0u) * nkb) * 16u + (sb_ok ? (sb_c & 15u) : 0u));
    const uintptr_t sc_step = is_sa ? sizeof(float) : (16u * sizeof(uint16_t));
    uintptr_t sc_ptr = sc_ptr0;

    uint32_t w0_cur = 0u, w1_cur = 0u, w2_cur = 0u;
    v10_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v10_u32x4 ac1{ 0u, 0u, 0u, 0u };
    uint32_t sc_raw = 0u;

    if (nkb > 0u) {
        if (tile_live) {
            w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
            w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
            w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
        }
        if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
        if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
        if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
        else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
    }

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        if (a_row_base < TM) *(v10_u32x4*)(&sA[a_row_base][a_stp * 4u]) = ac0;
        if constexpr (TM > 32u) { if (a_row_base + 32u < TM) *(v10_u32x4*)(&sA[a_row_base + 32u][a_stp * 4u]) = ac1; }
        if (is_sa)      sSA[tid] = __uint_as_float(sc_raw);
        else if (is_sb) sSB[tid - TM] = bf16_to_f32((uint16_t)sc_raw);
        if (tile_live) {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur, w1_cur, w2_cur, wd, tbl_lo, tbl_hi);
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v10_u32x4{ wd[0], wd[1], wd[2], wd[3] };
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v10_u32x4{ wd[4], wd[5], wd[6], wd[7] };
        } else {
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v10_u32x4{ 0u, 0u, 0u, 0u };
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v10_u32x4{ 0u, 0u, 0u, 0u };
        }
        __syncthreads();

        if (kb + 1u < nkb) {
            wp  += 192u;
            ap0 += kBlock;
            if constexpr (TM > 32u) ap1 += kBlock;
            sc_ptr += sc_step;
            if (tile_live) {
                w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
                w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
                w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
            }
            if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
            if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
            if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
            else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
        }

        if constexpr (TM == 32u) {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
#pragma unroll
                for (uint32_t j0 = 0; j0 < 4u; j0 += 2u) {
                    const v10_u32x4 b0 = *(const v10_u32x4*)(&sB[tc + (j0 + 0u) * 16u][kc]);
                    const v10_u32x4 b1 = *(const v10_u32x4*)(&sB[tc + (j0 + 1u) * 16u][kc]);
#pragma unroll
                    for (uint32_t i = 0; i < 2u; ++i) {
                        const v10_u32x4 af = *(const v10_u32x4*)(&sA[tr + i * 16u][kc]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.x, b0.x, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.y, b0.y, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.z, b0.z, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.w, b0.w, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.x, b1.x, sub_i[i][j0 + 1u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.y, b1.y, sub_i[i][j0 + 1u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.z, b1.z, sub_i[i][j0 + 1u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.w, b1.w, sub_i[i][j0 + 1u]);
                    }
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                v10_u32x4 bf[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) bf[j] = *(const v10_u32x4*)(&sB[tc + j * 16u][kc]);
#pragma unroll
                for (uint32_t i = 0; i < MI; ++i) {
                    const v10_u32x4 af = *(const v10_u32x4*)(&sA[tr + i * 16u][kc]);
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        sub_i[i][j] = sdot4_i8x4(af.x, bf[j].x, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.y, bf[j].y, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.z, bf[j].z, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.w, bf[j].w, sub_i[i][j]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const float sai = sSA[tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = __builtin_fmaf((float)sub_i[i][j], sai * sSB[tc + j * 16u], acc[i][j]);
                sub_i[i][j] = 0;
            }
        }
        if (kb + 1u < nkb) __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t m = m0 + tr + i * 16u;
        if (m >= M) continue;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t n = n0 + tc + j * 16u;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

/* Per-(device, stream, Y) split-K workspace pool (AQL-recording safe: allocated & zeroed once
 * off-stream, keyed by Y so unordered concurrent dispatches to distinct Y never collide). */
struct IqrSplitKKey {
    int         dev;
    hipStream_t stream;
    const void* out;
    bool operator<(const IqrSplitKKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        if (stream != o.stream) return stream < o.stream;
        return out < o.out;
    }
};
struct IqrSplitKWs {
    float*    partials = nullptr;
    uint32_t* counters = nullptr;
    size_t    part_cap = 0;
    size_t    ctr_cap  = 0;
};
static bool get_iqr_splitk_ws(hipStream_t stream, const void* out, size_t need_floats,
                              size_t need_ctrs, float** out_partials, uint32_t** out_counters) {
    static std::mutex mu;
    static std::map<IqrSplitKKey, IqrSplitKWs> pool;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return false; }
    const IqrSplitKKey key{ dev, stream, out };

    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = pool.find(key);
        if (it != pool.end() && it->second.part_cap >= need_floats && it->second.ctr_cap >= need_ctrs) {
            *out_partials = it->second.partials;
            *out_counters = it->second.counters;
            return true;
        }
    }

    const size_t alloc_floats = (need_floats > (size_t)4 * 64 * 34816) ? need_floats : (size_t)4 * 64 * 34816;
    const size_t alloc_ctrs   = (need_ctrs > 4096u) ? need_ctrs : 4096u;
    float*    p_part = nullptr;
    uint32_t* p_ctr  = nullptr;
    if (hipMalloc((void**)&p_part, alloc_floats * sizeof(float)) != hipSuccess || !p_part) {
        (void)hipGetLastError();
        return false;
    }
    if (hipMalloc((void**)&p_ctr, alloc_ctrs * sizeof(uint32_t)) != hipSuccess || !p_ctr) {
        (void)hipFree(p_part);
        (void)hipGetLastError();
        return false;
    }
    /* Zero counters synchronously off the compute stream: issuing hipMemsetAsync on `stream`
     * during first-time lazy allocation would record a one-time memset packet into an AQL pass
     * capture and fail replay verification on the next step. */
    if (hipMemset(p_ctr, 0, alloc_ctrs * sizeof(uint32_t)) != hipSuccess) {
        (void)hipFree(p_part);
        (void)hipFree(p_ctr);
        (void)hipGetLastError();
        return false;
    }

    std::lock_guard<std::mutex> lk(mu);
    auto& ws = pool[key];
    if (ws.part_cap >= need_floats && ws.ctr_cap >= need_ctrs) {
        (void)hipFree(p_part);
        (void)hipFree(p_ctr);
    } else {
        /* Never free an old buffer synchronously if a recorded graph might hold it; swap in larger. */
        ws.partials = p_part;
        ws.counters = p_ctr;
        ws.part_cap = alloc_floats;
        ws.ctr_cap  = alloc_ctrs;
    }
    *out_partials = ws.partials;
    *out_counters = ws.counters;
    return true;
}

/* Fused Split-K TM in {16, 32, 64}, TN=64 kSigned i3 GEMM:
 *   - FULL-PREF + LDS scales + deferred sb_raw + pointer-increment (V10_WAVES(4) for TM<=32,
 *     V10_WAVES(2) + 4x4 quarter-tile for TM=64, 0 VGPR spills).
 *   - Last arriving split-K WG reduces partials in fixed s=0..split_k-1 order (bit-deterministic)
 *     via coherent L2 volatile reads (GLC on gfx900) and resets its counter to 0. */
template <uint32_t TM, bool A_ALIGN16, bool B_NT, bool IS_TABLE = false>
__global__ __launch_bounds__(kIqrTileThreads) V10_WAVES((TM <= 32u) ? 4 : ((TM == 48u) ? 3 : 2)) void iqr_s3_tiled_splitk_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, float* __restrict__ partials, uint32_t* __restrict__ counters,
    uint32_t M, uint32_t N, uint32_t nkb, uint32_t split_k,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 16u || TM == 32u || TM == 48u || TM == 64u, "TM must be 16, 32, 48, or 64");
    constexpr uint32_t TN = 64u;
    constexpr uint32_t MI = TM / 16u;
    constexpr uint32_t kS3Pad16 = 36u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    __shared__ __align__(16) uint32_t sA[TM][kS3Pad16];
    __shared__ __align__(16) uint32_t sB[TN][kS3Pad16];
    __shared__ float sSA[TM];
    __shared__ float sSB[TN];
    __shared__ uint32_t s_arr;

    const uint32_t tid        = (uint32_t)threadIdx.x;
    const uint32_t wave       = tid >> 6;
    const uint32_t lane       = tid & (kWave - 1u);
    uint32_t tr, tc;
    if constexpr (TM == 64u) {
        const uint32_t q  = lane >> 4;
        const uint32_t ql = lane & 15u;
        tr = (wave & 1u) * 8u + (q & 1u) * 4u + (ql >> 2);
        tc = (wave >> 1) * 8u + (q >> 1) * 4u + (ql & 3u);
    } else {
        tr = tid >> 4;
        tc = tid & 15u;
    }
    const uint32_t br         = lane >> 2;
    const uint32_t kl         = lane & 3u;
    const uint32_t a_row_base = tid >> 3;
    const uint32_t a_stp      = tid & 7u;

    const uint32_t bx        = (uint32_t)blockIdx.x;
    const uint32_t by        = (uint32_t)blockIdx.y;
    const uint32_t bz        = (uint32_t)blockIdx.z;
    const uint32_t m0        = by * TM;
    const uint32_t n0        = bx * TN;
    const uint32_t rt        = (n0 / 16u) + wave;
    const bool     tile_live = (rt * 16u < N);

    const uint32_t kb_begin = (nkb * bz) / split_k;
    const uint32_t kb_end   = (nkb * (bz + 1u)) / split_k;

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) { acc[i][j] = 0.0f; sub_i[i][j] = 0; }
    }

    const uint32_t* wp  = (const uint32_t*)(W + ((size_t)rt * nkb + kb_begin) * 768u) + lane;
    const bool a0_ok    = (a_row_base < TM) && (m0 + a_row_base < M);
    const int8_t* ap0   = A + (size_t)(a0_ok ? (m0 + a_row_base) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool a1_ok    = (TM > 32u) && (a_row_base + 32u < TM) && (m0 + a_row_base + 32u < M);
    const int8_t* ap1   = A + (size_t)(a1_ok ? (m0 + a_row_base + 32u) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool is_sa    = (tid < TM);
    const bool is_sb    = (tid >= TM && tid < TM + TN);
    const bool sa_ok    = is_sa && (m0 + tid < M);
    const uint32_t sb_c = is_sb ? (n0 + (tid - TM)) : 0u;
    const bool sb_ok    = is_sb && (sb_c < N);
    /* Unified scale pointer (1 VGPR pair + 1 raw VGPR instead of 2 pairs + 2 regs -> 0 spills!) */
    const uintptr_t sc_ptr0 = is_sa
        ? (uintptr_t)(AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld + kb_begin)
        : (uintptr_t)(S + ((size_t)(sb_ok ? (sb_c / 16u) : 0u) * nkb + kb_begin) * 16u + (sb_ok ? (sb_c & 15u) : 0u));
    const uintptr_t sc_step = is_sa ? sizeof(float) : (16u * sizeof(uint16_t));
    uintptr_t sc_ptr = sc_ptr0;

    uint32_t w0_cur = 0u, w1_cur = 0u, w2_cur = 0u;
    v10_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v10_u32x4 ac1{ 0u, 0u, 0u, 0u };
    uint32_t sc_raw = 0u;

    if (kb_begin < kb_end) {
        if (tile_live) {
            w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
            w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
            w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
        }
        if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
        if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
        if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
        else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
    }

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        if (a_row_base < TM) *(v10_u32x4*)(&sA[a_row_base][a_stp * 4u]) = ac0;
        if constexpr (TM > 32u) { if (a_row_base + 32u < TM) *(v10_u32x4*)(&sA[a_row_base + 32u][a_stp * 4u]) = ac1; }
        if (is_sa)      sSA[tid] = __uint_as_float(sc_raw);
        else if (is_sb) sSB[tid - TM] = bf16_to_f32((uint16_t)sc_raw);
        if (tile_live) {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur, w1_cur, w2_cur, wd, tbl_lo, tbl_hi);
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v10_u32x4{ wd[0], wd[1], wd[2], wd[3] };
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v10_u32x4{ wd[4], wd[5], wd[6], wd[7] };
        } else {
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v10_u32x4{ 0u, 0u, 0u, 0u };
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v10_u32x4{ 0u, 0u, 0u, 0u };
        }
        __syncthreads();

        if (kb + 1u < kb_end) {
            wp  += 192u;
            ap0 += kBlock;
            if constexpr (TM > 32u) ap1 += kBlock;
            sc_ptr += sc_step;
            if (tile_live) {
                w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
                w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
                w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
            }
            if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
            if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
            if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
            else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
        }

        if constexpr (TM == 32u) {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                const v10_u32x4 a0 = *(const v10_u32x4*)(&sA[tr][kc]);
                const v10_u32x4 a1 = *(const v10_u32x4*)(&sA[tr + 16u][kc]);
#pragma unroll
                for (uint32_t j0 = 0; j0 < 4u; j0 += 2u) {
                    const v10_u32x4 b0 = *(const v10_u32x4*)(&sB[tc + (j0 + 0u) * 16u][kc]);
                    const v10_u32x4 b1 = *(const v10_u32x4*)(&sB[tc + (j0 + 1u) * 16u][kc]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.x, b0.x, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.y, b0.y, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.z, b0.z, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.w, b0.w, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.x, b1.x, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.y, b1.y, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.z, b1.z, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.w, b1.w, sub_i[0][j0 + 1u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.x, b0.x, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.y, b0.y, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.z, b0.z, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.w, b0.w, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.x, b1.x, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.y, b1.y, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.z, b1.z, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.w, b1.w, sub_i[1][j0 + 1u]);
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                v10_u32x4 bf[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) bf[j] = *(const v10_u32x4*)(&sB[tc + j * 16u][kc]);
#pragma unroll
                for (uint32_t i = 0; i < MI; ++i) {
                    const v10_u32x4 af = *(const v10_u32x4*)(&sA[tr + i * 16u][kc]);
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        sub_i[i][j] = sdot4_i8x4(af.x, bf[j].x, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.y, bf[j].y, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.z, bf[j].z, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.w, bf[j].w, sub_i[i][j]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const float sai = sSA[tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = __builtin_fmaf((float)sub_i[i][j], sai * sSB[tc + j * 16u], acc[i][j]);
                sub_i[i][j] = 0;
            }
        }
        if (kb + 1u < kb_end) __syncthreads();
    }

    const uint32_t tile_id = by * (uint32_t)gridDim.x + bx;
    const size_t tile_stride = (size_t)TM * TN;
    float* const my_part = partials + ((size_t)tile_id * (size_t)split_k + (size_t)bz) * tile_stride;
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t r = tr + i * 16u;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            my_part[(size_t)r * TN + tc + j * 16u] = acc[i][j];
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_arr = __hip_atomic_fetch_add(&counters[tile_id], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    if (s_arr == split_k - 1u) {
        __threadfence();
        const volatile float* const base_p = partials + (size_t)tile_id * (size_t)split_k * tile_stride;
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t r = tr + i * 16u;
            const uint32_t m = m0 + r;
            if (m >= M) continue;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t c = tc + j * 16u;
                const uint32_t n = n0 + c;
                if (n >= N) continue;
                const size_t off = (size_t)r * TN + c;
                float sum = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    sum += base_p[(size_t)s * tile_stride + off];
                }
                Y[(size_t)m * y_ld + n] = f32_to_bf16(sum);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&counters[tile_id], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/* Fused Tiled Gated-SiLU + FWHT-128 + symmetric i8g kSigned i3 GEMM for M >= 9 (TM in {16, 32, 48, 64}):
 *   - FULL-PREF + LDS scales + deferred sb_raw + pointer-increment (V10_WAVES(4) for TM<=32,
 *     V10_WAVES(2) + 4x4 quarter-tile for TM=64, 0 VGPR spills).
 *   - Optional SPLIT_K eliminates 60-CU wave-quantization tail on N=17408 (272->544 WGs) and
 *     N=34816 (544->1088 WGs): last split reduces FP32 gate/up -> BF16 SiLU*up -> g_part -> FWHT-128. */
template <uint32_t TM, bool A_ALIGN16, bool SPLIT_K, bool IS_TABLE = false>
__global__ __launch_bounds__(kIqrTileThreads) V10_WAVES((TM <= 32u) ? 4 : ((TM == 48u) ? 3 : 2)) void iqr_s3_tiled_gated_fwht_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint8_t* __restrict__ Q, float* __restrict__ QS, uint16_t* __restrict__ O,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_ctr,
    uint16_t* __restrict__ g_part, uint32_t* __restrict__ g_ctr,
    uint32_t M, uint32_t n_half, uint32_t nkb, uint32_t split_k,
    uint32_t a_ld, uint32_t sa_ld, uint32_t q_ld, uint32_t qs_ld, uint32_t o_ld, int q_align4,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 16u || TM == 32u || TM == 48u || TM == 64u, "TM must be 16, 32, 48, or 64");
    constexpr uint32_t MI = TM / 16u;
    constexpr uint32_t kS3Pad16 = 36u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    __shared__ __align__(16) uint32_t sA[TM][kS3Pad16];
    __shared__ __align__(16) uint32_t sB[kIqrTN][kS3Pad16];
    __shared__ float sSA[TM];
    __shared__ float sSB[kIqrTN];
    __shared__ uint32_t s_arr;

    const uint32_t tid        = (uint32_t)threadIdx.x;
    const uint32_t wave       = tid >> 6;
    const uint32_t lane       = tid & (kWave - 1u);
    uint32_t tr, tc;
    if constexpr (TM == 64u) {
        const uint32_t q  = lane >> 4;
        const uint32_t ql = lane & 15u;
        tr = (wave & 1u) * 8u + (q & 1u) * 4u + (ql >> 2);
        tc = (wave >> 1) * 8u + (q >> 1) * 4u + (ql & 3u);
    } else {
        tr = tid >> 4;
        tc = tid & 15u;
    }
    const uint32_t br         = lane >> 2;
    const uint32_t kl         = lane & 3u;
    const uint32_t a_row_base = tid >> 3;
    const uint32_t a_stp      = tid & 7u;

    const uint32_t bx = (uint32_t)blockIdx.x;
    const uint32_t by = (uint32_t)blockIdx.y;
    const uint32_t bz = SPLIT_K ? (uint32_t)blockIdx.z : 0u;
    const uint32_t m0 = by * TM;
    const uint32_t g0 = bx * 32u;
    const uint32_t rt = (wave < 2u)
        ? ((g0 / 16u) + wave)
        : (((g0 + n_half) / 16u) + (wave - 2u));

    const uint32_t kb_begin = SPLIT_K ? ((nkb * bz) / split_k) : 0u;
    const uint32_t kb_end   = SPLIT_K ? ((nkb * (bz + 1u)) / split_k) : nkb;

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) { acc[i][j] = 0.0f; sub_i[i][j] = 0; }
    }

    const uint32_t* wp  = (const uint32_t*)(W + ((size_t)rt * nkb + kb_begin) * 768u) + lane;
    const bool a0_ok    = (a_row_base < TM) && (m0 + a_row_base < M);
    const int8_t* ap0   = A + (size_t)(a0_ok ? (m0 + a_row_base) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool a1_ok    = (TM > 32u) && (a_row_base + 32u < TM) && (m0 + a_row_base + 32u < M);
    const int8_t* ap1   = A + (size_t)(a1_ok ? (m0 + a_row_base + 32u) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool is_sa    = (tid < TM);
    const bool is_sb    = (tid >= TM && tid < TM + kIqrTN);
    const bool sa_ok    = is_sa && (m0 + tid < M);
    const uint32_t sbi  = is_sb ? (tid - TM) : 0u;
    const uint32_t sb_c = (sbi < 32u) ? (g0 + sbi) : (g0 + n_half + (sbi - 32u));
    const float* asp    = AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld + kb_begin;
    const uint16_t* sp  = S + ((size_t)(sb_c / 16u) * nkb + kb_begin) * 16u + (sb_c & 15u);

    uint32_t w0_cur = 0u, w1_cur = 0u, w2_cur = 0u;
    v10_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v10_u32x4 ac1{ 0u, 0u, 0u, 0u };
    float sa_raw = 0.0f;
    uint16_t sb_raw = 0u;

    if (kb_begin < kb_end) {
        w0_cur = __builtin_nontemporal_load(wp +   0u);
        w1_cur = __builtin_nontemporal_load(wp +  64u);
        w2_cur = __builtin_nontemporal_load(wp + 128u);
        if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
        if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
        if (sa_ok) sa_raw = ldg_f32(asp);
        if (is_sb) sb_raw = (uint16_t)ldg_u16(sp);
    }

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        if (a_row_base < TM) *(v10_u32x4*)(&sA[a_row_base][a_stp * 4u]) = ac0;
        if constexpr (TM > 32u) { if (a_row_base + 32u < TM) *(v10_u32x4*)(&sA[a_row_base + 32u][a_stp * 4u]) = ac1; }
        if (is_sa) sSA[tid] = sa_raw;
        if (is_sb) sSB[tid - TM] = bf16_to_f32(sb_raw);
        {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur, w1_cur, w2_cur, wd, tbl_lo, tbl_hi);
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v10_u32x4{ wd[0], wd[1], wd[2], wd[3] };
            *(v10_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v10_u32x4{ wd[4], wd[5], wd[6], wd[7] };
        }
        __syncthreads();

        if (kb + 1u < kb_end) {
            wp  += 192u;
            ap0 += kBlock;
            if constexpr (TM > 32u) ap1 += kBlock;
            asp += 1u;
            sp  += 16u;
            w0_cur = __builtin_nontemporal_load(wp +   0u);
            w1_cur = __builtin_nontemporal_load(wp +  64u);
            w2_cur = __builtin_nontemporal_load(wp + 128u);
            if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
            if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
            if (sa_ok) sa_raw = ldg_f32(asp);
            if (is_sb) sb_raw = (uint16_t)ldg_u16(sp);
        }

        if constexpr (TM == 32u) {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                const v10_u32x4 a0 = *(const v10_u32x4*)(&sA[tr][kc]);
                const v10_u32x4 a1 = *(const v10_u32x4*)(&sA[tr + 16u][kc]);
#pragma unroll
                for (uint32_t j0 = 0; j0 < 4u; j0 += 2u) {
                    const v10_u32x4 b0 = *(const v10_u32x4*)(&sB[tc + (j0 + 0u) * 16u][kc]);
                    const v10_u32x4 b1 = *(const v10_u32x4*)(&sB[tc + (j0 + 1u) * 16u][kc]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.x, b0.x, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.y, b0.y, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.z, b0.z, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.w, b0.w, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.x, b1.x, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.y, b1.y, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.z, b1.z, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.w, b1.w, sub_i[0][j0 + 1u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.x, b0.x, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.y, b0.y, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.z, b0.z, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.w, b0.w, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.x, b1.x, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.y, b1.y, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.z, b1.z, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.w, b1.w, sub_i[1][j0 + 1u]);
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                v10_u32x4 bf[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) bf[j] = *(const v10_u32x4*)(&sB[tc + j * 16u][kc]);
#pragma unroll
                for (uint32_t i = 0; i < MI; ++i) {
                    const v10_u32x4 af = *(const v10_u32x4*)(&sA[tr + i * 16u][kc]);
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        sub_i[i][j] = sdot4_i8x4(af.x, bf[j].x, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.y, bf[j].y, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.z, bf[j].z, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.w, bf[j].w, sub_i[i][j]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const float sai = sSA[tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = __builtin_fmaf((float)sub_i[i][j], sai * sSB[tc + j * 16u], acc[i][j]);
                sub_i[i][j] = 0;
            }
        }
        if (kb + 1u < kb_end) __syncthreads();
    }

    if constexpr (SPLIT_K) {
        const uint32_t tile_id = by * (uint32_t)gridDim.x + bx;
        const size_t tile_stride = (size_t)TM * 64u;
        float* const my_part = sk_part + ((size_t)tile_id * (size_t)split_k + (size_t)bz) * tile_stride;
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t r = tr + i * 16u;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                my_part[(size_t)r * 64u + tc + j * 16u] = acc[i][j];
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0u) {
            s_arr = __hip_atomic_fetch_add(&sk_ctr[tile_id], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (s_arr != split_k - 1u) return;
        __threadfence();
        const volatile float* const base_p = sk_part + (size_t)tile_id * (size_t)split_k * tile_stride;
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t r = tr + i * 16u;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const size_t off = (size_t)r * 64u + tc + j * 16u;
                float sum = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) sum += base_p[(size_t)s * tile_stride + off];
                acc[i][j] = sum;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&sk_ctr[tile_id], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    const uint32_t grp   = bx >> 2;
    const uint32_t sub   = bx & 3u;
    const uint32_t ngrp  = n_half >> 7;
    const uint32_t gtile = by * ngrp + grp;
    uint16_t* const gp   = g_part + (size_t)gtile * (size_t)TM * 128u;
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t r = tr + i * 16u;
        const uint32_t m = m0 + r;
        if (m >= M) continue;
        const float g0f = bf16_to_f32(f32_to_bf16(acc[i][0]));
        const float u0f = bf16_to_f32(f32_to_bf16(acc[i][2]));
        const uint16_t hb0 = f32_to_bf16((g0f / (1.0f + expf(-g0f))) * u0f);
        const float g1f = bf16_to_f32(f32_to_bf16(acc[i][1]));
        const float u1f = bf16_to_f32(f32_to_bf16(acc[i][3]));
        const uint16_t hb1 = f32_to_bf16((g1f / (1.0f + expf(-g1f))) * u1f);
        gp[(size_t)r * 128u + sub * 32u + tc]       = hb0;
        gp[(size_t)r * 128u + sub * 32u + tc + 16u] = hb1;
        if (O) {
            O[(size_t)m * o_ld + g0 + tc]       = hb0;
            O[(size_t)m * o_ld + g0 + tc + 16u] = hb1;
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_arr = __hip_atomic_fetch_add(&g_ctr[gtile], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    if (s_arr == 3u) {
        __threadfence();
        const uint32_t hw    = tid >> 5;
        const uint32_t hlane = tid & 31u;
        const uint32_t c0    = grp * 128u + hlane * 4u;
        for (uint32_t r = hw; r < TM; r += 8u) {
            const uint32_t m = m0 + r;
            if (m >= M) continue;
            const volatile uint16_t* prow = gp + (size_t)r * 128u + hlane * 4u;
            float v[4] = {
                bf16_to_f32(prow[0]), bf16_to_f32(prow[1]),
                bf16_to_f32(prow[2]), bf16_to_f32(prow[3])
            };
            v10_fwht128_half32(v, (int)hlane);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = v10_xor_max<32>(am);
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
            if (hlane == 0u) QS[(size_t)m * qs_ld + grp] = sc;
            const float inv = 1.0f / sc;
            const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
            const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
            const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
            const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
            const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint8_t* dst = Q + (size_t)m * q_ld + c0;
            if (q_align4) {
                *(uint32_t*)dst = pk;
            } else {
                dst[0] = (uint8_t)b0; dst[1] = (uint8_t)b1;
                dst[2] = (uint8_t)b2; dst[3] = (uint8_t)b3;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&g_ctr[gtile], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/* NR=1 (16 N-rows/block) wave-private sA-LDS kSigned i3 decode with optional deterministic Split-K:
 *   - Eliminates 60-CU tail effect on N <= 8192 shapes (attn_k/v N=512, ffn_down/ssm_out/attn_out N=5120,
 *     attn_qg N=6144, ssm_inz N=8192) across M in 1..8!
 *   - Half the VGPRs of NR=2 -> high occupancy (V10_WAVES(4..6)), 0 VGPR spills.
 *   - When SPLIT_K == true, gridDim.y splits K across blocks; last arriving split reduces in fixed
 *     s=0..split_k-1 order via coherent L2 volatile reads and resets its counter to 0. */
template <uint32_t MT, uint32_t KW, bool A_ALIGN16, bool SPLIT_K, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) V10_WAVES((MT <= 2u) ? 6 : ((MT <= 4u) ? 5 : 4)) void iqr_s3_decode_nr1_sa_splitk_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, float* __restrict__ partials, uint32_t* __restrict__ counters,
    uint32_t M, uint32_t N, uint32_t nkb, uint32_t split_k,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(MT == 2u || MT == 4u || MT == 8u, "MT must be 2, 4, or 8");
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }
    union Shared {
        struct {
            __align__(16) uint32_t sA[KW][MT][36];
            __align__(16) float    sSA[KW][MT];
        } k;
        struct {
            float    sRed[KW][16u * MT];
            uint32_t s_arr;
        } r;
    };
    __shared__ Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;
    const uint32_t r     = lane >> 2;  /* 0..15: row within 16-row tile */
    const uint32_t kl    = lane & 3u;  /* 0..3 : 32-col chunk */
    const uint32_t rt    = (uint32_t)blockIdx.x;
    const uint32_t row0  = rt * 16u;
    if (row0 >= N) return;

    const uint32_t sk = SPLIT_K ? (uint32_t)blockIdx.y : 0u;
    const uint32_t kb_start = SPLIT_K ? ((nkb * sk) / split_k) : 0u;
    const uint32_t kb_end   = SPLIT_K ? ((nkb * (sk + 1u)) / split_k) : nkb;

    float acc[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) acc[m] = 0.0f;

    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    uint16_t sp = 0u;
    const uint32_t kb0 = kb_start + kw;
    if (kb0 < kb_end) {
        const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt * nkb + kb0) * 768u);
        w0 = __builtin_nontemporal_load(t0 +   0u + lane);
        w1 = __builtin_nontemporal_load(t0 +  64u + lane);
        w2 = __builtin_nontemporal_load(t0 + 128u + lane);
        sp = (uint16_t)ldg_u16(S + ((size_t)rt * nkb + kb0) * 16u + r);
    }

    for (uint32_t kb = kb0; kb < kb_end; kb += KW) {
        const uint32_t cw0 = w0, cw1 = w1, cw2 = w2;
        const uint16_t csp = sp;
        const uint32_t kbn = kb + KW;

        if (r < MT) {
            const uint32_t mr = (r < M) ? r : (M - 1u);
            const int8_t* ap  = A + (size_t)mr * a_ld + (size_t)kb * kBlock + (size_t)kl * 32u;
            const v10_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v10_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            *(v10_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 0u]) = a0;
            *(v10_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 4u]) = a1;
            if (kl == 0u) smem.k.sSA[kw][r] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        const float sb = bf16_to_f32(csp);
        uint32_t wd[8];
        unpack_i3x32_packed<IS_TABLE>(cw0, cw1, cw2, wd, tbl_lo, tbl_hi);

        __builtin_amdgcn_wave_barrier();

        if (kbn < kb_end) {
            const uint32_t* tn = (const uint32_t*)(W + ((size_t)rt * nkb + kbn) * 768u);
            w0 = __builtin_nontemporal_load(tn +   0u + lane);
            w1 = __builtin_nontemporal_load(tn +  64u + lane);
            w2 = __builtin_nontemporal_load(tn + 128u + lane);
            sp = (uint16_t)ldg_u16(S + ((size_t)rt * nkb + kbn) * 16u + r);
        }

        v10_u32x4 a0 = *(const v10_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 0u]);
        v10_u32x4 a1 = *(const v10_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 4u]);
        float sa = smem.k.sSA[kw][0];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            v10_u32x4 a0n, a1n;
            float san = 0.0f;
            if (m + 1u < MT) {
                a0n = *(const v10_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 0u]);
                a1n = *(const v10_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 4u]);
                san = smem.k.sSA[kw][m + 1u];
            }
            int32_t s0 = 0;
            s0 = sdot4_i8x4(a0.x, wd[0], s0);
            s0 = sdot4_i8x4(a0.y, wd[1], s0);
            s0 = sdot4_i8x4(a0.z, wd[2], s0);
            s0 = sdot4_i8x4(a0.w, wd[3], s0);
            s0 = sdot4_i8x4(a1.x, wd[4], s0);
            s0 = sdot4_i8x4(a1.y, wd[5], s0);
            s0 = sdot4_i8x4(a1.z, wd[6], s0);
            s0 = sdot4_i8x4(a1.w, wd[7], s0);
            if constexpr (MT == 8u) acc[m] = acc[m] + ((float)s0 * sa) * sb;
            else                    acc[m] = fmaf((float)s0, sa * sb, acc[m]);
            if (m + 1u < MT) { a0 = a0n; a1 = a1n; sa = san; }
        }
        __builtin_amdgcn_wave_barrier();
    }

    __syncthreads();
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v = acc[m];
        v = v + v10_xor_lane<1>(v);
        v = v + v10_xor_lane<2>(v);
        if (kl == 0u) smem.r.sRed[kw][r * MT + m] = v;
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        if (tid < 16u * MT) {
            const uint32_t q = tid / MT;
            const uint32_t m = tid - q * MT;
            const uint32_t out_n = row0 + q;
            if (m < M && out_n < N) {
                float v = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < KW; ++w) v = v + smem.r.sRed[w][tid];
                Y[(size_t)m * y_ld + out_n] = f32_to_bf16(v);
            }
        }
    } else {
        const size_t tbase = (size_t)rt * (size_t)split_k * (size_t)(16u * MT);
        if (tid < 16u * MT) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + smem.r.sRed[w][tid];
            partials[tbase + (size_t)sk * (size_t)(16u * MT) + tid] = v;
        }
        __syncthreads();
        __threadfence();
        if (tid == 0u) {
            smem.r.s_arr = __hip_atomic_fetch_add(&counters[rt], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (smem.r.s_arr == split_k - 1u) {
            __threadfence();
            const volatile float* const pbase = partials + tbase;
            if (tid < 16u * MT) {
                const uint32_t q = tid / MT;
                const uint32_t m = tid - q * MT;
                const uint32_t out_n = row0 + q;
                if (m < M && out_n < N) {
                    float sum = 0.0f;
                    for (uint32_t s = 0; s < split_k; ++s) {
                        sum += pbase[(size_t)s * (size_t)(16u * MT) + tid];
                    }
                    Y[(size_t)m * y_ld + out_n] = f32_to_bf16(sum);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_store(&counters[rt], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

/* Single-kernel Fused kSigned i3 Gated GEMM + SiLU + FWHT-128 + i8 Quant (M <= 16, N % 256 == 0):
 *   - Each block owns 16 matched (gate, up) pairs: rt_gate = blockIdx.x, rt_up = blockIdx.x + (n_half / 16).
 *   - 8 blocks per 128-wide FWHT group (grp = blockIdx.x >> 3) -> 544 blocks for N=17408 (zero 60-CU tail!).
 *   - Each block computes bf16(SiLU(gate)*up) in registers, stages 16*M floats to L2-resident partials,
 *     and the 8th arriving block runs v10_fwht128_half32 + i8 quant directly across its 8 half-waves!
 *   - Eliminates 64 extra kernel launches + M*N BF16 HBM2 scratch traffic per step! */

template <uint32_t MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(256) V10_WAVES((MT <= 4u) ? 4 : ((MT <= 8u) ? 3 : 2)) void iqr_s3_gated_fwht_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint8_t* __restrict__ Q, float* __restrict__ QS, uint16_t* __restrict__ O,
    float* __restrict__ partials, uint32_t* __restrict__ counters,
    uint32_t M, uint32_t n_half, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t q_ld, uint32_t qs_ld, uint32_t o_ld, int q_align4,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(MT == 2u || MT == 4u || MT == 8u || MT == 16u, "MT in {2,4,8,16}");
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }
    union Shared {
        struct {
            __align__(16) uint32_t sA[4][MT][36];
            __align__(16) float    sSA[4][MT];
        } k;
        struct {
            float    sRed[4][32u * MT];
            uint32_t s_arr;
        } r;
    };
    __shared__ Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;
    const uint32_t r     = lane >> 2;
    const uint32_t kl    = lane & 3u;
    const uint32_t n_half_tiles = n_half >> 4;
    const uint32_t rt0   = (uint32_t)blockIdx.x;               /* gate 16-row tile */
    const uint32_t rt1   = rt0 + n_half_tiles;                 /* up   16-row tile */
    if (rt0 >= n_half_tiles) return;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t w0a = 0u, w1a = 0u, w2a = 0u;
    uint32_t w0b = 0u, w1b = 0u, w2b = 0u;
    uint16_t s0p = 0u, s1p = 0u;
    if (kw < nkb) {
        const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kw) * 768u);
        const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kw) * 768u);
        w0a = __builtin_nontemporal_load(t0 +   0u + lane);
        w1a = __builtin_nontemporal_load(t0 +  64u + lane);
        w2a = __builtin_nontemporal_load(t0 + 128u + lane);
        w0b = __builtin_nontemporal_load(t1 +   0u + lane);
        w1b = __builtin_nontemporal_load(t1 +  64u + lane);
        w2b = __builtin_nontemporal_load(t1 + 128u + lane);
        s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kw) * 16u + r);
        s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kw) * 16u + r);
    }

    for (uint32_t kb = kw; kb < nkb; kb += 4u) {
        const uint32_t cw0a = w0a, cw1a = w1a, cw2a = w2a;
        const uint32_t cw0b = w0b, cw1b = w1b, cw2b = w2b;
        const uint16_t cs0  = s0p, cs1  = s1p;
        const uint32_t kbn = kb + 4u;

        if (r < MT) {
            const uint32_t mr = (r < M) ? r : (M - 1u);
            const int8_t* ap  = A + (size_t)mr * a_ld + (size_t)kb * kBlock + (size_t)kl * 32u;
            const v10_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v10_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            *(v10_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 0u]) = a0;
            *(v10_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 4u]) = a1;
            if (kl == 0u) smem.k.sSA[kw][r] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        const float sb0 = bf16_to_f32(cs0);
        const float sb1 = bf16_to_f32(cs1);

        uint32_t wda[8], wdb[8];
        if constexpr (IS_TABLE) {
            uint32_t vlo = tbl_lo;
            asm volatile("" : "+v"(vlo));
            unpack_i3x32_packed<true>(cw0a, cw1a, cw2a, wda, vlo, tbl_hi);
            unpack_i3x32_packed<true>(cw0b, cw1b, cw2b, wdb, vlo, tbl_hi);
        } else {
            unpack_i3x32_packed<false>(cw0a, cw1a, cw2a, wda, 0u, 0u);
            unpack_i3x32_packed<false>(cw0b, cw1b, cw2b, wdb, 0u, 0u);
        }

        __builtin_amdgcn_wave_barrier();

        if (kbn < nkb) {
            const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kbn) * 768u);
            const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kbn) * 768u);
            w0a = __builtin_nontemporal_load(t0 +   0u + lane);
            w1a = __builtin_nontemporal_load(t0 +  64u + lane);
            w2a = __builtin_nontemporal_load(t0 + 128u + lane);
            w0b = __builtin_nontemporal_load(t1 +   0u + lane);
            w1b = __builtin_nontemporal_load(t1 +  64u + lane);
            w2b = __builtin_nontemporal_load(t1 + 128u + lane);
            s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kbn) * 16u + r);
            s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kbn) * 16u + r);
        }

        v10_u32x4 a0 = *(const v10_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 0u]);
        v10_u32x4 a1 = *(const v10_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 4u]);
        float sa = smem.k.sSA[kw][0];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            v10_u32x4 a0n, a1n;
            float san = 0.0f;
            if (m + 1u < MT) {
                a0n = *(const v10_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 0u]);
                a1n = *(const v10_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 4u]);
                san = smem.k.sSA[kw][m + 1u];
            }
            int32_t s0 = 0, s1 = 0;
            s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
            s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
            s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
            s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
            s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
            s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
            s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
            s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);
            if constexpr (MT == 8u) {
                acc0[m] = acc0[m] + ((float)s0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)s1 * sa) * sb1;
            } else {
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
            }
            if (m + 1u < MT) { a0 = a0n; a1 = a1n; sa = san; }
        }
        __builtin_amdgcn_wave_barrier();
    }

    __syncthreads();
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v10_xor_lane<1>(v0);
        v0 = v0 + v10_xor_lane<2>(v0);
        float v1 = acc1[m];
        v1 = v1 + v10_xor_lane<1>(v1);
        v1 = v1 + v10_xor_lane<2>(v1);
        if (kl == 0u) {
            smem.r.sRed[kw][r * MT + m]          = v0;
            smem.r.sRed[kw][(16u + r) * MT + m]  = v1;
        }
    }
    __syncthreads();

    const uint32_t grp      = rt0 >> 3;         /* 128-wide FWHT group index */
    const uint32_t sub_tile = rt0 & 7u;         /* 0..7: 16-row slice inside group */
    const size_t   gbase    = (size_t)grp * (size_t)MT * 128u;
    for (uint32_t idx = tid; idx < 16u * MT; idx += 256u) {
        const uint32_t q = idx / MT;            /* 0..15 */
        const uint32_t m = idx - q * MT;        /* 0..MT-1 */
        if (m < M) {
            float gv = 0.0f, uv = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                gv = gv + smem.r.sRed[w][idx];
                uv = uv + smem.r.sRed[w][16u * MT + idx];
            }
            /* Match iqr_gated_epilogue_kernel BF16 rounding before SiLU & before FWHT. */
            const float gf = bf16_to_f32(f32_to_bf16(gv));
            const float uf = bf16_to_f32(f32_to_bf16(uv));
            const uint16_t hb = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
            const float hf = bf16_to_f32(hb);
            partials[gbase + (size_t)m * 128u + sub_tile * 16u + q] = hf;
            if (O) O[(size_t)m * o_ld + rt0 * 16u + q] = hb;
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        smem.r.s_arr = __hip_atomic_fetch_add(&counters[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    if (smem.r.s_arr == 7u) {
        __threadfence();
        const uint32_t hw    = tid >> 5;  /* 0..7: 8 half-waves of 32 lanes */
        const uint32_t hlane = tid & 31u; /* 0..31: 4 elements per lane = 128 */
        const uint32_t c0    = grp * 128u + hlane * 4u;
        for (uint32_t m = hw; m < M; m += 8u) {
            const volatile float* prow = partials + gbase + (size_t)m * 128u + hlane * 4u;
            float v[4] = { prow[0], prow[1], prow[2], prow[3] };
            v10_fwht128_half32(v, (int)hlane);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = v10_xor_max<32>(am);
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
            if (hlane == 0u) QS[(size_t)m * qs_ld + grp] = sc;
            const float inv = 1.0f / sc;
            const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
            const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
            const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
            const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
            const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint8_t* dst = Q + (size_t)m * q_ld + c0;
            if (q_align4) {
                *(uint32_t*)dst = pk;
            } else {
                dst[0] = (uint8_t)b0; dst[1] = (uint8_t)b1;
                dst[2] = (uint8_t)b2; dst[3] = (uint8_t)b3;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&counters[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <uint32_t B, bool IS_TABLE = false>
int iqr_dispatch_signed(const uint8_t* W, const uint8_t* S, const int8_t* A, const float* AS,
                        uint16_t* Y, uint32_t M, uint32_t N, uint32_t nkb,
                        uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld, hipStream_t st) {
    const uint16_t* BS = (const uint16_t*)S;
    const bool a_al16  = ((((uintptr_t)A) & 15u) == 0u) && ((a_ld & 15u) == 0u);
    const size_t K     = (size_t)nkb * kBlock;

    if constexpr (B == 4u) {
        constexpr Form kT4Form{ kTable, 4u, 0u, 0u, 0u, kBf16, 0u, 0u };
        const uint32_t* TBL = IS_TABLE
            ? (const uint32_t*)(W + aux_off(kT4Form, (int64_t)N, (int64_t)K))
            : nullptr;
        if (M <= 4u) {
            const uint32_t mt = (M == 1u) ? 1u : (M <= 2u ? 2u : 4u);
            const size_t lds_bytes = (size_t)mt * K;
            if (M >= 2u && lds_bytes <= 32768u) {
                const dim3 grid((N + (uint32_t)kSgnLdsRowsBlk - 1u) / (uint32_t)kSgnLdsRowsBlk);
                const dim3 block(kSgnLdsThreads);
#define V10_S4_LDS(MTV)                                                                           \
                do {                                                                              \
                    if (a_al16) iqr_s4_stream_nt_lds_kernel<MTV, true, IS_TABLE><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                    else iqr_s4_stream_nt_lds_kernel<MTV, false, IS_TABLE><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                } while (0)
                if (M <= 2u) V10_S4_LDS(2);
                else         V10_S4_LDS(4);
#undef V10_S4_LDS
            } else {
                const dim3 grid((N + (uint32_t)kSgnStreamRowsBlk - 1u) / (uint32_t)kSgnStreamRowsBlk);
                const dim3 block(kSgnStreamThreads);
#define V10_S4_STRM(MTV)                                                                          \
                do {                                                                              \
                    if (a_al16) iqr_s4_stream_nt_kernel<MTV, true, IS_TABLE><<<grid, block, 0, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                    else iqr_s4_stream_nt_kernel<MTV, false, IS_TABLE><<<grid, block, 0, st>>>(   \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                } while (0)
                if (M == 1u)      V10_S4_STRM(1);
                else if (M <= 2u) V10_S4_STRM(2);
                else              V10_S4_STRM(4);
#undef V10_S4_STRM
            }
        } else if (M <= 8u) {
            if (N <= 2048u) {
                const dim3 grid((N + 15u) / 16u, 1u);
                if (a_al16) iqr_s4_m16_kw_kernel<8, 16, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<8, 16, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            } else {
                const dim3 grid((N + 31u) / 32u, 1u);
                if (a_al16) iqr_s4_m16_kw_kernel<8, 32, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<8, 32, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            }
        } else if (M <= 32u || (M <= 64u && N <= 2048u)) {
            const uint32_t gy = (M + 15u) / 16u;
            if (N <= 2048u) {
                const dim3 grid((N + 15u) / 16u, gy);
                if (a_al16) iqr_s4_m16_kw_kernel<16, 16, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<16, 16, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            } else {
                const dim3 grid((N + 31u) / 32u, gy);
                if (a_al16) iqr_s4_m16_kw_kernel<16, 32, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<16, 32, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            }
        } else {
            const dim3 grid((N + (uint32_t)kSgnTN - 1u) / (uint32_t)kSgnTN, (M + 63u) / 64u);
            if (a_al16) iqr_s4_tiled_m64_kernel<true, IS_TABLE><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            else iqr_s4_tiled_m64_kernel<false, IS_TABLE><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
        }
    } else if constexpr (B == 2u) {
        if (M <= 4u) {
            const uint32_t mt = (M == 1u) ? 1u : (M <= 2u ? 2u : 4u);
            const size_t lds_bytes = (size_t)mt * K;
            if (M >= 2u && lds_bytes <= 32768u) {
                const dim3 grid((N + (uint32_t)kSgnLdsRowsBlk - 1u) / (uint32_t)kSgnLdsRowsBlk);
                const dim3 block(kSgnLdsThreads);
#define V10_S2_LDS(MTV)                                                                           \
                do {                                                                              \
                    if (a_al16) iqr_s2_stream_nt_lds_kernel<MTV, true><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                    else iqr_s2_stream_nt_lds_kernel<MTV, false><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                } while (0)
                if (M <= 2u) V10_S2_LDS(2);
                else         V10_S2_LDS(4);
#undef V10_S2_LDS
            } else {
                const dim3 grid((N + (uint32_t)kSgnStreamRowsBlk - 1u) / (uint32_t)kSgnStreamRowsBlk);
                const dim3 block(kSgnStreamThreads);
#define V10_S2_STRM(MTV)                                                                          \
                do {                                                                              \
                    if (a_al16) iqr_s2_stream_nt_kernel<MTV, true><<<grid, block, 0, st>>>(       \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                    else iqr_s2_stream_nt_kernel<MTV, false><<<grid, block, 0, st>>>(             \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                } while (0)
                if (M == 1u)      V10_S2_STRM(1);
                else if (M <= 2u) V10_S2_STRM(2);
                else              V10_S2_STRM(4);
#undef V10_S2_STRM
            }
        } else if (M <= 16u) {
            const dim3 grid((N + (uint32_t)kSgnTN - 1u) / (uint32_t)kSgnTN, 1u);
            if (a_al16) iqr_s2_tiled_kernel<16, true, true><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
            else iqr_s2_tiled_kernel<16, false, true><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
        } else {
            const dim3 grid((N + (uint32_t)kSgnTN - 1u) / (uint32_t)kSgnTN, (M + 63u) / 64u);
            if (a_al16) iqr_s2_tiled_kernel<64, true, false><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
            else iqr_s2_tiled_kernel<64, false, false><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
        }
    } else {
        static_assert(B == 3u, "kSigned/kTable fast path supports B in {2, 3, 4}");
        constexpr Form kT3Form{ kTable, 3u, 0u, 0u, 0u, kBf16, 0u, 0u };
        const uint32_t* TBL = IS_TABLE
            ? (const uint32_t*)(W + aux_off(kT3Form, (int64_t)N, (int64_t)K))
            : nullptr;
        if (M <= 8u && M >= 2u && N <= 8192u && nkb >= 12u && !(M > 4u && N >= 5120u && nkb >= 48u)) {
            /* NR=1 wave-private sA-LDS (+ Split-K for N <= 5120): kills 60-CU tail effect on
             * attn_k/v (N=512), ffn_down/ssm_out/attn_out (N=5120), attn_qg (6144), ssm_inz (8192). */
            const uint32_t n_tiles = N / 16u;
            const uint32_t mt = (M <= 2u) ? 2u : ((M <= 4u) ? 4u : 8u);
            uint32_t split_k = 1u;
            if (N <= 1024u && nkb >= 16u)      split_k = 4u;
            else if (N <= 5120u && nkb >= 48u) split_k = 2u;
            float* sk_p = nullptr;
            uint32_t* sk_c = nullptr;
            if (split_k > 1u &&
                !get_iqr_splitk_ws(st, Y, (size_t)n_tiles * split_k * (size_t)(16u * mt),
                                   (size_t)n_tiles, &sk_p, &sk_c)) {
                split_k = 1u;
            }
#define V10_S3_NR1_SA(MT_, KW_, SKB_)                                                             \
            do {                                                                                  \
                const dim3 grid(n_tiles, split_k);                                                \
                if (a_al16) iqr_s3_decode_nr1_sa_splitk_kernel<MT_, KW_, true, SKB_, IS_TABLE>    \
                    <<<grid, dim3((KW_) * kWave), 0, st>>>(                                       \
                        W, BS, A, AS, Y, sk_p, sk_c, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
                else iqr_s3_decode_nr1_sa_splitk_kernel<MT_, KW_, false, SKB_, IS_TABLE>          \
                    <<<grid, dim3((KW_) * kWave), 0, st>>>(                                       \
                        W, BS, A, AS, Y, sk_p, sk_c, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
            } while (0)
            if (split_k > 1u) {
                if (M <= 2u)      V10_S3_NR1_SA(2u, 2u, true);
                else if (M <= 4u) V10_S3_NR1_SA(4u, 2u, true);
                else              V10_S3_NR1_SA(8u, 2u, true);
            } else {
                if (M <= 2u)      V10_S3_NR1_SA(2u, 4u, false);
                else if (M <= 4u) V10_S3_NR1_SA(4u, 4u, false);
                else              V10_S3_NR1_SA(8u, 4u, false);
            }
#undef V10_S3_NR1_SA
        } else if (M <= 4u) {
            if (M >= 2u && nkb >= 8u) {
                const dim3 grid(((N / 16u) + 1u) / 2u);
#define V10_S3_NR2(MT_)                                                                           \
                do {                                                                              \
                    if (a_al16) iqr_s3_decode_nr2_kernel<MT_, true, IS_TABLE><<<grid, dim3(256u), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else iqr_s3_decode_nr2_kernel<MT_, false, IS_TABLE><<<grid, dim3(256u), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                } while (0)
                if (M <= 2u) V10_S3_NR2(2u);
                else         V10_S3_NR2(4u);
#undef V10_S3_NR2
            } else {
                const dim3 grid(N / 16u);
                const bool use_kw2 = (nkb < 8u);
#define V10_S3_DEC(MT_, KW_)                                                                      \
                do {                                                                              \
                    if (a_al16) iqr_s3_decode_kernel<MT_, KW_, true, IS_TABLE><<<grid, dim3(KW_ * kWave), 0, st>>>( \
                        W, BS, A, AS, Y, M, nkb, a_ld, sa_ld, y_ld, TBL);                         \
                    else iqr_s3_decode_kernel<MT_, KW_, false, IS_TABLE><<<grid, dim3(KW_ * kWave), 0, st>>>( \
                        W, BS, A, AS, Y, M, nkb, a_ld, sa_ld, y_ld, TBL);                         \
                } while (0)
#define V10_S3_DEC_M(MT_)                                                                         \
                do { if (use_kw2) V10_S3_DEC(MT_, 2u); else V10_S3_DEC(MT_, 4u); } while (0)
                if (M == 1u)      V10_S3_DEC_M(1u);
                else if (M <= 2u) V10_S3_DEC_M(2u);
                else              V10_S3_DEC_M(4u);
#undef V10_S3_DEC_M
#undef V10_S3_DEC
            }
        } else if (M <= 8u) {
            if (nkb >= 8u && N >= 1024u) {
                const dim3 grid(((N / 16u) + 1u) / 2u);
                if (a_al16) iqr_s3_decode_nr2_sa_kernel<8u, true, IS_TABLE><<<grid, dim3(256u), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
                else iqr_s3_decode_nr2_sa_kernel<8u, false, IS_TABLE><<<grid, dim3(256u), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
            } else {
                const dim3 grid((N + 15u) / 16u, 1u);
                if (a_al16) iqr_s3_m16_kw_kernel<8u, 16u, 4u, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
                else iqr_s3_m16_kw_kernel<8u, 16u, 4u, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
            }
        } else if (M <= 64u && N <= 1024u) {
            const uint32_t gy = (M + 15u) / 16u;
            const dim3 grid((N + 15u) / 16u, gy);
            if (a_al16) iqr_s3_m16_kw_kernel<16u, 16u, 4u, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
            else iqr_s3_m16_kw_kernel<16u, 16u, 4u, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
        } else {
            const uint32_t tm = (M <= 16u) ? 16u : ((M <= 32u) ? 32u : ((M <= 48u) ? 48u : 64u));
            const uint32_t gx = (N + kIqrTN - 1u) / kIqrTN;
            const uint32_t gy = (M + tm - 1u) / tm;
            const uint32_t n_tiles = gx * gy;
            uint32_t split_k = 1u;
            if (M <= 64u) {
                if (N <= 2048u && nkb >= 24u)       split_k = 4u;
                else if (N <= 5120u && nkb >= 40u)  split_k = 4u;
                else if (N <= 5120u && nkb >= 24u)  split_k = 3u;
                else if (N <= 12288u && nkb >= 16u) split_k = 2u;
                else if (N <= 20480u && nkb >= 24u) split_k = (tm <= 32u) ? 3u : 2u;
            }

            float*    sk_partials = nullptr;
            uint32_t* sk_counters = nullptr;
            const bool use_sk = (split_k > 1u) &&
                get_iqr_splitk_ws(st, Y, (size_t)n_tiles * split_k * (size_t)tm * 64u, (size_t)n_tiles,
                                  &sk_partials, &sk_counters);
            const bool b_nt = (M <= 64u);
#define V10_S3_TILED_LAUNCH(TM_)                                                                  \
            do {                                                                                  \
                if (use_sk) {                                                                     \
                    const dim3 grid(gx, gy, split_k);                                             \
                    if (a_al16) iqr_s3_tiled_splitk_kernel<TM_, true, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, sk_partials, sk_counters, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
                    else iqr_s3_tiled_splitk_kernel<TM_, false, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, sk_partials, sk_counters, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
                } else {                                                                          \
                    const dim3 grid(gx, gy);                                                      \
                    if (a_al16 && b_nt) iqr_s3_tiled_kernel<TM_, true, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else if (a_al16) iqr_s3_tiled_kernel<TM_, true, false, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else if (b_nt) iqr_s3_tiled_kernel<TM_, false, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else iqr_s3_tiled_kernel<TM_, false, false, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                }                                                                                 \
            } while (0)
            if (tm == 16u)      V10_S3_TILED_LAUNCH(16u);
            else if (tm == 32u) V10_S3_TILED_LAUNCH(32u);
            else if (tm == 48u) V10_S3_TILED_LAUNCH(48u);
            else                V10_S3_TILED_LAUNCH(64u);
#undef V10_S3_TILED_LAUNCH
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

template <class F>
int iqr_dispatch_form(const uint8_t* W, const uint8_t* S, const int8_t* A, const float* AS,
                      uint16_t* Y, uint32_t M, uint32_t N, uint32_t nkb, uint32_t run_tiles,
                      uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld, hipStream_t st) {
    if constexpr (F::KIND == kSigned) {
        (void)run_tiles;
        return iqr_dispatch_signed<F::B, false>(W, S, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, st);
    } else if constexpr (F::KIND == kTable && (F::B == 3u || F::B == 4u)) {
        (void)run_tiles;
        return iqr_dispatch_signed<F::B, true>(W, S, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, st);
    } else {
        if (M <= 4u) {
            const dim3 grid(N / 16u);
            const bool use_kw2 = (nkb < 8u);
#define V10_IQR_DEC(MT_, KW_)                                                                     \
            iqr_decode_kernel<F, MT_, KW_><<<grid, dim3(KW_ * kWave), 0, st>>>(                   \
                W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld)
#define V10_IQR_DEC_M(MT_)                                                                        \
            do { if (use_kw2) V10_IQR_DEC(MT_, 2u); else V10_IQR_DEC(MT_, 4u); } while (0)
            if (M == 1u)      V10_IQR_DEC_M(1u);
            else if (M <= 2u) V10_IQR_DEC_M(2u);
            else              V10_IQR_DEC_M(4u);
#undef V10_IQR_DEC_M
#undef V10_IQR_DEC
        } else {
            const bool a_al16 = ((((uintptr_t)A) & 15u) == 0u) && ((a_ld & 15u) == 0u);
#define V10_IQR_TILED(TM_) \
    do { \
        const dim3 grid((N + kIqrTN - 1u) / kIqrTN, (M + (TM_) - 1u) / (TM_)); \
        if (a_al16) \
            iqr_tiled_kernel<F, (TM_), true><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld); \
        else \
            iqr_tiled_kernel<F, (TM_), false><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld); \
    } while (0)
            if (M <= 16u)      V10_IQR_TILED(16u);
            else if (M <= 32u) V10_IQR_TILED(32u);
            else               V10_IQR_TILED(64u);
#undef V10_IQR_TILED
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
    }
}

/* ================================================================== IQR gated epilogue (M <= 16)
 *
 * Reads L2-hot [M, 2*n_half] bf16 gate_up scratch produced by the full-grid iqr_dispatch_form
 * (zero 60-CU tail imbalance!) and fuses SiLU(gate)*up + FWHT-128 + symmetric i8g quantisation.
 * Grid: ((ngrp + 1)/2, M), block: 64 (1 wave64 = 2 half-waves32 = 2 groups of 128 columns).
 */
__global__ __launch_bounds__(kWave) void iqr_gated_epilogue_kernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ Q, float* __restrict__ QS,
    uint16_t* __restrict__ O, uint32_t n_half, uint32_t ngrp,
    uint32_t gu_ld, uint32_t q_ld, uint32_t qs_ld, uint32_t o_ld, int q_align4) {
    const uint32_t half  = (uint32_t)threadIdx.x >> 5;
    const uint32_t hlane = (uint32_t)threadIdx.x & 31u;
    const uint32_t grp   = (uint32_t)blockIdx.x * 2u + half;
    const uint32_t m     = (uint32_t)blockIdx.y;
    if (grp >= ngrp) return;

    const uint16_t* gr = gu + (size_t)m * gu_ld;
    uint16_t*       orow = O ? (O + (size_t)m * o_ld) : nullptr;
    const uint32_t  c0 = grp * kBlock + hlane * 4u;

    const v10_u32x2 graw = *(const __attribute__((address_space(1))) v10_u32x2*)(gr + c0);
    const v10_u32x2 uraw = *(const __attribute__((address_space(1))) v10_u32x2*)(gr + n_half + c0);
    const uint16_t gs[4] = { (uint16_t)(graw.x & 0xffffu), (uint16_t)(graw.x >> 16),
                             (uint16_t)(graw.y & 0xffffu), (uint16_t)(graw.y >> 16) };
    const uint16_t us[4] = { (uint16_t)(uraw.x & 0xffffu), (uint16_t)(uraw.x >> 16),
                             (uint16_t)(uraw.y & 0xffffu), (uint16_t)(uraw.y >> 16) };

    float v[4];
    uint16_t hs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gf = bf16_to_f32(gs[j]);
        const float uf = bf16_to_f32(us[j]);
        hs[j] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
        v[j]  = bf16_to_f32(hs[j]);
    }
    if (orow) {
        orow[c0 + 0u] = hs[0]; orow[c0 + 1u] = hs[1];
        orow[c0 + 2u] = hs[2]; orow[c0 + 3u] = hs[3];
    }

    v10_fwht128_half32(v, (int)hlane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = v10_xor_max<32>(am);
    const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
    if (hlane == 0u) QS[(size_t)m * qs_ld + grp] = sc;
    const float inv = 1.0f / sc;
    const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
    const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
    const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
    const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
    const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    uint8_t* dst = Q + (size_t)m * q_ld + c0;
    if (q_align4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)b0; dst[1] = (uint8_t)b1; dst[2] = (uint8_t)b2; dst[3] = (uint8_t)b3;
    }
}

/* ================================================================== plain i8a8 / i8a8h & IQ8R kernels
 *
 * Row-major i8 weights [N, K] with either:
 *   - Single-level scale: bf16 / f16 / f32 [N, K/GROUP] (container bytes directly, no relayout), OR
 *   - Two-level IQ8R scale: joined rad.planes holding u8 "scale" [N, K/GROUP] and bf16/f16/f32
 *     "scale.1" [N, 1] (effective scale = (float)s1[n, g] * s2[n, 0], matching libref).
 * Plain row-major i8 activations [M, K] + f32 [M, K/GROUP] scales -> bf16 [M, N], GROUP in {128, 256}.
 */

struct V20I8BScale {
    const uint8_t* ptr;      /* single-level scale bytes OR joined rad.planes base */
    int64_t        row_bytes;/* single-level row stride in bytes, or total joined bytes */
    int            sdt;      /* single-level: 0=bf16, 1=f16, 2=f32; ignored when TWO_LEVEL */
};

struct V20I8BScaleDev {
    const uint8_t* s1;
    int64_t        s1_rb;
    const uint8_t* s2;
    int64_t        s2_rb;
    int            s1dt;     /* -1=u8 (two-level), 0=bf16, 1=f16, 2=f32 */
    int            s2dt;     /* 0=bf16, 1=f16, 2=f32 */
};

__device__ __forceinline__ int64_t v10_readfirstlane_i64(int64_t v) {
    uint32_t lo = (uint32_t)((uint64_t)v & 0xffffffffull);
    uint32_t hi = (uint32_t)((uint64_t)v >> 32);
    lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)lo);
    hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)hi);
    return (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);
}

__device__ __forceinline__ const uint8_t* v10_readfirstlane_ptr(const uint8_t* p) {
    return (const uint8_t*)(uintptr_t)v10_readfirstlane_i64((int64_t)(uintptr_t)p);
}

__device__ __forceinline__ bool v10_i8_role_is(const char* r, const char* want) {
    for (int i = 0; i < RAD_ENC_STR; ++i) {
        if (r[i] != want[i]) return false;
        if (r[i] == '\0') return true;
    }
    return true;
}

__device__ __forceinline__ float v10_i8_load_flt(const uint8_t* p, int dt) {
    if (dt == 0) return bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)p));
    if (dt == 1) return f16_to_f32((uint16_t)ldg_u16((const uint16_t*)p));
    return ldg_f32((const float*)p);
}

template <bool TWO_LEVEL>
__device__ __forceinline__ bool v10_i8_resolve_bs(const V20I8BScale& bs, int N, int G,
                                                  V20I8BScaleDev* out) {
    if constexpr (!TWO_LEVEL) {
        out->s1    = bs.ptr;
        out->s1_rb = bs.row_bytes;
        out->s2    = nullptr;
        out->s2_rb = 0;
        out->s1dt  = bs.sdt;
        out->s2dt  = 0;
        return true;
    } else {
        const uint8_t* s1 = nullptr;
        int64_t s1_rb = 0;
        const uint8_t* s2 = nullptr;
        int64_t s2_rb = 0;
        int s2dt_out = 0;
        const uint8_t* base = bs.ptr;
        const RadPlanesHeader* ph = (const RadPlanesHeader*)base;
        if (ph->magic != RAD_PLANES_MAGIC || ph->n_planes < 2 ||
            ph->n_planes > RAD_ENC_MAX_PLANES || ph->bytes <= 0 ||
            (bs.row_bytes > 0 && ph->bytes > bs.row_bytes))
            return false;
        const RadPlanesEntry* entries = (const RadPlanesEntry*)(base + sizeof(RadPlanesHeader));
        const int64_t hdr_end = (int64_t)sizeof(RadPlanesHeader) +
                                (int64_t)ph->n_planes * (int64_t)sizeof(RadPlanesEntry);
        if (hdr_end > ph->bytes) return false;
        for (int i = 0; i < ph->n_planes; ++i) {
            const RadPlanesEntry& e = entries[i];
            if (e.offset < hdr_end || e.rows < 0 || e.row_bytes <= 0) continue;
            if (e.rows > (ph->bytes - e.offset) / e.row_bytes) continue;
            if (v10_i8_role_is(e.role, "scale")) {
                if (e.dtype != RAD_U8 || e.rows < (int64_t)N || e.cols < (int64_t)G ||
                    e.row_bytes < (int64_t)G)
                    return false;
                s1    = base + e.offset;
                s1_rb = e.row_bytes;
            } else if (v10_i8_role_is(e.role, "scale.1")) {
                int s2dt = -1;
                int64_t al = 2;
                if (e.dtype == RAD_BF16)      { s2dt = 0; al = 2; }
                else if (e.dtype == RAD_F16)  { s2dt = 1; al = 2; }
                else if (e.dtype == RAD_F32)  { s2dt = 2; al = 4; }
                if (s2dt < 0 || e.rows < (int64_t)N || e.cols < 1 || e.row_bytes < al ||
                    (e.offset % al) != 0 || (e.row_bytes % al) != 0)
                    return false;
                s2       = base + e.offset;
                s2_rb    = e.row_bytes;
                s2dt_out = s2dt;
            }
        }
        if (s1 == nullptr || s2 == nullptr) return false;
        out->s1    = v10_readfirstlane_ptr(s1);
        out->s1_rb = v10_readfirstlane_i64(s1_rb);
        out->s2    = v10_readfirstlane_ptr(s2);
        out->s2_rb = v10_readfirstlane_i64(s2_rb);
        out->s1dt  = -1;
        out->s2dt  = __builtin_amdgcn_readfirstlane(s2dt_out);
        return true;
    }
}

template <bool TWO_LEVEL>
__device__ __forceinline__ float v10_i8_row_s2(const V20I8BScaleDev& bd, int n) {
    if constexpr (!TWO_LEVEL) return 1.0f;
    return v10_i8_load_flt(bd.s2 + (size_t)n * (size_t)bd.s2_rb, bd.s2dt);
}

template <bool TWO_LEVEL>
__device__ __forceinline__ float v10_i8_group_sb(const V20I8BScaleDev& bd, int n, int g,
                                                 float s2_row) {
    if constexpr (TWO_LEVEL) {
        return (float)bd.s1[(size_t)n * (size_t)bd.s1_rb + (size_t)g] * s2_row;
    } else {
        const size_t elem_b = (bd.s1dt == 2) ? 4u : 2u;
        return v10_i8_load_flt(bd.s1 + (size_t)n * (size_t)bd.s1_rb + (size_t)g * elem_b,
                               bd.s1dt);
    }
}

constexpr int kI8StreamThreads = 256; /* 4 wave64s */
constexpr int kI8StreamWaves   = kI8StreamThreads / kWave;

/* Zero-LDS wave64 NT streaming decode for plain i8a8 / IQ8R (M <= 4):
 *   No V10_WAVES max-cap so VGPR <= 36 runs at 7-8 waves/SIMD (28-32 waves/CU) -> ~700 GB/s. */
template <int MT, int NR, bool ALIGN16, int GROUP, bool TWO_LEVEL>
__global__ __launch_bounds__((NR == 1) ? kWave : kI8StreamThreads)
void i8a8_stream_nt_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, V20I8BScale BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int y_ld) {
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    static_assert(NR == 1 || NR == 2, "NR must be 1 or 2");
    constexpr int kLanesPerGrp = GROUP / 16;
    constexpr int kGrpsPerWave = kWave / kLanesPerGrp;

    V20I8BScaleDev bd;
    if (!v10_i8_resolve_bs<TWO_LEVEL>(BS, N, G, &bd)) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = (NR == 1) ? 0 : (tid >> 6);
    const int q    = lane / kLanesPerGrp;
    const int kl   = lane & (kLanesPerGrp - 1);

    const int n0 = (NR == 1)
        ? (int)blockIdx.x
        : ((int)blockIdx.x * (kI8StreamWaves * 2) + wave * 2);
    if (n0 >= N) return;
    const int n1 = (NR == 2 && n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const float s2_0 = (kl == 0) ? v10_i8_row_s2<TWO_LEVEL>(bd, n0) : 0.0f;
    const float s2_1 = (NR == 2 && kl == 0) ? v10_i8_row_s2<TWO_LEVEL>(bd, n1) : 0.0f;

    const int8_t* b0_base = B + (size_t)n0 * (size_t)b_ld + (size_t)kl * 16u;
    const int8_t* b1_base = B + (size_t)n1 * (size_t)b_ld + (size_t)kl * 16u;

    for (int g = q; g < G; g += kGrpsPerWave) {
        const size_t g_off = (size_t)g * (size_t)GROUP;
        const v10_u32x4 b0 = load_i8x16<ALIGN16, true>(b0_base + g_off);
        const v10_u32x4 b1 = (NR == 2) ? load_i8x16<ALIGN16, true>(b1_base + g_off)
                                       : v10_u32x4{ 0u, 0u, 0u, 0u };
        const float sb0 = (kl == 0) ? v10_i8_group_sb<TWO_LEVEL>(bd, n0, g, s2_0) : 0.0f;
        const float sb1 = (NR == 2 && kl == 0) ? v10_i8_group_sb<TWO_LEVEL>(bd, n1, g, s2_1) : 0.0f;
        const size_t k_off = g_off + (size_t)kl * 16u;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const v10_u32x4 av = load_i8x16<ALIGN16, false>(A + (size_t)mr * (size_t)a_ld + k_off);
            int32_t s0 = 0;
            s0 = sdot4_i8x4(av.x, b0.x, s0);
            s0 = sdot4_i8x4(av.y, b0.y, s0);
            s0 = sdot4_i8x4(av.z, b0.z, s0);
            s0 = sdot4_i8x4(av.w, b0.w, s0);
            const int32_t tot0 = v10_xor_sum_i32<kLanesPerGrp>(s0);
            if constexpr (NR == 2) {
                int32_t s1 = 0;
                s1 = sdot4_i8x4(av.x, b1.x, s1);
                s1 = sdot4_i8x4(av.y, b1.y, s1);
                s1 = sdot4_i8x4(av.z, b1.z, s1);
                s1 = sdot4_i8x4(av.w, b1.w, s1);
                const int32_t tot1 = v10_xor_sum_i32<kLanesPerGrp>(s1);
                if (kl == 0) {
                    const float sa = ldg_f32(AS + (size_t)mr * (size_t)sa_ld + (size_t)g);
                    acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                    acc1[m] = acc1[m] + ((float)tot1 * sa) * sb1;
                }
            } else {
                if (kl == 0) {
                    const float sa = ldg_f32(AS + (size_t)mr * (size_t)sa_ld + (size_t)g);
                    acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (kl == 0) ? acc0[m] : 0.0f;
        if constexpr (GROUP == 128) v0 = v0 + v10_xor_lane<8>(v0);
        v0 = v0 + v10_xor_lane<16>(v0);
        v0 = v0 + v10_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * (size_t)y_ld + (size_t)n0] = f32_to_bf16(v0);

        if constexpr (NR == 2) {
            float v1 = (kl == 0) ? acc1[m] : 0.0f;
            if constexpr (GROUP == 128) v1 = v1 + v10_xor_lane<8>(v1);
            v1 = v1 + v10_xor_lane<16>(v1);
            v1 = v1 + v10_xor_lane<32>(v1);
            if (lane == 0 && m < M && n0 + 1 < N)
                Y[(size_t)m * (size_t)y_ld + (size_t)(n0 + 1)] = f32_to_bf16(v1);
        }
    }
}

/* Wave-private K-parallel (KW=4) 128B-burst kernel for M = 5..8 (and small N <= 1024 for M <= 16):
 *   - TN = 8 (small N <= 1024 -> 64 blocks x 4 waves = 256 waves on N=512, 16.9 us!)
 *   - TN = 16 (M = 5..8, N > 1024 -> 128B contiguous HBM2 bursts, 2048B B in flight/wave,
 *              pointer increments, ZERO __syncthreads() in K loop, 612 GB/s, 0 VGPR spills!). */
constexpr int kI8Kw128Pad = 36; /* 32 dwords (128B) + 4 pad = 144B (16B-aligned) */

template <int TM, int TN, bool ALIGN16, int GROUP, bool TWO_LEVEL>
__global__ __launch_bounds__(256) void i8a8_m16_kw4_kc128_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, V20I8BScale BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int y_ld) {
    static_assert(TM == 8 || TM == 16, "TM must be 8 or 16");
    static_assert(TN == 8 || TN == 16, "TN must be 8 or 16");
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int kHalves = GROUP / 128;
    constexpr int MI      = (TN == 8) ? (TM / 8) : (TM / 4);

    V20I8BScaleDev bd;
    if (!v10_i8_resolve_bs<TWO_LEVEL>(BS, N, G, &bd)) return;

    union Shared {
        struct {
            __align__(16) uint32_t sA[4][TM][kI8Kw128Pad];
            __align__(16) uint32_t sB[4][TN][kI8Kw128Pad];
        } k;
        float sRed[4][TM][TN];
    };
    __shared__ __align__(16) Shared smem;

    const int tid  = (int)threadIdx.x;
    const int kw   = tid >> 6;
    const int lane = tid & (kWave - 1);
    const int tr   = (TN == 8) ? (lane >> 3) : (lane >> 4);
    const int tc   = (TN == 8) ? (lane & 7)  : (lane & 15);
    const int mstr = (TN == 8) ? 8 : 4;
    const int ld_r = lane >> 3;
    const int ld_s = lane & 7;
    const int n0   = (int)blockIdx.x * TN;
    const int m0   = (int)blockIdx.y * TM;

    const int  bn0    = n0 + ld_r;
    const int  bn1    = n0 + ld_r + 8;
    const bool bn0_ok = (bn0 < N);
    const bool bn1_ok = (TN == 16) && (bn1 < N);
    const bool a0_ok  = (m0 + ld_r < M);
    const bool a1_ok  = (TM == 16) && (m0 + ld_r + 8 < M);

    const int  col_n  = n0 + tc;
    const bool col_ok = (col_n < N);
    const float s2_col = col_ok ? v10_i8_row_s2<TWO_LEVEL>(bd, col_n) : 0.0f;

    const size_t k_init = (size_t)kw * (size_t)GROUP + (size_t)ld_s * 16u;
    const size_t g_jump = (size_t)(4 * GROUP - (kHalves - 1) * 128);
    const int8_t* a0_p = A + (size_t)(a0_ok ? (m0 + ld_r) : 0) * (size_t)a_ld + k_init;
    const int8_t* a1_p = A + (size_t)(a1_ok ? (m0 + ld_r + 8) : 0) * (size_t)a_ld + k_init;
    const int8_t* b0_p = B + (size_t)(bn0_ok ? bn0 : 0) * (size_t)b_ld + k_init;
    const int8_t* b1_p = B + (size_t)(bn1_ok ? bn1 : 0) * (size_t)b_ld + k_init;

    float acc[MI];
    int32_t sub[MI];
#pragma unroll
    for (int i = 0; i < MI; ++i) { acc[i] = 0.0f; sub[i] = 0; }

    v10_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v10_u32x4 ac1{ 0u, 0u, 0u, 0u };
    v10_u32x4 bc0{ 0u, 0u, 0u, 0u };
    v10_u32x4 bc1{ 0u, 0u, 0u, 0u };
    if (kw < G) {
        if (a0_ok)  ac0 = load_i8x16<ALIGN16, false>(a0_p);
        if constexpr (TM == 16) { if (a1_ok) ac1 = load_i8x16<ALIGN16, false>(a1_p); }
        if (bn0_ok) bc0 = load_i8x16<ALIGN16, true>(b0_p);
        if constexpr (TN == 16) { if (bn1_ok) bc1 = load_i8x16<ALIGN16, true>(b1_p); }
    }

    for (int g = kw; g < G; g += 4) {
#pragma unroll
        for (int half = 0; half < kHalves; ++half) {
            *(v10_u32x4*)(&smem.k.sA[kw][ld_r][ld_s * 4]) = ac0;
            if constexpr (TM == 16) *(v10_u32x4*)(&smem.k.sA[kw][ld_r + 8][ld_s * 4]) = ac1;
            *(v10_u32x4*)(&smem.k.sB[kw][ld_r][ld_s * 4]) = bc0;
            if constexpr (TN == 16) *(v10_u32x4*)(&smem.k.sB[kw][ld_r + 8][ld_s * 4]) = bc1;

            const bool is_last = (half == kHalves - 1);
            const bool has_nxt = !is_last || (g + 4 < G);
            if (has_nxt) {
                const size_t adv = is_last ? g_jump : 128u;
                a0_p += adv;
                if constexpr (TM == 16) a1_p += adv;
                b0_p += adv;
                if constexpr (TN == 16) b1_p += adv;
                if (a0_ok)  ac0 = load_i8x16<ALIGN16, false>(a0_p);
                if constexpr (TM == 16) { if (a1_ok) ac1 = load_i8x16<ALIGN16, false>(a1_p); }
                if (bn0_ok) bc0 = load_i8x16<ALIGN16, true>(b0_p);
                if constexpr (TN == 16) { if (bn1_ok) bc1 = load_i8x16<ALIGN16, true>(b1_p); }
            }

            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
            for (int kc = 0; kc < 32; kc += 4) {
                const v10_u32x4 bf = *(const v10_u32x4*)(&smem.k.sB[kw][tc][kc]);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v10_u32x4 af = *(const v10_u32x4*)(&smem.k.sA[kw][tr + i * mstr][kc]);
                    sub[i] = sdot4_i8x4(af.x, bf.x, sub[i]);
                    sub[i] = sdot4_i8x4(af.y, bf.y, sub[i]);
                    sub[i] = sdot4_i8x4(af.z, bf.z, sub[i]);
                    sub[i] = sdot4_i8x4(af.w, bf.w, sub[i]);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }

        const float sb = col_ok ? v10_i8_group_sb<TWO_LEVEL>(bd, col_n, g, s2_col) : 0.0f;
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * mstr;
            const float sa = (m < M) ? ldg_f32(AS + (size_t)m * (size_t)sa_ld + (size_t)g) : 0.0f;
            acc[i] = acc[i] + ((float)sub[i] * sa) * sb;
            sub[i] = 0;
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i) smem.sRed[kw][tr + i * mstr][tc] = acc[i];
    __syncthreads();

    if (tid < TM * TN) {
        const int ml = tid / TN;
        const int nl = tid & (TN - 1);
        const int m  = m0 + ml;
        const int n  = n0 + nl;
        if (m < M && n < N) {
            const float v = (smem.sRed[0][ml][nl] + smem.sRed[1][ml][nl]) +
                            (smem.sRed[2][ml][nl] + smem.sRed[3][ml][nl]);
            Y[(size_t)m * (size_t)y_ld + (size_t)n] = f32_to_bf16(v);
        }
    }
}

/* Wave-private K-parallel (KW=4) TN=32 kernel for M = 9..16 (general N > 1024):
 *   - 2048B B in flight/wave, 2x less A traffic than TN=16, pointer increments, 0 spills. */
constexpr int kI8Kw64Pad = 20;

template <bool ALIGN16, int GROUP, bool TWO_LEVEL>
__global__ __launch_bounds__(256)
void i8a8_m16_kw4_tn32_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, V20I8BScale BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int y_ld) {
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int TM      = 16;
    constexpr int kHalves = GROUP / 64;
    constexpr int MI      = 4;

    V20I8BScaleDev bd;
    if (!v10_i8_resolve_bs<TWO_LEVEL>(BS, N, G, &bd)) return;

    union Shared {
        struct {
            __align__(16) uint32_t sA[4][TM][kI8Kw64Pad];
            __align__(16) uint32_t sB[4][32][kI8Kw64Pad];
        } k;
        float sRed[4][TM][32];
    };
    __shared__ __align__(16) Shared smem;

    const int tid  = (int)threadIdx.x;
    const int kw   = tid >> 6;
    const int lane = tid & (kWave - 1);
    const int tr   = lane >> 4;
    const int tc   = lane & 15;
    const int ld_r = lane >> 2;
    const int ld_s = lane & 3;
    const int n0   = (int)blockIdx.x * 32;
    const int m0   = (int)blockIdx.y * TM;

    const int  bn0    = n0 + ld_r;
    const int  bn1    = n0 + ld_r + 16;
    const bool bn0_ok = (bn0 < N);
    const bool bn1_ok = (bn1 < N);
    const bool a_ok   = (m0 + ld_r < M);

    const int  col0    = n0 + tc;
    const int  col1    = n0 + tc + 16;
    const bool col0_ok = (col0 < N);
    const bool col1_ok = (col1 < N);
    const float s2_0   = col0_ok ? v10_i8_row_s2<TWO_LEVEL>(bd, col0) : 0.0f;
    const float s2_1   = col1_ok ? v10_i8_row_s2<TWO_LEVEL>(bd, col1) : 0.0f;

    const size_t k_init = (size_t)kw * (size_t)GROUP + (size_t)ld_s * 16u;
    const size_t g_jump = (size_t)(4 * GROUP - (kHalves - 1) * 64);
    const int8_t* a_p  = A + (size_t)(a_ok ? (m0 + ld_r) : 0) * (size_t)a_ld + k_init;
    const int8_t* b0_p = B + (size_t)(bn0_ok ? bn0 : 0) * (size_t)b_ld + k_init;
    const int8_t* b1_p = B + (size_t)(bn1_ok ? bn1 : 0) * (size_t)b_ld + k_init;

    float acc0[MI], acc1[MI];
    int32_t sub0[MI], sub1[MI];
#pragma unroll
    for (int i = 0; i < MI; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; sub0[i] = 0; sub1[i] = 0; }

    v10_u32x4 ac{ 0u, 0u, 0u, 0u };
    v10_u32x4 bc0{ 0u, 0u, 0u, 0u };
    v10_u32x4 bc1{ 0u, 0u, 0u, 0u };
    if (kw < G) {
        if (a_ok)   ac  = load_i8x16<ALIGN16, false>(a_p);
        if (bn0_ok) bc0 = load_i8x16<ALIGN16, true>(b0_p);
        if (bn1_ok) bc1 = load_i8x16<ALIGN16, true>(b1_p);
    }

    for (int g = kw; g < G; g += 4) {
#pragma unroll 1
        for (int half = 0; half < kHalves; ++half) {
            *(v10_u32x4*)(&smem.k.sA[kw][ld_r][ld_s * 4])      = ac;
            *(v10_u32x4*)(&smem.k.sB[kw][ld_r][ld_s * 4])      = bc0;
            *(v10_u32x4*)(&smem.k.sB[kw][ld_r + 16][ld_s * 4]) = bc1;

            const bool is_last = (half == kHalves - 1);
            const bool has_nxt = !is_last || (g + 4 < G);
            if (has_nxt) {
                const size_t adv = is_last ? g_jump : 64u;
                a_p  += adv;
                b0_p += adv;
                b1_p += adv;
                if (a_ok)   ac  = load_i8x16<ALIGN16, false>(a_p);
                if (bn0_ok) bc0 = load_i8x16<ALIGN16, true>(b0_p);
                if (bn1_ok) bc1 = load_i8x16<ALIGN16, true>(b1_p);
            }

            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
            for (int kc = 0; kc < 16; kc += 4) {
                const v10_u32x4 bf0 = *(const v10_u32x4*)(&smem.k.sB[kw][tc][kc]);
                const v10_u32x4 bf1 = *(const v10_u32x4*)(&smem.k.sB[kw][tc + 16][kc]);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v10_u32x4 af = *(const v10_u32x4*)(&smem.k.sA[kw][tr + i * 4][kc]);
                    sub0[i] = sdot4_i8x4(af.x, bf0.x, sub0[i]);
                    sub0[i] = sdot4_i8x4(af.y, bf0.y, sub0[i]);
                    sub0[i] = sdot4_i8x4(af.z, bf0.z, sub0[i]);
                    sub0[i] = sdot4_i8x4(af.w, bf0.w, sub0[i]);
                    sub1[i] = sdot4_i8x4(af.x, bf1.x, sub1[i]);
                    sub1[i] = sdot4_i8x4(af.y, bf1.y, sub1[i]);
                    sub1[i] = sdot4_i8x4(af.z, bf1.z, sub1[i]);
                    sub1[i] = sdot4_i8x4(af.w, bf1.w, sub1[i]);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }

        const float sb0 = col0_ok ? v10_i8_group_sb<TWO_LEVEL>(bd, col0, g, s2_0) : 0.0f;
        const float sb1 = col1_ok ? v10_i8_group_sb<TWO_LEVEL>(bd, col1, g, s2_1) : 0.0f;
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 4;
            const float sa = (m < M) ? ldg_f32(AS + (size_t)m * (size_t)sa_ld + (size_t)g) : 0.0f;
            acc0[i] = acc0[i] + ((float)sub0[i] * sa) * sb0;
            acc1[i] = acc1[i] + ((float)sub1[i] * sa) * sb1;
            sub0[i] = 0;
            sub1[i] = 0;
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i) {
        smem.sRed[kw][tr + i * 4][tc]      = acc0[i];
        smem.sRed[kw][tr + i * 4][tc + 16] = acc1[i];
    }
    __syncthreads();

    for (int idx = tid; idx < TM * 32; idx += 256) {
        const int ml = idx >> 5;
        const int nl = idx & 31;
        const int m  = m0 + ml;
        const int n  = n0 + nl;
        if (m < M && n < N) {
            const float v = (smem.sRed[0][ml][nl] + smem.sRed[1][ml][nl]) +
                            (smem.sRed[2][ml][nl] + smem.sRed[3][ml][nl]);
            Y[(size_t)m * (size_t)y_ld + (size_t)n] = f32_to_bf16(v);
        }
    }
}

/* Double-buffered zero-bank-conflict ds_read_b64 tiled plain i8a8 / IQ8R kernel (M > 16):
 *   - TM in {32, 64}, TN = 64, KC = 64 (16 dwords), 256 threads (4 wave64s), 0 VGPR spills!
 *   - kI8TilePad = 18 (72B, 8B-aligned): across tc=0..15, (tc * 18) % 32 visits all 32 LDS banks
 *     with ZERO bank conflicts on ds_read_b64 (v10_u32x2)!
 *   - LDS = 19,456 B for TM=64 (3 blocks/CU = 12 waves/CU in 64 KiB LDS, V10_WAVES(3) <= 84 VGPRs)
 *     and 14,592 B for TM=32 (V10_WAVES(3) <= 64 VGPRs, 0 spills, 4 blocks/CU LDS fit)!
 *   - Full 4x4 outer product reads sA ONCE (8 ds_read_b64 for 32 v_dot4_i32_i8, 16 fragment VGPRs).
 *   - Compile-time unrolled half loop makes sA[0/1] & sB[0/1] offsets compile-time constants
 *     with ONE __syncthreads() per KC=64 step.
 *   - L2 block swizzling (8-wide M-tile groups) for !B_NT maximizes 8 MiB L2 reuse of B & A. */
constexpr int kI8TileThreads = 256;
constexpr int kI8TN          = 64;

template <int TM, bool ALIGN16, bool B_NT, int GROUP, bool TWO_LEVEL, bool FAST_FP16 = false>
__global__ __launch_bounds__(kI8TileThreads)
V10_WAVES((TM == 64) ? 2 : 3)
void i8a8_tiled_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, V20I8BScale BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int y_ld) {
    static_assert(TM == 32 || TM == 64, "TM must be 32 or 64");
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int kHalves = GROUP / 64;
    constexpr int MI      = TM / 16;

    V20I8BScaleDev bd;
    if (!v10_i8_resolve_bs<TWO_LEVEL>(BS, N, G, &bd)) return;

    /* Vega 10 (gfx900) Phase 2:
     *   - Default (FAST_FP16=false): bit-exact v_mad_i32_i16 (4 cycles / 4 MACs, 0 overflow).
     *   - Opt-in  (FAST_FP16=true, RAD_V10_FAST_FP16=1): 2x-rate packed FP16 v_pk_fma_f16
     *     (22.4 TFLOPS peak, i8*2^-4 exact in FP16, max sum 8192 << 65504, rel_l2 ~4e-3).
     * XOR-swizzled [row][u4 ^ (row & 7)] gives 0-bank-conflict ds_read_b128 in 17 KiB LDS
     * with 0 VGPR spills. */
    __shared__ __align__(16) v10_u32x4 sA[TM][8];
    __shared__ __align__(16) v10_u32x4 sB[kI8TN][8];
    __shared__ float sSA[2][TM];
    __shared__ float sSB[2][kI8TN];

    const int tid = (int)threadIdx.x;

    int bx = (int)blockIdx.x;
    int by = (int)blockIdx.y;
    if constexpr (!B_NT) {
        constexpr int kSwz = 8;
        const int grp_idx = by / kSwz;
        const int m_rem   = (int)gridDim.y - grp_idx * kSwz;
        const int g_h     = (m_rem < kSwz) ? m_rem : kSwz;
        const int lin     = (by - grp_idx * kSwz) * (int)gridDim.x + bx;
        bx = lin / g_h;
        by = grp_idx * kSwz + (lin - bx * g_h);
    }
    const int m0 = __builtin_amdgcn_readfirstlane(by * TM);
    const int n0 = __builtin_amdgcn_readfirstlane(bx * kI8TN);

    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const int st_swz = st_row & 7;
    const int st_c0  = (st_stp * 2 + 0) ^ st_swz;
    const int st_c1  = (st_stp * 2 + 1) ^ st_swz;
    const bool a0_in = (st_row < TM);
    const bool a0_ok = a0_in && (m0 + st_row < M);
    const bool bn_ok = (n0 + st_row < N);

    const int8_t* a0_p = A + (size_t)(a0_ok ? (m0 + st_row) : 0) * (size_t)a_ld + (size_t)st_stp * 16u;
    const int8_t* b_p  = B + (size_t)(bn_ok ? (n0 + st_row) : 0) * (size_t)b_ld + (size_t)st_stp * 16u;

    const bool is_sa = (tid < TM);
    const bool is_sb = (tid >= TM && tid < TM + kI8TN);
    const int  sa_m  = m0 + tid;
    const bool sa_ok = is_sa && (sa_m < M);
    const int  sb_n  = n0 + (tid - TM);
    const bool sb_ok = is_sb && (sb_n < N);
    const float s2_coop = sb_ok ? v10_i8_row_s2<TWO_LEVEL>(bd, sb_n) : 0.0f;

    float acc[MI][4];
    using SubT = typename std::conditional<FAST_FP16, uint32_t, int32_t>::type;
    SubT sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = (SubT)0; }
    }

    auto store_i8x16_lds = [&](v10_u32x4 dst[8], v10_u32x4 raw) {
        uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
        if constexpr (FAST_FP16) {
            i8x4_to_f16x4_scaled(raw.x, h0, h1);
            i8x4_to_f16x4_scaled(raw.y, h2, h3);
            i8x4_to_f16x4_scaled(raw.z, h4, h5);
            i8x4_to_f16x4_scaled(raw.w, h6, h7);
        } else {
            i8x4_to_i16x4(raw.x, h0, h1);
            i8x4_to_i16x4(raw.y, h2, h3);
            i8x4_to_i16x4(raw.z, h4, h5);
            i8x4_to_i16x4(raw.w, h6, h7);
        }
        dst[st_c0] = v10_u32x4{ h0, h1, h2, h3 };
        dst[st_c1] = v10_u32x4{ h4, h5, h6, h7 };
    };

    {
        v10_u32x4 ac0{ 0u, 0u, 0u, 0u };
        v10_u32x4 bc{ 0u, 0u, 0u, 0u };
        if (a0_ok) ac0 = load_i8x16<ALIGN16, false>(a0_p);
        if (bn_ok) bc  = load_i8x16<ALIGN16, B_NT>(b_p);

        if (a0_in) store_i8x16_lds(sA[st_row], ac0);
        store_i8x16_lds(sB[st_row], bc);

        if (is_sa) {
            const float v = sa_ok ? ldg_f32(AS + (size_t)sa_m * (size_t)sa_ld) : 0.0f;
            sSA[0][tid] = FAST_FP16 ? (v * kV10UnscaleI8F16) : v;
        }
        if (is_sb) sSB[0][tid - TM] = sb_ok ? v10_i8_group_sb<TWO_LEVEL>(bd, sb_n, 0, s2_coop) : 0.0f;
    }
    __syncthreads();

    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int tr_swz = tr & 7;
    const int tc_swz = tc & 7;

    auto compute_lds = [&]() {
#pragma unroll 1
        for (int kc = 0; kc < 8; ++kc) {
            const int col_b = kc ^ tc_swz;
            const int col_a = kc ^ tr_swz;
            const v10_u32x4 b0 = sB[tc +  0][col_b];
            const v10_u32x4 b1 = sB[tc + 16][col_b];
            const v10_u32x4 b2 = sB[tc + 32][col_b];
            const v10_u32x4 b3 = sB[tc + 48][col_b];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const v10_u32x4 a = sA[tr + i * 16][col_a];
                if constexpr (FAST_FP16) {
                    sub[i][0] = pk_fma_f16(a.x, b0.x, sub[i][0]);
                    sub[i][1] = pk_fma_f16(a.x, b1.x, sub[i][1]);
                    sub[i][2] = pk_fma_f16(a.x, b2.x, sub[i][2]);
                    sub[i][3] = pk_fma_f16(a.x, b3.x, sub[i][3]);
                    sub[i][0] = pk_fma_f16(a.y, b0.y, sub[i][0]);
                    sub[i][1] = pk_fma_f16(a.y, b1.y, sub[i][1]);
                    sub[i][2] = pk_fma_f16(a.y, b2.y, sub[i][2]);
                    sub[i][3] = pk_fma_f16(a.y, b3.y, sub[i][3]);
                    sub[i][0] = pk_fma_f16(a.z, b0.z, sub[i][0]);
                    sub[i][1] = pk_fma_f16(a.z, b1.z, sub[i][1]);
                    sub[i][2] = pk_fma_f16(a.z, b2.z, sub[i][2]);
                    sub[i][3] = pk_fma_f16(a.z, b3.z, sub[i][3]);
                    sub[i][0] = pk_fma_f16(a.w, b0.w, sub[i][0]);
                    sub[i][1] = pk_fma_f16(a.w, b1.w, sub[i][1]);
                    sub[i][2] = pk_fma_f16(a.w, b2.w, sub[i][2]);
                    sub[i][3] = pk_fma_f16(a.w, b3.w, sub[i][3]);
                } else {
                    sub[i][0] = dot2_i16x2(a.x, b0.x, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.x, b1.x, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.x, b2.x, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.x, b3.x, sub[i][3]);
                    sub[i][0] = dot2_i16x2(a.y, b0.y, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.y, b1.y, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.y, b2.y, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.y, b3.y, sub[i][3]);
                    sub[i][0] = dot2_i16x2(a.z, b0.z, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.z, b1.z, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.z, b2.z, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.z, b3.z, sub[i][3]);
                    sub[i][0] = dot2_i16x2(a.w, b0.w, sub[i][0]);
                    sub[i][1] = dot2_i16x2(a.w, b1.w, sub[i][1]);
                    sub[i][2] = dot2_i16x2(a.w, b2.w, sub[i][2]);
                    sub[i][3] = dot2_i16x2(a.w, b3.w, sub[i][3]);
                }
            }
        }
    };

    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int half = 0; half < kHalves; ++half) {
            const bool is_last  = (half == kHalves - 1);
            const bool has_next = !is_last || (g + 1 < G);

            v10_u32x4 ac0{ 0u, 0u, 0u, 0u };
            v10_u32x4 bc{ 0u, 0u, 0u, 0u };
            if (has_next) {
                a0_p += 64u;
                b_p  += 64u;
                if (a0_ok) ac0 = load_i8x16<ALIGN16, false>(a0_p);
                if (bn_ok) bc  = load_i8x16<ALIGN16, B_NT>(b_p);
            }

            compute_lds();

            if (is_last) {
                const int gbuf  = g & 1;
                const int ngbuf = gbuf ^ 1;
                if (g + 1 < G) {
                    if (is_sa) {
                        const float v = sa_ok ? ldg_f32(AS + (size_t)sa_m * (size_t)sa_ld + (size_t)(g + 1)) : 0.0f;
                        sSA[ngbuf][tid] = FAST_FP16 ? (v * kV10UnscaleI8F16) : v;
                    }
                    if (is_sb) sSB[ngbuf][tid - TM] = sb_ok ? v10_i8_group_sb<TWO_LEVEL>(bd, sb_n, g + 1, s2_coop) : 0.0f;
                }
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const float sa = sSA[gbuf][tr + i * 16];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sb = sSB[gbuf][tc + j * 16];
                        if constexpr (FAST_FP16) {
                            acc[i][j] = mad_mix_f32_h2_scale(sub[i][j], sa * sb, acc[i][j]);
                            sub[i][j] = 0u;
                        } else {
                            acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa) * sb;
                            sub[i][j] = 0;
                        }
                    }
                }
            }

            if (has_next) {
                __syncthreads();
                if (a0_in) store_i8x16_lds(sA[st_row], ac0);
                store_i8x16_lds(sB[st_row], bc);
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * (size_t)y_ld + (size_t)n] = f32_to_bf16(acc[i][j]);
        }
    }
}

}  /* namespace */

/* ================================================================== exported entry points */

extern "C" int v10_rad_gemm_iqr(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0 && std::strcmp(dt, "i8a8") != 0)
        return V10_NO(RAD_E_DTYPE);

    const RadTensor* A    = v10_opt(a, 0);
    const RadTensor* AS   = v10_opt(a, 1);
    const RadTensor* B    = v10_opt(a, 2);
    const RadTensor* BS   = v10_opt(a, 3);
    const RadTensor* Y    = v10_opt(a, 4);
    const RadTensor* ASUM = v10_opt(a, 5);
    const RadTensor* BREF = v10_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V10_NO(RAD_E_INVAL);
    if (v10_has(ASUM) || v10_has(BREF)) return V10_NO(RAD_E_DTYPE);

    if (!v10_is_i8(A) || !v10_is_f32(AS) || !v10_is_bf16(Y)) return V10_NO(RAD_E_DTYPE);
    if (!is_weight_dtype(B->dtype) || !is_scale_dtype(BS->dtype)) return V10_NO(RAD_E_DTYPE);
    const uint32_t wword = B->dtype & kWordMask;
    if ((BS->dtype & kWordMask) != wword) return V10_NO(RAD_E_DTYPE);
    if (B->rank != 2 || A->rank < 2 || AS->rank != 2 || Y->rank < 2) return V10_NO(RAD_E_SHAPE);

    const long long N = B->shape[0];
    const long long K = B->shape[1];
    if (N < 16 || (N % 16) != 0 || K < (long long)kBlock || (K % (long long)kBlock) != 0)
        return V10_NO(RAD_E_SHAPE);
    const long long gp = v10_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V10_NO(RAD_E_SHAPE);

    const long long ynel = v10_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M   = ynel / N;
    const long long nkb = K / (long long)kBlock;
    if (M < 1 || M > 65535LL * 64LL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);
    if (v10_numel(A) < M * K || AS->shape[0] < M || AS->shape[1] != nkb)
        return V10_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, yrows = 0;
    const long long a_ld  = v10_rows_pitch(A, K, &arows);
    const long long sa_ld = v10_rows_pitch(AS, nkb, &sarows);
    const long long y_ld  = v10_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < nkb || y_ld < N ||
        a_ld > 0x7fffffffLL || sa_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL) return V10_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || yrows < M) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(A), 4) || !v10_aligned(v10_p(B), 256) || !v10_aligned(v10_p(BS), 16))
        return V10_NO(RAD_E_ALIGN);

    const Form f = form(wword);
    if (is_trellis(f.kind) && (f.lrun < 4u || (N % ((long long)1 << f.lrun)) != 0))
        return V10_NO(RAD_E_SHAPE);

    const uint32_t run_tiles = is_trellis(f.kind) ? ((1u << f.lrun) / 16u) : 1u;
    const uint32_t kw        = kernel_word(wword);
    const hipStream_t st     = (hipStream_t)stream;

    const uint8_t* Wp  = (const uint8_t*)v10_p(B);
    const uint8_t* Sp  = (const uint8_t*)v10_p(BS);
    const int8_t*  Ap  = (const int8_t*)v10_p(A);
    const float*   ASp = (const float*)v10_p(AS);
    uint16_t*      Yp  = (uint16_t*)v10_wp(Y);

#define V10_IQR_DISPATCH(k, b, lv, l, lrb, sc)                                                    \
    if (kw == IqrFormT<k, b, lv, l, lrb, sc>::kWord)                                              \
        return iqr_dispatch_form<IqrFormT<k, b, lv, l, lrb, sc>>(                                 \
            Wp, Sp, Ap, ASp, Yp, (uint32_t)M, (uint32_t)N, (uint32_t)nkb, run_tiles,              \
            (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)y_ld, st);
    V10_IQR_FORMS(V10_IQR_DISPATCH)
#undef V10_IQR_DISPATCH
    return V10_NO(RAD_E_UNSUPPORTED);
}

extern "C" int64_t v10_rad_gemm_iqr_gated_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = v10_geti_or(a, "M", 0);
    long long N = v10_geti_or(a, "N", 0);
    const RadTensor* B = v10_opt(a, 2);
    const RadTensor* Q = v10_opt(a, 4);
    if (N <= 0 && B && B->rank == 2) N = B->shape[0];
    if (M <= 0 && Q && N > 0) M = v10_numel(Q) / (N / 2);
    if (M <= 0 || N <= 0) return 0;
    return ((M * N * 2LL) + 255LL) & ~255LL;
}

extern "C" int v10_rad_gemm_iqr_gated(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0) return V10_NO(RAD_E_DTYPE);
    const char* act = v10_gets(a, "act");
    if (act && std::strcmp(act, "silu") != 0) return V10_NO(RAD_E_INVAL);

    const RadTensor* A  = v10_opt(a, 0);
    const RadTensor* AS = v10_opt(a, 1);
    const RadTensor* B  = v10_opt(a, 2);
    const RadTensor* BS = v10_opt(a, 3);
    const RadTensor* Q  = v10_opt(a, 4);
    const RadTensor* QS = v10_opt(a, 5);
    const RadTensor* O  = v10_opt(a, 6);
    if (!A || !AS || !B || !BS || !Q || !QS) return V10_NO(RAD_E_INVAL);

    if (!v10_is_i8(A) || !v10_is_f32(AS) || !v10_is_i8(Q) || !v10_is_f32(QS))
        return V10_NO(RAD_E_DTYPE);
    if (v10_has(O) && !v10_is_bf16(O)) return V10_NO(RAD_E_DTYPE);
    if (!is_weight_dtype(B->dtype) || !is_scale_dtype(BS->dtype)) return V10_NO(RAD_E_DTYPE);
    const uint32_t wword = B->dtype & kWordMask;
    if ((BS->dtype & kWordMask) != wword) return V10_NO(RAD_E_DTYPE);
    if (B->rank != 2 || A->rank < 2 || AS->rank != 2 || Q->rank < 2 || QS->rank != 2)
        return V10_NO(RAD_E_SHAPE);

    const long long N = B->shape[0];
    const long long K = B->shape[1];
    if (N < 256 || (N % 256) != 0 || K < 256 || (K % 256) != 0) return V10_NO(RAD_E_SHAPE);
    const long long gp = v10_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V10_NO(RAD_E_SHAPE);

    const long long n_half = N / 2;
    const long long ngrp   = n_half / (long long)kBlock;
    const long long nkb    = K / (long long)kBlock;
    const long long qnel   = v10_numel(Q);
    if (qnel < n_half || (qnel % n_half) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M = qnel / n_half;
    if (M < 1 || M > 64 || N > 0x7fffffffLL || K > 0x7fffffffLL) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(A) < M * K || AS->shape[0] < M || AS->shape[1] != nkb ||
        QS->shape[0] < M || QS->shape[1] != ngrp)
        return V10_NO(RAD_E_SHAPE);

    const long long need = ((M * N * 2LL) + 255LL) & ~255LL;
    if (!a->scratch || a->scratch_bytes < need) return V10_NO(RAD_E_SCRATCH);

    long long arows = 0, sarows = 0, qrows = 0, qsrows = 0, orows = 0;
    const long long a_ld  = v10_rows_pitch(A, K, &arows);
    const long long sa_ld = v10_rows_pitch(AS, nkb, &sarows);
    const long long q_ld  = v10_rows_pitch(Q, n_half, &qrows);
    const long long qs_ld = v10_rows_pitch(QS, ngrp, &qsrows);
    const long long o_ld  = v10_has(O) ? v10_rows_pitch(O, n_half, &orows) : n_half;
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < nkb || q_ld < n_half || qs_ld < ngrp ||
        (v10_has(O) && (o_ld < n_half || orows < M)))
        return V10_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || qrows < M || qsrows < M) return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(A), 4) || !v10_aligned(v10_p(B), 256) || !v10_aligned(v10_p(BS), 16))
        return V10_NO(RAD_E_ALIGN);

    const Form f = form(wword);
    if (is_trellis(f.kind) && (f.lrun < 4u || (N % ((long long)1 << f.lrun)) != 0))
        return V10_NO(RAD_E_SHAPE);

    const uint32_t run_tiles = is_trellis(f.kind) ? ((1u << f.lrun) / 16u) : 1u;
    const uint32_t kw        = kernel_word(wword);
    const hipStream_t st     = (hipStream_t)stream;

    const uint8_t* Wp  = (const uint8_t*)v10_p(B);
    const uint8_t* Sp  = (const uint8_t*)v10_p(BS);
    const int8_t*  Ap  = (const int8_t*)v10_p(A);
    const float*   ASp = (const float*)v10_p(AS);
    uint8_t*  Qp  = (uint8_t*)v10_wp(Q);
    float*    QSp = (float*)v10_wp(QS);
    uint16_t* Op  = v10_has(O) ? (uint16_t*)v10_wp(O) : nullptr;
    const int q_align4 = (v10_aligned(Qp, 4) && ((q_ld % 4) == 0)) ? 1 : 0;

    /* Fast single-kernel fused path for kSigned i3 and kTable t3 (M in 2..256): eliminates BF16
     * scratch round-trip and the separate iqr_gated_epilogue_kernel launch across all FFN layers! */
    const bool is_s3 = (kw == IqrFormT<kSigned, 3u, 0u, 0u, 0u, kBf16>::kWord);
    const bool is_t3 = (kw == IqrFormT<kTable,  3u, 0u, 0u, 0u, kBf16>::kWord);
    constexpr Form kT3Form{ kTable, 3u, 0u, 0u, 0u, kBf16, 0u, 0u };
    const uint32_t* TBL = is_t3
        ? (const uint32_t*)(Wp + aux_off(kT3Form, (int64_t)N, (int64_t)K))
        : nullptr;
    if ((is_s3 || is_t3) && M >= 2 && M <= 8) {
        const uint32_t mt = (M <= 2) ? 2u : ((M <= 4) ? 4u : 8u);
        float* g_part = nullptr;
        uint32_t* g_ctr = nullptr;
        if (get_iqr_splitk_ws(st, Qp, (size_t)ngrp * (size_t)mt * 128u, (size_t)ngrp,
                              &g_part, &g_ctr)) {
            const bool a_al16 = ((((uintptr_t)Ap) & 15u) == 0u) && ((a_ld & 15u) == 0u);
            const dim3 grid((uint32_t)(n_half / 16));
#define V10_S3_GATED_FUSED_T(MT_, IST_)                                                           \
            do {                                                                                  \
                if (a_al16) iqr_s3_gated_fwht_kernel<MT_, true, IST_><<<grid, dim3(256u), 0, st>>>( \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, g_part, g_ctr,                 \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb,                                 \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
                else iqr_s3_gated_fwht_kernel<MT_, false, IST_><<<grid, dim3(256u), 0, st>>>(     \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, g_part, g_ctr,                 \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb,                                 \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
            } while (0)
#define V10_S3_GATED_FUSED(MT_)                                                                   \
            do { if (is_t3) V10_S3_GATED_FUSED_T(MT_, true); else V10_S3_GATED_FUSED_T(MT_, false); } while (0)
            if (M <= 2)      V10_S3_GATED_FUSED(2u);
            else if (M <= 4) V10_S3_GATED_FUSED(4u);
            else             V10_S3_GATED_FUSED(8u);
#undef V10_S3_GATED_FUSED
#undef V10_S3_GATED_FUSED_T
            return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
        }
    } else if ((is_s3 || is_t3) && M >= 9 && M <= 256) {
        const uint32_t tm = (M <= 16) ? 16u : ((M <= 32) ? 32u : ((M <= 48) ? 48u : 64u));
        const uint32_t gx = (uint32_t)(n_half / 32);
        const uint32_t gy = ((uint32_t)M + tm - 1u) / tm;
        const size_t n_tiles  = (size_t)gx * (size_t)gy;
        const size_t n_gtiles = (size_t)gy * (size_t)ngrp;
        uint32_t split_k = 1u;
        if (M <= 64 && nkb >= 24) {
            if (n_half <= 10240)      split_k = (tm <= 32u) ? 3u : 2u;
            else if (n_half <= 20480) split_k = 2u;
        }
        const size_t sk_floats = (split_k > 1u) ? (n_tiles * (size_t)split_k * (size_t)tm * 64u) : 0u;
        const size_t g_floats  = ((n_gtiles * (size_t)tm * 128u + 1u) / 2u + 3u) & ~(size_t)3u;
        const size_t need_ctrs = ((split_k > 1u) ? n_tiles : 0u) + n_gtiles;
        float* ws_f = nullptr;
        uint32_t* ws_c = nullptr;
        if (get_iqr_splitk_ws(st, Qp, sk_floats + g_floats, need_ctrs, &ws_f, &ws_c)) {
            float*    sk_part = (split_k > 1u) ? ws_f : nullptr;
            uint32_t* sk_ctr  = (split_k > 1u) ? ws_c : nullptr;
            uint16_t* g_part  = (uint16_t*)(ws_f + sk_floats);
            uint32_t* g_ctr   = ws_c + ((split_k > 1u) ? n_tiles : 0u);
            const bool a_al16 = ((((uintptr_t)Ap) & 15u) == 0u) && ((a_ld & 15u) == 0u);
            const dim3 grid(gx, gy, split_k);
#define V10_S3_TILED_GATED_T(TM_, SK_, IST_)                                                      \
            do {                                                                                  \
                if (a_al16) iqr_s3_tiled_gated_fwht_kernel<TM_, true, SK_, IST_><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, sk_part, sk_ctr, g_part, g_ctr, \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb, split_k,                        \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
                else iqr_s3_tiled_gated_fwht_kernel<TM_, false, SK_, IST_><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, sk_part, sk_ctr, g_part, g_ctr, \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb, split_k,                        \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
            } while (0)
#define V10_S3_TILED_GATED(TM_, SK_)                                                              \
            do { if (is_t3) V10_S3_TILED_GATED_T(TM_, SK_, true); else V10_S3_TILED_GATED_T(TM_, SK_, false); } while (0)
            if (split_k > 1u) {
                if (tm == 16u)      V10_S3_TILED_GATED(16u, true);
                else if (tm == 32u) V10_S3_TILED_GATED(32u, true);
                else if (tm == 48u) V10_S3_TILED_GATED(48u, true);
                else                V10_S3_TILED_GATED(64u, true);
            } else {
                if (tm == 16u)      V10_S3_TILED_GATED(16u, false);
                else if (tm == 32u) V10_S3_TILED_GATED(32u, false);
                else if (tm == 48u) V10_S3_TILED_GATED(48u, false);
                else                V10_S3_TILED_GATED(64u, false);
            }
#undef V10_S3_TILED_GATED
#undef V10_S3_TILED_GATED_T
            return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
        }
    }

    uint16_t*      Yp  = (uint16_t*)a->scratch;

    int rc = RAD_E_UNSUPPORTED;
#define V10_IQR_GATED_DISPATCH(k, b, lv, l, lrb, sc)                                                  else if (kw == IqrFormT<k, b, lv, l, lrb, sc>::kWord)                                                 rc = iqr_dispatch_form<IqrFormT<k, b, lv, l, lrb, sc>>(                                               Wp, Sp, Ap, ASp, Yp, (uint32_t)M, (uint32_t)N, (uint32_t)nkb, run_tiles,                          (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)N, st);
    if (false) {}
    V10_IQR_FORMS(V10_IQR_GATED_DISPATCH)
#undef V10_IQR_GATED_DISPATCH
    if (rc != RAD_OK) return V10_NO(rc);

    const dim3 egrid((unsigned)((ngrp + 1) / 2), (unsigned)M);
    iqr_gated_epilogue_kernel<<<egrid, dim3(kWave), 0, st>>>(
        Yp, Qp, QSp, Op, (uint32_t)n_half, (uint32_t)ngrp,
        (uint32_t)N, (uint32_t)q_ld, (uint32_t)qs_ld, (uint32_t)o_ld, q_align4);
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

extern "C" int v10_rad_gemm_i8a8(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8") != 0 && std::strcmp(dt, "i8a8h") != 0)
        return V10_NO(RAD_E_DTYPE);

    const RadTensor* A    = v10_opt(a, 0);
    const RadTensor* AS   = v10_opt(a, 1);
    const RadTensor* B    = v10_opt(a, 2);
    const RadTensor* BS   = v10_opt(a, 3);
    const RadTensor* Y    = v10_opt(a, 4);
    const RadTensor* ASUM = v10_opt(a, 5);
    const RadTensor* BREF = v10_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V10_NO(RAD_E_INVAL);
    if (v10_has(ASUM) || v10_has(BREF)) return V10_NO(RAD_E_DTYPE);

    if (!v10_is_i8(A) || !v10_is_f32(AS) || !v10_is_i8(B) || !v10_is_bf16(Y))
        return V10_NO(RAD_E_DTYPE);

    const long long N  = v10_geti_or(a, "N", B->rank >= 2 ? v10_dim(B, (int)B->rank - 2) : 0);
    const long long K  = v10_geti_or(a, "K", B->rank >= 2 ? v10_dim(B, (int)B->rank - 1) : 0);
    const long long gp = v10_geti_or(a, "group", (long long)kBlock);
    const long long grp = (gp == 0) ? (long long)kBlock : gp;
    if (grp != (long long)kBlock && grp != 2LL * (long long)kBlock)
        return V10_NO(RAD_E_SHAPE);
    if (N < 1 || K < grp || (K % grp) != 0)
        return V10_NO(RAD_E_SHAPE);

    const long long ynel = v10_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V10_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    const long long G = K / grp;
    if (M < 1 || M > 65535LL * kI8TN || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V10_NO(RAD_E_SHAPE);

    /* Joined rad.planes two-level IQ8R scale arrives with dtype RAD_U8 (canonicalized by
     * v10_rad_layout_i8_rowmajor so scale comes first), either as a rank-1 byte buffe
     * [lay.bytes] or with its logical declared shape [N, K] (rad_linear.h) / [N, G]
     * (rad-kbench kf_describe_laid). Also accept logical [N, K] float descriptors defensively.
     * Single-level scales are BF16/F16/F32 with shape [N, G] (or flat 1D [N * G]). */
    const bool two_level = (BS->dtype == RAD_U8) ||
                           (BS->rank >= 2 && v10_dim(BS, (int)BS->rank - 1) == K);
    V20I8BScale bs_desc{};
    if (two_level) {
        if (BS->dtype != RAD_U8 && BS->dtype != RAD_BF16 &&
            BS->dtype != RAD_F16 && BS->dtype != RAD_F32)
            return V10_NO(RAD_E_DTYPE);
        if (BS->rank == 1) {
            if (BS->stride[0] != 1) return V10_NO(RAD_E_STRIDE);
            const int64_t min_bytes = (int64_t)sizeof(RadPlanesHeader) +
                                      2 * (int64_t)sizeof(RadPlanesEntry);
            if (BS->shape[0] < min_bytes) return V10_NO(RAD_E_SHAPE);
            bs_desc.row_bytes = BS->shape[0];
        } else if (BS->rank >= 2) {
            for (uint32_t d = 0; d < BS->rank; ++d) {
                if (BS->shape[d] <= 0) return V10_NO(RAD_E_SHAPE);
            }
            if (!v10_contig(BS)) return V10_NO(RAD_E_STRIDE);
            const long long bs_cols = BS->shape[BS->rank - 1];
            if (bs_cols != K && bs_cols != G) return V10_NO(RAD_E_SHAPE);
            long long bs_rows = 1;
            for (uint32_t d = 0; d + 1 < BS->rank; ++d) {
                const long long dim = BS->shape[d];
                if (dim > 0x7fffffffLL / bs_rows) {
                    bs_rows = N;
                    break;
                }
                bs_rows *= dim;
            }
            if (bs_rows < N) return V10_NO(RAD_E_SHAPE);
            bs_desc.row_bytes = 0; /* logical [N, K] or [N, G] descriptor; checked via ph->bytes */
        } else {
            return V10_NO(RAD_E_SHAPE);
        }
        if (!v10_aligned(v10_p(BS), 8)) return V10_NO(RAD_E_ALIGN);
        bs_desc.ptr = (const uint8_t*)v10_p(BS);
        bs_desc.sdt = -1;
    } else {
        int sdt = -1;
        int align_req = 2;
        if (v10_is_bf16(BS))      { sdt = 0; align_req = 2; }
        else if (v10_is_f16(BS))  { sdt = 1; align_req = 2; }
        else if (v10_is_f32(BS))  { sdt = 2; align_req = 4; }
        else return V10_NO(RAD_E_DTYPE);
        long long sbrows = 0;
        const long long sb_ld = v10_rows_pitch(BS, G, &sbrows);
        if (sb_ld < G) return V10_NO(RAD_E_STRIDE);
        if (sbrows < N) return V10_NO(RAD_E_SHAPE);
        if (!v10_aligned(v10_p(BS), align_req)) return V10_NO(RAD_E_ALIGN);
        bs_desc.ptr       = (const uint8_t*)v10_p(BS);
        bs_desc.row_bytes = (int64_t)sb_ld * (int64_t)align_req;
        bs_desc.sdt       = sdt;
    }

    long long arows = 0, sarows = 0, brows = 0, yrows = 0;
    const long long a_ld  = v10_rows_pitch(A, K, &arows);
    const long long sa_ld = v10_rows_pitch(AS, G, &sarows);
    const long long b_ld  = v10_rows_pitch(B, K, &brows);
    const long long y_ld  = v10_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < G || b_ld < K || (b_ld % 4) != 0 || y_ld < N ||
        a_ld > 0x7fffffffLL || sa_ld > 0x7fffffffLL || b_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || brows < N || yrows < M)
        return V10_NO(RAD_E_SHAPE);
    if (!v10_aligned(v10_p(A), 4) || !v10_aligned(v10_p(B), 4)) return V10_NO(RAD_E_ALIGN);

    const bool a_al16 = v10_aligned(v10_p(A), 16) && ((a_ld % 16) == 0);
    const bool b_al16 = v10_aligned(v10_p(B), 16) && ((b_ld % 16) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const int8_t* Ap  = (const int8_t*)v10_p(A);
    const float*  ASp = (const float*)v10_p(AS);
    const int8_t* Bp  = (const int8_t*)v10_p(B);
    uint16_t*     Yp  = (uint16_t*)v10_wp(Y);

#define V10_I8_LAUNCH_STREAM(MTV, NRV, GV, TLV)                                                   \
    do {                                                                                          \
        const int rows_blk = (NRV == 1) ? 1 : (kI8StreamWaves * 2);                               \
        const dim3 grid((unsigned)((N + rows_blk - 1) / rows_blk));                               \
        const dim3 block((NRV == 1) ? (unsigned)kWave : (unsigned)kI8StreamThreads);              \
        if (al16) i8a8_stream_nt_kernel<MTV, NRV, true,  GV, TLV><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
        else      i8a8_stream_nt_kernel<MTV, NRV, false, GV, TLV><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
    } while (0)

#define V10_I8_LAUNCH_KW4_KC128(TMV, TNV, GV, TLV)                                                \
    do {                                                                                          \
        const dim3 grid((unsigned)((N + (TNV) - 1) / (TNV)), (unsigned)((M + (TMV) - 1) / (TMV)));\
        const dim3 block(256u);                                                                   \
        if (al16) i8a8_m16_kw4_kc128_kernel<TMV, TNV, true,  GV, TLV><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
        else      i8a8_m16_kw4_kc128_kernel<TMV, TNV, false, GV, TLV><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
    } while (0)

#define V10_I8_LAUNCH_KW4_TN32(GV, TLV)                                                           \
    do {                                                                                          \
        const dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 15) / 16));                    \
        const dim3 block(256u);                                                                   \
        if (al16) i8a8_m16_kw4_tn32_kernel<true,  GV, TLV><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
        else      i8a8_m16_kw4_tn32_kernel<false, GV, TLV><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
    } while (0)

#define V10_I8_LAUNCH_TILED(TMV, BNTV, GV, TLV)                                                   \
    do {                                                                                          \
        const dim3 grid((unsigned)((N + kI8TN - 1) / kI8TN), (unsigned)((M + (TMV) - 1) / (TMV)));\
        const dim3 block(kI8TileThreads);                                                         \
        if (fast16) {                                                                             \
            if (al16) i8a8_tiled_kernel<TMV, true,  BNTV, GV, TLV, true><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
            else      i8a8_tiled_kernel<TMV, false, BNTV, GV, TLV, true><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
        } else {                                                                                  \
            if (al16) i8a8_tiled_kernel<TMV, true,  BNTV, GV, TLV, false><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
            else      i8a8_tiled_kernel<TMV, false, BNTV, GV, TLV, false><<<grid, block, 0, st>>>(Ap, ASp, Bp, bs_desc, Yp, (int)M, (int)N, (int)G, (int)a_ld, (int)sa_ld, (int)b_ld, (int)y_ld); \
        }                                                                                         \
    } while (0)

    const bool al16   = a_al16 && b_al16;
    const bool fast16 = (v10_fast_fp16_on() != 0);

#define V10_I8_DISPATCH(GV, TLV)                                                                  \
    do {                                                                                          \
        if (M <= 4) {                                                                             \
            if (N <= 1024) {                                                                      \
                if (M == 1)      V10_I8_LAUNCH_STREAM(1, 1, GV, TLV);                             \
                else if (M == 2) V10_I8_LAUNCH_STREAM(2, 1, GV, TLV);                             \
                else             V10_I8_LAUNCH_STREAM(4, 1, GV, TLV);                             \
            } else {                                                                              \
                if (M == 1)      V10_I8_LAUNCH_STREAM(1, 2, GV, TLV);                             \
                else if (M == 2) V10_I8_LAUNCH_STREAM(2, 2, GV, TLV);                             \
                else             V10_I8_LAUNCH_STREAM(4, 2, GV, TLV);                             \
            }                                                                                     \
        } else if (M <= 8) {                                                                      \
            if (N <= 1024)       V10_I8_LAUNCH_KW4_KC128(8, 8, GV, TLV);                          \
            else                 V10_I8_LAUNCH_KW4_KC128(8, 16, GV, TLV);                         \
        } else if (M <= 16) {                                                                     \
            if (N <= 1024)       V10_I8_LAUNCH_KW4_KC128(16, 8, GV, TLV);                         \
            else                 V10_I8_LAUNCH_KW4_TN32(GV, TLV);                                 \
        } else if (M <= 32) {                                                                     \
            V10_I8_LAUNCH_TILED(32, true, GV, TLV);                                               \
        } else if (M <= 64) {                                                                     \
            V10_I8_LAUNCH_TILED(64, true, GV, TLV);                                               \
        } else {                                                                                  \
            V10_I8_LAUNCH_TILED(64, false, GV, TLV);                                              \
        }                                                                                         \
    } while (0)

    if (grp == 256) {
        if (two_level) V10_I8_DISPATCH(256, true);
        else           V10_I8_DISPATCH(256, false);
    } else {
        if (two_level) V10_I8_DISPATCH(128, true);
        else           V10_I8_DISPATCH(128, false);
    }
#undef V10_I8_DISPATCH
#undef V10_I8_LAUNCH_TILED
#undef V10_I8_LAUNCH_KW4_TN32
#undef V10_I8_LAUNCH_KW4_KC128
#undef V10_I8_LAUNCH_STREAM

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
