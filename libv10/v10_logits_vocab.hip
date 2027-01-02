/* v10_logits_vocab.hip -- vocabulary-class IQR MAD-trellis lm_head for Vega 10 (MI25, gfx900).
 *
 * Wave64 port of libr4d/r4d_logits_vocab.hip:
 *   - Pass 1 (vocab_quant_kernel): wave64 half32 in-register FWHT-128 (v10_fwht128_half32) +
 *     16-bit split int8 quantisation (kQMax = 16256.0f, q = 128*hi + lo, |q| <= 16256).
 *   - Pass 2 (vocab_decode_kernel / vocab_tiled_kernel): single-launch multi-class MAD Trellis
 *     GEMM (B in 2..7, L=16, kRowF32, lrun=8) using sdot4_i8x4 + NT weight streaming at decode
 *     (M <= 4) and 0-spill LDS tiled sdot4 at M > 4, scattering directly to logits[m, id - off].
 *
 * Exports:
 *   - v10_rad_logits_gemm_vocab_scratch
 *   - v10_rad_logits_gemm_vocab_iqr
 */

#include "v10_common.h"
#include "v10_fwht.h"
#include "v10_args.h"
#include "v10_iqr.h"

#include <algorithm>

namespace {

using namespace v10_iqr;

constexpr uint32_t kBlock    = V10_ACT_GROUP; /* 128 columns per Hadamard & scale group */
constexpr uint32_t kMaxClass = 4;
constexpr float    kQMax     = 16256.0f;      /* 127 * 128 */

struct VocabCls {
    const uint8_t* W;
    const uint8_t* S;
    const int32_t* ids;
    uint32_t N;
    uint32_t bits;
    uint32_t blk0;
};

struct VocabHead {
    VocabCls c[kMaxClass]; /* widest first */
    uint32_t n;
    uint32_t nkb;
    int32_t  off;
    uint32_t n_vocab;
};

/* ================================================================== Pass 1: FWHT-128 + split i8 */

template <bool ALIGNED8>
__global__ __launch_bounds__(kWave) void vocab_quant_kernel(
    const uint16_t* __restrict__ X, uint32_t x_ld,
    int8_t* __restrict__ XH, int8_t* __restrict__ XL, float* __restrict__ XS,
    uint32_t K, uint32_t nkb) {
    const uint32_t lane = (uint32_t)threadIdx.x;
    const uint32_t half = lane >> 5;
    const uint32_t sub  = lane & 31u;
    const uint32_t m    = (uint32_t)blockIdx.x;
    const uint32_t kb   = (uint32_t)blockIdx.y * 2u + half;
    if (kb >= nkb) return;

    const uint16_t* xp = X + (size_t)m * x_ld + (size_t)kb * kBlock + 4u * sub;
    float v[4];
    if constexpr (ALIGNED8) {
        const v10_u32x2 raw = *(const __attribute__((address_space(1))) v10_u32x2*)xp;
        v[0] = bf16w_lo(raw.x);
        v[1] = bf16w_hi(raw.x);
        v[2] = bf16w_lo(raw.y);
        v[3] = bf16w_hi(raw.y);
    } else {
        v[0] = bf16_to_f32((uint16_t)ldg_u16(xp + 0u));
        v[1] = bf16_to_f32((uint16_t)ldg_u16(xp + 1u));
        v[2] = bf16_to_f32((uint16_t)ldg_u16(xp + 2u));
        v[3] = bf16_to_f32((uint16_t)ldg_u16(xp + 3u));
    }

    v10_fwht128_half32(v, (int)lane);

    float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    a = v10_xor_max<32>(a);
    const float inv = (a > 0.0f) ? (kQMax / a) : 0.0f;

    uint32_t hp = 0u, lp = 0u;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const int q  = (int)fminf(fmaxf(rintf(v[i] * inv), -kQMax), kQMax);
        const int hi = (q + 64) >> 7;
        const int lo = q - (hi << 7);
        hp |= ((uint32_t)hi & 0xFFu) << (8u * i);
        lp |= ((uint32_t)lo & 0xFFu) << (8u * i);
    }

    const size_t o = (size_t)m * K + (size_t)kb * kBlock + 4u * sub;
    *(uint32_t*)(XH + o) = hp;
    *(uint32_t*)(XL + o) = lp;
    if (sub == 0u) XS[(size_t)m * nkb + kb] = a / kQMax;
}

/* ================================================================== MAD Trellis decoder */

__device__ __forceinline__ uint32_t vpack2(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x0c0c0400u);
}

__device__ __forceinline__ uint32_t vpack4(uint32_t p01, uint32_t p23) {
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
}

template <uint32_t ND>
__device__ __forceinline__ uint32_t vfield(const uint32_t (&d)[ND], uint32_t o, uint32_t n) {
    const uint32_t q = o >> 5;
    const uint32_t s = o & 31u;
    const uint32_t m = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    if (s + n <= 32u) return (d[q] >> s) & m;
    const uint32_t hi = (q + 1u < ND) ? d[q + 1u] : 0u;
    return __builtin_amdgcn_alignbit(hi, d[q], s) & m;
}

template <uint32_t ND, bool NT_LOAD>
__device__ __forceinline__ void vload_dw(uint32_t (&d)[ND], const uint8_t* p) {
    static_assert((ND % 2u) == 0u, "even dword count");
    if constexpr ((ND % 4u) == 0u) {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 4u) {
            const v10_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load((const v10_u32x4*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v10_u32x4*)(p + 4u * i);
            d[i + 0u] = v.x; d[i + 1u] = v.y; d[i + 2u] = v.z; d[i + 3u] = v.w;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 2u) {
            const v10_u32x2 v = NT_LOAD
                ? __builtin_nontemporal_load((const v10_u32x2*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v10_u32x2*)(p + 4u * i);
            d[i + 0u] = v.x; d[i + 1u] = v.y;
        }
    }
}

template <uint32_t B>
struct VocabDec {
    static constexpr uint32_t L       = 16u;
    static constexpr uint32_t ND      = 2u * B;
    static constexpr uint32_t CB      = 16u * B;
    static constexpr uint32_t NC_D    = B / 2u;
    static constexpr size_t   UNIT_B  = 256u * (B + 1u);
    static constexpr Form     kForm{ kTrellisMad, B, 0, L, 0, kRowF32, 0, 0 };

    struct Raw {
        uint32_t d[ND];
        uint32_t p[2]; /* p[0] = tail(0) | (tail(1) << 16), p[1] = tail(2) | (tail(3) << 16) */
    };

    /* Zero-LDS, zero-barrier coalesced 32-lane SOA load directly into registers. */
    template <bool NT_LOAD, bool NEED_P = true>
    __device__ __forceinline__ static Raw fetch(const uint8_t* W, uint32_t nkb, uint32_t rt,
                                                uint32_t kb, uint32_t sub) {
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

    __device__ __forceinline__ static uint32_t row_i8x4(const Raw& r, uint32_t mA, uint32_t mB,
                                                        uint32_t q) {
        uint32_t t[4];
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            const uint32_t pos = e * CB + q * B;
            const uint32_t own = CB - q * B;
            const uint32_t st  = (L <= own)
                ? vfield<ND>(r.d, pos, L)
                : (vfield<ND>(r.d, pos, own) |
                   (((r.p[e >> 1] >> ((e & 1u) * 16u)) & ((1u << (L - own)) - 1u)) << own));
            const uint32_t h = (__umul24(st, mA) + mB) & 0x3F3F3F3Fu;
            t[e] = (uint32_t)sdot4_i8x4(h, 0x01010101u, -126);
        }
        return vpack4(vpack2(t[0], t[1]), vpack2(t[2], t[3]));
    }
};

/* ================================================================== Pass 2A: Decode (M <= 4)
 *
 * 1 block per 16-row tile, KW = 2 wave64s (4 x 32-lane halves across K), coalesced-LDS NT streaming.
 */
constexpr uint32_t kVocabDecKW = 4;

template <uint32_t B, uint32_t MT>
__device__ __forceinline__ void vocab_decode_body(
    const VocabHead& h, const VocabCls& cl, uint32_t rt,
    const int8_t* __restrict__ XH, const int8_t* __restrict__ XL, const float* __restrict__ XS,
    float* __restrict__ out, uint32_t c_ld, uint32_t M, float (*s_red)[16u * MT]) {
    using D = VocabDec<B>;

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;
    const uint32_t half = lane >> 5;
    const uint32_t sub  = lane & 31u;
    const uint32_t K    = h.nkb * kBlock;
    const uint32_t row0 = rt * 16u;

    const uint32_t* ab = (const uint32_t*)(cl.W + aux_off(D::kForm, cl.N, (int64_t)K));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);
    const float* cf    = (const float*)(cl.S + cf_off(D::kForm, cl.N, (int64_t)K));

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;

    for (uint32_t kb = wave * 2u + half; kb < h.nkb; kb += kVocabDecKW * 2u) {
        const typename D::Raw cur = D::template fetch<true, true>(cl.W, h.nkb, rt, kb, sub);
        const float f = ldg_f32(cf + kb);

        uint32_t xhv[MT], xlv[MT];
        float ws[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr = (m < M) ? m : (M - 1u);
            const size_t off  = (size_t)mr * K + (size_t)kb * kBlock + 4u * sub;
            xhv[m] = ldg_u32((const uint32_t*)(XH + off));
            xlv[m] = ldg_u32((const uint32_t*)(XL + off));
            ws[m]  = f * ldg_f32(XS + (size_t)mr * h.nkb + kb);
        }

#pragma unroll
        for (uint32_t q = 0; q < 16u; ++q) {
            const uint32_t rq = 15u - q;
            const uint32_t wq = D::row_i8x4(cur, mA, mB, q);
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                const int32_t dh = sdot4_i8x4(wq, xhv[m], 0);
                const int32_t dl = sdot4_i8x4(wq, xlv[m], 0);
                const int32_t d  = (dh << 7) + dl;
                acc[rq][m] = __builtin_fmaf((float)d, ws[m], acc[rq][m]);
            }
        }
    }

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
            for (uint32_t w = 0; w < kVocabDecKW; ++w) v = v + s_red[w][tid];
            const uint32_t row = row0 + q;
            const uint32_t col = (uint32_t)(cl.ids[row] - h.off);
            if (col < h.n_vocab) {
                const float rs = ldg_f32((const float*)cl.S + row);
                out[(size_t)m * c_ld + col] = v * rs;
            }
        }
    }
}

#define V10_VOCAB_BITS(X) X(2) X(3) X(4) X(5) X(6) X(7)

template <uint32_t MT>
__global__ __launch_bounds__(kVocabDecKW * kWave) void vocab_decode_kernel(
    VocabHead h, const int8_t* __restrict__ XH, const int8_t* __restrict__ XL,
    const float* __restrict__ XS, float* __restrict__ out, uint32_t c_ld, uint32_t M) {
    __shared__ float s_red[kVocabDecKW][16u * MT];
    VocabCls cl = h.c[0];
#pragma unroll
    for (uint32_t i = 1; i < kMaxClass; ++i)
        if (i < h.n && (uint32_t)blockIdx.x >= h.c[i].blk0) cl = h.c[i];
    const uint32_t rt = (uint32_t)blockIdx.x - cl.blk0;
    switch (cl.bits) {
#define V10_VD_CASE(b)                                                                            \
        case b:                                                                                   \
            vocab_decode_body<b, MT>(h, cl, rt, XH, XL, XS, out, c_ld, M, s_red);                 \
            break;
        V10_VOCAB_BITS(V10_VD_CASE)
#undef V10_VD_CASE
        default: break;
    }
}

/* ================================================================== Pass 2B: Tiled (M > 4)
 *
 * 256 threads = 4 wave64s, TM in {16, 64}, TN = 64 (4 tiles of 16 rows per block), KB_STEP = 128.
 * Single sub[MI][4] accumulator reused for hi (<< 7) then lo -> ~56 VGPRs, 0 spills!
 */
constexpr uint32_t kVocabTileThreads = 256;
constexpr uint32_t kVocabTN          = 64;
constexpr uint32_t kVocabPad         = 33;

template <uint32_t B, uint32_t TM>
__device__ __forceinline__ void vocab_tiled_body(
    const VocabHead& h, const VocabCls& cl, uint32_t bx,
    const int8_t* __restrict__ XH, const int8_t* __restrict__ XL, const float* __restrict__ XS,
    float* __restrict__ out, uint32_t c_ld, uint32_t M,
    uint32_t (*sAH)[kVocabPad], uint32_t (*sAL)[kVocabPad], uint32_t (*sB)[kVocabPad]) {
    static_assert(TM == 16u || TM == 64u, "TM must be 16 or 64");
    constexpr uint32_t MI = TM / 16u;
    using D = VocabDec<B>;

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t tr   = tid >> 4;
    const uint32_t tc   = tid & 15u;
    const uint32_t wave = tid >> 6;
    const uint32_t half = (tid >> 5) & 1u;
    const uint32_t sub  = tid & 31u;

    const uint32_t m0  = (uint32_t)blockIdx.y * TM;
    const uint32_t rt0 = bx * 4u;
    const uint32_t n0  = rt0 * 16u;
    const uint32_t K   = h.nkb * kBlock;

    const uint32_t* ab = (const uint32_t*)(cl.W + aux_off(D::kForm, cl.N, (int64_t)K));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);
    const float* cf    = (const float*)(cl.S + cf_off(D::kForm, cl.N, (int64_t)K));

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) { acc[i][j] = 0.0f; sub_i[i][j] = 0; }
    }

    const uint32_t a_row_base = tid >> 5;
    const uint32_t a_col_dw   = tid & 31u;
    const uint32_t rt         = rt0 + wave;

    for (uint32_t kb = 0; kb < h.nkb; ++kb) {
        /* 1. Stage TM x 128 hi and lo activation blocks into LDS. */
#pragma unroll
        for (uint32_t r = a_row_base; r < TM; r += 8u) {
            const uint32_t am = m0 + r;
            if (am < M) {
                const size_t off = (size_t)am * K + (size_t)kb * kBlock + 4u * a_col_dw;
                sAH[r][a_col_dw] = ldg_u32((const uint32_t*)(XH + off));
                sAL[r][a_col_dw] = ldg_u32((const uint32_t*)(XL + off));
            } else {
                sAH[r][a_col_dw] = 0u;
                sAL[r][a_col_dw] = 0u;
            }
        }

        /* 2. Decode 4 tiles of 16 x 128 MAD trellis weights into sB (all 4 live: N % 256 == 0). */
        if (half == 0u) {
            const typename D::Raw cur = D::template fetch<false, false>(cl.W, h.nkb, rt, kb, sub);
#pragma unroll
            for (uint32_t q = 0; q < 8u; ++q)
                sB[wave * 16u + (15u - q)][sub] = D::row_i8x4(cur, mA, mB, q);
        } else {
            const typename D::Raw cur = D::template fetch<false, true>(cl.W, h.nkb, rt, kb, sub);
#pragma unroll
            for (uint32_t q = 8u; q < 16u; ++q)
                sB[wave * 16u + (15u - q)][sub] = D::row_i8x4(cur, mA, mB, q);
        }
        __syncthreads();

        /* 3a. Pass 1: hi activation plane. */
#pragma unroll 1
        for (uint32_t kc = 0; kc < 32u; ++kc) {
            uint32_t af[MI], bf[4];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) af[i] = sAH[tr + i * 16u][kc];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) bf[j] = sB[tc + j * 16u][kc];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    sub_i[i][j] = sdot4_i8x4(af[i], bf[j], sub_i[i][j]);
            }
        }

        /* Scale hi sum by 128 exactly in int32 before adding lo plane. */
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i)
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) sub_i[i][j] <<= 7;

        /* 3b. Pass 2: lo activation plane. */
#pragma unroll 1
        for (uint32_t kc = 0; kc < 32u; ++kc) {
            uint32_t af[MI], bf[4];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) af[i] = sAL[tr + i * 16u][kc];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) bf[j] = sB[tc + j * 16u][kc];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    sub_i[i][j] = sdot4_i8x4(af[i], bf[j], sub_i[i][j]);
            }
        }

        /* 4. Fold block kb into f32 with shared block factor f * token scale XS. */
        const float f = ldg_f32(cf + kb);
        float ws[MI];
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t m = m0 + tr + i * 16u;
            ws[i] = (m < M) ? (f * ldg_f32(XS + (size_t)m * h.nkb + kb)) : 0.0f;
        }
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = acc[i][j] + (float)sub_i[i][j] * ws[i];
                sub_i[i][j] = 0;
            }
        }
        __syncthreads();
    }

    float rs[4];
    int32_t ids[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t n = n0 + tc + j * 16u;
        rs[j]  = ldg_f32((const float*)cl.S + n);
        ids[j] = cl.ids[n];
    }

#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t m = m0 + tr + i * 16u;
        if (m >= M) continue;
        float* const row_out = out + (size_t)m * c_ld;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t col = (uint32_t)(ids[j] - h.off);
            if (col < h.n_vocab) row_out[col] = acc[i][j] * rs[j];
        }
    }
}

template <uint32_t TM>
__global__ __launch_bounds__(kVocabTileThreads) V10_WAVES(2) void vocab_tiled_kernel(
    VocabHead h, const int8_t* __restrict__ XH, const int8_t* __restrict__ XL,
    const float* __restrict__ XS, float* __restrict__ out, uint32_t c_ld, uint32_t M) {
    __shared__ uint32_t sAH[TM][kVocabPad];
    __shared__ uint32_t sAL[TM][kVocabPad];
    __shared__ uint32_t sB[kVocabTN][kVocabPad];

    VocabCls cl = h.c[0];
#pragma unroll
    for (uint32_t i = 1; i < kMaxClass; ++i)
        if (i < h.n && (uint32_t)blockIdx.x >= h.c[i].blk0) cl = h.c[i];
    const uint32_t bx = (uint32_t)blockIdx.x - cl.blk0;
    switch (cl.bits) {
#define V10_VT_CASE(b)                                                                            \
        case b:                                                                                   \
            vocab_tiled_body<b, TM>(h, cl, bx, XH, XL, XS, out, c_ld, M, sAH, sAL, sB);           \
            break;
        V10_VOCAB_BITS(V10_VT_CASE)
#undef V10_VT_CASE
        default: break;
    }
}

/* ================================================================== operand parsing & scratch */

struct VocabOps {
    const RadTensor* x = nullptr;
    const RadTensor* y = nullptr;
    const RadTensor *w[kMaxClass] = {}, *s[kMaxClass] = {}, *r[kMaxClass] = {}, *vrow = nullptr;
    long long M = 0, K = 0, rows[kMaxClass] = {};
    uint32_t n = 0;
};

constexpr int kOpX = 0, kOpMap = 1 + 3 * (int)kMaxClass, kOpY = kOpMap + 1;

int parse_vocab_ops(const RadArgs* a, VocabOps* g) {
    if (!a) return V10_NO(RAD_E_INVAL);
    g->x = v10_opt(a, kOpX);
    g->y = v10_opt(a, kOpY);
    if (!g->x || !g->y) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(g->x) || !v10_is_f32(g->y)) return V10_NO(RAD_E_DTYPE);
    if (g->x->rank < 2 || g->y->rank < 2) return V10_NO(RAD_E_SHAPE);

    g->K = v10_geti_or(a, "n_embd", 0);
    if (g->K < (long long)kBlock || (g->K % (long long)kBlock) != 0) return V10_NO(RAD_E_SHAPE);
    const long long xnel = v10_numel(g->x);
    if (xnel < g->K || (xnel % g->K) != 0) return V10_NO(RAD_E_SHAPE);
    g->M = xnel / g->K;
    if (g->M < 1 || g->y->shape[0] < g->M) return V10_NO(RAD_E_SHAPE);

    static const char* const kRows[kMaxClass] = { "rows0", "rows1", "rows2", "rows3" };
    for (uint32_t i = 0; i < kMaxClass; ++i) {
        const RadTensor* w = v10_opt(a, 1 + 3 * (int)i);
        const RadTensor* s = v10_opt(a, 2 + 3 * (int)i);
        const RadTensor* r = v10_opt(a, 3 + 3 * (int)i);
        const long long nr = v10_geti_or(a, kRows[i], 0);
        if (!w && !s && !r && nr == 0) break;
        if (!w || !s || !r || nr < 256 || (nr % 256) != 0) return V10_NO(RAD_E_SHAPE);
        if (!is_weight_dtype(w->dtype) || !is_scale_dtype(s->dtype) || !v10_is_i32(r))
            return V10_NO(RAD_E_DTYPE);
        const uint32_t ww = w->dtype & kWordMask;
        const Form f      = form(ww);
        if ((s->dtype & kWordMask) != ww || f.kind != kTrellisMad || f.L != 16u || f.lrb != 0u ||
            f.scale != kRowF32 || f.lrun != 8u || f.bits < 2u || f.bits > 7u)
            return V10_NO(RAD_E_DTYPE);
        if (w->shape[0] != nr || w->shape[1] != g->K || v10_numel(r) != nr)
            return V10_NO(RAD_E_SHAPE);
        if (!v10_aligned(w->data, 256) || !v10_aligned(s->data, 16) || !v10_aligned(r->data, 4))
            return V10_NO(RAD_E_ALIGN);
        g->w[i]    = w;
        g->s[i]    = s;
        g->r[i]    = r;
        g->rows[i] = nr;
        g->n       = i + 1u;
    }
    if (g->n == 0u) return V10_NO(RAD_E_INVAL);

    g->vrow = v10_opt(a, kOpMap);
    if (g->vrow && (!v10_is_i32(g->vrow) || v10_numel(g->vrow) != v10_geti_or(a, "n_vocab", -1)))
        return V10_NO(RAD_E_SHAPE);
    return RAD_OK;
}

long long vocab_scratch_bytes(long long M, long long K) {
    return 2 * align256(M * K) + align256(M * (K / (long long)kBlock) * 4);
}

}  /* namespace */

/* ================================================================== exported entry points */

extern "C" int64_t v10_rad_logits_gemm_vocab_scratch(const RadArgs* a) {
    const long long M = v10_geti_or(a, "M", 0);
    const long long K = v10_geti_or(a, "n_embd", 0);
    if (M < 1 || K < (long long)kBlock) return 0;
    return (int64_t)vocab_scratch_bytes(M, K);
}

extern "C" int v10_rad_logits_gemm_vocab_iqr(const RadArgs* a, RadStream stream) {
    VocabOps g;
    const int rc = parse_vocab_ops(a, &g);
    if (rc != RAD_OK) return rc;

    const long long M   = g.M;
    const long long K   = g.K;
    const long long nkb = K / (long long)kBlock;
    const long long need = vocab_scratch_bytes(M, K);
    if (!a->scratch || a->scratch_bytes < need) return V10_NO(RAD_E_SCRATCH);

    long long xrows = 0, yrows = 0;
    const long long x_ld = v10_rows_pitch(g.x, K, &xrows);
    const long long nv   = v10_geti_or(a, "n_vocab", 0);
    const long long voff = v10_geti_or(a, "vocab_offset", 0);
    if (nv < 1 || voff < 0) return V10_NO(RAD_E_SHAPE);
    const long long c_ld = v10_rows_pitch(g.y, nv, &yrows);
    if (x_ld < K || c_ld < nv) return V10_NO(RAD_E_STRIDE);
    if (xrows < M || yrows < M) return V10_NO(RAD_E_SHAPE);

    int8_t* const xh = (int8_t*)a->scratch;
    int8_t* const xl = xh + align256(M * K);
    float*  const xs = (float*)(xl + align256(M * K));

    /* Sort classes widest-first so narrower classes' cheaper blocks fill the tail. */
    uint32_t ord[kMaxClass];
    for (uint32_t i = 0; i < g.n; ++i) ord[i] = i;
    std::sort(ord, ord + g.n, [&](uint32_t lhs, uint32_t rhs) {
        return form(g.w[lhs]->dtype & kWordMask).bits > form(g.w[rhs]->dtype & kWordMask).bits;
    });

    const bool use_decode = (M <= 4);
    const uint32_t blk_rows = use_decode ? 16u : kVocabTN;

    VocabHead h{};
    h.n       = g.n;
    h.nkb     = (uint32_t)nkb;
    h.off     = (int32_t)voff;
    h.n_vocab = (uint32_t)nv;
    uint32_t blocks = 0u;
    for (uint32_t i = 0; i < g.n; ++i) {
        const uint32_t k = ord[i];
        VocabCls& c      = h.c[i];
        c.W    = (const uint8_t*)g.w[k]->data;
        c.S    = (const uint8_t*)g.s[k]->data;
        c.ids  = (const int32_t*)g.r[k]->data;
        c.N    = (uint32_t)g.rows[k];
        c.bits = form(g.w[k]->dtype & kWordMask).bits;
        c.blk0 = blocks;
        blocks += c.N / blk_rows;
    }

    const hipStream_t st = (hipStream_t)stream;
    const bool x_al8     = v10_aligned(v10_p(g.x), 8) && ((x_ld % 4) == 0);
    const dim3 qgrid((unsigned)M, (unsigned)((nkb + 1) / 2));

    if (x_al8) {
        vocab_quant_kernel<true><<<qgrid, dim3(kWave), 0, st>>>(
            (const uint16_t*)v10_p(g.x), (uint32_t)x_ld, xh, xl, xs, (uint32_t)K, (uint32_t)nkb);
    } else {
        vocab_quant_kernel<false><<<qgrid, dim3(kWave), 0, st>>>(
            (const uint16_t*)v10_p(g.x), (uint32_t)x_ld, xh, xl, xs, (uint32_t)K, (uint32_t)nkb);
    }

    float* const out = (float*)v10_wp(g.y);
    if (use_decode) {
        const dim3 grid(blocks);
        const dim3 block(kVocabDecKW * kWave);
        if (M == 1) {
            vocab_decode_kernel<1u><<<grid, block, 0, st>>>(h, xh, xl, xs, out, (uint32_t)c_ld, (uint32_t)M);
        } else if (M <= 2) {
            vocab_decode_kernel<2u><<<grid, block, 0, st>>>(h, xh, xl, xs, out, (uint32_t)c_ld, (uint32_t)M);
        } else {
            vocab_decode_kernel<4u><<<grid, block, 0, st>>>(h, xh, xl, xs, out, (uint32_t)c_ld, (uint32_t)M);
        }
    } else if (M <= 16) {
        const dim3 grid(blocks, 1u);
        vocab_tiled_kernel<16u><<<grid, dim3(kVocabTileThreads), 0, st>>>(
            h, xh, xl, xs, out, (uint32_t)c_ld, (uint32_t)M);
    } else {
        const dim3 grid(blocks, (unsigned)((M + 63) / 64));
        vocab_tiled_kernel<64u><<<grid, dim3(kVocabTileThreads), 0, st>>>(
            h, xh, xl, xs, out, (uint32_t)c_ld, (uint32_t)M);
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
