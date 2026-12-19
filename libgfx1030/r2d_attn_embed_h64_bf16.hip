// R2d bidirectional encoder attention: dense, non-causal, head_dim 64, bf16 in and out.
//
// 2-threads-per-query-row split-D FlashAttention-2 using native RDNA2 v_dot2c_f32_f16
// (modeled on r2d_attn_vit_h72_bf16.hip, specialized for exact head_dim 64 with arbitrary
// GQA, cu_seqlens stride, and device-side `valid` flag for `embed_attn` — e.g. Pixtral ViT
// in Nemotron-3.5 Embed/Rerank and DeepSeek-V4.1-Flash's vision tower).
//
// Each (even, odd) thread pair shares a 64-dim query row (32 dims / 16 fp16x2 dwords each)
// and exchanges one scalar __shfl_xor(sum, 1) per key and row. K and V are staged in
// double-buffered LDS (TILE_K = 16: sK[2][16][32] + sV[2][8][64] = 8,192 B total). Each tile
// reads 128 16-byte K pieces and 128 V pieces (one of each per thread at NWARPS=4, two at
// NWARPS=2), pairing adjacent keys with __shfl_xor(..., 8) for packed fp16x2 V dwords.
//
// Precision note: Q and K are converted BF16 -> FP16 WITHOUT pre-folding `scale * log2(e)`.
// Because BF16 has 7 mantissa bits and FP16 has 10, BF16 values inside the FP16 normal range
// convert bit-exact to FP16, v_dot2c_f32_f16 accumulates products in full IEEE FP32, and
// `scale_log2e` is applied once in FP32 after the dot reduction — avoiding the Q-scaling
// rounding error on large cancelling coordinates (such as Pixtral's learned large head
// coordinates). This path assumes BF16 Q/K/V values fit the FP16 normal range (as the
// vision-encoder activations/coordinates it serves do); out-of-range BF16 values overflow or
// underflow here, while the unaligned three-pass BF16 fallback preserves full BF16 range.
// This one-pass online-softmax path is within vision-encoder tolerance of that eager fallback,
// not bit-identical to it.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_dt16.h"

#include <cstdint>

namespace {

__device__ __forceinline__ float r2d_e64_fdot2_f16(float acc, uint32_t a, uint32_t b) {
    typedef _Float16 v2f16 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2f16, a),
                                  __builtin_bit_cast(v2f16, b), acc, false);
}

template <int NWARPS, int RPT>
__global__ __launch_bounds__(NWARPS * 32)
void r2d_attn_embed_h64_kernel(
    const uint16_t* __restrict__ gq, const uint16_t* __restrict__ gk,
    const uint16_t* __restrict__ gv, uint16_t* __restrict__ go,
    const int* __restrict__ cu, int64_t cu_stride, int gqa, float scale,
    int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld,
    const int* __restrict__ valid)
{
    if (*valid != 1) return;

    constexpr int HD       = 64;
    constexpr int HD_HALF  = 32;
    constexpr int HD2_HALF = 16;
    constexpr int TILE_K   = 16;
    constexpr int TK2      = 8;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int PAIRS    = NWARPS * 16;   /* thread pairs per block */
    constexpr int ROWS     = PAIRS * RPT;   /* query rows per block */

    __shared__ __align__(16) uint32_t sK[2][TILE_K][32];
    __shared__ __align__(16) uint32_t sV[2][TK2][HD];

    const int tid    = (int)threadIdx.x;
    const int half   = tid & 1;
    const int head   = (int)blockIdx.y;
    const int kh     = head / gqa;
    const int seq    = (int)blockIdx.z;
    const int seg0   = cu[(int64_t)seq * cu_stride];
    const int seg1   = cu[(int64_t)(seq + 1) * cu_stride];
    const int seqlen = seg1 - seg0;

    /* Block-uniform early exit when this block's query rows lie past the segment. */
    if (seqlen <= 0 || (int)blockIdx.x * ROWS >= seqlen) return;

    int q_row[RPT];
    #pragma unroll
    for (int r = 0; r < RPT; ++r) q_row[r] = (int)blockIdx.x * ROWS + r * PAIRS + (tid >> 1);

    const float scale_log2e = scale * 1.4426950408889634f;
    uint32_t qf[RPT][HD2_HALF];
    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        if (q_row[r] < seqlen) {
            const uint16_t* qp =
                gq + (int64_t)(seg0 + q_row[r]) * q_ld + (int64_t)head * HD + half * HD_HALF;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 v = *reinterpret_cast<const uint4*>(qp + c * 8);
                qf[r][c * 4 + 0] = DT16<1>::from_bf16w(v.x);
                qf[r][c * 4 + 1] = DT16<1>::from_bf16w(v.y);
                qf[r][c * 4 + 2] = DT16<1>::from_bf16w(v.z);
                qf[r][c * 4 + 3] = DT16<1>::from_bf16w(v.w);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < HD2_HALF; ++c) qf[r][c] = 0u;
        }
    }

    float acc[RPT][HD_HALF];
    float m_i[RPT], l_i[RPT];
    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        #pragma unroll
        for (int d = 0; d < HD_HALF; ++d) acc[r][d] = 0.0f;
        m_i[r] = -3.0e38f;
        l_i[r] = 0.0f;
    }

    /* Stage one 16-key tile of K and V into LDS buffer `buf`.
     * TILE_K * 8 = 128 16-byte pieces (1 per thread at NWARPS=4, 2 per thread at NWARPS=2).
     * Each 8-lane group loads one full 64-element row; lane ^ 8 is the adjacent odd/even key row
     * inside the same wave32, so __shfl_xor(..., 8) pairs (k0, k1) for packed V without doubling
     * loads per thread. */
    auto stage_tile = [&](int buf, int kb) {
        #pragma unroll
        for (int idx = tid; idx < TILE_K * 8; idx += NTHREADS) {
            const int kr = idx >> 3;
            const int kc = idx & 7;
            uint4 dst = {0u, 0u, 0u, 0u};
            uint4 v0  = {0u, 0u, 0u, 0u};
            if (kb + kr < seqlen) {
                const uint4 kv = *reinterpret_cast<const uint4*>(
                    gk + (int64_t)(seg0 + kb + kr) * k_ld + (int64_t)kh * HD + kc * 8);
                dst.x = DT16<1>::from_bf16w(kv.x);
                dst.y = DT16<1>::from_bf16w(kv.y);
                dst.z = DT16<1>::from_bf16w(kv.z);
                dst.w = DT16<1>::from_bf16w(kv.w);

                const uint4 vv = *reinterpret_cast<const uint4*>(
                    gv + (int64_t)(seg0 + kb + kr) * v_ld + (int64_t)kh * HD + kc * 8);
                v0.x = DT16<1>::from_bf16w(vv.x);
                v0.y = DT16<1>::from_bf16w(vv.y);
                v0.z = DT16<1>::from_bf16w(vv.z);
                v0.w = DT16<1>::from_bf16w(vv.w);
            }
            *reinterpret_cast<uint4*>(&sK[buf][kr][kc * 4]) = dst;

            uint4 v1;
            v1.x = __shfl_xor(v0.x, 8);
            v1.y = __shfl_xor(v0.y, 8);
            v1.z = __shfl_xor(v0.z, 8);
            v1.w = __shfl_xor(v0.w, 8);
            if ((kr & 1) == 0) {
                const int k2 = kr >> 1;
                uint4 e0, e1;
                e0.x = __builtin_amdgcn_perm(v1.x, v0.x, 0x05040100u);
                e0.y = __builtin_amdgcn_perm(v1.x, v0.x, 0x07060302u);
                e0.z = __builtin_amdgcn_perm(v1.y, v0.y, 0x05040100u);
                e0.w = __builtin_amdgcn_perm(v1.y, v0.y, 0x07060302u);
                e1.x = __builtin_amdgcn_perm(v1.z, v0.z, 0x05040100u);
                e1.y = __builtin_amdgcn_perm(v1.z, v0.z, 0x07060302u);
                e1.z = __builtin_amdgcn_perm(v1.w, v0.w, 0x05040100u);
                e1.w = __builtin_amdgcn_perm(v1.w, v0.w, 0x07060302u);
                *reinterpret_cast<uint4*>(&sV[buf][k2][kc * 8 + 0]) = e0;
                *reinterpret_cast<uint4*>(&sV[buf][k2][kc * 8 + 4]) = e1;
            }
        }
    };

    const bool any_row = q_row[0] < seqlen;
    stage_tile(0, 0);

    for (int k_base = 0, buf = 0; k_base < seqlen; k_base += TILE_K, buf ^= 1) {
        lds_barrier();
        if (k_base + TILE_K < seqlen) stage_tile(buf ^ 1, k_base + TILE_K);

        if (any_row) {
            const int rem     = seqlen - k_base;
            const int valid_k = rem < TILE_K ? rem : TILE_K;
            float s[RPT][TILE_K];
            float m_tile[RPT];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) m_tile[r] = -3.0e38f;
            #pragma unroll
            for (int k = 0; k < TILE_K; ++k) {
                float sum[RPT];
                #pragma unroll
                for (int r = 0; r < RPT; ++r) sum[r] = 0.0f;
                const uint4* skp = reinterpret_cast<const uint4*>(&sK[buf][k][half * HD2_HALF]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 kv = skp[c];
                    #pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        sum[r] = r2d_e64_fdot2_f16(sum[r], qf[r][c * 4 + 0], kv.x);
                        sum[r] = r2d_e64_fdot2_f16(sum[r], qf[r][c * 4 + 1], kv.y);
                        sum[r] = r2d_e64_fdot2_f16(sum[r], qf[r][c * 4 + 2], kv.z);
                        sum[r] = r2d_e64_fdot2_f16(sum[r], qf[r][c * 4 + 3], kv.w);
                    }
                }
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    float t = (sum[r] + __shfl_xor(sum[r], 1)) * scale_log2e;
                    if (k >= valid_k) t = -3.0e38f;
                    s[r][k] = t;
                    m_tile[r] = fmaxf(m_tile[r], t);
                }
            }

            uint32_t pp[RPT][TK2];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const float m_new = fmaxf(m_i[r], m_tile[r]);
                const float alpha = ex2(m_i[r] - m_new);
                l_i[r] *= alpha;
                #pragma unroll
                for (int d = 0; d < HD_HALF; ++d) acc[r][d] *= alpha;
                m_i[r] = m_new;
                #pragma unroll
                for (int k2 = 0; k2 < TK2; ++k2) {
                    const float p0 = (2 * k2     < valid_k) ? ex2(s[r][2 * k2    ] - m_i[r]) : 0.0f;
                    const float p1 = (2 * k2 + 1 < valid_k) ? ex2(s[r][2 * k2 + 1] - m_i[r]) : 0.0f;
                    l_i[r] += p0 + p1;
                    pp[r][k2] = DT16<1>::pk(p0, p1);
                }
            }

            #pragma unroll
            for (int k2 = 0; k2 < TK2; ++k2) {
                if (2 * k2 >= valid_k) break;
                const uint4* svp = reinterpret_cast<const uint4*>(&sV[buf][k2][half * HD_HALF]);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint4 vv = svp[c];
                    #pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        acc[r][c * 4 + 0] = r2d_e64_fdot2_f16(acc[r][c * 4 + 0], pp[r][k2], vv.x);
                        acc[r][c * 4 + 1] = r2d_e64_fdot2_f16(acc[r][c * 4 + 1], pp[r][k2], vv.y);
                        acc[r][c * 4 + 2] = r2d_e64_fdot2_f16(acc[r][c * 4 + 2], pp[r][k2], vv.z);
                        acc[r][c * 4 + 3] = r2d_e64_fdot2_f16(acc[r][c * 4 + 3], pp[r][k2], vv.w);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        if (q_row[r] < seqlen) {
            const float inv = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            uint16_t* op =
                go + (int64_t)(seg0 + q_row[r]) * o_ld + (int64_t)head * HD + half * HD_HALF;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 out;
                out.x = DT16<0>::pk(acc[r][c * 8 + 0] * inv, acc[r][c * 8 + 1] * inv);
                out.y = DT16<0>::pk(acc[r][c * 8 + 2] * inv, acc[r][c * 8 + 3] * inv);
                out.z = DT16<0>::pk(acc[r][c * 8 + 4] * inv, acc[r][c * 8 + 5] * inv);
                out.w = DT16<0>::pk(acc[r][c * 8 + 6] * inv, acc[r][c * 8 + 7] * inv);
                *reinterpret_cast<uint4*>(op + c * 8) = out;
            }
        }
    }
}

}  // namespace

#define E64_NWARPS  4   /* large instantiation: 64 pairs * 3 rows = 192 rows/block (244 VGPRs, 0 spill) */
#define E64_RPT     3
#define E64_SNWARPS 2   /* small instantiation: 32 pairs * 2 rows = 64 rows/block (189 VGPRs, 0 spill) */
#define E64_SRPT    2
#define E64_SPLIT   512

extern "C" int r2d_embed_attn_h64_fdot2_launch(
    const void* q, const void* k, const void* v, void* o,
    const int* cu, int64_t cu_stride, int heads, int gqa, int num_seqs, int max_seqlen,
    float scale, int64_t q_ld, int64_t k_ld, int64_t v_ld, int64_t o_ld,
    const int* valid, RadStream stream)
{
#define E64_LAUNCH(NW, RP)                                                                      \
    do {                                                                                        \
        constexpr int ROWS = (NW) * 16 * (RP);                                                  \
        dim3 grid((max_seqlen + ROWS - 1) / ROWS, heads, num_seqs);                             \
        hipLaunchKernelGGL((r2d_attn_embed_h64_kernel<(NW), (RP)>), grid, dim3((NW) * 32), 0,   \
                           (hipStream_t)stream, (const uint16_t*)q, (const uint16_t*)k,         \
                           (const uint16_t*)v, (uint16_t*)o, cu, cu_stride, gqa, scale,         \
                           q_ld, k_ld, v_ld, o_ld, valid);                                      \
    } while (0)

    if (max_seqlen < E64_SPLIT) E64_LAUNCH(E64_SNWARPS, E64_SRPT);
    else                        E64_LAUNCH(E64_NWARPS, E64_RPT);
#undef E64_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
