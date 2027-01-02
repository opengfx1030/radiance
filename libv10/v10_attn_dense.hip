/* v10_attn_dense.hip -- unpaged varlen dense attention (bf16) for Vega 10 (MI25, gfx900, wave64).
 *
 * Implements:
 *   v10_rad_attn_dense(const RadArgs*, RadStream)
 *
 * Covers vision and encoder towers (e.g. Qwen3.5/3.6 head_dim=72, Qwen2.5 head_dim=80, and
 * general head_dim in 2..512), causal or non-causal, arbitrary gqa >= 1, optional sliding
 * window / asymmetric window_right, block-diagonal masking, cu_div scaling, and pitched 2-D / 3-D
 * Q/K/V/O tensors.
 *
 * Design tailored for gfx900 wave64 (64 KiB LDS/CU, no MFMA):
 *   - 256 threads/block = 4 wave64s = 8 subwaves of 32 lanes (each subwave owns one (q_pos, gqa)).
 *   - Subwave-32 dot reduction uses pure intra-half-wave DPP + ds_swizzle via v10_xor_lane<16..1>
 *     (zero cross-half shuffles, zero MFMA).
 *   - LDS tile: sK[16][HDP] + sV[16][HDP] bf16 -> 8 KiB (HDP=128), 16 KiB (256), 32 KiB (512).
 *   - Online FP32 softmax with a single BF16 rounding on output store.
 */
#include "v10_plugin.h"
#include "v10_args.h"
#include "v10_common.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr int kDenseThreads  = 256; /* 4 wave64s */
constexpr int kDenseSubWaves = 8;   /* 8 x 32-lane half-waves */
constexpr int kDenseTile     = 16;  /* keys per LDS tile */
constexpr int kDenseMinHD    = 2;
constexpr int kDenseMaxHDP   = 1152;

__device__ __forceinline__ float subwave_sum32(float v) {
    v += v10_xor_lane<16>(v);
    v += v10_xor_lane<8>(v);
    v += v10_xor_lane<4>(v);
    v += v10_xor_lane<2>(v);
    v += v10_xor_lane<1>(v);
    return v;
}

template <int HDP>
__global__ void __launch_bounds__(kDenseThreads)
v10_attn_dense_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                      const uint16_t* __restrict__ v, const int32_t* __restrict__ cu,
                      uint16_t* __restrict__ out, int head_dim, int n_head, int gqa,
                      long long total_q, long long total_k,
                      long long q_ld, long long k_ld, long long v_ld, long long o_ld,
                      float scale, int causal, int window, int wright, int block_sz, int cdiv)
{
    constexpr int NC = HDP / 128; /* 1..4 chunks of 4 elements per 32-lane subwave */
    __shared__ uint16_t sK[kDenseTile][HDP];
    __shared__ uint16_t sV[kDenseTile][HDP];

    const int tid   = (int)threadIdx.x;
    const int sw_id = tid >> 5; /* 0..7 */
    const int hlane = tid & 31; /* 0..31 */
    const int h_kv  = (int)blockIdx.y;
    const int seq   = (int)blockIdx.z;

    const long long c0 = (long long)cu[seq];
    const long long c1 = (long long)cu[seq + 1];
    if (c0 < 0 || c1 < c0) return;
    const long long s0   = c0 / cdiv;
    const long long s1   = c1 / cdiv;
    const long long slen = s1 - s0;
    if (slen <= 0 || s1 > total_q || s1 > total_k) return;

    /* Key range visible to any query in this workgroup (uniform across all 256 threads). */
    const long long q_pos_min = ((long long)blockIdx.x * kDenseSubWaves) / gqa;
    if (q_pos_min >= slen) return;
    long long q_pos_max = (((long long)blockIdx.x + 1) * kDenseSubWaves - 1) / gqa;
    if (q_pos_max >= slen) q_pos_max = slen - 1;

    const long long qg_idx = (long long)blockIdx.x * kDenseSubWaves + sw_id;
    const long long q_pos  = qg_idx / gqa;
    const int g_off        = (int)(qg_idx % gqa);
    const int h_q          = h_kv * gqa + g_off;
    const bool live        = (q_pos < slen && h_q < n_head);

    float qf[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d0 = c * 128 + hlane * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = d0 + e;
            if (live && d < head_dim) {
                const uint16_t qb =
                    q[(s0 + q_pos) * q_ld + (long long)h_q * head_dim + d];
                qf[c][e] = bf16_to_f32(qb) * scale;
            } else {
                qf[c][e] = 0.0f;
            }
        }
    }

    long long kb = 0;
    long long ke = slen;
    const long long wr = (wright > 0) ? (long long)wright : (long long)window;
    if (window > 0) {
        const long long wlo = q_pos_min - (long long)window + 1;
        if (wlo > kb) kb = wlo;
        if (!causal) {
            const long long whi = q_pos_max + wr;
            if (whi < ke) ke = whi;
        }
    }
    if (causal) {
        const long long chi = q_pos_max + 1;
        if (chi < ke) ke = chi;
    }
    if (block_sz > 0) {
        const long long blo = (q_pos_min / block_sz) * block_sz;
        const long long bhi = (q_pos_max / block_sz + 1) * block_sz;
        if (blo > kb) kb = blo;
        if (bhi < ke) ke = bhi;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_acc[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[c][e] = 0.0f;

    for (long long k_base = kb; k_base < ke; k_base += kDenseTile) {
        const int n_keys      = (ke - k_base < kDenseTile) ? (int)(ke - k_base) : kDenseTile;
        const int total_elems = kDenseTile * HDP;
        for (int idx = tid; idx < total_elems; idx += kDenseThreads) {
            const int t_in = idx / HDP;
            const int d    = idx % HDP;
            uint16_t kv_k = 0, kv_v = 0;
            if (t_in < n_keys && d < head_dim) {
                const long long kt = s0 + k_base + t_in;
                kv_k = k[kt * k_ld + (long long)h_kv * head_dim + d];
                kv_v = v[kt * v_ld + (long long)h_kv * head_dim + d];
            }
            sK[t_in][d] = kv_k;
            sV[t_in][d] = kv_v;
        }
        __syncthreads();

        if (live) {
            for (int t = 0; t < n_keys; ++t) {
                const long long k_pos = k_base + t;
                const long long diff  = q_pos - k_pos;
                if (causal && diff < 0) continue;
                if (window > 0) {
                    if (diff >= window) continue;
                    if (!causal && (-diff >= wr)) continue;
                }
                if (block_sz > 0 && (k_pos / block_sz != q_pos / block_sz)) continue;

                float dot = 0.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int d0 = c * 128 + hlane * 4;
                    dot += qf[c][0] * bf16_to_f32(sK[t][d0 + 0]);
                    dot += qf[c][1] * bf16_to_f32(sK[t][d0 + 1]);
                    dot += qf[c][2] * bf16_to_f32(sK[t][d0 + 2]);
                    dot += qf[c][3] * bf16_to_f32(sK[t][d0 + 3]);
                }
                const float score = subwave_sum32(dot);
                const float m_new = fmaxf(m_i, score);
                const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p     = (score == -INFINITY) ? 0.0f : expf(score - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int d0 = c * 128 + hlane * 4;
                    o_acc[c][0] = o_acc[c][0] * alpha + p * bf16_to_f32(sV[t][d0 + 0]);
                    o_acc[c][1] = o_acc[c][1] * alpha + p * bf16_to_f32(sV[t][d0 + 1]);
                    o_acc[c][2] = o_acc[c][2] * alpha + p * bf16_to_f32(sV[t][d0 + 2]);
                    o_acc[c][3] = o_acc[c][3] * alpha + p * bf16_to_f32(sV[t][d0 + 3]);
                }
            }
        }
        __syncthreads();
    }

    if (!live) return;
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint16_t* dst = out + (s0 + q_pos) * o_ld + (long long)h_q * head_dim;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d0 = c * 128 + hlane * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (d0 + e < head_dim)
                dst[d0 + e] = f32_to_bf16(o_acc[c][e] * inv_l);
        }
    }
}

/* Wide-head path (513..1152, e.g. 2D VAE mid-block single-head 1024-channel attention):
 * 4 wave64s per block (256 threads), 1 wave64 per (q_pos, g_off), 18 cols/lane (64*18 = 1152). */
__global__ void __launch_bounds__(256)
v10_attn_dense_wide_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                           const uint16_t* __restrict__ v, const int32_t* __restrict__ cu,
                           uint16_t* __restrict__ out, int head_dim, int n_head, int gqa,
                           long long total_q, long long total_k,
                           long long q_ld, long long k_ld, long long v_ld, long long o_ld,
                           float scale, int causal, int window, int wright, int block_sz, int cdiv)
{
    constexpr int kWideWaves = 4;
    constexpr int kPerLane   = 18; /* 64 * 18 = 1152 */
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 6; /* 0..3 */
    const int lane = tid & 63; /* 0..63 */
    const int h_kv = (int)blockIdx.y;
    const int seq  = (int)blockIdx.z;

    const long long c0 = (long long)cu[seq];
    const long long c1 = (long long)cu[seq + 1];
    if (c0 < 0 || c1 < c0) return;
    const long long s0   = c0 / cdiv;
    const long long s1   = c1 / cdiv;
    const long long slen = s1 - s0;
    if (slen <= 0 || s1 > total_q || s1 > total_k) return;

    const long long qg_idx = (long long)blockIdx.x * kWideWaves + wid;
    const long long q_pos  = qg_idx / gqa;
    const int g_off        = (int)(qg_idx % gqa);
    const int h_q          = h_kv * gqa + g_off;
    if (q_pos >= slen || h_q >= n_head) return;

    const uint16_t* qr = q + (s0 + q_pos) * q_ld + (long long)h_q * head_dim;
    float qf[kPerLane];
    float o_acc[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d = lane + i * 64;
        qf[i]    = (d < head_dim) ? (bf16_to_f32(qr[d]) * scale) : 0.0f;
        o_acc[i] = 0.0f;
    }

    long long kb = 0, ke = slen;
    if (causal) ke = q_pos + 1;
    if (window > 0) {
        const long long lo = q_pos - (long long)window + 1;
        if (lo > kb) kb = lo;
        if (!causal) {
            const long long hi = q_pos + (long long)(wright > 0 ? wright : window) + 1;
            if (hi < ke) ke = hi;
        }
    }
    if (block_sz > 0) {
        const long long bstart = (q_pos / block_sz) * block_sz;
        const long long bend   = bstart + block_sz;
        if (bstart > kb) kb = bstart;
        if (bend < ke)   ke = bend;
    }

    float m_i = -1.0e38f;
    float l_i = 0.0f;
    for (long long kp = kb; kp < ke; ++kp) {
        const uint16_t* kr = k + (s0 + kp) * k_ld + (long long)h_kv * head_dim;
        const uint16_t* vr = v + (s0 + kp) * v_ld + (long long)h_kv * head_dim;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int d = lane + i * 64;
            if (d < head_dim) dot += qf[i] * bf16_to_f32(kr[d]);
        }
        const float score = wave_sum(dot);
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float w     = expf(score - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int d = lane + i * 64;
            if (d < head_dim) o_acc[i] = o_acc[i] * alpha + w * bf16_to_f32(vr[d]);
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint16_t* dst = out + (s0 + q_pos) * o_ld + (long long)h_q * head_dim;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int d = lane + i * 64;
        if (d < head_dim) dst[d] = f32_to_bf16(o_acc[i] * inv_l);
    }
}

/* Explicitly validate rank-2 [total, nh * head_dim] or rank-3 [total, nh, head_dim] layout.
 * Handles size-1 head axes (nh == 1 or hk == 1) with arbitrary stride[1] and pitched stride[0]. */
static inline int extract_dense_layout(const RadTensor* t, long long head_dim,
                                       long long* n_tok, long long* n_head, long long* ld) {
    if (!t || (t->rank != 2 && t->rank != 3)) return RAD_E_SHAPE;
    if (t->shape[0] <= 0 || t->shape[1] <= 0) return RAD_E_SHAPE;
    if (t->rank == 2) {
        if (t->shape[1] % head_dim != 0) return RAD_E_SHAPE;
        if (t->shape[1] > 1 && t->stride[1] != 1) return RAD_E_STRIDE;
        *n_tok  = t->shape[0];
        *n_head = t->shape[1] / head_dim;
        *ld     = t->stride[0];
    } else {
        if (t->shape[2] != head_dim) return RAD_E_SHAPE;
        if (t->shape[2] > 1 && t->stride[2] != 1) return RAD_E_STRIDE;
        if (t->shape[1] > 1 && t->stride[1] != head_dim) return RAD_E_STRIDE;
        *n_tok  = t->shape[0];
        *n_head = t->shape[1];
        *ld     = t->stride[0];
    }
    if (*n_head <= 0) return RAD_E_SHAPE;
    const long long width = (*n_head) * head_dim;
    if (*n_tok > 1) {
        if (*ld < width) return RAD_E_STRIDE;
    } else if (*ld < 0) {
        return RAD_E_STRIDE;
    }
    return RAD_OK;
}

/* Overflow-checked byte span for a [n_tok, width] bf16 matrix with row pitch ld. */
static inline bool bf16_span_bytes(long long n_tok, long long ld, long long width, size_t* out) {
    if (n_tok <= 0 || width <= 0 || ld < 0) return false;
    const uint64_t rows_minus_1 = (uint64_t)(n_tok - 1);
    const uint64_t uld          = (uint64_t)ld;
    const uint64_t uw           = (uint64_t)width;
    constexpr uint64_t kMaxElems = std::numeric_limits<size_t>::max() / sizeof(uint16_t);
    if (rows_minus_1 > 0 && uld > kMaxElems / rows_minus_1) return false;
    const uint64_t base = rows_minus_1 * uld;
    if (uw > kMaxElems - base) return false;
    *out = (size_t)((base + uw) * sizeof(uint16_t));
    return true;
}

/* Wraparound-free byte-range overlap test. */
static inline bool ranges_overlap(const void* a, size_t sa, const void* b, size_t sb) {
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    if (sa == 0 || sb == 0) return ua == ub;
    return (ua < ub) ? ((ub - ua) < sa) : ((ua - ub) < sb);
}

} /* namespace */

extern "C" int v10_rad_attn_dense(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* Q  = v10_opt(a, 0);
    const RadTensor* K  = v10_opt(a, 1);
    const RadTensor* V  = v10_opt(a, 2);
    const RadTensor* CU = v10_opt(a, 3);
    const RadTensor* O  = v10_opt(a, 4);
    if (!v10_has(Q) || !v10_has(K) || !v10_has(V) || !v10_has(CU) || !v10_has(O))
        return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(Q) || !v10_is_bf16(K) || !v10_is_bf16(V) || !v10_is_bf16(O))
        return V10_NO(RAD_E_DTYPE);
    if (CU->dtype != RAD_I32) return V10_NO(RAD_E_DTYPE);
    if (CU->rank != 1 || !v10_contig(CU) || CU->shape[0] < 2)
        return V10_NO(RAD_E_SHAPE);

    const long long causal   = v10_geti_or(a, "causal", 0);
    const long long head_dim = v10_geti_or(a, "head_dim", 0);
    const long long gqa      = v10_geti_or(a, "gqa", 1);
    if (causal < 0 || causal > 1 || head_dim < kDenseMinHD || head_dim > kDenseMaxHDP || gqa <= 0)
        return V10_NO(RAD_E_SHAPE);

    const long long window  = v10_geti_or(a, "window", 0);
    const long long wright  = v10_geti_or(a, "window_right", 0);
    const long long block_s = v10_geti_or(a, "block", 0);
    const long long cdiv    = v10_geti_or(a, "cu_div", 1);
    if (window < 0 || wright < 0 || block_s < 0 || cdiv <= 0 ||
        (wright > 0 && (causal || window == 0)))
        return V10_NO(RAD_E_SHAPE);
    if (window > 0x7fffffffLL || wright > 0x7fffffffLL ||
        block_s > 0x7fffffffLL || cdiv > 0x7fffffffLL)
        return V10_NO(RAD_E_UNSUPPORTED);

    const double scale_d = v10_getf(a, "scale", 1.0 / std::sqrt((double)head_dim));
    const float  scale   = (float)scale_d;
    if (!std::isfinite(scale_d) || !std::isfinite(scale)) return V10_NO(RAD_E_SHAPE);

    long long total = 0, nh = 0, q_ld = 0;
    long long tk = 0, hk = 0, k_ld = 0;
    long long tv = 0, hv = 0, v_ld = 0;
    long long to = 0, ho = 0, o_ld = 0;
    int rc = extract_dense_layout(Q, head_dim, &total, &nh, &q_ld);
    if (rc != RAD_OK) return V10_NO(rc);
    rc = extract_dense_layout(K, head_dim, &tk, &hk, &k_ld);
    if (rc != RAD_OK) return V10_NO(rc);
    rc = extract_dense_layout(V, head_dim, &tv, &hv, &v_ld);
    if (rc != RAD_OK) return V10_NO(rc);
    rc = extract_dense_layout(O, head_dim, &to, &ho, &o_ld);
    if (rc != RAD_OK) return V10_NO(rc);

    if (hk != hv || ho != nh || (nh % gqa) != 0 || (nh / gqa) != hk)
        return V10_NO(RAD_E_SHAPE);
    if (tk < total || tv < total || to < total)
        return V10_NO(RAD_E_SHAPE);

    const long long num_seqs = CU->shape[0] - 1;
    if (num_seqs <= 0 || num_seqs > 65535 || hk > 65535 || nh > 0x7fffffffLL)
        return V10_NO(RAD_E_UNSUPPORTED);

    size_t q_bytes = 0, k_bytes = 0, v_bytes = 0, o_bytes = 0;
    if (!bf16_span_bytes(total, q_ld, nh * head_dim, &q_bytes) ||
        !bf16_span_bytes(tk, k_ld, hk * head_dim, &k_bytes) ||
        !bf16_span_bytes(tv, v_ld, hv * head_dim, &v_bytes) ||
        !bf16_span_bytes(to, o_ld, ho * head_dim, &o_bytes))
        return V10_NO(RAD_E_SHAPE);
    const size_t cu_bytes = (size_t)CU->shape[0] * sizeof(int32_t);
    if (ranges_overlap(O->data, o_bytes, Q->data, q_bytes) ||
        ranges_overlap(O->data, o_bytes, K->data, k_bytes) ||
        ranges_overlap(O->data, o_bytes, V->data, v_bytes) ||
        ranges_overlap(O->data, o_bytes, CU->data, cu_bytes))
        return V10_NO(RAD_E_INVAL);

    long long msl = v10_geti_or(a, "max_seqlen", 0);
    if (msl <= 0 || msl > total) msl = total;
    if (msl > (0x7fffffffLL * kDenseSubWaves) / gqa)
        return V10_NO(RAD_E_UNSUPPORTED);
    const long long qg_tiles = (msl * gqa + kDenseSubWaves - 1) / kDenseSubWaves;
    if (qg_tiles <= 0 || qg_tiles > 0x7fffffffLL)
        return V10_NO(RAD_E_UNSUPPORTED);

    const long long total_k = (tk < tv) ? tk : tv;
    const dim3 grid((unsigned)qg_tiles, (unsigned)hk, (unsigned)num_seqs);
    const dim3 block(kDenseThreads);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);

#define V10_LAUNCH_DENSE(HDPV)                                                                     \
    hipLaunchKernelGGL((v10_attn_dense_kernel<HDPV>), grid, block, 0, st,                          \
                       (const uint16_t*)v10_p(Q), (const uint16_t*)v10_p(K),                       \
                       (const uint16_t*)v10_p(V), (const int32_t*)v10_p(CU),                       \
                       (uint16_t*)v10_wp(O), (int)head_dim, (int)nh, (int)gqa,                     \
                       total, total_k, q_ld, k_ld, v_ld, o_ld, scale, (int)causal, (int)window,    \
                       (int)wright, (int)block_s, (int)cdiv)

    if      (head_dim <= 128) V10_LAUNCH_DENSE(128);
    else if (head_dim <= 256) V10_LAUNCH_DENSE(256);
    else if (head_dim <= 512) V10_LAUNCH_DENSE(512);
    else {
        const long long w_tiles = (msl * gqa + 3) / 4;
        if (w_tiles <= 0 || w_tiles > 0x7fffffffLL) return V10_NO(RAD_E_UNSUPPORTED);
        const dim3 wgrid((unsigned)w_tiles, (unsigned)hk, (unsigned)num_seqs);
        hipLaunchKernelGGL(v10_attn_dense_wide_kernel, wgrid, block, 0, st,
                           (const uint16_t*)v10_p(Q), (const uint16_t*)v10_p(K),
                           (const uint16_t*)v10_p(V), (const int32_t*)v10_p(CU),
                           (uint16_t*)v10_wp(O), (int)head_dim, (int)nh, (int)gqa,
                           total, total_k, q_ld, k_ld, v_ld, o_ld, scale, (int)causal,
                           (int)window, (int)wright, (int)block_s, (int)cdiv);
    }
#undef V10_LAUNCH_DENSE

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
