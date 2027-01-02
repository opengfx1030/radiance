/* v10_gemma4_fused.hip -- Gemma 4 Q-only fused norm+RoPE for Vega 10 (MI25, gfx900, wave64):
 *
 *   v10_rad_q_norm_rope (per-head Q RMSNorm + NeoX RoPE in place, bf16)
 *
 * qkv_norm_rope[_kv_store], rmsnorm_quant_i8, and gelu_mul_quant_i8 are served by libgeneric.
 */
#include "v10_common.h"
#include "v10_args.h"
#include "v10_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float gain_at(const void* w, uint32_t i, bool wf32) {
    return wf32 ? ldg_f32((const float*)w + i)
                : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + i));
}

template <uint32_t HD>
__device__ __forceinline__ void qnr_rotate(const uint16_t* __restrict__ nb,
                                           uint16_t* __restrict__ out, float p0, uint32_t rot,
                                           uint32_t nfreq, int den, float theta) {
    const uint32_t half = rot >> 1;
    const uint32_t t = threadIdx.x;
    if (t < half) {
        float inv = 0.0f;
        if (t < nfreq) {
            inv = 1.0f / (float)pow((double)theta, (double)((float)(2u * t) / (float)den));
        }
        float s, c;
        sincosf(p0 * inv, &s, &c);
        const float x0 = bf16_to_f32(nb[t]);
        const float x1 = bf16_to_f32(nb[t + half]);
        out[t]        = f32_to_bf16(x0 * c - x1 * s);
        out[t + half] = f32_to_bf16(x0 * s + x1 * c);
    }
    if (t >= rot && t < HD) {
        out[t] = nb[t];
    }
}

template <uint32_t HD, bool WF32>
__global__ __launch_bounds__(HD) void v10_q_norm_rope_kernel(
    uint16_t* __restrict__ q, const int32_t* __restrict__ pos, const void* __restrict__ qw,
    uint32_t q_ld, float eps, float wadd, uint32_t rot, uint32_t nfreq, int den, float theta,
    float rscale, uint32_t n_pos) {
    constexpr uint32_t NW = HD / kWave;
    __shared__ float l1[NW];
    __shared__ uint16_t nb[HD];

    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0  = m < n_pos ? (float)pos[m] / div : 0.0f;

    uint16_t* __restrict__ x = q + (size_t)m * q_ld + (size_t)h * HD;
    const float xv = bf16_to_f32((uint16_t)ldg_u16(x + t));
    const float ss = block_sum<HD>(xv * xv, l1);
    const float s  = rsqrtf(ss / (float)HD + eps);
    const float g  = gain_at(qw, t, WF32);
    nb[t] = f32_to_bf16(xv * s * (g + wadd));
    __syncthreads();

    if (m < n_pos) {
        qnr_rotate<HD>(nb, x, p0, rot, nfreq, den, theta);
    } else {
        x[t] = nb[t];
    }
}

}  /* namespace */

extern "C" int v10_rad_q_norm_rope(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const RadTensor* q  = v10_opt(a, 0);
    const RadTensor* ps = v10_opt(a, 1);
    const RadTensor* qw = v10_opt(a, 2);
    if (!q || !ps || !qw) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(q)) return V10_NO(RAD_E_DTYPE);
    if (!v10_is_i32(ps) || ps->rank != 1 || !v10_contig(ps)) return V10_NO(RAD_E_SHAPE);
    if (!v10_is_bf16(qw) && !v10_is_f32(qw)) return V10_NO(RAD_E_DTYPE);

    const long long hd  = v10_geti_or(a, "head_dim", 0);
    const long long nq  = v10_geti_or(a, "n_head", 0);
    const long long rot = v10_geti_or(a, "rotary_dim", hd);
    if (hd != 128 && hd != 256 && hd != 512) return V10_NO(RAD_E_SHAPE);
    if (nq <= 0 || rot < 0 || rot > hd || (rot & 1)) return V10_NO(RAD_E_SHAPE);
    if (v10_numel(qw) != hd) return V10_NO(RAD_E_SHAPE);

    const char* mode = v10_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox") != 0) return V10_NO(RAD_E_UNSUPPORTED);
    if (v10_getf(a, "yarn_factor", 0.0) != 0.0) return V10_NO(RAD_E_UNSUPPORTED);

    const char* lad = v10_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return V10_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0;
    const long long q_ld = v10_rows_pitch(q, nq * hd, &M);
    if (q_ld < 0) return V10_NO(RAD_E_STRIDE);
    const long long Mp = v10_numel(ps);
    if (Mp <= 0 || M < Mp) return V10_NO(RAD_E_SHAPE);

    const float eps   = (float)v10_getf(a, "eps", 1e-6);
    const float wadd  = (float)v10_getf(a, "wadd", 0.0);
    const float theta = (float)v10_getf(a, "theta", 10000.0);
    const float rsc   = (float)v10_getf(a, "scale", 1.0);
    const dim3 grid((uint32_t)M, (uint32_t)nq);
    const hipStream_t st = (hipStream_t)stream;

#define V10_QONLY_L(HD, WF)                                                                        \
    v10_q_norm_rope_kernel<HD, WF><<<grid, dim3(HD), 0, st>>>(                                     \
        (uint16_t*)v10_wp(q), (const int32_t*)v10_p(ps), v10_p(qw), (uint32_t)q_ld,                \
        eps, wadd, (uint32_t)rot_l, (uint32_t)nfreq, (int)den, theta, rsc, (uint32_t)Mp)
#define V10_QONLY(HD)                                                                              \
    do { if (v10_is_f32(qw)) V10_QONLY_L(HD, true); else V10_QONLY_L(HD, false); } while (0)
    if (hd == 128)      V10_QONLY(128);
    else if (hd == 256) V10_QONLY(256);
    else                V10_QONLY(512);
#undef V10_QONLY
#undef V10_QONLY_L

    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
