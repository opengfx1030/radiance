/* v10_gen_ops.hip -- Vega 10 (gfx900, wave64) image / DiT / quantisation kernels:
 *
 *   - v10_quant_act_i8g         : quant_act_i8g (per-group symmetric int8 activation quant)
 *   - v10_conv2d_nhwc_bf16      : conv2d_nhwc (128x64x64 tiled v_mad_mix_f32 + direct fallback)
 *   - v10_attn_prefix_self_bf16 : attn_prefix_self (head_dim 64/128, bf16 & i8 Q.K, paged prefix)
 */

#include "v10_args.h"
#include "v10_common.h"
#include "v10_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ uint16_t gen_rne_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline int gen_hip_ok() {
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* ================================================================== 1. quant_act_i8g */

/* One wave64 per (row, group): exact symmetric per-group int8 quantisation (amax / 127, 1.0 if 0). */
__global__ __launch_bounds__(64)
void quant_act_i8g_kernel(const uint16_t* __restrict__ x, int8_t* __restrict__ q,
                          float* __restrict__ sc,
                          long long M, long long n, long long group, long long ng,
                          long long x_ld, long long q_ld, long long sc_ld) {
    const long long g = (long long)blockIdx.x;
    if (g >= ng) return;
    const long long c0 = g * group;
    const long long c1 = (c0 + group < n) ? (c0 + group) : n;
    const long long len = c1 - c0;
    const int lane = (int)threadIdx.x;

    for (long long r = (long long)blockIdx.y; r < M; r += (long long)gridDim.y) {
        const uint16_t* xr = x + r * x_ld + c0;
        int8_t* qr = q + r * q_ld + c0;
        float amax = 0.0f;
        for (long long i = lane; i < len; i += 64) {
            const float v = fabsf(bf16_to_f32(xr[i]));
            amax = fmaxf(amax, v);
        }
        amax = wave_max(amax);
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv   = __fdiv_rn(1.0f, scale);
        if (lane == 0) sc[r * sc_ld + g] = scale;
        for (long long i = lane; i < len; i += 64) {
            qr[i] = f32_to_i8_sym_rtne(bf16_to_f32(xr[i]) * inv);
        }
    }
}

/* ================================================================== 2. conv2d_nhwc (bf16) */

constexpr int kCvT = 256;

static inline bool cv_image_of(const RadTensor* t, long long c, long long* H, long long* W,
                               bool pitched = false) {
    if (!t || t->rank != 2 || c <= 0 || t->shape[1] % c || t->stride[1] != 1 ||
        (pitched ? t->stride[0] < t->shape[1] : t->stride[0] != t->shape[1]))
        return false;
    *H = t->shape[0];
    *W = t->shape[1] / c;
    return true;
}

typedef unsigned int cv_v4u __attribute__((ext_vector_type(4)));
typedef _Float16     cv_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ unsigned int cv_bf2_to_f16x2(unsigned int w) {
    return __builtin_bit_cast(unsigned int,
        (cv_f16x2)__builtin_amdgcn_cvt_pkrtz(__uint_as_float(w << 16),
                                             __uint_as_float(w & 0xffff0000u)));
}

/* 128x64x64 non-DPP tiled implicit GEMM using gfx900 native v_mad_mix_f32 (dot2_f16x2).
 * 256 threads = 4 wave64s, 8x4 thread tile, 24 KiB LDS, tap-major weight [cout][k*k][cin]. */
template <int KS, int UP>
__global__ __launch_bounds__(256)
void conv_igemm_v10_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ y,
    int Hv, int Wv, int cin, int Wo, int cout, int k, int stride, int up,
    int pt, int pl, int x_ld, int y_ld, int Mpx, int K) {
    constexpr int CV_BK64 = 64;
    __shared__ __attribute__((aligned(16))) unsigned int sA[32][128];
    __shared__ __attribute__((aligned(16))) unsigned int sW[32][64];

    const int tid  = (int)threadIdx.x;
    const int subw = tid >> 5; /* 0..7 virtual 32-lane sub-tiles */
    const int slan = tid & 31;
    const int wm   = subw >> 1; /* 0..3 */
    const int wn   = subw & 1;  /* 0..1 */
    const int lm   = slan >> 3; /* 0..3 */
    const int ln   = slan & 7;  /* 0..7 */

    constexpr unsigned kGroupM = 16;
    const unsigned nx = gridDim.x, ny = gridDim.y;
    const unsigned lin = blockIdx.y * nx + blockIdx.x;
    const unsigned per = kGroupM * ny;
    const unsigned first = (lin / per) * kGroupM, rem = lin % per;
    const unsigned gm = min(nx - first, kGroupM);
    const int p0 = (int)(first + rem % gm) * 128;
    const int c0 = (int)(rem / gm) * 64;

    const int kq = KS ? KS : k, kk2 = kq * kq;

    const int ar_base = tid >> 3, ak = tid & 7;
    const int sw_w = (ak & 3) << 3;
    const int e_init = ak * 8;
    int a_t = e_init / cin, a_ci = e_init % cin;

    int a_oy[4], a_ox[4], acol[4];
    bool a_ok[4];
#pragma unroll
    for (int ia = 0; ia < 4; ++ia) {
        const int ar = ar_base + ia * 32;
        const int m_px = p0 + ar;
        a_ok[ia] = m_px < Mpx;
        const int mm = a_ok[ia] ? m_px : 0;
        a_oy[ia] = mm / Wo;
        a_ox[ia] = mm % Wo;
        acol[ia] = ar ^ sw_w;
    }

    size_t woff[2];
    int wcol[2];
    bool wok[2];
#pragma unroll
    for (int iw = 0; iw < 2; ++iw) {
        const int wr = ar_base + iw * 32;
        wok[iw] = c0 + wr < cout;
        woff[iw] = (size_t)(wok[iw] ? (c0 + wr) : 0) * K + ak * 8;
        wcol[iw] = wr ^ sw_w;
    }

    const v10_u32x4 zero = {0u, 0u, 0u, 0u};
    auto loadA = [&](int ia) -> v10_u32x4 {
        if (!a_ok[ia] || a_t >= kk2) return zero;
        const int kh = a_t / kq, kw = a_t - kh * kq;
        const int iy = a_oy[ia] * stride + kh - pt, ix = a_ox[ia] * stride + kw - pl;
        if (iy < 0 || iy >= Hv || ix < 0 || ix >= Wv) return zero;
        const int sy = (UP == 1) ? iy : (UP == 2) ? (iy >> 1) : (iy / up);
        const int sx = (UP == 1) ? ix : (UP == 2) ? (ix >> 1) : (ix / up);
        return *(const v10_u32x4*)(x + (size_t)sy * x_ld + (size_t)sx * cin + a_ci);
    };
    auto loadW = [&](int iw, int kt) -> v10_u32x4 {
        if (!wok[iw] || kt * CV_BK64 + ak * 8 >= K) return zero;
        return *(const v10_u32x4*)(w + woff[iw] + (size_t)kt * CV_BK64);
    };

    const int a_col0 = wm * 32 + lm * 4;
    const int a_col1 = a_col0 + 16;
    const int w_col0 = wn * 32 + ln * 4;

    float acc[8][4];
#pragma unroll
    for (int im = 0; im < 8; ++im)
#pragma unroll
        for (int in = 0; in < 4; ++in) acc[im][in] = 0.0f;

    const int nk = (K + CV_BK64 - 1) / CV_BK64;
    v10_u32x4 ra[4], rw[2];
    if (nk > 0) {
#pragma unroll
        for (int ia = 0; ia < 4; ++ia) ra[ia] = loadA(ia);
#pragma unroll
        for (int iw = 0; iw < 2; ++iw) rw[iw] = loadW(iw, 0);
    }

    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
#pragma unroll
        for (int ia = 0; ia < 4; ++ia) {
#pragma unroll
            for (int d = 0; d < 4; ++d) sA[ak * 4 + d][acol[ia]] = cv_bf2_to_f16x2(ra[ia][d]);
        }
#pragma unroll
        for (int iw = 0; iw < 2; ++iw) {
#pragma unroll
            for (int d = 0; d < 4; ++d) sW[ak * 4 + d][wcol[iw]] = cv_bf2_to_f16x2(rw[iw][d]);
        }
        __syncthreads();

        if (kt + 1 < nk) {
            a_ci += CV_BK64;
            while (a_ci >= cin) { a_ci -= cin; ++a_t; }
#pragma unroll
            for (int ia = 0; ia < 4; ++ia) ra[ia] = loadA(ia);
#pragma unroll
            for (int iw = 0; iw < 2; ++iw) rw[iw] = loadW(iw, kt + 1);
        }

#pragma unroll 1
        for (int kg = 0; kg < 8; ++kg) {
            const int sw = (kg & 3) << 3;
            const unsigned int* pa0 = &sA[kg * 4][a_col0 ^ sw];
            const unsigned int* pa1 = &sA[kg * 4][a_col1 ^ sw];
            const unsigned int* pw  = &sW[kg * 4][w_col0 ^ sw];
            cv_v4u av0 = *(const cv_v4u*)pa0;
            cv_v4u av1 = *(const cv_v4u*)pa1;
            cv_v4u wv  = *(const cv_v4u*)pw;
#pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const unsigned int au[8] = {
                    av0[0], av0[1], av0[2], av0[3],
                    av1[0], av1[1], av1[2], av1[3]
                };
                const unsigned int wu[4] = { wv[0], wv[1], wv[2], wv[3] };
                if (kh + 1 < 4) {
                    av0 = *(const cv_v4u*)(pa0 + (kh + 1) * 128);
                    av1 = *(const cv_v4u*)(pa1 + (kh + 1) * 128);
                    wv  = *(const cv_v4u*)(pw  + (kh + 1) * 64);
                }
#pragma unroll
                for (int im = 0; im < 8; ++im)
#pragma unroll
                    for (int in = 0; in < 4; ++in)
                        acc[im][in] = dot2_f16x2(au[im], wu[in], acc[im][in]);
            }
        }
    }

    const int mbase0 = p0 + a_col0;
    const int mbase1 = p0 + a_col1;
    const int ncol0  = c0 + w_col0;
    float bval[4];
#pragma unroll
    for (int in = 0; in < 4; ++in)
        bval[in] = (ncol0 + in < cout) ? bf16_to_f32(bias[ncol0 + in]) : 0.0f;

    const bool full_c = (ncol0 + 4 <= cout);
    const bool vec_ok = full_c && (((uintptr_t)y & 7u) == 0u) && ((y_ld & 3) == 0) && ((cout & 3) == 0);
    auto pk = [](float a, float b) -> uint32_t {
        return (uint32_t)gen_rne_bf16(a) | ((uint32_t)gen_rne_bf16(b) << 16);
    };
#pragma unroll
    for (int im = 0; im < 8; ++im) {
        const int px = (im < 4) ? (mbase0 + im) : (mbase1 + (im - 4));
        if (px >= Mpx) continue;
        const int oy = px / Wo, ox = px % Wo;
        uint16_t* dst = y + (size_t)oy * y_ld + (size_t)ox * cout;
        if (vec_ok) {
            *(uint2*)(dst + ncol0) = make_uint2(
                pk(acc[im][0] + bval[0], acc[im][1] + bval[1]),
                pk(acc[im][2] + bval[2], acc[im][3] + bval[3]));
        } else {
#pragma unroll
            for (int in = 0; in < 4; ++in)
                if (ncol0 + in < cout) dst[ncol0 + in] = gen_rne_bf16(acc[im][in] + bval[in]);
        }
    }
}

__global__ __launch_bounds__(kCvT)
void conv_direct_v10_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ y,
    int Hv, int Wv, int cin, int Wo, int cout, int k, int stride, int up,
    int pt, int pl, int x_ld, int y_ld, int64_t total) {
    const int64_t t = (int64_t)blockIdx.x * kCvT + threadIdx.x;
    if (t >= total) return;
    const int co = (int)(t % cout);
    const int64_t px = t / cout;
    const int oy = (int)(px / Wo), ox = (int)(px % Wo);
    const int K = k * k * cin;
    float acc = 0.0f;
    for (int kh = 0; kh < k; ++kh) {
        const int iy = oy * stride + kh - pt;
        if (iy < 0 || iy >= Hv) continue;
        for (int kw = 0; kw < k; ++kw) {
            const int ix = ox * stride + kw - pl;
            if (ix < 0 || ix >= Wv) continue;
            const uint16_t* xp = x + (size_t)(iy / up) * x_ld + (size_t)(ix / up) * cin;
            const uint16_t* wp = w + (size_t)co * K + (size_t)(kh * k + kw) * cin;
            for (int ci = 0; ci < cin; ++ci) acc += bf16_to_f32(wp[ci]) * bf16_to_f32(xp[ci]);
        }
    }
    y[(size_t)oy * y_ld + (size_t)ox * cout + co] = gen_rne_bf16(acc + bf16_to_f32(bias[co]));
}

/* ================================================================== 3. attn_prefix_self (hd=64/128) */

constexpr int kPsThreads  = 256; /* 4 wave64s = 8 x 32-lane subwaves */
constexpr int kPsSubWaves = 8;
constexpr int kPsTile     = 16;  /* keys per LDS tile (matches block_size=16) */

template <int HD, bool QK_I8>
__global__ __launch_bounds__(kPsThreads)
void attn_prefix_self_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const int8_t*   __restrict__ k8,
    const float*    __restrict__ ks,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ kv_cache,
    const int32_t*  __restrict__ block_table,
    const int32_t*  __restrict__ seqused,
    const int32_t*  __restrict__ cu,
    uint16_t*       __restrict__ out,
    int n_head, int n_head_kv, int gqa, int causal,
    long long q_ld, long long k_ld, long long k8_ld, long long ks_ld,
    long long v_ld, long long o_ld, long long bt_pitch,
    long long kv_sb, long long kv_sh, long long kv_so,
    float scale) {
    static_assert(HD == 64 || HD == 128, "head_dim 64 or 128");
    constexpr int E = HD / 32; /* 2 (hd=64) or 4 (hd=128) elements per lane */

    __shared__ uint16_t sV[kPsTile][HD];
    __shared__ uint16_t sK_bf[QK_I8 ? 1 : kPsTile][QK_I8 ? 1 : HD];
    __shared__ int8_t   sK_i8[QK_I8 ? kPsTile : 1][QK_I8 ? HD : 1];
    __shared__ float    sK_sc[QK_I8 ? kPsTile : 1];

    const int tid   = (int)threadIdx.x;
    const int sw_id = tid >> 5; /* 0..7 */
    const int hlane = tid & 31; /* 0..31 */
    const int h_kv  = (int)blockIdx.y;
    const int seq   = (int)blockIdx.z;

    const long long b0   = (long long)cu[seq];
    const long long b1   = (long long)cu[seq + 1];
    const long long slen = b1 - b0;
    if (slen <= 0) return;

    const long long q_pos_min = ((long long)blockIdx.x * kPsSubWaves) / gqa;
    if (q_pos_min >= slen) return;
    long long q_pos_max = (((long long)blockIdx.x + 1) * kPsSubWaves - 1) / gqa;
    if (q_pos_max >= slen) q_pos_max = slen - 1;

    const long long P = seqused ? (long long)seqused[seq] : 0LL;
    const long long nself_max = causal ? (q_pos_max + 1) : slen;

    const long long qg_idx = (long long)blockIdx.x * kPsSubWaves + sw_id;
    const long long q_pos  = qg_idx / gqa;
    const int g_off        = (int)(qg_idx % gqa);
    const int h_q          = h_kv * gqa + g_off;
    const bool live        = (q_pos < slen && h_q < n_head);
    const long long my_k_end = live ? (P + (causal ? (q_pos + 1) : slen)) : 0LL;

    /* Load Q into registers (and quantize per (row, head) if QK_I8). */
    float qf[E];
    uint32_t q_i8_pk = 0u;
    float q_sc_scaled = scale;
    const int d0 = hlane * E;
    float q_amax = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const float val = live
            ? bf16_to_f32(q[(b0 + q_pos) * q_ld + (long long)h_q * HD + d0 + e])
            : 0.0f;
        if constexpr (QK_I8) {
            qf[e] = val;
            q_amax = fmaxf(q_amax, fabsf(val));
        } else {
            qf[e] = val * scale;
        }
    }
    if constexpr (QK_I8) {
        q_amax = v10_xor_max<32>(q_amax);
        const float sq  = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = __fdiv_rn(1.0f, sq);
        q_sc_scaled = sq * scale;
        if constexpr (E == 4) {
            const uint32_t c0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(qf[0] * inv);
            const uint32_t c1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(qf[1] * inv);
            const uint32_t c2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(qf[2] * inv);
            const uint32_t c3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(qf[3] * inv);
            q_i8_pk = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        } else {
            const uint32_t c0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(qf[0] * inv);
            const uint32_t c1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(qf[1] * inv);
            q_i8_pk = c0 | (c1 << 8);
        }
    }

    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) acc[e] = 0.0f;
    float m_max = -1.0e38f;
    float l_sum = 0.0f;

    /* Helper lambda to process a staged LDS tile of `tlen` keys starting at global key index `kt0`. */
    auto run_tile = [&](long long kt0, int tlen) {
        if (!live) return;
        const int my_lim = (my_k_end <= kt0) ? 0
                         : (my_k_end >= kt0 + tlen) ? tlen
                         : (int)(my_k_end - kt0);
        for (int j = 0; j < my_lim; ++j) {
            float score;
            if constexpr (QK_I8) {
                int32_t idot = 0;
                if constexpr (E == 4) {
                    const uint32_t kp = *(const uint32_t*)&sK_i8[j][d0];
                    idot = sdot4_i8x4(q_i8_pk, kp, 0);
                } else {
                    const int32_t q0 = (int32_t)(int8_t)(q_i8_pk & 0xffu);
                    const int32_t q1 = (int32_t)(int8_t)((q_i8_pk >> 8) & 0xffu);
                    idot = q0 * (int32_t)sK_i8[j][d0] + q1 * (int32_t)sK_i8[j][d0 + 1];
                }
                idot = v10_xor_sum_i32<32>(idot);
                score = (float)idot * q_sc_scaled * sK_sc[j];
            } else {
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < E; ++e) dot += qf[e] * bf16_to_f32(sK_bf[j][d0 + e]);
                score = v10_xor_sum<32>(dot);
            }
            const float m_new = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
            const float w     = expf(score - m_new);
            l_sum = l_sum * alpha + w;
            m_max = m_new;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                acc[e] = acc[e] * alpha + w * bf16_to_f32(sV[j][d0 + e]);
            }
        }
    };

    /* Phase 1: paged prefix keys [0, P) in 16-key blocks (one physical block per tile). */
    for (long long p0 = 0; p0 < P; p0 += kPsTile) {
        const int tlen = (int)((p0 + kPsTile <= P) ? kPsTile : (P - p0));
        const int32_t blk = block_table[(long long)seq * bt_pitch + (p0 >> 4)];
        const uint16_t* blk_base = (blk >= 0) ? (kv_cache + (long long)blk * kv_sb + (long long)h_kv * kv_sh) : nullptr;

        /* Stage 16 keys using 8 subwaves (2 keys per subwave, 32 lanes per key -> HD elements). */
        for (int s = 0; s < 2; ++s) {
            const int j = sw_id * 2 + s;
            if (j < tlen) {
                const uint16_t* kptr = blk_base ? (blk_base + (long long)j * kv_so) : nullptr;
                const uint16_t* vptr = kptr ? (kptr + HD) : nullptr;
                float kf[E];
                float kamax = 0.0f;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    const uint16_t kb = kptr ? kptr[d0 + e] : 0u;
                    const uint16_t vb = vptr ? vptr[d0 + e] : 0u;
                    sV[j][d0 + e] = vb;
                    if constexpr (QK_I8) {
                        kf[e] = bf16_to_f32(kb);
                        kamax = fmaxf(kamax, fabsf(kf[e]));
                    } else {
                        sK_bf[j][d0 + e] = kb;
                    }
                }
                if constexpr (QK_I8) {
                    kamax = v10_xor_max<32>(kamax);
                    const float sk  = (kamax > 0.0f) ? (kamax * (1.0f / 127.0f)) : 1.0f;
                    const float inv = __fdiv_rn(1.0f, sk);
                    if (hlane == 0) sK_sc[j] = sk;
#pragma unroll
                    for (int e = 0; e < E; ++e)
                        sK_i8[j][d0 + e] = f32_to_i8_sym_rtne(kf[e] * inv);
                }
            }
        }
        __syncthreads();
        run_tile(p0, tlen);
        __syncthreads();
    }

    /* Phase 2: own (self) keys [0, nself_max) in 16-key tiles. */
    for (long long s0 = 0; s0 < nself_max; s0 += kPsTile) {
        const int tlen = (int)((s0 + kPsTile <= nself_max) ? kPsTile : (nself_max - s0));
        for (int s = 0; s < 2; ++s) {
            const int j = sw_id * 2 + s;
            if (j < tlen) {
                const long long r = b0 + s0 + j;
                const uint16_t* vptr = v + r * v_ld + (long long)h_kv * HD;
                if constexpr (QK_I8) {
                    const int8_t* k8ptr = k8 + r * k8_ld + (long long)h_kv * HD;
                    if (hlane == 0) sK_sc[j] = ks[r * ks_ld + h_kv];
#pragma unroll
                    for (int e = 0; e < E; ++e) {
                        sK_i8[j][d0 + e] = k8ptr[d0 + e];
                        sV[j][d0 + e]    = vptr[d0 + e];
                    }
                } else {
                    const uint16_t* kptr = k + r * k_ld + (long long)h_kv * HD;
#pragma unroll
                    for (int e = 0; e < E; ++e) {
                        sK_bf[j][d0 + e] = kptr[d0 + e];
                        sV[j][d0 + e]    = vptr[d0 + e];
                    }
                }
            }
        }
        __syncthreads();
        run_tile(P + s0, tlen);
        __syncthreads();
    }

    if (live) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint16_t* op = out + (b0 + q_pos) * o_ld + (long long)h_q * HD;
#pragma unroll
        for (int e = 0; e < E; ++e) op[d0 + e] = gen_rne_bf16(acc[e] * inv_l);
    }
}

enum { PS_Q = 0, PS_K, PS_V, PS_KV, PS_BT, PS_USED, PS_CU, PS_KDES, PS_VDES, PS_K8, PS_KS,
       PS_OUT, PS_VS };

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int v10_rad_quant_act_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor *x = v10_opt(a, 0), *q = v10_opt(a, 1), *sc = v10_opt(a, 2);
    if (!x || !q || !sc || !x->data || !q->data || !sc->data) return V10_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return V10_NO(RAD_E_DTYPE);
    const long long n     = v10_geti_or(a, "n", 0);
    const long long group = v10_geti_or(a, "group", 128);
    if (n <= 0 || group <= 0) return V10_NO(RAD_E_SHAPE);
    const long long ng = (n + group - 1) / group;
    long long Mx = 0, Mq = 0, Ms = 0;
    const long long x_ld  = v10_rows_pitch(x, n, &Mx);
    const long long q_ld  = v10_rows_pitch(q, n, &Mq);
    const long long sc_ld = v10_rows_pitch(sc, ng, &Ms);
    if (x_ld < 0 || q_ld < 0 || sc_ld < 0) return V10_NO(RAD_E_STRIDE);
    if (Mx <= 0 || Mq < Mx || Ms < Mx) return V10_NO(RAD_E_SHAPE);
    const unsigned gy = (unsigned)(Mx < 65535 ? Mx : 65535);
    hipLaunchKernelGGL(quant_act_i8g_kernel, dim3((unsigned)ng, gy), dim3(64), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)x->data, (int8_t*)q->data, (float*)sc->data,
                       Mx, n, group, ng, x_ld, q_ld, sc_ld);
    return gen_hip_ok();
}

extern "C" int v10_rad_conv2d_nhwc(const RadArgs* a, RadStream stream) {
    const RadTensor *x = v10_opt(a, 0), *w = v10_opt(a, 1), *b = v10_opt(a, 2),
                    *y = v10_opt(a, 3);
    if (!x || !w || !b || !y || !x->data || !w->data || !b->data || !y->data)
        return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(x) || !v10_is_bf16(w) || !v10_is_bf16(b) || !v10_is_bf16(y))
        return V10_NO(RAD_E_DTYPE);
    const long long cin = v10_geti_or(a, "cin", 0), cout = v10_geti_or(a, "cout", 0);
    const long long k = v10_geti_or(a, "k", 0), stride = v10_geti_or(a, "stride", 1);
    const long long up = v10_geti_or(a, "up", 1);
    const char* pad = v10_gets(a, "pad");
    const bool down = pad && !std::strcmp(pad, "down");
    const bool causal = pad && !std::strcmp(pad, "causal");
    if (pad && !down && !causal && std::strcmp(pad, "same")) return V10_NO(RAD_E_INVAL);
    if (cin <= 0 || cout <= 0 || k <= 0 || stride <= 0 || up <= 0) return V10_NO(RAD_E_SHAPE);
    long long Hin = 0, Win = 0, Ho = 0, Wo = 0;
    if (!cv_image_of(x, cin, &Hin, &Win, true) || !cv_image_of(y, cout, &Ho, &Wo, true))
        return V10_NO(RAD_E_SHAPE);
    const long long Hv = Hin * up, Wv = Win * up;
    const long long pt = down ? 0 : causal ? k - 1 : k / 2;
    const long long pb = down ? 1 : causal ? 0 : k / 2;
    const long long pl = down ? 0 : k / 2;
    const long long pr = down ? 1 : k / 2;
    if ((Hv + pt + pb - k) / stride + 1 != Ho || (Wv + pl + pr - k) / stride + 1 != Wo)
        return V10_NO(RAD_E_SHAPE);
    const long long K = k * k * cin;
    if (v10_numel(w) < cout * K || v10_numel(b) < cout) return V10_NO(RAD_E_SHAPE);
    const long long Mpx = Ho * Wo;
    if (Mpx <= 0 || Mpx >= (1ll << 31) || (long long)Ho * Wo * cout >= (1ll << 40))
        return V10_NO(RAD_E_SHAPE);
    hipStream_t st = (hipStream_t)stream;
    if ((cin % 8) || (x->stride[0] % 8) || ((uintptr_t)x->data & 15u) || ((uintptr_t)w->data & 15u)) {
        const long long total = Mpx * cout;
        hipLaunchKernelGGL(conv_direct_v10_kernel,
                           dim3((unsigned)((total + kCvT - 1) / kCvT)), dim3(kCvT), 0, st,
                           (const uint16_t*)x->data, (const uint16_t*)w->data,
                           (const uint16_t*)b->data, (uint16_t*)y->data,
                           (int)Hv, (int)Wv, (int)cin, (int)Wo, (int)cout, (int)k,
                           (int)stride, (int)up, (int)pt, (int)pl,
                           (int)x->stride[0], (int)y->stride[0], (int64_t)total);
        return gen_hip_ok();
    }
    const long long gx = (Mpx + 127) / 128;
    const long long gy = (cout + 63) / 64;
    if (gx <= 0 || gx > 0x7fffffffLL || gy <= 0 || gy > 65535LL) return V10_NO(RAD_E_SHAPE);
#define V10_CONV(KS, UP)                                                                           \
    hipLaunchKernelGGL((conv_igemm_v10_kernel<KS, UP>), dim3((unsigned)gx, (unsigned)gy),          \
                       dim3(256), 0, st, (const uint16_t*)x->data, (const uint16_t*)w->data,       \
                       (const uint16_t*)b->data, (uint16_t*)y->data, (int)Hv, (int)Wv, (int)cin,   \
                       (int)Wo, (int)cout, (int)k, (int)stride, (int)up, (int)pt, (int)pl,         \
                       (int)x->stride[0], (int)y->stride[0], (int)Mpx, (int)K)
    if (k == 3 && up == 1)      V10_CONV(3, 1);
    else if (k == 3 && up == 2) V10_CONV(3, 2);
    else if (k == 1 && up == 1) V10_CONV(1, 1);
    else                        V10_CONV(0, 0);
#undef V10_CONV
    return gen_hip_ok();
}

extern "C" int v10_rad_attn_prefix_self(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 12) return V10_NO(RAD_E_INVAL);
    const RadTensor* q  = v10_opt(a, PS_Q);
    const RadTensor* k  = v10_opt(a, PS_K);
    const RadTensor* v  = v10_opt(a, PS_V);
    const RadTensor* kv = v10_opt(a, PS_KV);
    const RadTensor* bt = v10_opt(a, PS_BT);
    const RadTensor* su = v10_opt(a, PS_USED);
    const RadTensor* cu = v10_opt(a, PS_CU);
    const RadTensor* k8 = v10_opt(a, PS_K8);
    const RadTensor* ks = v10_opt(a, PS_KS);
    const RadTensor* o  = v10_opt(a, PS_OUT);
    if (!q || !k || !v || !cu || !o || !q->data || !v->data || !cu->data || !o->data)
        return V10_NO(RAD_E_INVAL);
    const bool pre = (kv != nullptr);
    if (pre != (bt != nullptr) || pre != (su != nullptr)) return V10_NO(RAD_E_INVAL);
    if (v10_opt(a, PS_KDES) || v10_opt(a, PS_VDES)) return V10_NO(RAD_E_UNSUPPORTED);
    const char* pvs = v10_gets(a, "pv");
    if (pvs && std::strcmp(pvs, "bf16") != 0) return V10_NO(RAD_E_UNSUPPORTED);
    if (a->n_t > PS_VS && v10_opt(a, PS_VS)) return V10_NO(RAD_E_UNSUPPORTED);
    const char* qks = v10_gets(a, "qk");
    const bool i8 = (qks && std::strcmp(qks, "i8") == 0);
    if (qks && !i8 && std::strcmp(qks, "bf16") != 0) return V10_NO(RAD_E_INVAL);
    if (i8 != (k8 != nullptr) || i8 != (ks != nullptr)) return V10_NO(RAD_E_INVAL);
    if (!i8 && !k->data) return V10_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || v->dtype != RAD_BF16 || o->dtype != RAD_BF16)
        return V10_NO(RAD_E_DTYPE);
    if (!i8 && k->dtype != RAD_BF16) return V10_NO(RAD_E_DTYPE);
    if (i8 && (k8->dtype != RAD_I8 || ks->dtype != RAD_F32)) return V10_NO(RAD_E_DTYPE);
    if (pre && (kv->dtype != RAD_BF16 || bt->dtype != RAD_I32 || su->dtype != RAD_I32))
        return V10_NO(RAD_E_DTYPE);
    if (cu->dtype != RAD_I32) return V10_NO(RAD_E_DTYPE);

    const long long hd     = v10_geti_or(a, "head_dim", 0);
    const long long gqa    = v10_geti_or(a, "gqa", 1);
    const long long causal = v10_geti_or(a, "causal", 0);
    if ((hd != 64 && hd != 128) || gqa <= 0 || (causal != 0 && causal != 1))
        return V10_NO(RAD_E_SHAPE);
    if (pre && (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != 2 * hd))
        return V10_NO(RAD_E_SHAPE);
    if (!v10_contig(cu) || (pre && !v10_contig(su)) || cu->rank != 1 || cu->shape[0] < 2)
        return V10_NO(RAD_E_SHAPE);
    const int num_seqs = (int)(cu->shape[0] - 1);
    if (pre && v10_numel(su) < num_seqs) return V10_NO(RAD_E_SHAPE);

    long long total = 0, nh = 0, q_ld = 0;
    long long tk = 0, hk = 0, k_ld = 0;
    long long tv = 0, hv = 0, v_ld = 0;
    long long to = 0, ho = 0, o_ld = 0;
    long long tk8 = 0, hk8 = 0, k8_ld = 0;
    long long tks = 0, ks_ld = 0;
    if (!v10_head_rows(q, hd, &total, &nh, &q_ld) ||
        !v10_head_rows(v, hd, &tv, &hv, &v_ld) ||
        !v10_head_rows(o, hd, &to, &ho, &o_ld))
        return V10_NO(RAD_E_STRIDE);
    if (!i8) {
        if (!v10_head_rows(k, hd, &tk, &hk, &k_ld)) return V10_NO(RAD_E_STRIDE);
        if (hk != hv || tk < total) return V10_NO(RAD_E_SHAPE);
    } else {
        if (!v10_head_rows(k8, hd, &tk8, &hk8, &k8_ld)) return V10_NO(RAD_E_STRIDE);
        ks_ld = v10_rows_pitch(ks, hv, &tks);
        if (ks_ld < 0) return V10_NO(RAD_E_STRIDE);
        if (hk8 != hv || tk8 < total || tks < total) return V10_NO(RAD_E_SHAPE);
    }
    if (ho != nh || hv * gqa != nh || (pre && hv != kv->shape[1]) || tv < total || to < total)
        return V10_NO(RAD_E_SHAPE);

    long long bt_pitch = 0;
    if (pre) {
        if (bt->rank == 2) {
            if (bt->shape[0] < num_seqs) return V10_NO(RAD_E_SHAPE);
            if (bt->stride[1] != 1 || bt->stride[0] < bt->shape[1]) return V10_NO(RAD_E_STRIDE);
            bt_pitch = bt->stride[0];
        } else if (bt->rank == 1) {
            if (!v10_contig(bt)) return V10_NO(RAD_E_STRIDE);
            if (v10_numel(bt) < num_seqs) return V10_NO(RAD_E_SHAPE);
            bt_pitch = v10_numel(bt) / num_seqs;
        } else {
            return V10_NO(RAD_E_SHAPE);
        }
    }

    const float scale = (float)v10_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    const long long kv_sb = pre ? kv->stride[0] : 0;
    const long long kv_sh = pre ? kv->stride[1] : 0;
    const long long kv_so = pre ? kv->stride[2] : 0;
    const long long gx = (total * gqa + kPsSubWaves - 1) / kPsSubWaves;
    if (gx <= 0 || gx > 0x7fffffffLL || hv > 65535 || num_seqs > 65535)
        return V10_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)gx, (unsigned)hv, (unsigned)num_seqs);

#define V10_PS(HD_, I8_)                                                                           \
    hipLaunchKernelGGL((attn_prefix_self_kernel<HD_, I8_>), grid, dim3(kPsThreads), 0,             \
                       (hipStream_t)stream,                                                        \
                       (const uint16_t*)q->data,                                                   \
                       i8 ? nullptr : (const uint16_t*)k->data,                                    \
                       i8 ? (const int8_t*)k8->data : nullptr,                                     \
                       i8 ? (const float*)ks->data : nullptr,                                      \
                       (const uint16_t*)v->data,                                                   \
                       pre ? (const uint16_t*)kv->data : nullptr,                                  \
                       pre ? (const int32_t*)bt->data : nullptr,                                   \
                       pre ? (const int32_t*)su->data : nullptr,                                   \
                       (const int32_t*)cu->data,                                                   \
                       (uint16_t*)o->data,                                                         \
                       (int)nh, (int)hv, (int)gqa, (int)causal,                                    \
                       q_ld, k_ld, k8_ld, ks_ld, v_ld, o_ld, bt_pitch,                             \
                       kv_sb, kv_sh, kv_so, scale)
    if (hd == 128) {
        if (i8) V10_PS(128, true);
        else    V10_PS(128, false);
    } else {
        if (i8) V10_PS(64, true);
        else    V10_PS(64, false);
    }
#undef V10_PS
    return gen_hip_ok();
}
