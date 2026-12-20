/* Derived from libr4d/r4d_hc_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter, hc_read,
// hc_write and hc_project.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// ============================== hc_read is two kernels ==============================
//
// The read is
//
//     N   = grouped_rmsnorm(h)                     [HN]   HN = hc * n
//     d   = silu(W_down @ N / hc)                  [LR]   LR = lowrank
//     x   = mean_c( sigmoid(W_up @ d)[c] * N[c] )  [n]
//     inj = 2 * sigmoid(W_inj @ N / hc)            [hc]
//
// `x` depends on all of `d`, so no workgroup can produce a channel of `x` before every column of
// `d` exists. The kernel boundary serves as the grid-wide barrier, without cooperative launch.
//
// Weight traffic, not arithmetic, decides the decomposition. At Qwen3.8-Flash-Next's shape
// (n 2560, hc 4, LR 320) each mixing matrix is 6.55 MB and there are 96 connections: 1.27 GB per
// step, a 2.1 ms floor at ~600 GB/s, against a negligible 6.6M MACs per token. So each weight byte
// must be read once per step:
//
//   kernel A   grid (ceil(LR/64), T). A workgroup owns 64 columns of W_down and reads all of h
//              for the norm, so W_down is read once and h ceil(LR/64) times per row (100 KB
//              against 1.3 MB of W_down per workgroup).
//   kernel B   grid (n/128, T). A workgroup owns 128 channels (hc*128 rows of W_up), so W_up is
//              read once, and `u` is never materialised because the workgroup holds all hc rows of
//              a channel and does the mean itself.
//
// 128 channels are exactly one fp8 scale group, so kernel B also quantises `x` to fp8 with no
// extra pass or launch (a separate quant_act_fp8 at 96 connections would cost ~0.43 ms of launch
// overhead).
//
// Tiled path: above ~8 rows the per-row kernels would re-read both matrices per row, so the
// products run tiled. A tile over the flattened channel index (64 consecutive `j`) covers one
// sub-stream, putting a channel's hc terms in different workgroups; `u` must then go through
// `ubuf` and a third kernel (`hc_mix`), costing a launch and a 1.28 MB round trip per connection.
//
// `hc_up_mix_tiled_kernel` instead tiles over (sub-stream, channel) pairs: the same W_up bytes in
// hc runs of NT/hc rows, with all hc terms of a channel in one workgroup. A workgroup then owns
// NT/hc = 16 channels of a 128-wide scale group, so an arrival counter lets the last of the eight
// workgroups covering a group quantise it (1-2% of the step at multi-sequence decode, same
// output). At the 128-row prefill tile the same pairing is `hc_up_mix_wide_kernel`, which keeps a
// channel's sub-streams in one lane's accumulators instead of LDS.
//
// ============================== matching the reference ==============================
//
// libref/ref_hc.cpp is the oracle. torch's grouped norm returns `.type_as(x)`, so the reference
// model reads a bf16 N in both matrix products and the final multiply. This kernel narrows N, `d`
// and sigmoid(u) in the same places. Sums of squares are f32 here and f64 there, within bf16
// tolerance.
#include <hip/hip_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdlib>
#include <mutex>
#include "r2d.h"
#include "r2d_emit.h"
#include "r2d_gdn_args.h"
#include "r2d_common.h"
#include "r2d_chain.h"
#include "r2d_gdn_wmma.h"
#include "r2d_fwht.h"
#include "r2d_hc_fp8.h"
#include "r2d_fp8_wmma.h"
#include "r2d_q8.h"

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8

/* bf16 in whole registers. gfx12's compiler holds a 16-bit value in a register half: shorts written
 * through a union cost a half move each before the pack, and a lone d16 load leaves the other half
 * live, waiting on that register's last write. These helpers keep values 32 bits wide (pairs packed
 * with f2bf2, same rounding as f2bf; halves read by shift and mask; lone bf16 loaded zero-extended)
 * and give the same bits. */
__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}
__device__ __forceinline__ void bf8_f(r2d_u32x4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                     long rows, long n, int hc, long xrow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long)c * n + i] = v;
    }
}

__global__ __launch_bounds__(kThreads)
void hc_enter_vec8_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                          long rows, long n, int hc, long xrow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    const long n8 = n >> 3;
    for (long i = threadIdx.x; i < n8; i += kThreads) {
        const r2d_u32x4 v = *(const r2d_u32x4*)(xp + i * 8);
        for (int c = 0; c < hc; ++c)
            *(r2d_u32x4*)(hp + (long)c * n + i * 8) = v;
    }
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
__device__ __forceinline__ void hc_write_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

/* hc_write_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = R2dUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    if (CH::on) r2d_chain_wait();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) r2d_chain_done();
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(64)
void hc_write_vec8_hc4_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                              unsigned short* __restrict__ h,
                              long rows, long n, long yrow, long irow, long hrow) {
    if (CH::on) r2d_chain_wait();
    const long r = blockIdx.y;
    if (r < rows) {
        const unsigned short* ir = inj + r * irow;
        const float g0 = bf2f(ir[0]), g1 = bf2f(ir[1]), g2 = bf2f(ir[2]), g3 = bf2f(ir[3]);
        const unsigned short* yp = y + r * yrow;
        unsigned short* h0p = h + r * hrow;
        unsigned short* h1p = h0p + n;
        unsigned short* h2p = h1p + n;
        unsigned short* h3p = h2p + n;
        const long n8 = n >> 3;
        for (long i = (long)blockIdx.x * 64 + threadIdx.x; i < n8; i += (long)gridDim.x * 64) {
            const long k = i * 8;
            const r2d_u32x4 yv = *(const r2d_u32x4*)(yp + k);
            const r2d_u32x4 h0v = *(const r2d_u32x4*)(h0p + k);
            const r2d_u32x4 h1v = *(const r2d_u32x4*)(h1p + k);
            const r2d_u32x4 h2v = *(const r2d_u32x4*)(h2p + k);
            const r2d_u32x4 h3v = *(const r2d_u32x4*)(h3p + k);
            float yf[8], f0[8], f1[8], f2[8], f3[8];
            bf8_f(yv, yf);
            bf8_f(h0v, f0); bf8_f(h1v, f1); bf8_f(h2v, f2); bf8_f(h3v, f3);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                f0[e] += g0 * yf[e];
                f1[e] += g1 * yf[e];
                f2[e] += g2 * yf[e];
                f3[e] += g3 * yf[e];
            }
            const uint4 o0 = f2bf8(f0), o1 = f2bf8(f1), o2 = f2bf8(f2), o3 = f2bf8(f3);
            *(r2d_u32x4*)(h0p + k) = (r2d_u32x4){ o0.x, o0.y, o0.z, o0.w };
            *(r2d_u32x4*)(h1p + k) = (r2d_u32x4){ o1.x, o1.y, o1.z, o1.w };
            *(r2d_u32x4*)(h2p + k) = (r2d_u32x4){ o2.x, o2.y, o2.z, o2.w };
            *(r2d_u32x4*)(h3p + k) = (r2d_u32x4){ o3.x, o3.y, o3.z, o3.w };
        }
    }
    if (CH::on) r2d_chain_done();
}

/* ============================================================== hc_project
 *
 * The control vector (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the hc streams of a
 * row whose `on` flag is 1 -- llama.cpp's `--cvec-mode project`, issued after a layer's write into
 * the stream. ONE direction for every stream: the dot is per stream, against the same v. One
 * workgroup per (row, stream), and a zero flag is not read and not written, so an unprojected
 * request's stream is the stock model's.
 *
 * A nonzero flag also names the row's direction and mode: positive `sw` projects along the n
 * floats at `v + (sw - 1)` (1 is `v` itself), negative `sw` adds `scale * d` with `d` at
 * `v + (-sw - 1)` (-1 is `v` itself). With control-vector slots each row of one launch reads its
 * own slot's block of the table, and projection and additive rows may share one launch. */
__global__ __launch_bounds__(kThreads)
void hc_project_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                       const int32_t* __restrict__ on, long rows, long n, long hrow, long vsep,
                       float scale) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int32_t sw = on[r];
    if (sw == 0) return;                   /* a row's switch: the whole workgroup takes it */
    unsigned short* hp = h + r * hrow + (long)blockIdx.x * n;
    if (sw < 0) {
        const float* __restrict__ d = v + (-(long)sw - 1) + (long)blockIdx.x * vsep;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * d[i]);
        return;
    }
    const float* __restrict__ d = v + ((long)sw - 1) + (long)blockIdx.x * vsep; /* this row's direction */

    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * d[i];
    /* A wave sums itself and the waves meet in LDS, at kWave 32: the shuttle is the wave's own
     * width here, not the 64 a 64-wide __shfl_down would assume but gfx12 does not run. */
    __shared__ float s_g[kWaves];
    const float w = r2d_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) - g * d[i]);
}

/* hc_read and its scratch sizing live in r2d_hc_read.hip; mtp_enter lives in
 * r2d_mtp_enter.hip. This unit carries hc_enter/hc_write/hc_project and the CAST/token-gate
 * operations below. */

/* CAST routing and per-token gate steering, ported from libr4d's r4d_hc_bf16.hip.
 * These ops are scalar bf16/f32 elementwise reductions and scans; unlike the read trunk they
 * need no WMMA fragments or architecture-specific matrix layout. */

__device__ __forceinline__ float hc_red1(float v, float s_buf[kWaves]) {
    const float w = r2d_wave_sum(v);
    if ((threadIdx.x % kWave) == 0) s_buf[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < kWaves; ++k) tot += s_buf[k];
        s_buf[0] = tot;
    }
    __syncthreads();
    const float res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void hc_red3(float v0, float v1, float v2, float s_buf[3][kWaves],
                                        float* o0, float* o1, float* o2) {
    const float w0 = r2d_wave_sum(v0);
    const float w1 = r2d_wave_sum(v1);
    const float w2 = r2d_wave_sum(v2);
    if ((threadIdx.x % kWave) == 0) {
        const int wid = threadIdx.x / kWave;
        s_buf[0][wid] = w0;
        s_buf[1][wid] = w1;
        s_buf[2][wid] = w2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            t0 += s_buf[0][k];
            t1 += s_buf[1][k];
            t2 += s_buf[2][k];
        }
        s_buf[0][0] = t0;
        s_buf[1][0] = t1;
        s_buf[2][0] = t2;
    }
    __syncthreads();
    *o0 = s_buf[0][0];
    *o1 = s_buf[1][0];
    *o2 = s_buf[2][0];
    __syncthreads();
}

/* Exact scale-invariant geodesic cosine rotation coefficients in span(h, d):
 *   h' = a * h + b * d, with ||h'|| == ||h|| and cos(h', d_hat) == cos(theta').
 * Uses scale-invariant angular interpolation toward acos(c_star) weighted by t = min(1, ||d||),
 * avoiding 1/||h|| underdosing and FP32 1 - c*c cancellation near +/-1. */
__device__ __forceinline__ bool hc_geodesic_coeffs(float tot_h, float tot_d, float tot_dot,
                                                   float target, int is_cos,
                                                   float* out_a, float* out_b) {
    if (!isfinite(tot_h) || !isfinite(tot_d) || !isfinite(tot_dot) || !isfinite(target))
        return false;
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return false;
    const float L_h = sqrtf(tot_h);
    const float L_d = sqrtf(tot_d);
    const float denom = L_h * L_d;
    if (!isfinite(L_h) || !isfinite(L_d) || !isfinite(denom) || denom <= 0.0f) return false;
    const float c = fminf(1.0f, fmaxf(-1.0f, tot_dot / denom));
    const float c_raw = (is_cos != 0) ? target : (target / L_h);
    if (!isfinite(c) || !isfinite(c_raw)) return false;
    const float c_star = fminf(0.999999f, fmaxf(-0.999999f, c_raw));
    if (c >= c_star) return false;
    /* Factored (1 - c)*(1 + c) avoids catastrophic FP32 cancellation near c = +/-1. */
    const float sin_theta = sqrtf(fmaxf(0.0f, (1.0f - c) * (1.0f + c)));
    if (sin_theta <= 1e-4f) return false;
    const float theta = atan2f(sin_theta, c);
    const float sin_star = sqrtf(fmaxf(0.0f, (1.0f - c_star) * (1.0f + c_star)));
    const float theta_star = atan2f(sin_star, c_star);
    /* Scale-invariant angular interpolation toward theta_star (independent of ||h||). */
    const float t = fminf(1.0f, L_d);
    const float dtheta = t * (theta - theta_star);
    if (dtheta <= 1e-7f) return false;
    const float theta_p = theta - dtheta;
    const float a = sinf(theta_p) / sin_theta;
    const float b = (L_h / L_d) * (sinf(dtheta) / sin_theta);
    if (!isfinite(a) || !isfinite(b)) return false;
    *out_a = a;
    *out_b = b;
    return true;
}

template <int kMaxReg>
__device__ __forceinline__ void hc_steer_reg(float hr[kMaxReg], int cnt,
                                             const float* __restrict__ vs, float eff_scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kWaves], bool* modified) {
    if (mode == 0) {
        for (int k = 0; k < cnt; ++k)
            hr[k] += eff_scale * vs[(long)k * kThreads + threadIdx.x];
        *modified = true;
        return;
    }
    float dr[kMaxReg];
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const float hv = hr[k];
        const float dv = eff_scale * vs[(long)k * kThreads + threadIdx.x];
        dr[k] = dv;
        ss_h += hv * hv;
        ss_d += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return;
    if (mode == 3) {
        float ga = 1.0f, gb = 0.0f;
        if (!hc_geodesic_coeffs(tot_h, tot_d, tot_dot, target, is_cos, &ga, &gb)) return;
        for (int k = 0; k < cnt; ++k) hr[k] = ga * hr[k] + gb * dr[k];
        *modified = true;
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) return;
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            const float u = hr[k] + frac * dr[k];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = L_h * rsqrtf(tot_u);
    for (int k = 0; k < cnt; ++k) hr[k] = (hr[k] + frac * dr[k]) * g_scale;
    *modified = true;
}

__device__ __forceinline__ void hc_steer_mem(unsigned short* __restrict__ hp, long n,
                                             const float* __restrict__ vs, float eff_scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kWaves]) {
    if (mode == 0) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + eff_scale * vs[i]);
        return;
    }
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        const float hv = bf2f(hp[i]);
        const float dv = eff_scale * vs[i];
        ss_h += hv * hv;
        ss_d += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return;
    if (mode == 3) {
        float ga = 1.0f, gb = 0.0f;
        if (!hc_geodesic_coeffs(tot_h, tot_d, tot_dot, target, is_cos, &ga, &gb)) return;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(ga * bf2f(hp[i]) + gb * eff_scale * vs[i]);
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) return;
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const float u = bf2f(hp[i]) + frac * eff_scale * vs[i];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = L_h * rsqrtf(tot_u);
    for (long i = threadIdx.x; i < n; i += kThreads)
        hp[i] = f2bf((bf2f(hp[i]) + frac * eff_scale * vs[i]) * g_scale);
}

/* Sequence-latched CAST activation router with optional OOD abstention and trace output. */
__global__ __launch_bounds__(kThreads)
void hc_cast_route_kernel(const unsigned short* __restrict__ h,
                          const float* __restrict__ rtbl,
                          const int32_t* __restrict__ on,
                          int32_t* __restrict__ seq_route,
                          const float* __restrict__ ood_basis,
                          const float* __restrict__ ood_inv_std,
                          float* __restrict__ trace_out,
                          long rows, long n, int hc, long hrow,
                          int n_routes, int max_slots, float min_margin,
                          int ood_rank, float ood_max_dist, int ood_norm) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t flag = on[r];
    if ((flag & 0xF) != 1) return;
    const int slot = (flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;

    /* Deterministic last-row-wins when multiple batch rows target the same slot: if any later
     * row r2 > r also latches this slot, exit before computing or writing seq_route/trace_out. */
    __shared__ int s_superseded;
    if (threadIdx.x == 0) s_superseded = 0;
    __syncthreads();
    for (long r2 = r + 1 + threadIdx.x; r2 < rows; r2 += kThreads) {
        const int32_t f2 = on[r2];
        if ((f2 & 0xF) == 1 && ((f2 >> 8) & 0xFFF) == slot) {
            atomicOr(&s_superseded, 1);
            break;
        }
    }
    __syncthreads();
    if (s_superseded) return;

    const long hn = (long)hc * n;
    const unsigned short* hp = h + r * hrow;
    const float* mu = rtbl;

    float ss = 0.0f, ss_w = 0.0f;
    for (long j = threadIdx.x; j < hn; j += kThreads) {
        const float d = bf2f(hp[j]) - mu[j];
        ss += d * d;
        if (ood_inv_std) {
            const float wd = d * ood_inv_std[j];
            ss_w += wd * wd;
        }
    }
    __shared__ float s_red[4][kWaves];
    float tot_ss = 0.0f, tot_ss_w = 0.0f, dummy = 0.0f;
    if (ood_inv_std) {
        hc_red3(ss, ss_w, 0.0f, s_red, &tot_ss, &tot_ss_w, &dummy);
    } else {
        tot_ss = hc_red1(ss, s_red[0]);
    }
    const float inv_norm = rsqrtf(tot_ss + 1e-12f);

    const float* bias = rtbl + (long)(1 + n_routes) * hn;
    __shared__ float s_scores[16];
    for (int c = 0; c < n_routes && c < 16; ++c) {
        const float* wc = rtbl + (long)(1 + c) * hn;
        float acc = 0.0f;
        for (long j = threadIdx.x; j < hn; j += kThreads)
            acc += (bf2f(hp[j]) - mu[j]) * wc[j];
        const float tot = hc_red1(acc, s_red[0]);
        if (threadIdx.x == 0) s_scores[c] = bias[c] + tot * inv_norm;
    }

    const bool eval_ood = (ood_rank > 0 && ood_basis != nullptr) || (ood_inv_std != nullptr);
    const bool check_ood = eval_ood && (ood_max_dist > 0.0f);
    float ood_dist = 0.0f;
    if (eval_ood) {
        const float norm_sq = ood_inv_std ? tot_ss_w : tot_ss;
        const float s_ood = ood_norm ? rsqrtf(norm_sq + 1e-12f) : 1.0f;
        const float z_sq = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
        float proj_sq = 0.0f;
        if (ood_basis && ood_rank > 0) {
            int k = 0;
            for (; k + 3 < ood_rank; k += 4) {
                const float* u0 = ood_basis + (long)(k + 0) * hn;
                const float* u1 = ood_basis + (long)(k + 1) * hn;
                const float* u2 = ood_basis + (long)(k + 2) * hn;
                const float* u3 = ood_basis + (long)(k + 3) * hn;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    const float d = bf2f(hp[j]) - mu[j];
                    const float z = (ood_inv_std ? d * ood_inv_std[j] : d) * s_ood;
                    a0 += z * u0[j];
                    a1 += z * u1[j];
                    a2 += z * u2[j];
                    a3 += z * u3[j];
                }
                const float w0 = r2d_wave_sum(a0);
                const float w1 = r2d_wave_sum(a1);
                const float w2 = r2d_wave_sum(a2);
                const float w3 = r2d_wave_sum(a3);
                if ((threadIdx.x % kWave) == 0) {
                    const int wid = threadIdx.x / kWave;
                    s_red[0][wid] = w0; s_red[1][wid] = w1;
                    s_red[2][wid] = w2; s_red[3][wid] = w3;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    for (int q = 0; q < kWaves; ++q) {
                        t0 += s_red[0][q]; t1 += s_red[1][q];
                        t2 += s_red[2][q]; t3 += s_red[3][q];
                    }
                    proj_sq += t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3;
                }
                __syncthreads();
            }
            for (; k < ood_rank; ++k) {
                const float* uk = ood_basis + (long)k * hn;
                float acc = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    const float d = bf2f(hp[j]) - mu[j];
                    const float z = (ood_inv_std ? d * ood_inv_std[j] : d) * s_ood;
                    acc += z * uk[j];
                }
                const float pk = hc_red1(acc, s_red[0]);
                if (threadIdx.x == 0) proj_sq += pk * pk;
            }
        }
        if (threadIdx.x == 0) ood_dist = sqrtf(fmaxf(0.0f, z_sq - proj_sq));
    } else {
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int best = -1;
        float best_s = -1e30f, second_s = -1e30f;
        for (int c = 0; c < n_routes && c < 16; ++c) {
            const float sc = s_scores[c];
            if (sc > best_s) { second_s = best_s; best_s = sc; best = c; }
            else if (sc > second_s) { second_s = sc; }
        }
        int abstained = 0;
        const float margin = (n_routes > 1) ? (best_s - second_s) : 0.0f;
        if (n_routes > 1 && margin < min_margin) { best = -1; abstained = 1; }
        if (check_ood && ood_dist > ood_max_dist) { best = -1; abstained = 2; }
        seq_route[slot] = best;
        if (trace_out) {
            float* tr = trace_out + (long)slot * 6;
            tr[0] = (float)best;
            tr[1] = best_s;
            tr[2] = (n_routes > 1) ? second_s : 0.0f;
            tr[3] = margin;
            tr[4] = ood_dist;
            tr[5] = (float)abstained;
        }
    }
}

/* Sequence-latched CAST expert steering (register-cached for n <= 4096). */
__global__ __launch_bounds__(kThreads)
void hc_cast_add_kernel(unsigned short* __restrict__ h,
                        const float* __restrict__ v,
                        const int32_t* __restrict__ on,
                        const int32_t* __restrict__ seq_route,
                        const int32_t* __restrict__ rmap,
                        const float* __restrict__ ecfg,
                        long rows, long n, int hc, long hrow,
                        int n_routes, int n_experts, int max_slots, float scale) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    if (phase < 2 || phase > 4) return;
    const int slot = (flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;
    const int route = seq_route[slot];
    if (route < 0 || route >= n_routes) return;
    const int expert = rmap[route * 3 + (phase - 2)];
    if (expert < 0 || expert >= n_experts) return;

    int mode = 0, is_cos = 0;
    float target = 0.0f;
    if (ecfg) {
        if (ecfg[expert * 4 + 3] == 0.0f) return;
        mode   = (int)ecfg[expert * 4 + 0];
        target = ecfg[expert * 4 + 1];
        is_cos = (int)ecfg[expert * 4 + 2];
    }

    const long s = (long)blockIdx.y;
    const float* vs = v + ((long)expert * hc + s) * n;
    unsigned short* hp = h + r * hrow + s * n;

    if (mode == 0) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * vs[i]);
        return;
    }

    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;
    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        hc_steer_reg<kMaxReg>(hr, cnt, vs, scale, mode, target, is_cos, s_red, &modified);
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        hc_steer_mem(hp, n, vs, scale, mode, target, is_cos, s_red);
    }
}

/* Per-token multi-gate cosine soft-ramp evaluator. */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_eval_kernel(const unsigned short* __restrict__ h,
                               const float* __restrict__ gtbl,
                               const float* __restrict__ gcfg,
                               const int32_t* __restrict__ on,
                               float* __restrict__ row_gates,
                               long rows, long n, int hc, long hrow,
                               int n_gates, long rgrow,
                               int eval_mask, int raw_mode) {
    const long r = (long)blockIdx.x;
    const int g = (int)blockIdx.y;
    if (g >= n_gates || r >= rows) return;
    if (((eval_mask >> g) & 1) == 0) return;

    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    const float* cfg = gcfg + (long)g * 5;
    const int pmask = (int)cfg[4];
    if (phase < 2 || phase > 4) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = 0.0f;
        return;
    }
    if (pmask <= 0 || ((pmask >> (phase - 2)) & 1) == 0) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = raw_mode ? -1.0f : 0.0f;
        return;
    }

    const long hn = (long)hc * n;
    const unsigned short* hp = h + r * hrow;
    const float* mu = gtbl + (long)g * hn;
    const float* c  = gtbl + (long)(n_gates + g) * hn;

    float ss = 0.0f, dot = 0.0f;
    for (long j = threadIdx.x; j < hn; j += kThreads) {
        const float d = bf2f(hp[j]) - mu[j];
        ss  += d * d;
        dot += d * c[j];
    }
    __shared__ float s_ss[kWaves];
    __shared__ float s_dot[kWaves];
    const float wss  = r2d_wave_sum(ss);
    const float wdot = r2d_wave_sum(dot);
    if ((threadIdx.x % kWave) == 0) {
        const int wid = threadIdx.x / kWave;
        s_ss[wid]  = wss;
        s_dot[wid] = wdot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_ss = 0.0f, tot_dot = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            tot_ss  += s_ss[k];
            tot_dot += s_dot[k];
        }
        const float inv_norm = rsqrtf(tot_ss + 1e-12f);
        const float s      = tot_dot * inv_norm;
        const float tau_lo = cfg[0];
        const float tau_hi = cfg[1];
        const float gscale = cfg[2];
        const float gsign  = cfg[3];
        const float v      = gsign * s;
        float e_t;
        if (tau_hi > tau_lo) {
            const float t = (v - tau_lo) / (tau_hi - tau_lo);
            e_t = fminf(fmaxf(t, 0.0f), 1.0f);
        } else {
            e_t = (v >= tau_lo) ? 1.0f : 0.0f;
        }
        row_gates[r * rgrow + g] = raw_mode ? e_t : (e_t * gscale);
    }
}

/* Rollback-exact card-side rolling-window leaky-PID scan over row_gates. */
__global__ __launch_bounds__(1)
void hc_token_gate_pid_kernel(float* __restrict__ row_gates,
                              const float* __restrict__ pid_cfg,
                              const float* __restrict__ gcfg,
                              const int32_t* __restrict__ on,
                              const int32_t* __restrict__ cu,
                              const int32_t* __restrict__ num_accepted,
                              float* __restrict__ pid_state,
                              long rows, long rgrow, int n_seq,
                              int n_gates, int max_slots, int pid_hist,
                              int eval_mask) {
    const int g = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    if (g >= n_gates || i >= n_seq || ((eval_mask >> g) & 1) == 0) return;

    const int32_t row0 = cu[i], row1 = cu[i + 1];
    if (row0 < 0 || row0 >= row1 || row0 >= rows) return;
    const int32_t rend = (row1 < rows) ? row1 : (int32_t)rows;
    const int32_t f0 = on[row0], fl = on[rend - 1];
    if ((f0 & 0xF) < 2 && (fl & 0xF) < 2) return;
    const int32_t active_flag = ((f0 & 0xF) >= 2) ? f0 : fl;
    if ((active_flag & 0xF) > 4) return;
    const int32_t slot = (active_flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;

    const int32_t n_acc = num_accepted ? num_accepted[i] : 1;
    int32_t prev_idx = n_acc - 1;
    if (prev_idx < 0) prev_idx = 0;
    if (prev_idx >= pid_hist) prev_idx = pid_hist - 1;
    float* hist = pid_state + (((long)slot * n_gates + g) * pid_hist) * 2;
    float I_prev = hist[prev_idx * 2 + 0];
    float e_prev = hist[prev_idx * 2 + 1];

    const float kp = pid_cfg[g * 5 + 0], ki = pid_cfg[g * 5 + 1], kd = pid_cfg[g * 5 + 2];
    const float gamma = pid_cfg[g * 5 + 3], i_max = pid_cfg[g * 5 + 4];
    const float gscale = gcfg[g * 5 + 2];
    const int32_t q_len = rend - row0;
    const bool is_prefill_chunk = ((f0 & 0x20) != 0) || ((fl & 0x20) != 0) ||
                                  ((f0 & 0xF) < 2) || (q_len > pid_hist);

    for (int32_t j = 0; j < q_len; ++j) {
        const int32_t r = row0 + j;
        const int32_t flg = on[r];
        if (flg & 0x10) { I_prev = 0.0f; e_prev = 0.0f; }
        const int32_t ph = flg & 0xF;
        float* cell = row_gates + (long)r * rgrow + g;
        const float e_t = *cell;
        if (ph < 2 || ph > 4 || e_t < 0.0f) {
            *cell = 0.0f;
            if (!is_prefill_chunk && j < pid_hist) {
                hist[j * 2 + 0] = I_prev;
                hist[j * 2 + 1] = e_prev;
            }
            continue;
        }
        const float u_t = kp * e_t + ki * I_prev + kd * (e_t - e_prev);
        const float I_next = fminf(fmaxf(gamma * I_prev + e_t, 0.0f), i_max);
        const float alpha = fminf(fmaxf(u_t, 0.0f), 1.0f) * gscale;
        *cell = alpha;
        I_prev = I_next;
        e_prev = e_t;
        if (!is_prefill_chunk && j < pid_hist) {
            hist[j * 2 + 0] = I_next;
            hist[j * 2 + 1] = e_t;
        }
    }
    if (is_prefill_chunk) {
        hist[0] = I_prev;
        hist[1] = e_prev;
    }
}

/* Per-token multi-gate steering (register-cached for n <= 4096). */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_add_kernel(unsigned short* __restrict__ h,
                              const float* __restrict__ v,
                              const float* __restrict__ row_gates,
                              const float* __restrict__ gsteer,
                              long rows, long n, int hc, long hrow,
                              int n_gates, long rgrow, float scale, int gate_mask) {
    const long r = (long)blockIdx.x;
    if (r >= rows) return;
    const float* rg = row_gates + r * rgrow;
    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any = false, all_mode0 = true;
    #pragma unroll
    for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
        const bool active = (g < n_gates) && (((gate_mask >> g) & 1) != 0) &&
                            (!gsteer || gsteer[g * 4 + 0] != 0.0f);
        const float ag = active ? rg[g] : 0.0f;
        alpha[g] = ag;
        if (ag != 0.0f) {
            any = true;
            if (gsteer && (int)gsteer[g * 4 + 1] != 0) all_mode0 = false;
        }
    }
    if (!any) return;

    const long s = (long)blockIdx.y;
    unsigned short* hp = h + r * hrow + s * n;
    if (all_mode0) {
        for (long i = threadIdx.x; i < n; i += kThreads) {
            float delta = 0.0f;
            #pragma unroll
            for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
                if (g < n_gates && alpha[g] != 0.0f)
                    delta += alpha[g] * v[((long)g * hc + s) * n + i];
            }
            hp[i] = f2bf(bf2f(hp[i]) + scale * delta);
        }
        return;
    }

    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;
    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        for (int g = 0; g < n_gates; ++g) {
            if (alpha[g] == 0.0f) continue;
            const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float* vg    = v + ((long)g * hc + s) * n;
            hc_steer_reg<kMaxReg>(hr, cnt, vg, scale * alpha[g], mode, target, is_cos, s_red,
                                  &modified);
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        for (int g = 0; g < n_gates; ++g) {
            if (alpha[g] == 0.0f) continue;
            const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float* vg    = v + ((long)g * hc + s) * n;
            hc_steer_mem(hp, n, vg, scale * alpha[g], mode, target, is_cos, s_red);
        }
    }
}

/* Fused CAST sequence-latched and per-token multi-gate steering on shared layers. */
__global__ __launch_bounds__(kThreads)
void hc_cast_tgate_add_kernel(unsigned short* __restrict__ h,
                              const float* __restrict__ v,
                              const int32_t* __restrict__ on,
                              const int32_t* __restrict__ seq_route,
                              const int32_t* __restrict__ rmap,
                              const float* __restrict__ tv,
                              const float* __restrict__ row_gates,
                              const float* __restrict__ ecfg,
                              const float* __restrict__ gsteer,
                              long rows, long n, int hc, long hrow,
                              int n_routes, int n_experts, int max_slots,
                              int n_gates, long rgrow,
                              float scale, float tscale, int gate_mask) {
    const long r = blockIdx.x;
    if (r >= rows) return;

    int expert = -1;
    if (scale != 0.0f) {
        const int32_t flag = on[r];
        const int phase = flag & 0xF;
        const int slot = (flag >> 8) & 0xFFF;
        if (phase >= 2 && phase <= 4 && slot >= 0 && slot < max_slots) {
            const int route = seq_route[slot];
            if (route >= 0 && route < n_routes) {
                const int cand = rmap[route * 3 + (phase - 2)];
                if (cand >= 0 && cand < n_experts && (!ecfg || ecfg[cand * 4 + 3] != 0.0f))
                    expert = cand;
            }
        }
    }

    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any_tg = false;
    if (tscale != 0.0f) {
        const float* rg = row_gates + r * rgrow;
        for (int g = 0; g < n_gates; ++g) {
            const bool active = (((gate_mask >> g) & 1) != 0) && (!gsteer || gsteer[g * 4 + 0] != 0.0f);
            const float ag = active ? rg[g] : 0.0f;
            alpha[g] = ag;
            if (ag != 0.0f) any_tg = true;
        }
    }
    if (expert < 0 && !any_tg) return;

    const long s = (long)blockIdx.y;
    unsigned short* hp = h + r * hrow + s * n;
    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;

    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        if (expert >= 0) {
            const int mode     = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
            const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
            const int is_cos   = ecfg ? (int)ecfg[expert * 4 + 2] : 0;
            const float* vs    = v + ((long)expert * hc + s) * n;
            hc_steer_reg<kMaxReg>(hr, cnt, vs, scale, mode, target, is_cos, s_red, &modified);
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                hc_steer_reg<kMaxReg>(hr, cnt, vg, tscale * alpha[g], mode, target, is_cos, s_red,
                                      &modified);
            }
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        if (expert >= 0) {
            const int mode     = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
            const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
            const int is_cos   = ecfg ? (int)ecfg[expert * 4 + 2] : 0;
            const float* vs    = v + ((long)expert * hc + s) * n;
            hc_steer_mem(hp, n, vs, scale, mode, target, is_cos, s_red);
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                hc_steer_mem(hp, n, vg, tscale * alpha[g], mode, target, is_cos, s_red);
            }
        }
    }
}


}  // namespace

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };


static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2,
                     long long max_rows = 65535) {
    *n  = r2d_geti_or(a, "n", 0);
    *hc = r2d_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R2D_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r2d_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R2D_NO(RAD_E_STRIDE);
    /* The older kernels put rows on grid.y (16-bit); the CAST/token-gate kernels use grid.x. */
    if (*rows > max_rows) return R2D_NO(RAD_E_SHAPE);
    return RAD_OK;
}

extern "C" int r2d_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, HCE_X);
    const RadTensor* h = r2d_opt(a, HCE_H);
    if (!x || !h) return R2D_NO(RAD_E_INVAL);
    R2D_DT(x, RAD_BF16); R2D_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = r2d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R2D_NO(RAD_E_STRIDE);

    if (n % 8 == 0 && xrow % 8 == 0 && hrow % 8 == 0 &&
        (((uintptr_t)x->data | (uintptr_t)h->data) & 15u) == 0) {
        hipLaunchKernelGGL(hc_enter_vec8_kernel, dim3(1, (unsigned)rows), dim3(kThreads), 0,
                           (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                           (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
        return (int)hipGetLastError();
    }
    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
    return (int)hipGetLastError();
}

extern "C" int r2d_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = r2d_opt(a, HCW_Y);
    const RadTensor* inj = r2d_opt(a, HCW_INJ);
    const RadTensor* h   = r2d_opt(a, HCW_H);
    if (!y || !inj || !h) return R2D_NO(RAD_E_INVAL);
    R2D_DT(y, RAD_BF16); R2D_DT(inj, RAD_BF16); R2D_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = r2d_rows_pitch(y, n, &yrows);
    const long long irow = r2d_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return R2D_NO(RAD_E_STRIDE);

    const bool ch = r2d_geti_or(a, "chain", 0) != 0 && rows <= 64;
    if (hc == 4 && n % 8 == 0 && yrow % 8 == 0 && hrow % 8 == 0 &&
        (((uintptr_t)y->data | (uintptr_t)h->data) & 15u) == 0) {
        const unsigned gx = rows <= 64 ? (unsigned)((n / 8 + 63) / 64) : 1u;
        if (ch)
            return R2D_EMIT(stream, hc_write_vec8_hc4_kernel<r4dchain>, dim3(gx, (unsigned)rows), dim3(64), 0,
                            (const unsigned short*)y->data, (const unsigned short*)inj->data,
                            (unsigned short*)h->data, (long)rows, (long)n, (long)yrow, (long)irow,
                            (long)hrow);
        return R2D_EMIT(stream, hc_write_vec8_hc4_kernel<R2dUnchained>, dim3(gx, (unsigned)rows), dim3(64), 0,
                        (const unsigned short*)y->data, (const unsigned short*)inj->data,
                        (unsigned short*)h->data, (long)rows, (long)n, (long)yrow, (long)irow,
                        (long)hrow);
    }
    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    /* The chained form (r2d_chain.h) where the row resolved with `chain`. */
#define R2D_HCW(CH)                                                                              \
    R2D_EMIT(stream, hc_write_kernel<CH>, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,       \
              (const unsigned short*)y->data, (const unsigned short*)inj->data,                   \
              (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)yrow, (long)irow,      \
              (long)hrow)
    const int erc = r2d_geti_or(a, "chain", 0) != 0 && rows <= 64 ? R2D_HCW(r4dchain)
                                                                  : R2D_HCW(R2dUnchained);
#undef R2D_HCW
    return erc;
}

enum { HCP_H = 0, HCP_V, HCP_ON };

/* The control vector's projection. `v` is one layer's unit direction, [n], used for EVERY stream
 * (the dot is per stream against the same direction): a [hc, n] table is refused here rather than
 * read as one direction a stream, which is what a per-stream offset would silently do. */
extern "C" int r2d_rad_hc_project(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = r2d_opt(a, HCP_H);
    const RadTensor* v  = r2d_opt(a, HCP_V);
    const RadTensor* on = r2d_opt(a, HCP_ON);
    if (!h || !v || !on) return R2D_NO(RAD_E_INVAL);
    R2D_DT(h, RAD_BF16); R2D_DT(v, RAD_F32); R2D_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long vsep = r2d_geti_or(a, "vsep", 0);
    if (vsep != 0 && vsep != n) return R2D_NO(RAD_E_SHAPE);
    long long vrows = 0, onrows = 0;
    if (r2d_rows_pitch(v, n, &vrows) < 0 || (vsep == 0 ? vrows != 1 : vrows < hc))
        return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R2D_NO(RAD_E_STRIDE);

    return R2D_EMIT(stream, hc_project_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow, (long)vsep,
                    (float)r2d_getf(a, "scale", 1.0));
}

/* CAST/token-gate entry points (device kernels above, in the anonymous namespace). */
extern "C" int r2d_rad_hc_cast_route(const RadArgs* a, RadStream stream) {
    const RadTensor* h           = r2d_opt(a, 0);
    const RadTensor* rtbl        = r2d_opt(a, 1);
    const RadTensor* on          = r2d_opt(a, 2);
    const RadTensor* seq_route   = r2d_opt(a, 3);
    const RadTensor* ood_basis   = r2d_opt(a, 4);
    const RadTensor* ood_inv_std = r2d_opt(a, 5);
    const RadTensor* trace_out   = r2d_opt(a, 6);
    if (!h || !rtbl || !on || !seq_route) return R2D_NO(RAD_E_INVAL);
    R2D_DT(h, RAD_BF16); R2D_DT(rtbl, RAD_F32); R2D_DT(on, RAD_I32); R2D_DT(seq_route, RAD_I32);
    if (ood_basis)   { R2D_DT(ood_basis, RAD_F32); }
    if (ood_inv_std) { R2D_DT(ood_inv_std, RAD_F32); }
    if (trace_out)   { R2D_DT(trace_out, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1, 2147483647LL);
    if (rc != RAD_OK) return rc;
    const int n_routes  = (int)r2d_geti_or(a, "n_routes", 0);
    const int max_slots = (int)r2d_geti_or(a, "max_slots", 0);
    const float min_margin = (float)r2d_getf(a, "min_margin", 0.0);
    const int ood_rank = (int)r2d_geti_or(a, "ood_rank", 0);
    const float ood_max_dist = (float)r2d_getf(a, "ood_max_dist", -1.0);
    const int ood_norm = (int)r2d_geti_or(a, "ood_norm", 1);
    if (n_routes < 1 || n_routes > 16 || max_slots < 1) return R2D_NO(RAD_E_INVAL);
    const long long hn = hc * n;
    if (r2d_numel(rtbl) < (long long)(1 + n_routes) * hn + n_routes ||
        r2d_numel(on) < rows || r2d_numel(seq_route) < max_slots)
        return R2D_NO(RAD_E_STRIDE);
    if (ood_basis && ood_rank > 0 && r2d_numel(ood_basis) < (long long)ood_rank * hn)
        return R2D_NO(RAD_E_STRIDE);
    if (ood_inv_std && r2d_numel(ood_inv_std) < hn) return R2D_NO(RAD_E_STRIDE);
    if (trace_out && r2d_numel(trace_out) < (long long)max_slots * 6) return R2D_NO(RAD_E_STRIDE);

    return R2D_EMIT(stream, hc_cast_route_kernel, dim3((unsigned)rows), dim3(kThreads),
                    0, (const unsigned short*)h->data, (const float*)rtbl->data,
                    (const int32_t*)on->data, (int32_t*)seq_route->data,
                    ood_basis ? (const float*)ood_basis->data : nullptr,
                    ood_inv_std ? (const float*)ood_inv_std->data : nullptr,
                    trace_out ? (float*)trace_out->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_routes, max_slots, min_margin,
                    ood_rank, ood_max_dist, ood_norm);
}

extern "C" int r2d_rad_hc_cast_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r2d_opt(a, 0);
    const RadTensor* v         = r2d_opt(a, 1);
    const RadTensor* on        = r2d_opt(a, 2);
    const RadTensor* seq_route = r2d_opt(a, 3);
    const RadTensor* rmap      = r2d_opt(a, 4);
    const RadTensor* ecfg      = r2d_opt(a, 5);
    if (!h || !v || !on || !seq_route || !rmap) return R2D_NO(RAD_E_INVAL);
    R2D_DT(h, RAD_BF16); R2D_DT(v, RAD_F32); R2D_DT(on, RAD_I32);
    R2D_DT(seq_route, RAD_I32); R2D_DT(rmap, RAD_I32);
    if (ecfg) { R2D_DT(ecfg, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1, 2147483647LL);
    if (rc != RAD_OK) return rc;
    const int n_routes  = (int)r2d_geti_or(a, "n_routes", 0);
    const int n_experts = (int)r2d_geti_or(a, "n_experts", 0);
    const int max_slots = (int)r2d_geti_or(a, "max_slots", 0);
    if (n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 || max_slots < 1)
        return R2D_NO(RAD_E_INVAL);
    if (r2d_numel(v) < (long long)n_experts * hc * n || r2d_numel(on) < rows ||
        r2d_numel(seq_route) < max_slots || r2d_numel(rmap) < (long long)n_routes * 3)
        return R2D_NO(RAD_E_STRIDE);
    if (ecfg && r2d_numel(ecfg) < (long long)n_experts * 4) return R2D_NO(RAD_E_STRIDE);

    return R2D_EMIT(stream, hc_cast_add_kernel, dim3((unsigned)rows, (unsigned)hc), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (const int32_t*)seq_route->data,
                    (const int32_t*)rmap->data,
                    ecfg ? (const float*)ecfg->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_routes, n_experts, max_slots, (float)r2d_getf(a, "scale", 1.0));
}

extern "C" int r2d_rad_hc_token_gate_eval(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r2d_opt(a, 0);
    const RadTensor* gtbl      = r2d_opt(a, 1);
    const RadTensor* gcfg      = r2d_opt(a, 2);
    const RadTensor* on        = r2d_opt(a, 3);
    const RadTensor* row_gates = r2d_opt(a, 4);
    if (!h || !gtbl || !gcfg || !on || !row_gates) return R2D_NO(RAD_E_INVAL);
    R2D_DT(h, RAD_BF16); R2D_DT(gtbl, RAD_F32); R2D_DT(gcfg, RAD_F32);
    R2D_DT(on, RAD_I32); R2D_DT(row_gates, RAD_F32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1, 2147483647LL);
    if (rc != RAD_OK) return rc;
    const int n_gates   = (int)r2d_geti_or(a, "n_gates", 0);
    const int eval_mask = (int)r2d_geti_or(a, "eval_mask", -1);
    const int raw_mode  = (int)r2d_geti_or(a, "raw_mode", 0);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return R2D_NO(RAD_E_INVAL);
    long long tblelems = 0, cfgrows = 0, onrows = 0, rgrows = 0;
    if (r2d_rows_pitch(gtbl, 1, &tblelems) < 0 || tblelems < 2LL * n_gates * hc * n)
        return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(gcfg, 5, &cfgrows) < 0 || cfgrows < n_gates)
        return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows)
        return R2D_NO(RAD_E_STRIDE);
    const long long rgrow = r2d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return R2D_NO(RAD_E_STRIDE);

    return R2D_EMIT(stream, hc_token_gate_eval_kernel, dim3((unsigned)rows, (unsigned)n_gates),
                    dim3(kThreads), 0, (const unsigned short*)h->data, (const float*)gtbl->data,
                    (const float*)gcfg->data, (const int32_t*)on->data, (float*)row_gates->data,
                    (long)rows, (long)n, (int)hc, (long)hrow, n_gates, (long)rgrow,
                    eval_mask, raw_mode);
}

extern "C" int r2d_rad_hc_token_gate_pid(const RadArgs* a, RadStream stream) {
    const RadTensor* row_gates = r2d_opt(a, 0);
    const RadTensor* pid_cfg   = r2d_opt(a, 1);
    const RadTensor* gcfg      = r2d_opt(a, 2);
    const RadTensor* on        = r2d_opt(a, 3);
    const RadTensor* cu        = r2d_opt(a, 4);
    const RadTensor* num_acc   = r2d_opt(a, 5);
    const RadTensor* pid_state = r2d_opt(a, 6);
    if (!row_gates || !pid_cfg || !gcfg || !on || !cu || !pid_state) return R2D_NO(RAD_E_INVAL);
    R2D_DT(row_gates, RAD_F32); R2D_DT(pid_cfg, RAD_F32); R2D_DT(gcfg, RAD_F32);
    R2D_DT(on, RAD_I32); R2D_DT(cu, RAD_I32); R2D_DT(pid_state, RAD_F32);
    if (num_acc) { R2D_DT(num_acc, RAD_I32); }
    const int n_gates   = (int)r2d_geti_or(a, "n_gates", 0);
    const int max_slots = (int)r2d_geti_or(a, "max_slots", 0);
    const int pid_hist  = (int)r2d_geti_or(a, "pid_hist", RAD_CONTROL_VECTOR_PID_HIST);
    const int eval_mask = (int)r2d_geti_or(a, "eval_mask", -1);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES || max_slots < 1 || pid_hist < 1)
        return R2D_NO(RAD_E_INVAL);
    long long rgrows = 0, pcrows = 0, gcrows = 0, onrows = 0;
    const long long rgrow = r2d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows <= 0) return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(pid_cfg, 5, &pcrows) < 0 || pcrows < n_gates) return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(gcfg, 5, &gcrows) < 0 || gcrows < n_gates) return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(on, 1, &onrows) < 0 || onrows < rgrows) return R2D_NO(RAD_E_STRIDE);
    const long long cu_n = r2d_numel(cu);
    /* The PID launch puts sequences on grid.y, whose hardware limit is 65535. */
    if (cu_n < 2) return R2D_NO(RAD_E_STRIDE);
    if (cu_n - 1 > 65535) return R2D_NO(RAD_E_SHAPE);
    const int n_seq = (int)(cu_n - 1);
    if (num_acc && r2d_numel(num_acc) < n_seq) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(pid_state) < (long long)max_slots * n_gates * pid_hist * 2)
        return R2D_NO(RAD_E_STRIDE);

    return R2D_EMIT(stream, hc_token_gate_pid_kernel, dim3((unsigned)n_gates, (unsigned)n_seq),
                    dim3(1), 0, (float*)row_gates->data, (const float*)pid_cfg->data,
                    (const float*)gcfg->data, (const int32_t*)on->data, (const int32_t*)cu->data,
                    num_acc ? (const int32_t*)num_acc->data : nullptr,
                    (float*)pid_state->data, (long)rgrows, (long)rgrow, n_seq,
                    n_gates, max_slots, pid_hist, eval_mask);
}

extern "C" int r2d_rad_hc_token_gate_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r2d_opt(a, 0);
    const RadTensor* v         = r2d_opt(a, 1);
    const RadTensor* row_gates = r2d_opt(a, 2);
    const RadTensor* gsteer    = r2d_opt(a, 3);
    if (!h || !v || !row_gates) return R2D_NO(RAD_E_INVAL);
    R2D_DT(h, RAD_BF16); R2D_DT(v, RAD_F32); R2D_DT(row_gates, RAD_F32);
    if (gsteer) { R2D_DT(gsteer, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1, 2147483647LL);
    if (rc != RAD_OK) return rc;
    const int n_gates   = (int)r2d_geti_or(a, "n_gates", 0);
    const int gate_mask = (int)r2d_geti_or(a, "gate_mask", -1);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return R2D_NO(RAD_E_INVAL);
    long long vrows = 0, rgrows = 0;
    if (r2d_rows_pitch(v, n, &vrows) < 0 || vrows < (long long)n_gates * hc)
        return R2D_NO(RAD_E_STRIDE);
    const long long rgrow = r2d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return R2D_NO(RAD_E_STRIDE);
    if (gsteer && r2d_numel(gsteer) < (long long)n_gates * 4) return R2D_NO(RAD_E_STRIDE);

    return R2D_EMIT(stream, hc_token_gate_add_kernel, dim3((unsigned)rows, (unsigned)hc),
                    dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                    (const float*)row_gates->data,
                    gsteer ? (const float*)gsteer->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_gates, (long)rgrow, (float)r2d_getf(a, "scale", 1.0), gate_mask);
}

extern "C" int r2d_rad_hc_cast_tgate_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = r2d_opt(a, 0);
    const RadTensor* v         = r2d_opt(a, 1);
    const RadTensor* on        = r2d_opt(a, 2);
    const RadTensor* seq_route = r2d_opt(a, 3);
    const RadTensor* rmap      = r2d_opt(a, 4);
    const RadTensor* tv        = r2d_opt(a, 5);
    const RadTensor* row_gates = r2d_opt(a, 6);
    const RadTensor* ecfg      = r2d_opt(a, 7);
    const RadTensor* gsteer    = r2d_opt(a, 8);
    if (!h || !v || !on || !seq_route || !rmap || !tv || !row_gates) return R2D_NO(RAD_E_INVAL);
    R2D_DT(h, RAD_BF16); R2D_DT(v, RAD_F32); R2D_DT(on, RAD_I32);
    R2D_DT(seq_route, RAD_I32); R2D_DT(rmap, RAD_I32);
    R2D_DT(tv, RAD_F32); R2D_DT(row_gates, RAD_F32);
    if (ecfg) { R2D_DT(ecfg, RAD_F32); }
    if (gsteer) { R2D_DT(gsteer, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1, 2147483647LL);
    if (rc != RAD_OK) return rc;
    const int n_routes  = (int)r2d_geti_or(a, "n_routes", 0);
    const int n_experts = (int)r2d_geti_or(a, "n_experts", 0);
    const int max_slots = (int)r2d_geti_or(a, "max_slots", 0);
    const int n_gates   = (int)r2d_geti_or(a, "n_gates", 0);
    const int gate_mask = (int)r2d_geti_or(a, "gate_mask", -1);
    if (n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 || max_slots < 1 ||
        n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return R2D_NO(RAD_E_INVAL);
    if (r2d_numel(v) < (long long)n_experts * hc * n || r2d_numel(on) < rows ||
        r2d_numel(seq_route) < max_slots || r2d_numel(rmap) < (long long)n_routes * 3)
        return R2D_NO(RAD_E_STRIDE);
    long long tvrows = 0, rgrows = 0;
    if (r2d_rows_pitch(tv, n, &tvrows) < 0 || tvrows < (long long)n_gates * hc)
        return R2D_NO(RAD_E_STRIDE);
    const long long rgrow = r2d_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return R2D_NO(RAD_E_STRIDE);
    if (ecfg && r2d_numel(ecfg) < (long long)n_experts * 4) return R2D_NO(RAD_E_STRIDE);
    if (gsteer && r2d_numel(gsteer) < (long long)n_gates * 4) return R2D_NO(RAD_E_STRIDE);

    return R2D_EMIT(stream, hc_cast_tgate_add_kernel, dim3((unsigned)rows, (unsigned)hc),
                    dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (const int32_t*)seq_route->data,
                    (const int32_t*)rmap->data, (const float*)tv->data,
                    (const float*)row_gates->data,
                    ecfg ? (const float*)ecfg->data : nullptr,
                    gsteer ? (const float*)gsteer->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_routes, n_experts, max_slots, n_gates, (long)rgrow,
                    (float)r2d_getf(a, "scale", 1.0), (float)r2d_getf(a, "tscale", 1.0),
                    gate_mask);
}
