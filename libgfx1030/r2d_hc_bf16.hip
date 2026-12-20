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
    for (long r = blockIdx.y; r < rows; r += gridDim.y) {
        const int32_t sw = on[r];
        if (sw == 0) continue;               /* a row's switch: the whole workgroup takes it */
        unsigned short* hp = h + r * hrow + (long)blockIdx.x * n;
        if (sw < 0) {
            const float* __restrict__ d = v + (-(long)sw - 1) + (long)blockIdx.x * vsep;
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf(bf2f(hp[i]) + scale * d[i]);
            continue;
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
        __syncthreads();
    }
}

/* ============================================================== hc_glp
 *
 * Unified GLP v1..v4 rank-k residual / multi-copy stream steering kernel in FP32:
 *   stream_conv = 0 (single)     : reads/writes stream 0 only [n]; streams 1..hc-1 untouched.
 *   stream_conv = 1 (mean)       : reduces mean_c(stream_c) [n], computes rank-k clamped/oblique
 *                                  coefficients once, shifts every stream copy by the same delta.
 *   stream_conv = 2 (per_stream) : projects/adds each stream copy s independently [n].
 *   stream_conv = 3 (concat)     : flattens all hc streams [hc * n] as one contiguous vector.
 * Zero switch (`on[r] == 0`) does not read or write `h`, preserving bit-identical stock output. */
constexpr int kGlpMaxRank = 64;
constexpr int kGlpBatch   = 4;

__global__ __launch_bounds__(kThreads)
void hc_glp_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                   const float* __restrict__ scales, const int32_t* __restrict__ on,
                   const float* __restrict__ w_probe, const float* __restrict__ b_bias,
                   long rows, long n, int hc, int rank, int mode, int stream_conv, int clamp,
                   float tau, long hrow, long vrow) {
    __shared__ float s_w[kGlpBatch][kWaves];
    __shared__ float s_coeff[kGlpMaxRank];
    const int tx = threadIdx.x;
    const int lane = tx % kWave;
    const int wid = tx / kWave;
    const long vw = (stream_conv == 3) ? ((long)hc * n) : n;
    const float inv_hc = 1.0f / (float)hc;
    const float* __restrict__ w_src = w_probe ? w_probe : v;

    for (long r = blockIdx.y; r < rows; r += gridDim.y) {
        if (on[r] == 0) continue;
        unsigned short* hp = (stream_conv == 2)
            ? (h + r * hrow + (long)blockIdx.x * n)
            : (h + r * hrow);

        if (mode == 1) {
            if (stream_conv == 1) {
                for (long i = tx; i < vw; i += kThreads) {
                    float delta = 0.0f;
                    for (int j = 0; j < rank; ++j) {
                        const float sc = scales[j];
                        if (sc != 0.0f) delta += sc * v[(long)j * vrow + i];
                    }
                    if (delta != 0.0f) {
                        for (int s = 0; s < hc; ++s)
                            hp[(long)s * n + i] = f2bf(bf2f(hp[(long)s * n + i]) + delta);
                    }
                }
            } else {
                for (long i = tx; i < vw; i += kThreads) {
                    float delta = 0.0f;
                    for (int j = 0; j < rank; ++j) {
                        const float sc = scales[j];
                        if (sc != 0.0f) delta += sc * v[(long)j * vrow + i];
                    }
                    if (delta != 0.0f) hp[i] = f2bf(bf2f(hp[i]) + delta);
                }
            }
            continue;
        }

        /* Pass 1: dot products with w_probe (or v) in batches of up to 4 directions. */
        for (int base = 0; base < rank; base += kGlpBatch) {
            const int cnt = (rank - base) < kGlpBatch ? (rank - base) : kGlpBatch;
            bool any_active = false;
            float acc[kGlpBatch];
            for (int k = 0; k < kGlpBatch; ++k) {
                acc[k] = 0.0f;
                if (k < cnt && scales[base + k] != 0.0f) any_active = true;
            }
            if (!any_active) {
                if (tx < cnt) s_coeff[base + tx] = 0.0f;
                continue;
            }

            const float* w0 = (cnt > 0 && scales[base + 0] != 0.0f) ? (w_src + (long)(base + 0) * vrow) : nullptr;
            const float* w1 = (cnt > 1 && scales[base + 1] != 0.0f) ? (w_src + (long)(base + 1) * vrow) : nullptr;
            const float* w2 = (cnt > 2 && scales[base + 2] != 0.0f) ? (w_src + (long)(base + 2) * vrow) : nullptr;
            const float* w3 = (cnt > 3 && scales[base + 3] != 0.0f) ? (w_src + (long)(base + 3) * vrow) : nullptr;

            for (long i = tx; i < vw; i += kThreads) {
                float hv;
                if (stream_conv == 1) {
                    float sum_s = 0.0f;
                    for (int s = 0; s < hc; ++s) sum_s += bf2f(hp[(long)s * n + i]);
                    hv = sum_s * inv_hc;
                } else {
                    hv = bf2f(hp[i]);
                }
                if (w0) acc[0] += hv * w0[i];
                if (w1) acc[1] += hv * w1[i];
                if (w2) acc[2] += hv * w2[i];
                if (w3) acc[3] += hv * w3[i];
            }

            for (int k = 0; k < cnt; ++k) {
                const float ws = r2d_wave_sum(acc[k]);
                if (lane == 0) s_w[k][wid] = ws;
            }
            __syncthreads();
            if (tx < cnt) {
                const int j = base + tx;
                const float sc = scales[j];
                if (sc == 0.0f) {
                    s_coeff[j] = 0.0f;
                } else {
                    float dot = 0.0f;
                    for (int kw = 0; kw < kWaves; ++kw) dot += s_w[tx][kw];
                    const float bias = b_bias ? b_bias[j] : 0.0f;
                    const float u = dot - bias;
                    const float c = clamp ? fmaxf(0.0f, u - tau) : u;
                    s_coeff[j] = sc * c;
                }
            }
            __syncthreads();
        }

        /* Pass 2: compute delta once per element in FP32 and update target stream(s). */
        if (stream_conv == 1) {
            for (long i = tx; i < vw; i += kThreads) {
                float delta = 0.0f;
                for (int j = 0; j < rank; ++j) {
                    const float c = s_coeff[j];
                    if (c != 0.0f) delta += c * v[(long)j * vrow + i];
                }
                if (delta != 0.0f) {
                    for (int s = 0; s < hc; ++s)
                        hp[(long)s * n + i] = f2bf(bf2f(hp[(long)s * n + i]) - delta);
                }
            }
        } else {
            for (long i = tx; i < vw; i += kThreads) {
                float delta = 0.0f;
                for (int j = 0; j < rank; ++j) {
                    const float c = s_coeff[j];
                    if (c != 0.0f) delta += c * v[(long)j * vrow + i];
                }
                if (delta != 0.0f) hp[i] = f2bf(bf2f(hp[i]) - delta);
            }
        }
        __syncthreads();
    }
}

// A wave's dot product of the LDS vector with a contiguous bf16 row, using 512-byte loads but

/* hc_read, its scratch sizing and mtp_enter are the rest of libr4d's r4d_hc_bf16.hip:
 * the split-K down product, the tiled up product, the fused mix/quantise finisher and the
 * fp8 trunk (kHcReadAStaticLds' 64 KiB LDS budget is a gfx12 figure). They are not ported
 * yet, so their entries (and mtp_enter's) stay in r2d_stubs.cpp. */

}  // namespace

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };


static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2,
                     bool allow_wide_rows = false) {
    *n  = r2d_geti_or(a, "n", 0);
    *hc = r2d_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R2D_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r2d_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R2D_NO(RAD_E_STRIDE);
    if (!allow_wide_rows && *rows > 65535) return R2D_NO(RAD_E_SHAPE);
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

enum { HGLP_H = 0, HGLP_V, HGLP_SCALES, HGLP_ON, HGLP_W, HGLP_B };

static int glp_matrix_pitch(const RadTensor* t, long long rank, long long vw, long long* out_pitch) {
    if (t->rank == 1) {
        if (!r2d_contig(t) || r2d_numel(t) < rank * vw) return RAD_E_STRIDE;
        *out_pitch = vw;
        return RAD_OK;
    }
    long long trows = 0;
    const long long tp = r2d_rows_pitch(t, vw, &trows);
    if (tp < 0 || trows < rank) return RAD_E_STRIDE;
    *out_pitch = tp;
    return RAD_OK;
}

extern "C" int r2d_rad_hc_glp(const RadArgs* a, RadStream stream) {
    const RadTensor* h      = r2d_opt(a, HGLP_H);
    const RadTensor* v      = r2d_opt(a, HGLP_V);
    const RadTensor* scales = r2d_opt(a, HGLP_SCALES);
    const RadTensor* on     = r2d_opt(a, HGLP_ON);
    const RadTensor* w      = r2d_opt(a, HGLP_W);
    const RadTensor* b      = r2d_opt(a, HGLP_B);
    if (!h || !v || !scales || !on) return R2D_NO(RAD_E_INVAL);
    R2D_DT(h, RAD_BF16); R2D_DT(v, RAD_F32); R2D_DT(scales, RAD_F32); R2D_DT(on, RAD_I32);
    if (w) R2D_DT(w, RAD_F32);
    if (b) R2D_DT(b, RAD_F32);

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1, true);
    if (rc != RAD_OK) return rc;

    const long long rank        = r2d_geti_or(a, "rank", 0);
    const long long mode        = r2d_geti_or(a, "mode", 0);
    const long long stream_conv = r2d_geti_or(a, "stream_conv", 0);
    const long long clamp       = r2d_geti_or(a, "clamp", 0);
    const float     tau         = (float)r2d_getf(a, "tau", 0.0);
    if (rank < 1 || rank > kGlpMaxRank || (mode != 0 && mode != 1) ||
        stream_conv < 0 || stream_conv > 3 || (clamp != 0 && clamp != 1))
        return R2D_NO(RAD_E_SHAPE);
    if (clamp != 0 && mode != 0) return R2D_NO(RAD_E_INVAL);

    const long long vw = (stream_conv == 3) ? (hc * n) : n;
    long long vrow = 0, wrow = 0, onrows = 0;
    if (glp_matrix_pitch(v, rank, vw, &vrow) != RAD_OK) return R2D_NO(RAD_E_STRIDE);
    if (!r2d_contig(scales) || r2d_numel(scales) < rank) return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R2D_NO(RAD_E_STRIDE);
    if (w) {
        if (glp_matrix_pitch(w, rank, vw, &wrow) != RAD_OK || wrow != vrow)
            return R2D_NO(RAD_E_STRIDE);
    }
    if (b && (!r2d_contig(b) || r2d_numel(b) < rank)) return R2D_NO(RAD_E_STRIDE);

    const unsigned gx = (stream_conv == 2) ? (unsigned)hc : 1u;
    const unsigned gy = (unsigned)(rows < 65535 ? rows : 65535);
    return R2D_EMIT(stream, hc_glp_kernel, dim3(gx, gy), dim3(kThreads), 0,
                    (unsigned short*)h->data, (const float*)v->data, (const float*)scales->data,
                    (const int32_t*)on->data, w ? (const float*)w->data : nullptr,
                    b ? (const float*)b->data : nullptr, (long)rows, (long)n, (int)hc, (int)rank,
                    (int)mode, (int)stream_conv, (int)clamp, tau, (long)hrow, (long)vrow);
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
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1, true);
    if (rc != RAD_OK) return rc;
    const long long vsep = r2d_geti_or(a, "vsep", 0);
    if (vsep != 0 && vsep != n) return R2D_NO(RAD_E_SHAPE);
    long long vrows = 0, onrows = 0;
    if (r2d_rows_pitch(v, n, &vrows) < 0 || (vsep == 0 ? vrows != 1 : vrows < hc))
        return R2D_NO(RAD_E_STRIDE);
    if (r2d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R2D_NO(RAD_E_STRIDE);

    const unsigned gy = (unsigned)(rows < 65535 ? rows : 65535);
    return R2D_EMIT(stream, hc_project_kernel, dim3((unsigned)hc, gy), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow, (long)vsep,
                    (float)r2d_getf(a, "scale", 1.0));
}
