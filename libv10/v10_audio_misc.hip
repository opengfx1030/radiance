/* v10_audio_misc.hip -- Vega 10 (gfx900, wave64) audio, speech, and elementwise kernels:
 *
 *   - v10_token_map_i32           : token_map (i32 id table lookup)
 *   - v10_ds41_rope_rows_bf16     : ds41_rope_rows (cos|sin table RoPE over head slice, in place)
 *   - v10_attn_dense_rope_h64_bf16: attn_dense_rope (head_dim=64, max_seqlen<=8, fused RoPE + attn)
 *   - v10_scale_rows_bf16         : scale_rows (per-row scalar * x [+ add], act=none|sigmoid|softplus)
 *   - v10_conv1d_bf16             : conv1d (bf16, PyTorch [cout, cin, k], causal/symmetric/padded)
 *   - v10_conv_t1d_bf16           : conv_t1d (bf16, PyTorch [cin, cout, k], transposed 1-D conv)
 */

#include "v10_args.h"
#include "v10_common.h"
#include "v10_plugin.h"

#include <climits>
#include <cmath>
#include <cstring>

namespace {

/* rad_f32_to_bf16: round to nearest even, quieting NaN (matches libref bit-for-bit). */
__device__ __forceinline__ uint16_t v10_rne_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline bool lin_step(const RadTensor& t, long* step) {
    if (t.rank == 0) return false;
    if (rad_tensor_is_contiguous(&t)) { *step = 1; return true; }
    if (t.rank == 1) { *step = (long)t.stride[0]; return true; }
    int nonunit = -1;
    for (uint32_t i = 0; i < t.rank; ++i) {
        if (t.shape[i] > 1) {
            if (nonunit >= 0) return false;
            nonunit = (int)i;
        }
    }
    *step = nonunit >= 0 ? (long)t.stride[nonunit] : 1;
    return true;
}

static inline bool mat_bf16(const RadTensor& t, long rows, long cols) {
    return t.dtype == RAD_BF16 && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols &&
           t.stride[1] == 1 && t.stride[0] >= cols;
}

static inline unsigned grid_rows(long rows) {
    return (unsigned)(rows < 65535 ? rows : 65535);
}

static inline int hip_ok() {
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* ================================================================== token_map */

__global__ __launch_bounds__(256)
void token_map_kernel(const int32_t* __restrict__ ids, long is,
                      const int32_t* __restrict__ tab, long ts,
                      int32_t* __restrict__ y, long ys, long M, long nv) {
    for (long m = (long)blockIdx.x * 256 + threadIdx.x; m < M; m += (long)gridDim.x * 256) {
        const long id = ids[m * is];
        y[m * ys] = (id < 0 || id >= nv) ? -1 : tab[id * ts];
    }
}

/* ================================================================== ds41_rope_rows */

__global__ __launch_bounds__(256)
void ds41_rope_rows_kernel(uint16_t* __restrict__ x, long xp,
                           const float* __restrict__ cs, long cp, long cst,
                           const int32_t* __restrict__ pos, long ps,
                           long M, long tab_rows, int hd, int half, int off,
                           int pairs, int gptj, float sign) {
    const int q = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (q >= pairs) return;
    const int hh = q / half;
    const int i  = q - hh * half;
    const long ia = (long)hh * hd + off + (gptj ? 2 * i : i);
    const long ib = gptj ? ia + 1 : ia + half;
    for (long m = blockIdx.y; m < M; m += gridDim.y) {
        const long p = pos[m * ps];
        if (p < 0 || p >= tab_rows) continue;
        const float c = cs[p * cp + (long)i * cst];
        const float s = sign * cs[p * cp + (long)(half + i) * cst];
        uint16_t* row = x + m * xp;
        const float va = bf16_to_f32(row[ia]);
        const float vb = bf16_to_f32(row[ib]);
        row[ia] = v10_rne_bf16(va * c - vb * s);
        row[ib] = v10_rne_bf16(va * s + vb * c);
    }
}

/* ================================================================== attn_dense_rope (h=64, seg<=8) */

constexpr int kArHd  = 64;
constexpr int kArSeg = 8;

struct ArArgs {
    const uint16_t *q, *k, *v;
    long qp, kp, vp;
    const float* cs;
    long cp, cst, tab_rows;
    const int32_t* pos;
    const int32_t* cu;
    uint16_t* o;
    long op;
    int rot, half, gptj;
    float scale;
};

__device__ __forceinline__ float ar_rotate(const uint16_t* row, int d, long p, const ArArgs& A) {
    const float x = bf16_to_f32(row[d]);
    if (d >= A.rot || p < 0 || p >= A.tab_rows) return x;
    int i, partner;
    bool first;
    if (A.gptj) {
        i = d >> 1;
        partner = d ^ 1;
        first = (d & 1) == 0;
    } else {
        first = d < A.half;
        i = first ? d : d - A.half;
        partner = first ? d + A.half : d - A.half;
    }
    const float c = A.cs[p * A.cp + (long)i * A.cst];
    const float s = A.cs[p * A.cp + (long)(A.half + i) * A.cst];
    const float y = bf16_to_f32(row[partner]);
    const float va = first ? x : y;
    const float vb = first ? y : x;
    return bf16_to_f32(v10_rne_bf16(first ? va * c - vb * s : va * s + vb * c));
}

/* One wave64 (64 threads) per (segment, head); one lane per head column. */
__global__ __launch_bounds__(kArHd)
void attn_dense_rope_h64_kernel(ArArgs A) {
    __shared__ float sq[kArSeg][kArHd], sk[kArSeg][kArHd], sv[kArSeg][kArHd];
    __shared__ float sw[kArSeg][kArSeg], sinv[kArSeg];
    const int seg = (int)blockIdx.x;
    const int h   = (int)blockIdx.y;
    const int d   = (int)threadIdx.x;
    const long b0 = A.cu[seg];
    const int n   = (int)min((long)A.cu[seg + 1] - b0, (long)kArSeg);
    for (int r = 0; r < n; ++r) {
        const long m = b0 + r;
        const long p = A.pos[m];
        sq[r][d] = ar_rotate(A.q + m * A.qp + (long)h * kArHd, d, p, A);
        sk[r][d] = ar_rotate(A.k + m * A.kp + (long)h * kArHd, d, p, A);
        sv[r][d] = bf16_to_f32(A.v[m * A.vp + (long)h * kArHd + d]);
    }
    __syncthreads();
    if (d < n * n) {
        const int i = d / n;
        const int j = d - i * n;
        float dot = 0.0f;
        for (int c = 0; c < kArHd; ++c) dot += sq[i][c] * sk[j][c];
        sw[i][j] = dot * A.scale;
    }
    __syncthreads();
    if (d < n) {
        float mx = -INFINITY;
        for (int j = 0; j < n; ++j) mx = fmaxf(mx, sw[d][j]);
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float w = expf(sw[d][j] - mx);
            sw[d][j] = w;
            sum += w;
        }
        sinv[d] = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int j = 0; j < n; ++j) acc += sw[i][j] * sv[j][d];
        A.o[(b0 + i) * A.op + (long)h * kArHd + d] = v10_rne_bf16(acc * sinv[i]);
    }
}

/* ================================================================== scale_rows */

template <uint32_t NTHR>
__global__ __launch_bounds__(NTHR)
void scale_rows_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ sc,
                       const uint16_t* __restrict__ ad, uint16_t* __restrict__ y,
                       uint32_t M, uint32_t n, uint32_t x_ld, uint32_t s_ld,
                       uint32_t a_ld, uint32_t y_ld, int act) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float v0 = bf16_to_f32(sc[(size_t)m * s_ld]);
    const float v  = act == 1 ? (1.0f / (1.0f + __expf(-v0)))
                    : act == 2 ? (v0 > 20.0f ? v0 : log1pf(__expf(v0)))
                    : v0;
    for (uint32_t i = threadIdx.x; i < n; i += NTHR) {
        const uint16_t p = v10_rne_bf16(bf16_to_f32(x[(size_t)m * x_ld + i]) * v);
        y[(size_t)m * y_ld + i] =
            ad ? v10_rne_bf16(bf16_to_f32(p) + bf16_to_f32(ad[(size_t)m * a_ld + i])) : p;
    }
}

/* ================================================================== conv1d & conv_t1d (bf16) */

__device__ __forceinline__ int seq_of(const int* cu, int n_seq, int r) {
    int s = 0;
    while (s + 1 < n_seq && cu[s + 1] <= r) ++s;
    return s;
}

__device__ __forceinline__ float conv_act(float v, int act) {
    if (act == 1) return tanhf(v);
    if (act == 2) return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
    return v;
}

static inline int conv1d_act_code(const char* act) {
    if (!act || !std::strcmp(act, "none")) return 0;
    if (!std::strcmp(act, "tanh")) return 1;
    if (!std::strcmp(act, "clamp")) return 2;
    return -1;
}

/* Wave64-friendly BF16 Conv1D over canonical PyTorch [cout, cin, k] weights.
 * dim3(64, 4) block: all 64 lanes in a wave share the exact same output row (so x[ir, ci] is a
 * uniform scalar broadcast from L1) while sweeping 64 consecutive output channels co. */
__global__ __launch_bounds__(256)
void conv1d_bf16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                        const uint16_t* __restrict__ bias, const uint16_t* res,
                        const int* __restrict__ cu, uint16_t* y,
                        int n_seq, int rows, int cin, int cout, int k, int dil,
                        int pad, int stride, int cdiv, int x_ld, int y_ld, int res_ld, int act) {
    const int co  = (int)blockIdx.x * 64 + (int)threadIdx.x;
    const int row = (int)blockIdx.y * 4  + (int)threadIdx.y;
    if (co >= cout || row >= rows) return;

    const int sq = seq_of(cu, n_seq, row * stride * cdiv);
    const int s0 = cu[sq] / cdiv;
    const int s1 = cu[sq + 1] / cdiv;
    const size_t w_base = (size_t)co * (size_t)cin * (size_t)k;

    float acc = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        const int ir = row * stride + kk * dil - pad;
        if (ir < s0 || ir >= s1) continue;
        const uint16_t* xp = x + (size_t)ir * x_ld;
        for (int ci = 0; ci < cin; ++ci) {
            const float xv = bf16_to_f32(xp[ci]);
            const float wv = bf16_to_f32(w[w_base + (size_t)ci * k + kk]);
            acc = __builtin_fmaf(wv, xv, acc);
        }
    }
    if (bias) acc += bf16_to_f32(bias[co]);
    if (res)  acc += bf16_to_f32(res[(size_t)row * res_ld + co]);
    y[(size_t)row * y_ld + co] = v10_rne_bf16(conv_act(acc, act));
}

/* Wave64-friendly BF16 ConvTranspose1D over canonical PyTorch [cin, cout, k] weights.
 * dim3(64, 4) block: all 64 lanes in a wave share the same output row o while sweeping 64 co. */
__global__ __launch_bounds__(256)
void conv_t1d_bf16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                          const uint16_t* __restrict__ bias, const int* __restrict__ cu,
                          uint16_t* __restrict__ y,
                          int n_seq, int out_rows, int cin, int cout, int K,
                          int stride, int P, int x_ld, int y_ld) {
    const int co = (int)blockIdx.x * 64 + (int)threadIdx.x;
    const int o  = (int)blockIdx.y * 4  + (int)threadIdx.y;
    if (co >= cout || o >= out_rows) return;

    const int sq = seq_of(cu, n_seq, o / stride);
    const int i0 = cu[sq];
    const int i1 = cu[sq + 1];
    const int lo = o - i0 * stride;
    const int q  = (lo + P) / stride;
    const int rr = (lo + P) % stride;

    float acc = bf16_to_f32(bias[co]);
    for (int t = 0; rr + t * stride < K; ++t) {
        const int qi  = q - t;
        const int tap = rr + t * stride;
        if (qi < 0 || i0 + qi >= i1) continue;
        const uint16_t* xp = x + (size_t)(i0 + qi) * x_ld;
        for (int ci = 0; ci < cin; ++ci) {
            const float xv = bf16_to_f32(xp[ci]);
            const float wv = bf16_to_f32(w[((size_t)ci * cout + co) * K + tap]);
            acc = __builtin_fmaf(wv, xv, acc);
        }
    }
    y[(size_t)o * y_ld + co] = v10_rne_bf16(acc);
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int v10_rad_token_map(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data)
        return V10_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &tab = a->t[1], &y = a->t[2];
    const long nv = (long)v10_geti_or(a, "n_vocab", 0);
    const long M  = (long)rad_tensor_numel(&x);
    if (nv < 1 || rad_tensor_numel(&tab) != nv || M < 1 || rad_tensor_numel(&y) != M)
        return V10_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_I32 || tab.dtype != RAD_I32 || y.dtype != RAD_I32)
        return V10_NO(RAD_E_DTYPE);
    long is = 0, ts = 0, ys = 0;
    if (!lin_step(x, &is) || !lin_step(tab, &ts) || !lin_step(y, &ys))
        return V10_NO(RAD_E_SHAPE);
    const long blocks = (M + 255) / 256;
    hipLaunchKernelGGL(token_map_kernel,
                       dim3((unsigned)(blocks < 65535 ? blocks : 65535)), dim3(256), 0,
                       (hipStream_t)stream,
                       (const int32_t*)x.data, is, (const int32_t*)tab.data, ts,
                       (int32_t*)y.data, ys, M, nv);
    return hip_ok();
}

extern "C" int v10_rad_ds41_rope_rows(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data)
        return V10_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &cs = a->t[1], &pos = a->t[2];
    const long nh  = (long)v10_geti_or(a, "n_head", 0);
    const long hd  = (long)v10_geti_or(a, "head_dim", 0);
    const long rot = (long)v10_geti_or(a, "rot", 0);
    const long off = (long)v10_geti_or(a, "off", -1);
    const long inv = (long)v10_geti_or(a, "inverse", -1);
    const char* mode = v10_gets(a, "mode");
    if (!mode) return V10_NO(RAD_E_UNSUPPORTED);
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return V10_NO(RAD_E_UNSUPPORTED);
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd ||
        (inv != 0 && inv != 1) || nh * hd > INT_MAX)
        return V10_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_BF16 || cs.dtype != RAD_F32 || pos.dtype != RAD_I32)
        return V10_NO(RAD_E_DTYPE);
    if (x.rank != 2 || x.shape[0] < 1) return V10_NO(RAD_E_SHAPE);
    const long M = (long)x.shape[0];
    long ps = 0;
    if (!mat_bf16(x, M, nh * hd) || cs.rank != 2 || cs.shape[1] != rot ||
        rad_tensor_numel(&pos) != M || !lin_step(pos, &ps))
        return V10_NO(RAD_E_SHAPE);
    const long half  = rot / 2;
    const long pairs = nh * half;
    hipLaunchKernelGGL(ds41_rope_rows_kernel,
                       dim3((unsigned)((pairs + 255) / 256), grid_rows(M)), dim3(256), 0,
                       (hipStream_t)stream,
                       (uint16_t*)x.data, (long)x.stride[0],
                       (const float*)cs.data, (long)cs.stride[0], (long)cs.stride[1],
                       (const int32_t*)pos.data, ps, M, (long)cs.shape[0],
                       (int)hd, (int)half, (int)off, (int)pairs,
                       gptj ? 1 : 0, inv ? -1.0f : 1.0f);
    return hip_ok();
}

extern "C" int v10_rad_attn_dense_rope_h64(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return V10_NO(RAD_E_INVAL);
    const RadTensor *q = &a->t[0], *k = &a->t[1], *v = &a->t[2], *cs = &a->t[3];
    const RadTensor *pos = &a->t[4], *cu = &a->t[5], *o = &a->t[6];
    if (!q->data || !k->data || !v->data || !cs->data || !pos->data || !cu->data || !o->data)
        return V10_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        o->dtype != RAD_BF16 || cs->dtype != RAD_F32 || pos->dtype != RAD_I32 ||
        cu->dtype != RAD_I32)
        return V10_NO(RAD_E_DTYPE);
    const long long hd  = v10_geti_or(a, "head_dim", 0);
    const long long nh  = v10_geti_or(a, "n_head", 0);
    const long long rot = v10_geti_or(a, "rot", 0);
    const long long msl = v10_geti_or(a, "max_seqlen", 0);
    const char* mode    = v10_gets(a, "mode");
    if (!mode || (std::strcmp(mode, "gptj") && std::strcmp(mode, "neox")))
        return V10_NO(RAD_E_UNSUPPORTED);
    if (hd != kArHd || nh < 1 || rot < 2 || (rot & 1) || rot > hd || msl < 1 || msl > kArSeg)
        return V10_NO(RAD_E_SHAPE);
    long long tq = 0, hq = 0, ldq = 0, tk = 0, hk = 0, ldk = 0;
    long long tv = 0, hv = 0, ldv = 0, to = 0, ho = 0, ldo = 0;
    if (!v10_head_rows(q, hd, &tq, &hq, &ldq) || !v10_head_rows(k, hd, &tk, &hk, &ldk) ||
        !v10_head_rows(v, hd, &tv, &hv, &ldv) || !v10_head_rows(o, hd, &to, &ho, &ldo))
        return V10_NO(RAD_E_STRIDE);
    if (hq != nh || hk != nh || hv != nh || ho != nh || tk < tq || tv < tq || to < tq)
        return V10_NO(RAD_E_SHAPE);
    if (cs->rank != 2 || cs->shape[1] != rot || !v10_contig(pos) ||
        rad_tensor_numel(pos) < tq || !v10_contig(cu) || cu->rank != 1 || cu->shape[0] < 2 ||
        cu->shape[0] - 1 > 65535)
        return V10_NO(RAD_E_SHAPE);
    ArArgs A{};
    A.q = (const uint16_t*)q->data;
    A.k = (const uint16_t*)k->data;
    A.v = (const uint16_t*)v->data;
    A.qp = (long)ldq;
    A.kp = (long)ldk;
    A.vp = (long)ldv;
    A.cs = (const float*)cs->data;
    A.cp = (long)cs->stride[0];
    A.cst = (long)cs->stride[1];
    A.tab_rows = (long)cs->shape[0];
    A.pos = (const int32_t*)pos->data;
    A.cu = (const int32_t*)cu->data;
    A.o = (uint16_t*)o->data;
    A.op = (long)ldo;
    A.rot = (int)rot;
    A.half = (int)(rot / 2);
    A.gptj = std::strcmp(mode, "gptj") == 0;
    A.scale = (float)v10_getf(a, "scale", 1.0 / std::sqrt((double)hd));
    const dim3 grid((unsigned)(cu->shape[0] - 1), (unsigned)nh);
    hipLaunchKernelGGL(attn_dense_rope_h64_kernel, grid, dim3(kArHd), 0, (hipStream_t)stream, A);
    return hip_ok();
}

extern "C" int v10_rad_scale_rows(const RadArgs* a, RadStream stream) {
    const RadTensor* x  = v10_opt(a, 0);
    const RadTensor* sc = v10_opt(a, 1);
    const RadTensor* ad = v10_opt(a, 2);
    const RadTensor* y  = v10_opt(a, 3);
    if (!x || !sc || !y || !x->data || !sc->data || !y->data) return V10_NO(RAD_E_INVAL);
    if (ad && !ad->data) ad = nullptr;
    if (x->dtype != RAD_BF16 || sc->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return V10_NO(RAD_E_DTYPE);
    if (ad && ad->dtype != RAD_BF16) return V10_NO(RAD_E_DTYPE);
    const long long n = v10_geti_or(a, "n", 0);
    if (n <= 0) return V10_NO(RAD_E_SHAPE);
    const char* act = v10_gets(a, "act");
    const int ac = (act && !std::strcmp(act, "sigmoid"))  ? 1
                 : (act && !std::strcmp(act, "softplus")) ? 2 : 0;
    if (act && std::strcmp(act, "sigmoid") && std::strcmp(act, "softplus") &&
        std::strcmp(act, "none"))
        return V10_NO(RAD_E_INVAL);
    long long M = 0;
    const long long y_ld = v10_rows_pitch(y, n, &M);
    if (y_ld < 0 || M <= 0) return V10_NO(RAD_E_STRIDE);
    long long Mx = 0;
    const long long x_ld = v10_rows_pitch(x, n, &Mx);
    if (x_ld < 0 || Mx < M) return V10_NO(RAD_E_STRIDE);
    if (v10_numel(sc) < M) return V10_NO(RAD_E_SHAPE);
    long long a_ld = 0;
    if (ad) {
        long long Ma = 0;
        a_ld = v10_rows_pitch(ad, n, &Ma);
        if (a_ld < 0 || Ma < M) return V10_NO(RAD_E_STRIDE);
    }
    const long long s_ld = v10_stride(sc, 0) > 0 ? v10_stride(sc, 0) : 1;
    hipLaunchKernelGGL((scale_rows_kernel<256>), dim3((unsigned)M), dim3(256), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)x->data, (const uint16_t*)sc->data,
                       ad ? (const uint16_t*)ad->data : nullptr, (uint16_t*)y->data,
                       (uint32_t)M, (uint32_t)n, (uint32_t)x_ld, (uint32_t)(s_ld ? s_ld : 1),
                       (uint32_t)a_ld, (uint32_t)y_ld, ac);
    return hip_ok();
}

extern "C" int v10_rad_conv1d_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor *x = v10_opt(a, 0), *w = v10_opt(a, 1), *cu = v10_opt(a, 2);
    const RadTensor *res = v10_opt(a, 3), *y = v10_opt(a, 4), *b = v10_opt(a, 5);
    if (!x || !w || !cu || !y || !x->data || !w->data || !cu->data || !y->data)
        return V10_NO(RAD_E_INVAL);
    if (res && !res->data) res = nullptr;
    if (b && !b->data) b = nullptr;
    if (!v10_is_bf16(x) || !v10_is_bf16(w) || (b && !v10_is_bf16(b)) || !v10_is_bf16(y) ||
        (res && !v10_is_bf16(res)) || !v10_is_i32(cu))
        return V10_NO(RAD_E_DTYPE);
    if (!v10_contig(w) || (b && !v10_contig(b)) || !v10_contig(cu))
        return V10_NO(RAD_E_STRIDE);
    const long long cin    = v10_geti_or(a, "cin", 0);
    const long long cout   = v10_geti_or(a, "cout", 0);
    const long long k      = v10_geti_or(a, "k", 0);
    const long long dil    = v10_geti_or(a, "dil", 1);
    const long long causal = v10_geti_or(a, "causal", 0);
    const long long st     = v10_geti_or(a, "stride", 1);
    const long long pp     = v10_geti_or(a, "pad", -1);
    const long long cd     = v10_geti_or(a, "cu_div", 1);
    const int act          = conv1d_act_code(v10_gets(a, "act"));
    if (act < 0) return V10_NO(RAD_E_INVAL);
    const bool padded = pp >= 0;
    if (cin <= 0 || cout <= 0 || k <= 0 || (!causal && st <= 1 && (k & 1) == 0) || dil <= 0 ||
        causal < 0 || causal > 1 || st < 1 || (pp >= 0 && (causal || cd != 1)) ||
        (st > 1 && pp < 0 && (!causal || dil * (k - 1) + 1 < st)) || cd < 1)
        return V10_NO(RAD_E_SHAPE);
    long long rx = 0, ry = 0, rr = 0;
    const long long xl = v10_rows_pitch(x, cin, &rx);
    const long long yl = v10_rows_pitch(y, cout, &ry);
    const long long rl = res ? v10_rows_pitch(res, cout, &rr) : 0;
    if (xl < 0 || yl < 0 || rl < 0) return V10_NO(RAD_E_STRIDE);
    const long long n_seq = v10_numel(cu) - 1;
    if (n_seq <= 0 || ry <= 0 || (!padded && rx < ry * st) || (res && rr < ry) ||
        v10_numel(w) < cout * cin * k || (b && v10_numel(b) < cout))
        return V10_NO(RAD_E_SHAPE);
    if (padded && (ry != (rx + 2 * pp - dil * (k - 1) - 1) / st + 1 || (st > 1 && n_seq != 1)))
        return V10_NO(RAD_E_SHAPE);
    const int pad  = (int)(padded ? pp : (causal ? dil * (k - 1) + 1 - st : dil * (k - 1) / 2));
    const int cdiv = (int)(padded ? 1 : cd);
    const dim3 grid((unsigned)((cout + 63) / 64), (unsigned)((ry + 3) / 4));
    hipLaunchKernelGGL(conv1d_bf16_kernel, grid, dim3(64, 4), 0, (hipStream_t)stream,
                       (const uint16_t*)x->data, (const uint16_t*)w->data,
                       b ? (const uint16_t*)b->data : nullptr,
                       res ? (const uint16_t*)res->data : nullptr,
                       (const int*)cu->data, (uint16_t*)y->data,
                       (int)n_seq, (int)ry, (int)cin, (int)cout, (int)k, (int)dil,
                       pad, (int)st, cdiv, (int)xl, (int)yl, (int)rl, act);
    return hip_ok();
}

extern "C" int v10_rad_conv_t1d_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor *x = v10_opt(a, 0), *w = v10_opt(a, 1), *b = v10_opt(a, 2);
    const RadTensor *cu = v10_opt(a, 3), *y = v10_opt(a, 4);
    if (!x || !w || !b || !cu || !y || !x->data || !w->data || !b->data || !cu->data || !y->data)
        return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(x) || !v10_is_bf16(w) || !v10_is_bf16(b) || !v10_is_bf16(y) ||
        !v10_is_i32(cu))
        return V10_NO(RAD_E_DTYPE);
    if (!v10_contig(w) || !v10_contig(b) || !v10_contig(cu))
        return V10_NO(RAD_E_STRIDE);
    const long long cin  = v10_geti_or(a, "cin", 0);
    const long long cout = v10_geti_or(a, "cout", 0);
    const long long st   = v10_geti_or(a, "stride", 0);
    const long long K    = v10_geti_or(a, "k", 2 * st);
    const long long pad  = v10_geti_or(a, "pad", -1);
    const long long P    = pad >= 0 ? pad : (K - st) / 2;
    if (cin <= 0 || cout <= 0 || st <= 0 || K < st || (pad < 0 && ((K - st) & 1)))
        return V10_NO(RAD_E_SHAPE);
    long long rx = 0, ry = 0;
    const long long xl = v10_rows_pitch(x, cin, &rx);
    const long long yl = v10_rows_pitch(y, cout, &ry);
    if (xl < 0 || yl < 0) return V10_NO(RAD_E_STRIDE);
    const long long n_seq = v10_numel(cu) - 1;
    if (n_seq <= 0 || rx <= 0 || ry < rx * st ||
        v10_numel(w) < cin * cout * K || v10_numel(b) < cout)
        return V10_NO(RAD_E_SHAPE);
    const long long out_rows = rx * st;
    const dim3 grid((unsigned)((cout + 63) / 64), (unsigned)((out_rows + 3) / 4));
    hipLaunchKernelGGL(conv_t1d_bf16_kernel, grid, dim3(64, 4), 0, (hipStream_t)stream,
                       (const uint16_t*)x->data, (const uint16_t*)w->data,
                       (const uint16_t*)b->data, (const int*)cu->data,
                       (uint16_t*)y->data,
                       (int)n_seq, (int)out_rows, (int)cin, (int)cout, (int)K,
                       (int)st, (int)P, (int)xl, (int)yl);
    return hip_ok();
}
