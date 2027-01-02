/* v10_gemm_bias_bf16.hip -- Biased BF16 GEMM (gemm_nt_bias, dtype="bf16") for Vega 10 (MI25, gfx900).
 *
 *   Y[M, N] = [res[M, N] +] act(A[M, K] @ B[N, K]^T [+ bias[N]])
 *
 * Each epilogue step (dot + bias, optional act, optional res) rounds to BF16 in f32,
 * matching libref/ref_gemm.cpp and the unfused tensor chain bit-for-bit.
 * Supports all 7 schema activations: none, gelu, gelu_tanh, lrelu, mish, sigmoid, lrelu001;
 * optional bf16/f32 bias; optional bf16 residual (including res == Y aliasing); any M, N, K >= 1.
 */
#include "v10_common.h"
#include "v10_args.h"
#include "v10_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kBiasTileThr = 256;
constexpr int kBiasKC      = 32;
constexpr int kBiasPad     = kBiasKC / 2 + 1; /* 17 dwords: odd stride avoids LDS bank conflicts */

template <bool ALIGNED16>
__device__ __forceinline__ v10_u32x4 load_bf16x8_bias(const uint16_t* __restrict__ row, int k, int K) {
    if constexpr (ALIGNED16) {
        if (k <= K - 8) {
            return *(const __attribute__((address_space(1))) v10_u32x4*)(row + k);
        }
    }
    uint32_t d[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = k + 2 * i;
        const uint32_t lo = (c < K) ? ldg_u16(row + c) : 0u;
        const uint32_t hi = (c + 1 < K) ? ldg_u16(row + c + 1) : 0u;
        d[i] = lo | (hi << 16);
    }
    return v10_u32x4{ d[0], d[1], d[2], d[3] };
}

__device__ __forceinline__ uint16_t gemm_bias_epilogue(
    float acc, const void* __restrict__ bias, int bias_f32,
    const uint16_t* res, int m, int n, int res_ld, int act) {
    float v = acc;
    if (bias) {
        const float bv = bias_f32
            ? ldg_f32(static_cast<const float*>(bias) + n)
            : bf16_to_f32((uint16_t)ldg_u16(static_cast<const uint16_t*>(bias) + n));
        v = v + bv;
    }
    uint16_t h = f32_to_bf16(v);
    if (act != 0) {
        v = bf16_to_f32(h);
        if (act == 1) {
            v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
        } else if (act == 2) {
            const float k0 = 0.7978845608028654f, k1 = 0.044715f;
            v = 0.5f * v * (1.0f + tanhf(k0 * (v + k1 * v * v * v)));
        } else if (act == 3) {
            v = (v < 0.0f) ? (0.2f * v) : v;
        } else if (act == 4) {
            const float sp = (v > 20.0f) ? v : log1pf(expf(v));
            v = v * tanhf(sp);
        } else if (act == 5) {
            v = 1.0f / (1.0f + expf(-v));
        } else if (act == 6) {
            v = (v < 0.0f) ? (0.01f * v) : v;
        }
        h = f32_to_bf16(v);
    }
    if (res) {
        const float rv = bf16_to_f32(res[(size_t)m * res_ld + n]);
        h = f32_to_bf16(rv + bf16_to_f32(h));
    }
    return h;
}

template <int TM, int TN, bool ALIGNED16>
__device__ __forceinline__ void gemm_bias_bf16_tiled_body(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const void* __restrict__ bias, int bias_f32,
    const uint16_t* res, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int res_ld, int y_ld, int act) {
    constexpr int RM = TM / 16;
    constexpr int RN = TN / 16;
    constexpr int kChunksA = TM * (kBiasKC / 8);
    constexpr int kChunksB = TN * (kBiasKC / 8);

    __shared__ uint32_t sA[TM][kBiasPad];
    __shared__ uint32_t sB[TN][kBiasPad];

    const int tid = (int)threadIdx.x;
    const int tr  = tid >> 4;
    const int tc  = tid & 15;
    const int m0  = (int)blockIdx.y * TM;
    const int n0  = (int)blockIdx.x * TN;

    float acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i) {
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += kBiasKC) {
#pragma unroll
        for (int idx = tid; idx < kChunksA; idx += kBiasTileThr) {
            const int r  = idx >> 2;
            const int c8 = idx & 3;
            const int m  = m0 + r;
            const int k  = k0 + c8 * 8;
            const v10_u32x4 v = (m < M && k < K)
                ? load_bf16x8_bias<ALIGNED16>(A + (size_t)m * a_ld, k, K)
                : v10_u32x4{ 0u, 0u, 0u, 0u };
            sA[r][c8 * 4 + 0] = v.x;
            sA[r][c8 * 4 + 1] = v.y;
            sA[r][c8 * 4 + 2] = v.z;
            sA[r][c8 * 4 + 3] = v.w;
        }
#pragma unroll
        for (int idx = tid; idx < kChunksB; idx += kBiasTileThr) {
            const int r  = idx >> 2;
            const int c8 = idx & 3;
            const int n  = n0 + r;
            const int k  = k0 + c8 * 8;
            const v10_u32x4 v = (n < N && k < K)
                ? load_bf16x8_bias<ALIGNED16>(B + (size_t)n * b_ld, k, K)
                : v10_u32x4{ 0u, 0u, 0u, 0u };
            sB[r][c8 * 4 + 0] = v.x;
            sB[r][c8 * 4 + 1] = v.y;
            sB[r][c8 * 4 + 2] = v.z;
            sB[r][c8 * 4 + 3] = v.w;
        }
        __syncthreads();

#pragma unroll
        for (int kc = 0; kc < kBiasKC / 2; ++kc) {
            uint32_t ap[RM], bp[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) ap[i] = sA[tr + i * 16][kc];
#pragma unroll
            for (int j = 0; j < RN; ++j) bp[j] = sB[tc + j * 16][kc];

            float bt[RN];
#pragma unroll
            for (int j = 0; j < RN; ++j) bt[j] = bf16w_lo(bp[j]);
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float a = bf16w_lo(ap[i]);
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = acc[i][j] + a * bt[j];
            }

#pragma unroll
            for (int j = 0; j < RN; ++j) bt[j] = bf16w_hi(bp[j]);
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float a = bf16w_hi(ap[i]);
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = acc[i][j] + a * bt[j];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) {
                Y[(size_t)m * y_ld + n] = gemm_bias_epilogue(
                    acc[i][j], bias, bias_f32, res, m, n, res_ld, act);
            }
        }
    }
}

template <bool ALIGNED16>
__global__ __launch_bounds__(kBiasTileThr) V10_WAVES(3) void gemm_bias_bf16_tiled64_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const void* __restrict__ bias, int bias_f32,
    const uint16_t* res, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int res_ld, int y_ld, int act) {
    gemm_bias_bf16_tiled_body<64, 64, ALIGNED16>(
        A, B, bias, bias_f32, res, Y, M, N, K, a_ld, b_ld, res_ld, y_ld, act);
}

template <bool ALIGNED16>
__global__ __launch_bounds__(kBiasTileThr) void gemm_bias_bf16_tiled128_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const void* __restrict__ bias, int bias_f32,
    const uint16_t* res, uint16_t* Y,
    int M, int N, int K, int a_ld, int b_ld, int res_ld, int y_ld, int act) {
    gemm_bias_bf16_tiled_body<128, 128, ALIGNED16>(
        A, B, bias, bias_f32, res, Y, M, N, K, a_ld, b_ld, res_ld, y_ld, act);
}

static long long bias_rows_pitch(const RadTensor* t, long long width, long long* rows) {
    if (!t || t->rank < 1 || width <= 0) return -1;
    const long long nel = v10_numel(t);
    if (nel <= 0 || (nel % width) != 0) return -1;
    *rows = nel / width;
    if (t->rank == 1) return (t->shape[0] <= 1 || t->stride[0] == 1) ? width : -1;
    if (t->shape[t->rank - 1] == width) {
        if (t->stride[t->rank - 1] != 1) return -1;
        if (*rows > 1 && t->stride[t->rank - 2] < width) return -1;
        for (int i = (int)t->rank - 2; i >= 1; --i) {
            if (t->shape[i - 1] > 1 && t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
        }
        return t->stride[t->rank - 2];
    }
    if (v10_contig(t)) return width;
    return -1;
}

static int parse_bias_act(const RadArgs* a) {
    const char* s = v10_gets(a, "act");
    if (!s || !s[0] || std::strcmp(s, "none") == 0) return 0;
    if (std::strcmp(s, "gelu") == 0)      return 1;
    if (std::strcmp(s, "gelu_tanh") == 0) return 2;
    if (std::strcmp(s, "lrelu") == 0)     return 3;
    if (std::strcmp(s, "mish") == 0)      return 4;
    if (std::strcmp(s, "sigmoid") == 0)   return 5;
    if (std::strcmp(s, "lrelu001") == 0)  return 6;
    return -1;
}

}  /* namespace */

/* 5-operand gemm_nt_bias schema: [a, b, bias?, res?, y]. */
extern "C" int v10_rad_gemm_bias_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return V10_NO(RAD_E_INVAL);
    const char* dt = v10_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V10_NO(RAD_E_DTYPE);

    const RadTensor* A    = v10_opt(a, 0);
    const RadTensor* B    = v10_opt(a, 1);
    const RadTensor* bias = v10_opt(a, 2);
    const RadTensor* res  = v10_opt(a, 3);
    const RadTensor* Y    = v10_opt(a, 4);
    if (!A || !B || !Y) return V10_NO(RAD_E_INVAL);
    if (!v10_is_bf16(A) || !v10_is_bf16(B) || !v10_is_bf16(Y)) return V10_NO(RAD_E_DTYPE);
    if (bias && !v10_is_bf16(bias) && !v10_is_f32(bias)) return V10_NO(RAD_E_DTYPE);
    if (res && !v10_is_bf16(res)) return V10_NO(RAD_E_DTYPE);

    const int act = parse_bias_act(a);
    if (act < 0) return V10_NO(RAD_E_INVAL);

    const long long N = v10_geti_or(a, "N", B->rank >= 2 ? v10_dim(B, (int)B->rank - 2) : 0);
    const long long K = v10_geti_or(a, "K", B->rank >= 2 ? v10_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < 1 || N > 65535LL * 64LL || K > (0x7fffffffLL - kBiasKC)) return V10_NO(RAD_E_SHAPE);

    long long arows = 0, brows = 0, yrows = 0, rrows = 0;
    const long long a_ld = bias_rows_pitch(A, K, &arows);
    const long long b_ld = bias_rows_pitch(B, K, &brows);
    const long long y_ld = bias_rows_pitch(Y, N, &yrows);
    const long long r_ld = res ? bias_rows_pitch(res, N, &rrows) : 0;
    if (a_ld < 0 || b_ld < 0 || y_ld < 0 || r_ld < 0) return V10_NO(RAD_E_STRIDE);
    const long long M = yrows;
    if (M < 1 || M > 65535LL * 64LL || arows < M || brows != N || (res && rrows < M))
        return V10_NO(RAD_E_SHAPE);
    if (a_ld > 0x7fffffffLL || b_ld > 0x7fffffffLL || y_ld > 0x7fffffffLL || r_ld > 0x7fffffffLL)
        return V10_NO(RAD_E_STRIDE);
    if (bias && v10_numel(bias) != N) return V10_NO(RAD_E_SHAPE);
    if (bias && !v10_contig(bias)) return V10_NO(RAD_E_STRIDE);
    if (!v10_aligned(v10_p(A), 2u) || !v10_aligned(v10_p(B), 2u) || !v10_aligned(v10_wp(Y), 2u))
        return V10_NO(RAD_E_ALIGN);
    if (res && !v10_aligned(v10_p(res), 2u)) return V10_NO(RAD_E_ALIGN);
    if (bias && !v10_aligned(v10_p(bias), v10_is_f32(bias) ? 4u : 2u)) return V10_NO(RAD_E_ALIGN);

    const uint16_t* Ap  = static_cast<const uint16_t*>(v10_p(A));
    const uint16_t* Bp  = static_cast<const uint16_t*>(v10_p(B));
    const void*     bp  = bias ? v10_p(bias) : nullptr;
    const int       bf32 = (bias && v10_is_f32(bias)) ? 1 : 0;
    const uint16_t* rp  = res ? static_cast<const uint16_t*>(v10_p(res)) : nullptr;
    uint16_t*       Yp  = static_cast<uint16_t*>(v10_wp(Y));

    const bool aligned16 = v10_aligned(Ap, 16u) && v10_aligned(Bp, 16u) &&
                           ((a_ld & 7) == 0) && ((b_ld & 7) == 0);
    hipStream_t st = static_cast<hipStream_t>(stream);

    if (M <= 64 || N <= 1024) {
        const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        if (aligned16) {
            gemm_bias_bf16_tiled64_kernel<true><<<grid, dim3(kBiasTileThr), 0, st>>>(
                Ap, Bp, bp, bf32, rp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)r_ld, (int)y_ld, act);
        } else {
            gemm_bias_bf16_tiled64_kernel<false><<<grid, dim3(kBiasTileThr), 0, st>>>(
                Ap, Bp, bp, bf32, rp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)r_ld, (int)y_ld, act);
        }
    } else {
        const dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 127) / 128));
        if (aligned16) {
            gemm_bias_bf16_tiled128_kernel<true><<<grid, dim3(kBiasTileThr), 0, st>>>(
                Ap, Bp, bp, bf32, rp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)r_ld, (int)y_ld, act);
        } else {
            gemm_bias_bf16_tiled128_kernel<false><<<grid, dim3(kBiasTileThr), 0, st>>>(
                Ap, Bp, bp, bf32, rp, Yp, (int)M, (int)N, (int)K,
                (int)a_ld, (int)b_ld, (int)r_ld, (int)y_ld, act);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
