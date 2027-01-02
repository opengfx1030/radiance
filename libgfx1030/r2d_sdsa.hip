/* r2d_sdsa.hip -- gfx1030 (RDNA2, wave32) SDSA Lightning Indexer kernels for mistrallarge5:
 *   - dsa_index_store:  scatter FP8 indexer keys + F32 scales into paged U8 cache
 *   - dsa_token_score:  wave32 software-E4M3 Lightning Indexer ReLU dot-product scoring
 *   - dsa_token_select: wave32 deterministic 4-pass radix top-k union local window -> slots
 */
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_chain.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_plugin.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {


/* -------------------------------------------------------------------------- device helpers */

__device__ __forceinline__ uint32_t nc_wave_prefix_u32(uint32_t v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    v += __builtin_amdgcn_update_dpp(0u, v, 0x111, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x112, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x114, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x118, 0xf, 0xf, true);
    const uint32_t hi_add = (uint32_t)__builtin_amdgcn_readlane((int)v, 15);
    if (lane >= 16) v += hi_add;
    return v;
#else
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t u = __shfl_up(v, d, 32);
        if (lane >= d) v += u;
    }
    return v;
#endif
}

__device__ __forceinline__ uint32_t nc_wave_suffix_u32(uint32_t v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    v += __builtin_amdgcn_update_dpp(0u, v, 0x101, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x102, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x104, 0xf, 0xf, true);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x108, 0xf, 0xf, true);
    const uint32_t lo_add = (uint32_t)__builtin_amdgcn_readlane((int)v, 16);
    if (lane < 16) v += lo_add;
    return v;
#else
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t u = __shfl_down(v, d, 32);
        if (lane + d < 32) v += u;
    }
    return v;
#endif
}

__device__ __forceinline__ uint32_t nc_bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* ========================================================================== dsa_index_store */

__device__ __forceinline__ void dsa_index_store_body(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int n, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const int32_t slot = sm[(long)m * smp];
    if (slot < 0 || (long)slot >= pages * bs) return;

    const long page = (long)(slot / bs), off = (long)(slot % bs);
    uint8_t* dst = cache + page * cp + off * ct;
    for (int d = lane * 4; d < n; d += 128)
        *(uint32_t*)(dst + d) = nc_bytes4(k + (long)m * kp + d);
    if (lane == 0) *(float*)(dst + n) = ks[(long)m * ksp];
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(128) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int n, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_index_store_body(k, ks, sm, cache, M, n, bs, pages, kp, ksp, smp, cp, ct);
    if constexpr (CH::on) r2d_chain_done();
}

/* ========================================================================== dsa_token_score */

struct DsaScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0, heads, n;
    float norm;
};

__global__ __launch_bounds__(64) void dsa_rebase_cu_kernel(
    const int32_t* __restrict__ cu, int32_t* __restrict__ out,
    long cs, long os, int count, int row0) {
    for (int i = (int)threadIdx.x; i < count; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
}

typedef _Float16 nc_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float nc_fdot2(float acc, uint32_t a, uint32_t b) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(nc_f16x2, a),
                                  __builtin_bit_cast(nc_f16x2, b), acc, false);
}
__device__ __forceinline__ uint16_t nc_e4m3_to_f16(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 8;
    const uint32_t a = b & 0x7Fu;
    const uint32_t norm = (a << 7) + 0x2000u;
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, a & 7u) << 8;
#else
    const uint32_t tbl = (a < 4u) ? 0x1e1c1800u : 0x23222120u;
    const uint32_t sub = ((tbl >> ((a & 3u) << 3)) & 0xFFu) << 8;
#endif
    const uint32_t m = (a < 8u) ? sub : norm;
    return (uint16_t)(s | ((a == 0x7Fu) ? 0x7e00u : m));
}
__device__ __forceinline__ uint32_t nc_e4m3_pair_f16x2(uint32_t lo, uint32_t hi) {
    return (uint32_t)nc_e4m3_to_f16(lo) | ((uint32_t)nc_e4m3_to_f16(hi) << 16);
}
#ifdef __HIP_DEVICE_COMPILE__
__device__ __forceinline__ uint32_t nc_lut_pair_d16(const uint16_t* lut, uint32_t b0, uint32_t b1) {
    uint32_t out;
    const uint32_t a0 = (uint32_t)(uintptr_t)(lut + b0);
    const uint32_t a1 = (uint32_t)(uintptr_t)(lut + b1);
    asm volatile("ds_read_u16 %0, %1\n\t"
                 "ds_read_u16_d16_hi %0, %2"
                 : "=&v"(out)
                 : "v"(a0), "v"(a1)
                 : "memory");
    return out;
}
#else
__device__ __forceinline__ uint32_t nc_lut_pair_d16(const uint16_t* lut, uint32_t b0, uint32_t b1) {
    return (uint32_t)lut[b0] | ((uint32_t)lut[b1] << 16);
}
#endif

/* 2D register-tiled prefill kernel for NemoChonk DSA (heads=4, n=128, rows>=16):
 * QT=8 query rows x KT=4 keys/lane (512 keys/WG, blockDim=128).
 * Eliminates sh_k staging & inner-loop barriers, uses a 512 B E4M3->FP16 LDS LUT
 * to keep VALU focused on v_dot2c_f32_f16, and swizzles grid(Q_tiles, K_tiles)
 * so all query tiles share each 512-key block hot in L2 cache (~2.5x vs 1lpk<8>). */
__global__ __launch_bounds__(128) void dsa_token_score_h4_n128_2d_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int QT = 8;
    constexpr int KT = 4;
    constexpr int kBlockKeys = 128 * KT;

    __shared__ uint32_t sh_q[QT][4][64];
    __shared__ float    sh_cf[QT][4];
    __shared__ uint16_t sh_lut[256];
    __shared__ int      sh_seq[QT], sh_rem[QT], sh_all_same, sh_max_rem;

    const int tid  = (int)threadIdx.x;
    const int o_r0 = (int)blockIdx.x * QT;
    const int nq   = min(QT, m.rows - o_r0);
    const int tb   = (int)blockIdx.y * kBlockKeys;

    if (tid < QT) {
        int s = -1, rem = 0;
        if (tid < nq) {
            const int r = m.row0 + o_r0 + tid;
            for (int i = 0; i < m.seqs; ++i) {
                if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
            const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[tid] = s;
        sh_rem[tid] = rem;
    }
    lds_barrier();

    if (tid == 0) {
        int s0 = sh_seq[0];
        bool same = (s0 >= 0);
        int mrem = 0;
        for (int qi = 0; qi < nq; ++qi) {
            if (sh_rem[qi] > mrem) mrem = sh_rem[qi];
            if (sh_seq[qi] != s0) same = false;
        }
        sh_all_same = same ? 1 : 0;
        sh_max_rem  = mrem;
    }
    lds_barrier();

    const int max_rem = sh_max_rem;
    if (tb >= max_rem) {
        for (int qi = 0; qi < nq; ++qi) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
            }
        }
        return;
    }

    const int bs = m.bs;
    const bool bs_pow2  = (bs & (bs - 1)) == 0;
    const int  bs_shift = bs_pow2 ? __builtin_ctz((unsigned)bs) : 0;
    const int  bs_mask  = bs - 1;
    const bool fast_b16 = (bs == 16 && m.btc == 1);

    if (sh_all_same) {
        sh_lut[tid]       = nc_e4m3_to_f16((uint32_t)tid);
        sh_lut[tid + 128] = nc_e4m3_to_f16((uint32_t)(tid + 128));

        for (int idx = tid; idx < QT * 4 * 32; idx += 128) {
            const int c  = idx & 31;
            const int h  = (idx >> 5) & 3;
            const int qi = idx >> 7;
            uint32_t x = 0u, y = 0u;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                const uint32_t qw = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + c * 4);
                x = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
                y = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            }
            sh_q[qi][h][c * 2 + 0] = x;
            sh_q[qi][h][c * 2 + 1] = y;
        }
        if (tid < QT * 4) {
            const int qi = tid >> 2;
            const int h  = tid & 3;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                sh_cf[qi][h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                               gate[(long)r * m.gr + (long)h * m.gc];
            } else {
                sh_cf[qi][h] = 0.0f;
            }
        }
        lds_barrier();

        const int32_t* bt_row = bt + (long)sh_seq[0] * m.btr;
        const uint8_t* kp_ptr[KT];
        float ksc[KT];
        int my_tok[KT];
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = tb + k * 128 + tid;
            my_tok[k] = tok;
            int p = -1;
            if (tok < m.cols && tok < max_rem) {
                if (fast_b16) {
                    p = bt_row[(long)(tok >> 4)];
                } else {
                    const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                    p = bt_row[(long)blk * m.btc];
                }
                if (p >= m.pages) p = -1;
            }
            if (p >= 0) {
                const int off = fast_b16 ? (tok & 15) : (bs_pow2 ? (tok & bs_mask) : (tok % bs));
                const uint8_t* ptr = cache + (long)p * m.kp + (long)off * m.kt;
                kp_ptr[k] = ptr;
                std::memcpy(&ksc[k], ptr + 128, 4);
            } else {
                kp_ptr[k] = nullptr;
                ksc[k] = 0.0f;
            }
        }

        float acc[QT][4][KT];
#pragma unroll
        for (int qi = 0; qi < QT; ++qi)
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int k = 0; k < KT; ++k)
                    acc[qi][h][k] = 0.0f;

#pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            uint4 kv[KT];
#pragma unroll
            for (int k = 0; k < KT; ++k) {
                if (kp_ptr[k]) std::memcpy(&kv[k], kp_ptr[k] + iter * 16, 16);
                else kv[k] = make_uint4(0u, 0u, 0u, 0u);
            }
            const int qb = iter * 8;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t kh[KT][2];
#pragma unroll
                for (int k = 0; k < KT; ++k) {
                    const uint32_t w = (r == 0) ? kv[k].x
                                     : (r == 1) ? kv[k].y
                                     : (r == 2) ? kv[k].z : kv[k].w;
                    kh[k][0] = nc_lut_pair_d16(sh_lut, w & 0xffu, (w >> 8) & 0xffu);
                    kh[k][1] = nc_lut_pair_d16(sh_lut, (w >> 16) & 0xffu, w >> 24);
                }
                const int qo = qb + r * 2;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        uint2 qv;
                        std::memcpy(&qv, &sh_q[qi][h][qo], 8);
#pragma unroll
                        for (int k = 0; k < KT; ++k) {
                            float a = acc[qi][h][k];
                            a = nc_fdot2(a, qv.x, kh[k][0]);
                            a = nc_fdot2(a, qv.y, kh[k][1]);
                            acc[qi][h][k] = a;
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = my_tok[k];
            if (tok < m.cols) {
                const float kn = ksc[k] * m.norm;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
                    if (qi < nq) {
                        if (!kp_ptr[k] || tok >= sh_rem[qi]) {
                            out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
                        } else {
                            const float sum = fmaxf(acc[qi][0][k], 0.0f) * sh_cf[qi][0]
                                            + fmaxf(acc[qi][1][k], 0.0f) * sh_cf[qi][1]
                                            + fmaxf(acc[qi][2][k], 0.0f) * sh_cf[qi][2]
                                            + fmaxf(acc[qi][3][k], 0.0f) * sh_cf[qi][3];
                            out[(long)(o_r0 + qi) * m.op + tok] = sum * kn;
                        }
                    }
                }
            }
        }
        return;
    }

    /* Mixed-seq boundary fallback (non-unrolled to keep hot-path ISA compact). */
    const int lane = tid & 31;
    const int d = lane << 2;
    for (int qi = 0; qi < nq; ++qi) {
        const int o_r = o_r0 + qi;
        const int seq = sh_seq[qi];
        const int rem = sh_rem[qi];
        if (seq < 0 || tb >= rem) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)o_r * m.op + tok] = -INFINITY;
            }
            continue;
        }
        const int r = m.row0 + o_r;
        const uint8_t* q_row = q + (long)r * m.qr + d;
        uint32_t qh[4][2];
        float cf[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t qw = nc_bytes4(q_row + (long)h * m.qh);
            qh[h][0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
            qh[h][1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            cf[h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                    gate[(long)r * m.gr + (long)h * m.gc];
        }
        const int32_t* bt_row = bt + (long)seq * m.btr;
        const int wave = tid >> 5;
        for (int kb = wave; kb < kBlockKeys; kb += 4) {
            const int tok = tb + kb;
            if (tok >= m.cols) continue;
            int p = -1;
            if (tok < rem) {
                const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                p = bt_row[(long)blk * m.btc];
                if (p >= m.pages) p = -1;
            }
            if (p < 0) {
                if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
                continue;
            }
            const int off = bs_pow2 ? (tok & bs_mask) : (tok % bs);
            const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
            const uint32_t kw = nc_bytes4(kp + d);
            const uint32_t kh0 = nc_e4m3_pair_f16x2(kw & 0xffu, (kw >> 8) & 0xffu);
            const uint32_t kh1 = nc_e4m3_pair_f16x2((kw >> 16) & 0xffu, kw >> 24);
            float d0 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[0][0], kh0), qh[0][1], kh1));
            float d1 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[1][0], kh0), qh[1][1], kh1));
            float d2 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[2][0], kh0), qh[2][1], kh1));
            float d3 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[3][0], kh0), qh[3][1], kh1));
            if (lane == 0) {
                float ksc;
                std::memcpy(&ksc, kp + 128, 4);
                const float sum = fmaxf(d0, 0.0f) * cf[0] + fmaxf(d1, 0.0f) * cf[1]
                                + fmaxf(d2, 0.0f) * cf[2] + fmaxf(d3, 0.0f) * cf[3];
                out[(long)o_r * m.op + tok] = sum * ksc * m.norm;
            }
        }
    }
}

/* Templated zero-sh_k, zero-inner-barrier 2D sh_lut kernel for decode/verify (rows < 16).
 * KT=2 (256 keys/WG) doubles WG count at 16K-131K ctx and lowers VGPR pressure vs 1lpk. */
template <int QT, int KT>
__global__ __launch_bounds__(128) void dsa_token_score_h4_n128_dec2d_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int kBlockKeys = 128 * KT;

    __shared__ uint32_t sh_q[QT][4][64];
    __shared__ float    sh_cf[QT][4];
    __shared__ uint16_t sh_lut[256];
    __shared__ int      sh_seq[QT], sh_rem[QT], sh_all_same, sh_max_rem;

    const int tid  = (int)threadIdx.x;
    const int o_r0 = (int)blockIdx.x * QT;
    const int nq   = min(QT, m.rows - o_r0);
    const int tb   = (int)blockIdx.y * kBlockKeys;

    if (tid < QT) {
        int s = -1, rem = 0;
        if (tid < nq) {
            const int r = m.row0 + o_r0 + tid;
            for (int i = 0; i < m.seqs; ++i) {
                if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
            const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[tid] = s;
        sh_rem[tid] = rem;
    }
    lds_barrier();

    if (tid == 0) {
        int s0 = sh_seq[0];
        bool same = (s0 >= 0);
        int mrem = 0;
        for (int qi = 0; qi < nq; ++qi) {
            if (sh_rem[qi] > mrem) mrem = sh_rem[qi];
            if (sh_seq[qi] != s0) same = false;
        }
        sh_all_same = same ? 1 : 0;
        sh_max_rem  = mrem;
    }
    lds_barrier();

    const int max_rem = sh_max_rem;
    if (tb >= max_rem) {
        for (int qi = 0; qi < nq; ++qi) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
            }
        }
        return;
    }

    const int bs = m.bs;
    const bool bs_pow2  = (bs & (bs - 1)) == 0;
    const int  bs_shift = bs_pow2 ? __builtin_ctz((unsigned)bs) : 0;
    const int  bs_mask  = bs - 1;
    const bool fast_b16 = (bs == 16 && m.btc == 1);

    if (sh_all_same) {
        sh_lut[tid]       = nc_e4m3_to_f16((uint32_t)tid);
        sh_lut[tid + 128] = nc_e4m3_to_f16((uint32_t)(tid + 128));

        for (int idx = tid; idx < QT * 4 * 32; idx += 128) {
            const int c  = idx & 31;
            const int h  = (idx >> 5) & 3;
            const int qi = idx >> 7;
            uint32_t x = 0u, y = 0u;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                const uint32_t qw = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + c * 4);
                x = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
                y = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            }
            sh_q[qi][h][c * 2 + 0] = x;
            sh_q[qi][h][c * 2 + 1] = y;
        }
        if (tid < QT * 4) {
            const int qi = tid >> 2;
            const int h  = tid & 3;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                sh_cf[qi][h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                               gate[(long)r * m.gr + (long)h * m.gc];
            } else {
                sh_cf[qi][h] = 0.0f;
            }
        }
        lds_barrier();

        const int32_t* bt_row = bt + (long)sh_seq[0] * m.btr;
        const uint8_t* kp_ptr[KT];
        float ksc[KT];
        int my_tok[KT];
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = tb + k * 128 + tid;
            my_tok[k] = tok;
            int p = -1;
            if (tok < m.cols && tok < max_rem) {
                if (fast_b16) {
                    p = bt_row[(long)(tok >> 4)];
                } else {
                    const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                    p = bt_row[(long)blk * m.btc];
                }
                if (p >= m.pages) p = -1;
            }
            if (p >= 0) {
                const int off = fast_b16 ? (tok & 15) : (bs_pow2 ? (tok & bs_mask) : (tok % bs));
                const uint8_t* ptr = cache + (long)p * m.kp + (long)off * m.kt;
                kp_ptr[k] = ptr;
                std::memcpy(&ksc[k], ptr + 128, 4);
            } else {
                kp_ptr[k] = nullptr;
                ksc[k] = 0.0f;
            }
        }

        float acc[QT][4][KT];
#pragma unroll
        for (int qi = 0; qi < QT; ++qi)
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int k = 0; k < KT; ++k)
                    acc[qi][h][k] = 0.0f;

#pragma unroll 1
        for (int iter = 0; iter < 8; ++iter) {
            uint4 kv[KT];
#pragma unroll
            for (int k = 0; k < KT; ++k) {
                if (kp_ptr[k]) std::memcpy(&kv[k], kp_ptr[k] + iter * 16, 16);
                else kv[k] = make_uint4(0u, 0u, 0u, 0u);
            }
            const int qb = iter * 8;
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t kh[2][KT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int k = 0; k < KT; ++k) {
                        const uint32_t w = (s2 * 2 + r == 0) ? kv[k].x
                                         : (s2 * 2 + r == 1) ? kv[k].y
                                         : (s2 * 2 + r == 2) ? kv[k].z : kv[k].w;
                        kh[r][k][0] = (uint32_t)sh_lut[w & 0xffu]
                                    | ((uint32_t)sh_lut[(w >> 8) & 0xffu] << 16);
                        kh[r][k][1] = (uint32_t)sh_lut[(w >> 16) & 0xffu]
                                    | ((uint32_t)sh_lut[w >> 24] << 16);
                    }
                }
                const int qo = qb + s2 * 4;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        uint4 qv;
                        std::memcpy(&qv, &sh_q[qi][h][qo], 16);
#pragma unroll
                        for (int k = 0; k < KT; ++k) {
                            float a = acc[qi][h][k];
                            a = nc_fdot2(a, qv.x, kh[0][k][0]);
                            a = nc_fdot2(a, qv.y, kh[0][k][1]);
                            a = nc_fdot2(a, qv.z, kh[1][k][0]);
                            a = nc_fdot2(a, qv.w, kh[1][k][1]);
                            acc[qi][h][k] = a;
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int tok = my_tok[k];
            if (tok < m.cols) {
                const float kn = ksc[k] * m.norm;
#pragma unroll
                for (int qi = 0; qi < QT; ++qi) {
                    if (qi < nq) {
                        if (!kp_ptr[k] || tok >= sh_rem[qi]) {
                            out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
                        } else {
                            const float sum = fmaxf(acc[qi][0][k], 0.0f) * sh_cf[qi][0]
                                            + fmaxf(acc[qi][1][k], 0.0f) * sh_cf[qi][1]
                                            + fmaxf(acc[qi][2][k], 0.0f) * sh_cf[qi][2]
                                            + fmaxf(acc[qi][3][k], 0.0f) * sh_cf[qi][3];
                            out[(long)(o_r0 + qi) * m.op + tok] = sum * kn;
                        }
                    }
                }
            }
        }
        return;
    }

    const int lane = tid & 31;
    const int d = lane << 2;
    for (int qi = 0; qi < nq; ++qi) {
        const int o_r = o_r0 + qi;
        const int seq = sh_seq[qi];
        const int rem = sh_rem[qi];
        if (seq < 0 || tb >= rem) {
            for (int t = tid; t < kBlockKeys; t += 128) {
                const int tok = tb + t;
                if (tok < m.cols) out[(long)o_r * m.op + tok] = -INFINITY;
            }
            continue;
        }
        const int r = m.row0 + o_r;
        const uint8_t* q_row = q + (long)r * m.qr + d;
        uint32_t qh[4][2];
        float cf[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t qw = nc_bytes4(q_row + (long)h * m.qh);
            qh[h][0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
            qh[h][1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            cf[h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                    gate[(long)r * m.gr + (long)h * m.gc];
        }
        const int32_t* bt_row = bt + (long)seq * m.btr;
        const int wave = tid >> 5;
        for (int kb = wave; kb < kBlockKeys; kb += 4) {
            const int tok = tb + kb;
            if (tok >= m.cols) continue;
            int p = -1;
            if (tok < rem) {
                const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
                p = bt_row[(long)blk * m.btc];
                if (p >= m.pages) p = -1;
            }
            if (p < 0) {
                if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
                continue;
            }
            const int off = bs_pow2 ? (tok & bs_mask) : (tok % bs);
            const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
            const uint32_t kw = nc_bytes4(kp + d);
            const uint32_t kh0 = nc_e4m3_pair_f16x2(kw & 0xffu, (kw >> 8) & 0xffu);
            const uint32_t kh1 = nc_e4m3_pair_f16x2((kw >> 16) & 0xffu, kw >> 24);
            float d0 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[0][0], kh0), qh[0][1], kh1));
            float d1 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[1][0], kh0), qh[1][1], kh1));
            float d2 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[2][0], kh0), qh[2][1], kh1));
            float d3 = r2d_wave_sum(nc_fdot2(nc_fdot2(0.0f, qh[3][0], kh0), qh[3][1], kh1));
            if (lane == 0) {
                float ksc;
                std::memcpy(&ksc, kp + 128, 4);
                const float sum = fmaxf(d0, 0.0f) * cf[0] + fmaxf(d1, 0.0f) * cf[1]
                                + fmaxf(d2, 0.0f) * cf[2] + fmaxf(d3, 0.0f) * cf[3];
                out[(long)o_r * m.op + tok] = sum * ksc * m.norm;
            }
        }
    }
}

/* 1-lane-per-key (1lpk) Q-tiled kernel for NemoChonk DSA (heads=4, n=128).
 * Block 128 (4 waves x 32 lanes): each wave handles 32 consecutive keys (1 key/lane),
 * so one WG covers 128 keys x QT query rows with zero wave shuffles and 100% coalesced
 * 128-byte output stores. Eliminates both the prefill rows<512 q4 cliff (64K-1M ctx)
 * and decode M=4..8 K-cache re-reading. */
template <int QT>
__global__ __launch_bounds__(128, (QT <= 4) ? 4 : 3) void dsa_token_score_h4_n128_1lpk_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int kBlockKeys = 128;
    __shared__ uint32_t sh_q[QT][4][64];
    __shared__ float    sh_cf[QT][4];
    __shared__ uint32_t sh_k[4][32][17];
    __shared__ float    sh_ksc[4][32];
    __shared__ int      sh_seq[QT], sh_rem[QT], sh_all_same, sh_max_rem;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int o_r0 = (int)blockIdx.y * QT;
    const int nq   = min(QT, m.rows - o_r0);
    const int tb   = (int)blockIdx.x * kBlockKeys;

    if (tid < QT) {
        int s = -1, rem = 0;
        if (tid < nq) {
            const int r = m.row0 + o_r0 + tid;
            for (int i = 0; i < m.seqs; ++i) {
                if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
            }
            const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[tid] = s;
        sh_rem[tid] = rem;
    }
    lds_barrier();

    if (tid == 0) {
        int s0 = sh_seq[0];
        bool same = (s0 >= 0);
        int mrem = 0;
        for (int qi = 0; qi < nq; ++qi) {
            if (sh_rem[qi] > mrem) mrem = sh_rem[qi];
            if (sh_seq[qi] != s0) same = false;
        }
        sh_all_same = same ? 1 : 0;
        sh_max_rem  = mrem;
    }
    lds_barrier();

    const int max_rem = sh_max_rem;
    if (tb >= max_rem) {
        for (int qi = 0; qi < nq; ++qi) {
            const int tok = tb + tid;
            if (tok < m.cols) out[(long)(o_r0 + qi) * m.op + tok] = -INFINITY;
        }
        return;
    }

    const int bs = m.bs;
    const bool bs_pow2  = (bs & (bs - 1)) == 0;
    const int  bs_shift = bs_pow2 ? __builtin_ctz((unsigned)bs) : 0;
    const int  bs_mask  = bs - 1;
    const int  wbase    = tb + wave * 32;

    if (sh_all_same) {
        /* Stage unpacked FP16x2 queries for all QT rows x 4 heads cooperatively. */
        for (int idx = tid; idx < QT * 4 * 32; idx += 128) {
            const int p_idx = idx & 31;
            const int h     = (idx >> 5) & 3;
            const int qi    = idx >> 7;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                const uint32_t qw = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + p_idx * 4);
                sh_q[qi][h][p_idx * 2 + 0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
                sh_q[qi][h][p_idx * 2 + 1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            } else {
                sh_q[qi][h][p_idx * 2 + 0] = 0u;
                sh_q[qi][h][p_idx * 2 + 1] = 0u;
            }
        }
        if (tid < QT * 4) {
            const int qi = tid >> 2;
            const int h  = tid & 3;
            if (qi < nq) {
                const int r = m.row0 + o_r0 + qi;
                sh_cf[qi][h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                               gate[(long)r * m.gr + (long)h * m.gc];
            } else {
                sh_cf[qi][h] = 0.0f;
            }
        }

        const int32_t* bt_row = bt + (long)sh_seq[0] * m.btr;
        const bool fast_b16 = (bs == 16 && m.btc == 1);
        int pg0 = -1, pg1 = -1;
        if (fast_b16) {
            if (wbase < m.cols && wbase < max_rem) {
                const int p = bt_row[(long)(wbase >> 4)];
                pg0 = (p >= 0 && p < m.pages) ? p : -1;
            }
            if (wbase + 16 < m.cols && wbase + 16 < max_rem) {
                const int p = bt_row[(long)((wbase >> 4) + 1)];
                pg1 = (p >= 0 && p < m.pages) ? p : -1;
            }
        }

        auto lookup_pg = [&](int tok) -> int {
            if (tok >= m.cols || tok >= max_rem) return -1;
            if (fast_b16) return ((tok - wbase) < 16) ? pg0 : pg1;
            const int blk = bs_pow2 ? (tok >> bs_shift) : (tok / bs);
            const int p = bt_row[(long)blk * m.btc];
            return (p >= 0 && p < m.pages) ? p : -1;
        };

        const int my_tok = wbase + lane;
        const int my_pg  = lookup_pg(my_tok);

        float acc[QT][4];
#pragma unroll
        for (int qi = 0; qi < QT; ++qi)
#pragma unroll
            for (int h = 0; h < 4; ++h)
                acc[qi][h] = 0.0f;

        const int sub = lane >> 2;
        const int sl  = lane & 3;
        const int lim = min(32, min(m.cols, max_rem) - wbase);

#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            if (lim > 0) {
#pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const int k_idx = it * 8 + sub;
                    const int tok = wbase + k_idx;
                    const int p = lookup_pg(tok);
                    if (p >= 0) {
                        const int off = bs_pow2 ? (tok & bs_mask) : (tok % bs);
                        const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
                        uint4 kv;
                        std::memcpy(&kv, kp + half * 64 + sl * 16, 16);
                        sh_k[wave][k_idx][sl * 4 + 0] = kv.x;
                        sh_k[wave][k_idx][sl * 4 + 1] = kv.y;
                        sh_k[wave][k_idx][sl * 4 + 2] = kv.z;
                        sh_k[wave][k_idx][sl * 4 + 3] = kv.w;
                        if (half == 0 && sl == 0) {
                            float sc;
                            std::memcpy(&sc, kp + 128, 4);
                            sh_ksc[wave][k_idx] = sc;
                        }
                    }
                }
            }
            lds_barrier();

            if (lim > 0 && my_pg >= 0) {
                const int q_base = half * 32;
#pragma unroll 1
                for (int c = 0; c < 8; ++c) {
                    const uint32_t w0 = sh_k[wave][lane][c * 2 + 0];
                    const uint32_t w1 = sh_k[wave][lane][c * 2 + 1];
                    const uint32_t kh0 = nc_e4m3_pair_f16x2(w0 & 0xffu, (w0 >> 8) & 0xffu);
                    const uint32_t kh1 = nc_e4m3_pair_f16x2((w0 >> 16) & 0xffu, w0 >> 24);
                    const uint32_t kh2 = nc_e4m3_pair_f16x2(w1 & 0xffu, (w1 >> 8) & 0xffu);
                    const uint32_t kh3 = nc_e4m3_pair_f16x2((w1 >> 16) & 0xffu, w1 >> 24);
                    const int q_off = q_base + c * 4;
#pragma unroll
                    for (int qi = 0; qi < QT; ++qi) {
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            float a = acc[qi][h];
                            const uint32_t q0 = sh_q[qi][h][q_off + 0];
                            const uint32_t q1 = sh_q[qi][h][q_off + 1];
                            const uint32_t q2 = sh_q[qi][h][q_off + 2];
                            const uint32_t q3 = sh_q[qi][h][q_off + 3];
                            a = nc_fdot2(a, q0, kh0);
                            a = nc_fdot2(a, q1, kh1);
                            a = nc_fdot2(a, q2, kh2);
                            a = nc_fdot2(a, q3, kh3);
                            acc[qi][h] = a;
                        }
                    }
                }
            }
            if (half == 0) lds_barrier();
        }

        if (my_tok < m.cols) {
            const float kn = (my_pg >= 0) ? (sh_ksc[wave][lane] * m.norm) : 0.0f;
#pragma unroll
            for (int qi = 0; qi < QT; ++qi) {
                if (qi < nq) {
                    if (my_pg < 0 || my_tok >= sh_rem[qi]) {
                        out[(long)(o_r0 + qi) * m.op + my_tok] = -INFINITY;
                    } else {
                        const float sum = fmaxf(acc[qi][0], 0.0f) * sh_cf[qi][0]
                                        + fmaxf(acc[qi][1], 0.0f) * sh_cf[qi][1]
                                        + fmaxf(acc[qi][2], 0.0f) * sh_cf[qi][2]
                                        + fmaxf(acc[qi][3], 0.0f) * sh_cf[qi][3];
                        out[(long)(o_r0 + qi) * m.op + my_tok] = sum * kn;
                    }
                }
            }
        }
        return;
    }

    /* Mixed-seq boundary fallback: process each row with its own block table. */
    const int d = lane << 2;
    for (int qi = 0; qi < nq; ++qi) {
        const int o_r = o_r0 + qi;
        const int seq = sh_seq[qi];
        const int rem = sh_rem[qi];
        if (seq < 0 || tb >= rem) {
            const int tok = tb + tid;
            if (tok < m.cols) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const int r = m.row0 + o_r;
        const uint8_t* q_row = q + (long)r * m.qr + d;
        uint32_t qh[4][2];
        float cf[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t qw = nc_bytes4(q_row + (long)h * m.qh);
            qh[h][0] = nc_e4m3_pair_f16x2(qw & 0xffu, (qw >> 8) & 0xffu);
            qh[h][1] = nc_e4m3_pair_f16x2((qw >> 16) & 0xffu, qw >> 24);
            cf[h] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                    gate[(long)r * m.gr + (long)h * m.gc];
        }
        const int32_t* bt_row = bt + (long)seq * m.btr;
        for (int kb = 0; kb < 32; kb += 4) {
            int tok[4], pg[4];
            uint32_t kw[4];
            float ksc[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                tok[t] = wbase + kb + t;
                int p = -1;
                if (tok[t] < m.cols && tok[t] < rem) {
                    const int blk = bs_pow2 ? (tok[t] >> bs_shift) : (tok[t] / bs);
                    p = bt_row[(long)blk * m.btc];
                    if (p >= m.pages) p = -1;
                }
                pg[t] = p;
                if (p >= 0) {
                    const int off = bs_pow2 ? (tok[t] & bs_mask) : (tok[t] % bs);
                    const uint8_t* kp = cache + (long)p * m.kp + (long)off * m.kt;
                    kw[t] = nc_bytes4(kp + d);
                    std::memcpy(&ksc[t], kp + 128, 4);
                } else {
                    kw[t] = 0u;
                    ksc[t] = 0.0f;
                }
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (tok[t] >= m.cols) continue;
                if (pg[t] < 0) {
                    if (lane == 0) out[(long)o_r * m.op + tok[t]] = -INFINITY;
                    continue;
                }
                const uint32_t kh0 = nc_e4m3_pair_f16x2(kw[t] & 0xffu, (kw[t] >> 8) & 0xffu);
                const uint32_t kh1 = nc_e4m3_pair_f16x2((kw[t] >> 16) & 0xffu, kw[t] >> 24);
                float d0 = nc_fdot2(nc_fdot2(0.0f, qh[0][0], kh0), qh[0][1], kh1);
                float d1 = nc_fdot2(nc_fdot2(0.0f, qh[1][0], kh0), qh[1][1], kh1);
                float d2 = nc_fdot2(nc_fdot2(0.0f, qh[2][0], kh0), qh[2][1], kh1);
                float d3 = nc_fdot2(nc_fdot2(0.0f, qh[3][0], kh0), qh[3][1], kh1);
                d0 = r2d_wave_sum(d0);
                d1 = r2d_wave_sum(d1);
                d2 = r2d_wave_sum(d2);
                d3 = r2d_wave_sum(d3);
                if (lane == 0) {
                    const float sum = fmaxf(d0, 0.0f) * cf[0] + fmaxf(d1, 0.0f) * cf[1]
                                    + fmaxf(d2, 0.0f) * cf[2] + fmaxf(d3, 0.0f) * cf[3];
                    out[(long)o_r * m.op + tok[t]] = sum * ksc[t] * m.norm;
                }
            }
        }
    }
}

/* Wave32 software-E4M3 Lightning Indexer scoring:
 * 4 waves per block, 1 block handles 32 key tokens of one query row (8 keys/wave).
 * Query row [heads, n] + combined head coefficients [heads] are staged once in LDS. */
__global__ __launch_bounds__(128) void dsa_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int kKeysPerWave = 8;
    constexpr int kBlockKeys   = 4 * kKeysPerWave;
    __shared__ float coeffs[64];
    __shared__ float sh_e4m3[256];
    __shared__ int   sh_seq, sh_rem;
    extern __shared__ uint8_t qa[]; /* m.heads * m.n bytes */

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int o_r  = (int)blockIdx.y;
    const int r    = m.row0 + o_r;
    const int tb   = (int)blockIdx.x * kBlockKeys;

    sh_e4m3[tid]       = r2d_fp8::e4m3((uint32_t)tid);
    sh_e4m3[tid + 128] = r2d_fp8::e4m3((uint32_t)(tid + 128));

    if (tid == 0) {
        int s = -1;
        for (int i = 0; i < m.seqs; ++i) {
            if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int rem = sh_rem;
    if (tb >= rem || seq < 0) {
        for (int i = tid; i < kBlockKeys; i += 128)
            if (tb + i < m.cols) out[(long)o_r * m.op + tb + i] = -INFINITY;
        return;
    }

    if (tid < m.heads)
        coeffs[tid] = qs[(long)r * m.qsr + (long)tid * m.qsc] *
                      gate[(long)r * m.gr + (long)tid * m.gc];

    const int n4 = m.n >> 2;
    const int total_q4 = m.heads * n4;
    for (int j = tid; j < total_q4; j += 128) {
        const int h = j / n4;
        const int d = (j % n4) << 2;
        *(uint32_t*)(qa + h * m.n + d) = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
    }
    __syncthreads();

    for (int ki = 0; ki < kKeysPerWave; ++ki) {
        const int tok = tb + wave * kKeysPerWave + ki;
        if (tok >= m.cols) continue;
        if (tok >= rem) {
            if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const int pg = bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc];
        if (pg < 0 || pg >= m.pages) {
            if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const uint8_t* kp = cache + (long)pg * m.kp + (long)(tok % m.bs) * m.kt;
        const float k_sc = *(const float*)(kp + m.n);

        if (m.n <= 128) {
            const int d = lane << 2;
            const uint32_t kw = (d < m.n) ? nc_bytes4(kp + d) : 0u;
            const float k0 = (d < m.n) ? sh_e4m3[kw & 0xffu] : 0.0f;
            const float k1 = (d < m.n) ? sh_e4m3[(kw >> 8) & 0xffu] : 0.0f;
            const float k2 = (d < m.n) ? sh_e4m3[(kw >> 16) & 0xffu] : 0.0f;
            const float k3 = (d < m.n) ? sh_e4m3[(kw >> 24) & 0xffu] : 0.0f;

            float sum = 0.0f;
            for (int h = 0; h < m.heads; ++h) {
                const uint32_t qw = (d < m.n) ? *(const uint32_t*)(qa + h * m.n + d) : 0u;
                float dot = 0.0f;
                if (d < m.n) {
                    dot = fmaf(k0, sh_e4m3[qw & 0xffu],
                          fmaf(k1, sh_e4m3[(qw >> 8) & 0xffu],
                          fmaf(k2, sh_e4m3[(qw >> 16) & 0xffu],
                               k3 * sh_e4m3[(qw >> 24) & 0xffu])));
                }
                dot = r2d_wave_sum(dot);
                sum += fmaxf(dot, 0.0f) * coeffs[h];
            }
            if (lane == 0) out[(long)o_r * m.op + tok] = sum * k_sc * m.norm;
        } else {
            float sum = 0.0f;
            for (int h = 0; h < m.heads; ++h) {
                float dot = 0.0f;
                for (int d = lane << 2; d < m.n; d += 128) {
                    const uint32_t kw = nc_bytes4(kp + d);
                    const uint32_t qw = *(const uint32_t*)(qa + h * m.n + d);
                    dot += sh_e4m3[kw & 0xffu] * sh_e4m3[qw & 0xffu]
                         + sh_e4m3[(kw >> 8) & 0xffu] * sh_e4m3[(qw >> 8) & 0xffu]
                         + sh_e4m3[(kw >> 16) & 0xffu] * sh_e4m3[(qw >> 16) & 0xffu]
                         + sh_e4m3[(kw >> 24) & 0xffu] * sh_e4m3[(qw >> 24) & 0xffu];
                }
                dot = r2d_wave_sum(dot);
                sum += fmaxf(dot, 0.0f) * coeffs[h];
            }
            if (lane == 0) out[(long)o_r * m.op + tok] = sum * k_sc * m.norm;
        }
    }
}

/* ========================================================================== dsa_token_select */

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;

static inline int select_lds_cap() {
    static const int cap = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        const size_t stat = 4096;
        if (pr.sharedMemPerBlock <= stat) return 0;
        const size_t room = (pr.sharedMemPerBlock - stat) / sizeof(uint32_t);
        return (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }();
    return cap;
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = nc_wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

__device__ __forceinline__ void sel_counts_before(const uint32_t* wsum, int lane, int wave,
                                                  uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kSelWaves ? wsum[lane] : 0u;
    const uint32_t inc = nc_wave_prefix_u32(c, lane);
    const int w        = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kSelWaves - 1);
}

__device__ __forceinline__ void dsa_token_select_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap,
    uint32_t* sh_key) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;
    __shared__ int      sh_seq;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    if (!scores && rem_end <= topk && win == 0) {
        if (t == 0) sh_out = 0;
        __syncthreads();
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            int32_t sl = -1;
            if (b < rem_end) sl = slot_at(b);
            const bool valid = (b < rem_end) && (sl >= 0);
            const unsigned long long mv = __ballot(valid);
            const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
            if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
            __syncthreads();
            uint32_t before_v = 0, tot_v = 0;
            sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
            const uint32_t base_v = sh_out + before_v;
            if (valid) ou[base_v + rv] = sl;
            __syncthreads();
            if (t == 0) sh_out += tot_v;
            __syncthreads();
        }
        const uint32_t total_out = sh_out;
        for (int i = t + (int)total_out; i < topk; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
        return;
    }

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b = t; b < rem_end; b += kSelThreads) {
                const uint32_t k = cached ? sh_key[b] : key_at(b);
                if (k != 0u && (k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            const bool every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : sh_T;
            want  = sh_need;
            if (every) break;
        }
        T    = fixed;
        need = want;
    }

    __syncthreads();
    if (t == 0) sh_out = 0;
    __syncthreads();

    uint32_t taken_eq = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
        const int b = b0 + t;
        uint32_t k = 0;
        if (b < rem_end) k = cached ? sh_key[b] : key_at(b);
        const bool hi = (k != 0u) && (rem_end <= topk || k > T);
        const bool eq = (k != 0u) && (rem_end > topk) && (k == T);

        const unsigned long long mh = __ballot(hi), me = __ballot(eq);
        const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
        const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
        __syncthreads();
        uint32_t before_h = 0, tot_h = 0;
        sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
        const uint32_t base_h = sh_out + before_h;
        __syncthreads();
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
        __syncthreads();
        uint32_t before_e = 0, tot_e = 0;
        sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
        const uint32_t base_e = taken_eq + before_e;

        if (hi) {
            const uint32_t sl_idx = base_h + rh;
            if (sl_idx < (uint32_t)topk) ou[sl_idx] = slot_at(b);
        }
        if (eq) {
            const uint32_t rnk = base_e + re;
            if (rnk < need) {
                const uint32_t sl_idx = (uint32_t)topk - need + rnk;
                ou[sl_idx] = slot_at(b);
            }
        }
        __syncthreads();
        if (t == 0) sh_out += tot_h;
        taken_eq += tot_e;
        __syncthreads();
    }

    if (t == 0) {
        if (rem_end > topk && T != 0u) sh_out = (uint32_t)topk;
    }
    __syncthreads();

    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0, tot_v = 0;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_token_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    extern __shared__ uint32_t sh_key[];
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_token_select_body(scores, bt, pos, cu, slots, length, nb, bs, topk, win, nseq, s_cols,
                          s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s, cap, sh_key);
    if constexpr (CH::on) r2d_chain_done();
}

/* ========================================================================== dsa_token_select split-K
 * 2-scan 12-bit Split-K + exact refinement for decode (M <= 32, max_rem > kSelLdsCap, topk <= 4096).
 * Keeps bounded scratch independent of context length (<= ~4.75 MiB at topk=2048 up to 512K+ ctx).
 * Preserves 100% bit-exact ordering & ascending-index tie-breaking against dsa_token_select_body.
 */
constexpr int kSelSplitMaxM      = 32;
constexpr int kSelSplitMaxSplits = 32;
constexpr int kSelSplitTargetWgs = 144;  /* 72 CUs * 2 WGs/CU on gfx1030 */
constexpr int kSelSplitBins      = 4096; /* 12-bit top radix: k >> 20 */
constexpr int kSelSplitMaxTopk   = 4096;
constexpr int kSelSplitCandCap   = 8192;

enum : int {
    kSelModeEmpty    = 0,
    kSelModeAll      = 1,
    kSelModeFast     = 2,
    kSelModeFallback = 3,
};

struct DsaSelSplitRow {
    int seq;
    int p;
    int win_lo;
    int win_hi;
    int rem_end;
    int blk_per_split;
    int mode;
    int b0;
    int b_min;
    uint32_t want0;
    uint32_t n_cand;
    uint32_t pad;
};

static inline int dsa_sel_choose_splits(int M, long max_rem) {
    if (M < 1 || M > kSelSplitMaxM || max_rem <= kSelLdsCap) return 1;
    int s = kSelSplitTargetWgs / M;
    /* Cap split count at 16 so p2_red12 never drags 512 KB of part_hist through 1 WG. */
    if (s > 16) s = 16;
    /* Require >= 8K tokens (32 KB scores) per split so part_hist (16 KB/split) stays smaller than scores. */
    long by_len = (max_rem + 8191L) / 8192L;
    if ((long)s > by_len) s = (int)by_len;
    if (s < 2) return 1;
    return s;
}

static inline size_t dsa_sel_align16(size_t x) { return (x + 15u) & ~size_t(15u); }

struct DsaSelScratchLayout {
    size_t cand_off;
    size_t hist_off;
    size_t off_cand_off;
    size_t row_st_off;
    size_t total;
    int    cand_stride;
};

static inline DsaSelScratchLayout dsa_sel_scratch_layout(int M, int S, int topk) {
    DsaSelScratchLayout L{};
    L.cand_stride = topk + kSelSplitCandCap;
    L.cand_off = 0u;
    size_t cur = dsa_sel_align16((size_t)M * (size_t)L.cand_stride * sizeof(uint64_t));
    L.hist_off = cur;
    cur += dsa_sel_align16((size_t)M * (size_t)S * (size_t)kSelSplitBins * sizeof(uint32_t));
    L.off_cand_off = cur;
    cur += dsa_sel_align16((size_t)M * (size_t)S * sizeof(uint32_t));
    L.row_st_off = cur;
    cur += dsa_sel_align16((size_t)M * sizeof(DsaSelSplitRow));
    L.total = cur;
    return L;
}

/* Kernel 1: Grid (S, M), Block 256, 16 KB LDS. First (and possibly only) full scan of scores. */
__device__ __forceinline__ void dsa_sel_split_p1_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    uint32_t* __restrict__ part_hist, DsaSelSplitRow* __restrict__ row_st,
    int nb, int bs, int win, int nseq, int s_cols, int S,
    long s_ld, long bt_rs, long bt_cs, long pos_s, long cu_s) {
    __shared__ __align__(16) uint32_t sh_hist[kSelSplitBins];
    __shared__ int sh_seq;

    const int s = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int t = (int)threadIdx.x;

    int seq;
    if (nseq == 1) {
        seq = (m >= cu[0] && m < cu[cu_s]) ? 0 : -1;
    } else {
        if (t == 0) sh_seq = -1;
        __syncthreads();
        for (int i = t; i < nseq; i += kSelThreads)
            if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
        __syncthreads();
        seq = sh_seq;
    }
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    if (seq < 0 || p < 0) {
        if (s == 0 && t == 0) {
            DsaSelSplitRow r{};
            r.seq = seq;
            r.p = p;
            r.mode = kSelModeEmpty;
            row_st[m] = r;
        }
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = min(s_cols, max_tok);
    const int rem_end = min(win_lo, sc_lim);
    const int n_blks  = (rem_end + bs - 1) / bs;
    const int bps     = (n_blks + S - 1) / S;

    if (s == 0 && t == 0) {
        DsaSelSplitRow r{};
        r.seq = seq;
        r.p = p;
        r.win_lo = win_lo;
        r.win_hi = win_hi;
        r.rem_end = rem_end;
        r.blk_per_split = bps;
        r.mode = kSelModeAll;
        row_st[m] = r;
    }

    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int i4 = t; i4 < (kSelSplitBins >> 2); i4 += kSelThreads)
            *(uint4*)(sh_hist + (i4 << 2)) = z4;
    }
    __syncthreads();

    const int blk_lo = s * bps;
    const int blk_hi = min(blk_lo + bps, n_blks);
    const int tok_lo = blk_lo * bs;
    const int tok_hi = min(blk_hi * bs, rem_end);

    if (tok_lo < tok_hi) {
        const float*   sc = scores + (size_t)m * (size_t)s_ld;
        const int32_t* tb = bt + (size_t)seq * (size_t)bt_rs;
        const bool vec4_ok = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u) &&
                              ((tok_lo & 3) == 0));
        if (vec4_ok) {
            const int g4_lo = tok_lo >> 2;
            const int g4_hi = (tok_hi + 3) >> 2;
            for (int g4 = g4_lo + t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                if (pg < 0) continue;
                if (tok0 + 4 <= tok_hi) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    const uint32_t k0 = dsa_keyof(v.x, 0);
                    const uint32_t k1 = dsa_keyof(v.y, 0);
                    const uint32_t k2 = dsa_keyof(v.z, 0);
                    const uint32_t k3 = dsa_keyof(v.w, 0);
                    if (k0 != 0u) atomicAdd(&sh_hist[k0 >> 20], 1u);
                    if (k1 != 0u) atomicAdd(&sh_hist[k1 >> 20], 1u);
                    if (k2 != 0u) atomicAdd(&sh_hist[k2 >> 20], 1u);
                    if (k3 != 0u) atomicAdd(&sh_hist[k3 >> 20], 1u);
                } else {
                    for (int tok = tok0; tok < tok_hi; ++tok) {
                        const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                        if (k != 0u) atomicAdd(&sh_hist[k >> 20], 1u);
                    }
                }
            }
        } else {
            for (int tok = tok_lo + t; tok < tok_hi; tok += kSelThreads) {
                const int32_t pg = tb[(long)(tok / bs) * bt_cs];
                if (pg < 0) continue;
                const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                if (k != 0u) atomicAdd(&sh_hist[k >> 20], 1u);
            }
        }
        __syncthreads();
    }

    uint32_t* dst = part_hist + ((size_t)m * (size_t)S + (size_t)s) * (size_t)kSelSplitBins;
    if ((((uintptr_t)dst) & 15u) == 0u) {
        for (int i4 = t; i4 < (kSelSplitBins >> 2); i4 += kSelThreads)
            *(uint4*)(dst + (i4 << 2)) = *(const uint4*)(sh_hist + (i4 << 2));
    } else {
        for (int i = t; i < kSelSplitBins; i += kSelThreads) dst[i] = sh_hist[i];
    }
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p1_hist12(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    uint32_t* __restrict__ part_hist, DsaSelSplitRow* __restrict__ row_st,
    int nb, int bs, int win, int nseq, int s_cols, int S,
    long s_ld, long bt_rs, long bt_cs, long pos_s, long cu_s) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_sel_split_p1_body(scores, bt, pos, cu, part_hist, row_st,
                          nb, bs, win, nseq, s_cols, S,
                          s_ld, bt_rs, bt_cs, pos_s, cu_s);
    if constexpr (CH::on) r2d_chain_done();
}

/* Kernel 2: Grid (M,), Block 256, ~16.4 KB LDS. Reduces histograms, finds boundary bin B0,
 * and computes exclusive per-split candidate offsets (strict ascending order, zero atomics). */
__device__ __forceinline__ void dsa_sel_split_p2_body(
    const uint32_t* __restrict__ part_hist,
    uint32_t* __restrict__ off_cand, DsaSelSplitRow* __restrict__ row_st,
    int topk, int S) {
    __shared__ uint32_t sh_suf[kSelSplitBins];
    __shared__ uint32_t sh_wave_tot[kSelWaves];
    __shared__ uint32_t sh_part_cnt[kSelSplitMaxSplits];
    __shared__ int      sh_mode, sh_b0, sh_b_min;
    __shared__ uint32_t sh_want0;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    const DsaSelSplitRow rs = row_st[m];
    if (rs.mode == kSelModeEmpty) return;

    const size_t row_off = (size_t)m * (size_t)S * (size_t)kSelSplitBins;
    const bool h_v4 = (((uintptr_t)(part_hist + row_off) & 15u) == 0u);
    if (h_v4) {
        const int n4 = kSelSplitBins >> 2;
        for (int i4 = t; i4 < n4; i4 += kSelThreads) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            for (int s = 0; s < S; ++s) {
                const uint4 v = *(const uint4*)(part_hist + row_off + (size_t)s * (size_t)kSelSplitBins + (size_t)(i4 << 2));
                a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
            }
            *(uint4*)(sh_suf + (i4 << 2)) = make_uint4(a0, a1, a2, a3);
        }
    } else {
        for (int i = t; i < kSelSplitBins; i += kSelThreads) {
            uint32_t acc = 0u;
            for (int s = 0; s < S; ++s)
                acc += part_hist[row_off + (size_t)s * (size_t)kSelSplitBins + (size_t)i];
            sh_suf[i] = acc;
        }
    }
    __syncthreads();

    /* In-place 4096-bin suffix sum: each thread owns 16 contiguous bins [t*16, t*16+16). */
    const int base = t * 16;
    const uint4 v0 = *(const uint4*)(sh_suf + base + 0);
    const uint4 v1 = *(const uint4*)(sh_suf + base + 4);
    const uint4 v2 = *(const uint4*)(sh_suf + base + 8);
    const uint4 v3 = *(const uint4*)(sh_suf + base + 12);
    const uint32_t lsum =
        (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w) +
        (v2.x + v2.y) + (v2.z + v2.w) + (v3.x + v3.y) + (v3.z + v3.w);
    const uint32_t w_suf = nc_wave_suffix_u32(lsum, lane);
    if (lane == 0) sh_wave_tot[wave] = w_suf;
    __syncthreads();

    uint32_t carry = w_suf - lsum;
    for (int w = wave + 1; w < kSelWaves; ++w) carry += sh_wave_tot[w];
    uint4 o3, o2, o1, o0;
    carry += v3.w; o3.w = carry; carry += v3.z; o3.z = carry;
    carry += v3.y; o3.y = carry; carry += v3.x; o3.x = carry;
    carry += v2.w; o2.w = carry; carry += v2.z; o2.z = carry;
    carry += v2.y; o2.y = carry; carry += v2.x; o2.x = carry;
    carry += v1.w; o1.w = carry; carry += v1.z; o1.z = carry;
    carry += v1.y; o1.y = carry; carry += v1.x; o1.x = carry;
    carry += v0.w; o0.w = carry; carry += v0.z; o0.z = carry;
    carry += v0.y; o0.y = carry; carry += v0.x; o0.x = carry;
    *(uint4*)(sh_suf + base + 0)  = o0;
    *(uint4*)(sh_suf + base + 4)  = o1;
    *(uint4*)(sh_suf + base + 8)  = o2;
    *(uint4*)(sh_suf + base + 12) = o3;
    __syncthreads();

    if (t == 0) {
        sh_mode = kSelModeFallback;
        sh_b0 = 0;
        sh_b_min = 0;
        sh_want0 = 0u;
        if (rs.rem_end <= topk || sh_suf[0] <= (uint32_t)topk) {
            sh_mode = kSelModeAll;
            sh_b_min = 0;
        }
    }
    __syncthreads();

    if (sh_mode != kSelModeAll) {
        const uint32_t want = (uint32_t)topk;
        for (int b = t; b < kSelSplitBins; b += kSelThreads) {
            const uint32_t s_cur = sh_suf[b];
            const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? sh_suf[b + 1] : 0u;
            if (s_cur >= want && s_nxt < want) {
                const uint32_t cnt0 = s_cur - s_nxt;
                sh_b0 = b;
                sh_b_min = b;
                sh_want0 = want - s_nxt;
                sh_mode = (cnt0 <= (uint32_t)kSelSplitCandCap) ? kSelModeFast : kSelModeFallback;
            }
        }
    }
    __syncthreads();

    const int mode = sh_mode;
    if (mode == kSelModeAll || mode == kSelModeFast) {
        const int b_min = sh_b_min;
        const int b_aligned = (b_min + 3) & ~3;
        for (int s0 = 0; s0 < S; s0 += kSelWaves) {
            const int s = s0 + wave;
            uint32_t c = 0u;
            if (s < S) {
                const uint32_t* h = part_hist + row_off + (size_t)s * (size_t)kSelSplitBins;
                if (h_v4 && b_aligned < kSelSplitBins) {
                    if (b_min + lane < b_aligned) c += h[b_min + lane];
                    const int i4_lo = b_aligned >> 2;
                    const int i4_hi = kSelSplitBins >> 2;
                    for (int i4 = i4_lo + lane; i4 < i4_hi; i4 += 32) {
                        const uint4 v = *(const uint4*)(h + (i4 << 2));
                        c += (v.x + v.y) + (v.z + v.w);
                    }
                } else {
                    for (int b = b_min + lane; b < kSelSplitBins; b += 32) c += h[b];
                }
            }
            c = nc_wave_prefix_u32(c, lane);
            if (s < S && lane == 31) sh_part_cnt[s] = c;
        }
        __syncthreads();
        if (t == 0) {
            uint32_t run = 0u;
            for (int s = 0; s < S; ++s) {
                off_cand[(size_t)m * (size_t)S + (size_t)s] = run;
                run += sh_part_cnt[s];
            }
            DsaSelSplitRow out_r = rs;
            out_r.mode = mode;
            out_r.b0 = sh_b0;
            out_r.b_min = b_min;
            out_r.want0 = sh_want0;
            out_r.n_cand = run;
            row_st[m] = out_r;
        }
    } else if (t == 0) {
        DsaSelSplitRow out_r = rs;
        out_r.mode = mode;
        out_r.b0 = sh_b0;
        out_r.b_min = sh_b_min;
        out_r.want0 = sh_want0;
        out_r.n_cand = 0u;
        row_st[m] = out_r;
    }
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p2_red12(
    const uint32_t* __restrict__ part_hist,
    uint32_t* __restrict__ off_cand, DsaSelSplitRow* __restrict__ row_st,
    int topk, int S) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_sel_split_p2_body(part_hist, off_cand, row_st, topk, S);
    if constexpr (CH::on) r2d_chain_done();
}

/* Kernel 3: Grid (S, M), Block 256, ~36 B LDS. Second & final scan of scores.
 * Splits with zero matching candidates return immediately without touching scores. */
__device__ __forceinline__ void dsa_sel_split_p3_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const uint32_t* __restrict__ off_cand, const DsaSelSplitRow* __restrict__ row_st,
    uint64_t* __restrict__ cand,
    int nb, int bs, int S, int cand_stride,
    long s_ld, long bt_rs, long bt_cs) {
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t wsum2[2][kSelWaves];
    __shared__ uint32_t sh_out;

    const int s    = (int)blockIdx.x;
    const int m    = (int)blockIdx.y;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    const DsaSelSplitRow rs = row_st[m];
    if (rs.mode != kSelModeAll && rs.mode != kSelModeFast) return;

    const uint32_t my_off = off_cand[(size_t)m * (size_t)S + (size_t)s];
    const uint32_t my_end = (s + 1 < S)
        ? off_cand[(size_t)m * (size_t)S + (size_t)(s + 1)]
        : rs.n_cand;
    if (my_off >= my_end) return;

    const int n_blks = (rs.rem_end + bs - 1) / bs;
    const int blk_lo = s * rs.blk_per_split;
    const int blk_hi = min(blk_lo + rs.blk_per_split, n_blks);
    const int tok_lo = blk_lo * bs;
    const int tok_hi = min(blk_hi * bs, rs.rem_end);
    if (tok_lo >= tok_hi) return;

    const bool all_valid = (rs.mode == kSelModeAll);
    const int  b_min     = rs.b_min;
    const float*   sc    = scores + (size_t)m * (size_t)s_ld;
    const int32_t* tb    = bt + (size_t)rs.seq * (size_t)bt_rs;
    uint64_t* cand_row   = cand + (size_t)m * (size_t)cand_stride;
    const bool vec4_ok   = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u) &&
                            ((tok_lo & 3) == 0));

    if (vec4_ok) {
        uint32_t cur_base = my_off;
        int buf = 0;
        for (int c0 = tok_lo; c0 < tok_hi && cur_base < my_end; c0 += 1024) {
            const int tok0 = c0 + t * 4;
            int32_t pg = -1;
            if (tok0 < tok_hi) pg = tb[(long)(tok0 >> 4)];
            uint32_t kk[4] = {0u, 0u, 0u, 0u};
            bool keep[4] = {false, false, false, false};
            if (pg >= 0) {
                if (tok0 + 4 <= tok_hi) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    kk[0] = dsa_keyof(v.x, 0);
                    kk[1] = dsa_keyof(v.y, 0);
                    kk[2] = dsa_keyof(v.z, 0);
                    kk[3] = dsa_keyof(v.w, 0);
                } else {
                    for (int j = 0; j < 4; ++j)
                        if (tok0 + j < tok_hi) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    keep[j] = (tok0 + j < tok_hi) && (kk[j] != 0u) &&
                              (all_valid || ((kk[j] >> 20) >= (uint32_t)b_min));
            }
            const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                + (uint32_t)keep[2] + (uint32_t)keep[3];
            const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
            if (lane == 31) wsum2[buf][wave] = inc;
            __syncthreads();
            uint32_t before_w = 0u, tot_c = 0u;
#pragma unroll
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t wc = wsum2[buf][w];
                if (w < wave) before_w += wc;
                tot_c += wc;
            }
            uint32_t dst = cur_base + before_w + (inc - cnt4);
            const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (keep[j]) {
                    if (dst < my_end)
                        cand_row[dst] = ((uint64_t)(uint32_t)(base_sl + j) << 32) | (uint64_t)kk[j];
                    ++dst;
                }
            }
            cur_base += tot_c;
            buf ^= 1;
        }
        return;
    }

    if (t == 0) sh_out = my_off;
    __syncthreads();

    for (int b0 = tok_lo; b0 < tok_hi; b0 += kSelThreads) {
        const uint32_t cur_base = sh_out;
        if (cur_base >= my_end) break;

        const int b = b0 + t;
        int32_t sl = -1;
        uint32_t k = 0u;
        if (b < tok_hi) {
            const int32_t pg = (bs == 16 && bt_cs == 1)
                ? tb[(long)(b >> 4)]
                : tb[(long)(b / bs) * bt_cs];
            if (pg >= 0) {
                sl = (bs == 16) ? (int32_t)(pg * 16 + (b & 15))
                                : (int32_t)(pg * bs + (b % bs));
                k = dsa_keyof(sc[(size_t)b], sl);
            }
        }
        const bool keep = (b < tok_hi) && (k != 0u) && (all_valid || ((k >> 20) >= (uint32_t)b_min));
        const unsigned long long mv = __ballot(keep);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0u, tot_v = 0u;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        if (keep) {
            const uint32_t dst_idx = cur_base + before_v + rv;
            if (dst_idx < my_end)
                cand_row[dst_idx] = ((uint64_t)(uint32_t)sl << 32) | (uint64_t)k;
        }
        __syncthreads();
        if (t == 0) sh_out = cur_base + tot_v;
        __syncthreads();
    }
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p3_collect(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const uint32_t* __restrict__ off_cand, const DsaSelSplitRow* __restrict__ row_st,
    uint64_t* __restrict__ cand,
    int nb, int bs, int S, int cand_stride,
    long s_ld, long bt_rs, long bt_cs) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_sel_split_p3_body(scores, bt, off_cand, row_st, cand,
                          nb, bs, S, cand_stride, s_ld, bt_rs, bt_cs);
    if constexpr (CH::on) r2d_chain_done();
}

/* Kernel 4: Grid (M,), Block 256, ~2.1 KB LDS. Resolves remaining 20 bits of T inside cand,
 * emits top-k in strict ascending token order, appends local window, pads -1, writes length. */
__device__ __forceinline__ void dsa_sel_split_p4_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    const uint64_t* __restrict__ cand, const DsaSelSplitRow* __restrict__ row_st,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols, int cand_stride,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    __shared__ uint32_t sh_suf[kSelSplitBins];
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t wsum2[2][kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    const DsaSelSplitRow rs = row_st[m];
    int32_t* ou = slots + (size_t)m * (size_t)o_ld;

    if (rs.mode == kSelModeEmpty) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    if (rs.mode == kSelModeFallback) {
        const float*   sc = scores + (size_t)m * (size_t)s_ld;
        const int32_t* tb = bt + (size_t)rs.seq * (size_t)bt_rs;
        const bool vec4_ok = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u));
        if (!vec4_ok) {
            dsa_token_select_body(scores, bt, pos, cu, slots, length,
                                  nb, bs, topk, win, nseq, s_cols,
                                  s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s, 0, nullptr);
            return;
        }
        const int rem_end = rs.rem_end;
        const int g4_hi = (rem_end + 3) >> 2;
        const uint32_t b0_u = (uint32_t)rs.b0;
        const uint32_t want0 = rs.want0;
        for (int i = t; i < kSelSplitBins; i += kSelThreads) sh_suf[i] = 0u;
        __syncthreads();
        for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
            const int tok0 = g4 << 2;
            const int32_t pg = tb[(long)(tok0 >> 4)];
            if (pg < 0) continue;
            if (tok0 + 4 <= rem_end) {
                const float4 v = *(const float4*)(sc + (size_t)tok0);
                const uint32_t k0 = dsa_keyof(v.x, 0);
                const uint32_t k1 = dsa_keyof(v.y, 0);
                const uint32_t k2 = dsa_keyof(v.z, 0);
                const uint32_t k3 = dsa_keyof(v.w, 0);
                if (k0 != 0u && (k0 >> 20) == b0_u) atomicAdd(&sh_suf[(k0 >> 8) & 0xFFFu], 1u);
                if (k1 != 0u && (k1 >> 20) == b0_u) atomicAdd(&sh_suf[(k1 >> 8) & 0xFFFu], 1u);
                if (k2 != 0u && (k2 >> 20) == b0_u) atomicAdd(&sh_suf[(k2 >> 8) & 0xFFFu], 1u);
                if (k3 != 0u && (k3 >> 20) == b0_u) atomicAdd(&sh_suf[(k3 >> 8) & 0xFFFu], 1u);
            } else {
                for (int tok = tok0; tok < rem_end; ++tok) {
                    const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                    if (k != 0u && (k >> 20) == b0_u) atomicAdd(&sh_suf[(k >> 8) & 0xFFFu], 1u);
                }
            }
        }
        __syncthreads();
        {
            const int base = t * 16;
            const uint4 v0 = *(const uint4*)(sh_suf + base + 0);
            const uint4 v1 = *(const uint4*)(sh_suf + base + 4);
            const uint4 v2 = *(const uint4*)(sh_suf + base + 8);
            const uint4 v3 = *(const uint4*)(sh_suf + base + 12);
            const uint32_t lsum =
                (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w) +
                (v2.x + v2.y) + (v2.z + v2.w) + (v3.x + v3.y) + (v3.z + v3.w);
            const uint32_t w_suf = nc_wave_suffix_u32(lsum, lane);
            if (lane == 0) hist[wave] = w_suf;
            __syncthreads();
            uint32_t carry = w_suf - lsum;
            for (int w = wave + 1; w < kSelWaves; ++w) carry += hist[w];
            uint4 o3, o2, o1, o0;
            carry += v3.w; o3.w = carry; carry += v3.z; o3.z = carry;
            carry += v3.y; o3.y = carry; carry += v3.x; o3.x = carry;
            carry += v2.w; o2.w = carry; carry += v2.z; o2.z = carry;
            carry += v2.y; o2.y = carry; carry += v2.x; o2.x = carry;
            carry += v1.w; o1.w = carry; carry += v1.z; o1.z = carry;
            carry += v1.y; o1.y = carry; carry += v1.x; o1.x = carry;
            carry += v0.w; o0.w = carry; carry += v0.z; o0.z = carry;
            carry += v0.y; o0.y = carry; carry += v0.x; o0.x = carry;
            *(uint4*)(sh_suf + base + 0)  = o0;
            *(uint4*)(sh_suf + base + 4)  = o1;
            *(uint4*)(sh_suf + base + 8)  = o2;
            *(uint4*)(sh_suf + base + 12) = o3;
            __syncthreads();
        }
        if (t == 0) { sh_T = b0_u << 20; sh_need = want0; }
        __syncthreads();
        for (int b = t; b < kSelSplitBins; b += kSelThreads) {
            const uint32_t s_cur = sh_suf[b];
            const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? sh_suf[b + 1] : 0u;
            if (s_cur >= want0 && s_nxt < want0) {
                sh_T    = (b0_u << 20) | ((uint32_t)b << 8);
                sh_need = want0 - s_nxt;
            }
        }
        __syncthreads();
        const uint32_t b24_fixed = sh_T;
        const uint32_t want24    = sh_need;
        const uint32_t b24_hi    = b24_fixed >> 8;
        for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
        __syncthreads();
        for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
            const int tok0 = g4 << 2;
            const int32_t pg = tb[(long)(tok0 >> 4)];
            if (pg < 0) continue;
            if (tok0 + 4 <= rem_end) {
                const float4 v = *(const float4*)(sc + (size_t)tok0);
                const uint32_t k0 = dsa_keyof(v.x, 0);
                const uint32_t k1 = dsa_keyof(v.y, 0);
                const uint32_t k2 = dsa_keyof(v.z, 0);
                const uint32_t k3 = dsa_keyof(v.w, 0);
                if (k0 != 0u && (k0 >> 8) == b24_hi) atomicAdd(&hist[k0 & 255u], 1u);
                if (k1 != 0u && (k1 >> 8) == b24_hi) atomicAdd(&hist[k1 & 255u], 1u);
                if (k2 != 0u && (k2 >> 8) == b24_hi) atomicAdd(&hist[k2 & 255u], 1u);
                if (k3 != 0u && (k3 >> 8) == b24_hi) atomicAdd(&hist[k3 & 255u], 1u);
            } else {
                for (int tok = tok0; tok < rem_end; ++tok) {
                    const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                    if (k != 0u && (k >> 8) == b24_hi) atomicAdd(&hist[k & 255u], 1u);
                }
            }
        }
        __syncthreads();
        sel_bin_suffix(hist, suf, wsum);
        if (t == 0) { sh_T = b24_fixed; sh_need = want24 - suf[0]; }
        __syncthreads();
        {
            const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
            if (suf[t] >= want24 && after < want24) {
                sh_T    = b24_fixed | (uint32_t)t;
                sh_need = want24 - after;
            }
        }
        __syncthreads();
        const uint32_t T = sh_T, need = sh_need;
        uint32_t cur_h = 0u, cur_e = 0u;
        int buf = 0;
        for (int c0 = 0; c0 < rem_end; c0 += 1024) {
            const int tok0 = c0 + t * 4;
            int32_t pg = -1;
            if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
            uint32_t kk[4] = {0u, 0u, 0u, 0u};
            bool hi[4] = {false, false, false, false};
            bool eq[4] = {false, false, false, false};
            if (pg >= 0) {
                if (tok0 + 4 <= rem_end) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    kk[0] = dsa_keyof(v.x, 0);
                    kk[1] = dsa_keyof(v.y, 0);
                    kk[2] = dsa_keyof(v.z, 0);
                    kk[3] = dsa_keyof(v.w, 0);
                } else {
                    for (int j = 0; j < 4; ++j)
                        if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (tok0 + j < rem_end && kk[j] != 0u) {
                        hi[j] = (kk[j] > T);
                        eq[j] = (kk[j] == T);
                    }
                }
            }
            const uint32_t ch = (uint32_t)hi[0] + (uint32_t)hi[1] + (uint32_t)hi[2] + (uint32_t)hi[3];
            const uint32_t ce = (uint32_t)eq[0] + (uint32_t)eq[1] + (uint32_t)eq[2] + (uint32_t)eq[3];
            const uint32_t inch = nc_wave_prefix_u32(ch, lane);
            const uint32_t ince = nc_wave_prefix_u32(ce, lane);
            if (lane == 31) wsum2[buf][wave] = (inch << 16) | ince;
            __syncthreads();
            uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t pk = wsum2[buf][w];
                const uint32_t wh = pk >> 16;
                const uint32_t we = pk & 0xFFFFu;
                if (w < wave) { before_h += wh; before_e += we; }
                tot_h += wh;
                tot_e += we;
            }
            uint32_t dh = cur_h + before_h + (inch - ch);
            uint32_t de = cur_e + before_e + (ince - ce);
            const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (hi[j]) {
                    if (dh < (uint32_t)topk) ou[dh] = base_sl + j;
                    ++dh;
                }
                if (eq[j]) {
                    if (de < need) ou[(uint32_t)topk - need + de] = base_sl + j;
                    ++de;
                }
            }
            cur_h += tot_h;
            cur_e += tot_e;
            buf ^= 1;
        }
        if (t == 0) sh_out = (uint32_t)topk;
        __syncthreads();
    }

    const uint64_t* cand_row = cand + (size_t)m * (size_t)cand_stride;
    const int n_cand = (int)rs.n_cand;

    if (rs.mode == kSelModeAll) {
        for (int i = t; i < n_cand; i += kSelThreads) ou[i] = (int32_t)(cand_row[i] >> 32);
        if (t == 0) sh_out = (uint32_t)n_cand;
        __syncthreads();
    } else if (rs.mode == kSelModeFast) {
        /* ModeFast: refine remaining 20 bits of T starting from b0 << 20 and want0. */
        uint32_t fixed = (uint32_t)rs.b0 << 20;
        uint32_t want  = rs.want0;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
            const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
            const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < n_cand; b += kSelThreads) {
                const uint32_t k = (uint32_t)cand_row[b];
                if ((k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            fixed = sh_T;
            want  = sh_need;
        }
        const uint32_t T    = fixed;
        const uint32_t need = want;

        uint32_t cur_h = 0u, cur_e = 0u;
        int buf = 0;
        for (int b0 = 0; b0 < n_cand; b0 += kSelThreads) {
            const int b = b0 + t;
            uint32_t k = 0u;
            int32_t sl = -1;
            if (b < n_cand) {
                const uint64_t cv = cand_row[b];
                k  = (uint32_t)cv;
                sl = (int32_t)(cv >> 32);
            }
            const bool hi = (b < n_cand) && (k > T);
            const bool eq = (b < n_cand) && (k == T);

            const unsigned long long mh = __ballot(hi), me = __ballot(eq);
            const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
            const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
            if (lane == 0)
                wsum2[buf][wave] = ((uint32_t)__popcll(mh) << 16) | (uint32_t)__popcll(me);
            __syncthreads();
            uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t pk = wsum2[buf][w];
                const uint32_t wh = pk >> 16;
                const uint32_t we = pk & 0xFFFFu;
                if (w < wave) { before_h += wh; before_e += we; }
                tot_h += wh;
                tot_e += we;
            }
            if (hi) {
                const uint32_t sl_idx = cur_h + before_h + rh;
                if (sl_idx < (uint32_t)topk) ou[sl_idx] = sl;
            }
            if (eq) {
                const uint32_t rnk = cur_e + before_e + re;
                if (rnk < need) ou[(uint32_t)topk - need + rnk] = sl;
            }
            cur_h += tot_h;
            cur_e += tot_e;
            buf ^= 1;
        }
        if (t == 0) sh_out = (uint32_t)topk;
        __syncthreads();
    }

    const int32_t* tb = bt + (size_t)rs.seq * (size_t)bt_rs;
    for (int b0 = rs.win_lo; b0 < rs.win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < rs.win_hi) {
            const int32_t pg = tb[(long)(b / bs) * bt_cs];
            sl = (pg >= 0) ? (int32_t)(pg * bs + (b % bs)) : -1;
        }
        const bool valid = (b < rs.win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0u, tot_v = 0u;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_sel_split_p4_finalize(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    const uint64_t* __restrict__ cand, const DsaSelSplitRow* __restrict__ row_st,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols, int cand_stride,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_sel_split_p4_body(scores, bt, pos, cu, cand, row_st, slots, length,
                          nb, bs, topk, win, nseq, s_cols, cand_stride,
                          s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s);
    if constexpr (CH::on) r2d_chain_done();
}

/* ========================================================================== dsa_token_select prefill12
 * Zero-scratch, 1-WG-per-row 12-bit + float4 coalesced prefill selection (max_rem > 8192, topk <= 3584).
 * Strictly <= 32 KB LDS (30,816 B -> 2 WGs/CU on gfx1030).
 * 4-tier exact resolution:
 *   Tier 1 (total_valid <= topk): 2 coalesced scans (hist + direct emit).
 *   Tier 2 (n_cand <= 3584):      2 coalesced scans (hist + compact key/slot in LDS + in-LDS refine/emit).
 *   Tier 3 (cnt0 <= 7168):        3 coalesced scans (hist + compact boundary keys + emit).
 *   Tier 4 (cnt0 > 7168):         remaining 3 radix passes over [0, rem_end) + emit.
 */
constexpr int kSelPfCandCap = 3584; /* 3584 * 8 B = 28,672 B */
constexpr int kSelPfKeyCap  = 7168; /* 7168 * 4 B = 28,672 B */

__device__ __forceinline__ void dsa_token_select_prefill12_body(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    __shared__ __align__(16) union {
        uint32_t suf[kSelSplitBins];
        struct {
            uint32_t key[kSelPfCandCap];
            int32_t  slot[kSelPfCandCap];
        } cand;
        uint32_t key_only[kSelPfKeyCap];
    } u_lds;
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t wsum2[2][kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out, sh_tot, sh_ncand, sh_cnt0, sh_want0;
    __shared__ int      sh_seq, sh_b0, sh_tier;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    int seq;
    if (nseq == 1) {
        seq = (m >= cu[0] && m < cu[cu_s]) ? 0 : -1;
    } else {
        if (t == 0) sh_seq = -1;
        __syncthreads();
        for (int i = t; i < nseq; i += kSelThreads)
            if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
        __syncthreads();
        seq = sh_seq;
    }
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * (size_t)o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = min(s_cols, max_tok);
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores + (size_t)m * (size_t)s_ld;
    const int32_t* tb = bt + (size_t)seq * (size_t)bt_rs;
    const bool vec4_ok = (bs == 16 && bt_cs == 1 && (((uintptr_t)sc & 15u) == 0u));

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = (bs == 16 && bt_cs == 1)
            ? tb[(long)(tok >> 4)]
            : tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0)
            ? ((bs == 16) ? (int32_t)(pg * 16 + (tok & 15))
                          : (int32_t)(pg * bs + (tok % bs)))
            : -1;
    };

    /* Pass 1: 12-bit coarse histogram over [0, rem_end). */
    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int i4 = t; i4 < (kSelSplitBins >> 2); i4 += kSelThreads)
            *(uint4*)(u_lds.suf + (i4 << 2)) = z4;
    }
    __syncthreads();

    if (vec4_ok) {
        const int g4_hi = (rem_end + 3) >> 2;
        for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
            const int tok0 = g4 << 2;
            const int32_t pg = tb[(long)(tok0 >> 4)];
            if (pg < 0) continue;
            if (tok0 + 4 <= rem_end) {
                const float4 v = *(const float4*)(sc + (size_t)tok0);
                const uint32_t k0 = dsa_keyof(v.x, 0);
                const uint32_t k1 = dsa_keyof(v.y, 0);
                const uint32_t k2 = dsa_keyof(v.z, 0);
                const uint32_t k3 = dsa_keyof(v.w, 0);
                if (k0 != 0u) atomicAdd(&u_lds.suf[k0 >> 20], 1u);
                if (k1 != 0u) atomicAdd(&u_lds.suf[k1 >> 20], 1u);
                if (k2 != 0u) atomicAdd(&u_lds.suf[k2 >> 20], 1u);
                if (k3 != 0u) atomicAdd(&u_lds.suf[k3 >> 20], 1u);
            } else {
                for (int tok = tok0; tok < rem_end; ++tok) {
                    const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                    if (k != 0u) atomicAdd(&u_lds.suf[k >> 20], 1u);
                }
            }
        }
    } else {
        for (int tok = t; tok < rem_end; tok += kSelThreads) {
            const int32_t sl = slot_at(tok);
            if (sl < 0) continue;
            const uint32_t k = dsa_keyof(sc[(size_t)tok], sl);
            if (k != 0u) atomicAdd(&u_lds.suf[k >> 20], 1u);
        }
    }
    __syncthreads();

    /* Helper: in-place 4096-bin suffix sum in u_lds.suf, using hist[0..7] for wave totals. */
    auto suf4096 = [&]() {
        const int base = t * 16;
        const uint4 v0 = *(const uint4*)(u_lds.suf + base + 0);
        const uint4 v1 = *(const uint4*)(u_lds.suf + base + 4);
        const uint4 v2 = *(const uint4*)(u_lds.suf + base + 8);
        const uint4 v3 = *(const uint4*)(u_lds.suf + base + 12);
        const uint32_t lsum =
            (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w) +
            (v2.x + v2.y) + (v2.z + v2.w) + (v3.x + v3.y) + (v3.z + v3.w);
        const uint32_t w_suf = nc_wave_suffix_u32(lsum, lane);
        if (lane == 0) hist[wave] = w_suf;
        __syncthreads();

        uint32_t carry = w_suf - lsum;
        for (int w = wave + 1; w < kSelWaves; ++w) carry += hist[w];
        uint4 o3, o2, o1, o0;
        carry += v3.w; o3.w = carry; carry += v3.z; o3.z = carry;
        carry += v3.y; o3.y = carry; carry += v3.x; o3.x = carry;
        carry += v2.w; o2.w = carry; carry += v2.z; o2.z = carry;
        carry += v2.y; o2.y = carry; carry += v2.x; o2.x = carry;
        carry += v1.w; o1.w = carry; carry += v1.z; o1.z = carry;
        carry += v1.y; o1.y = carry; carry += v1.x; o1.x = carry;
        carry += v0.w; o0.w = carry; carry += v0.z; o0.z = carry;
        carry += v0.y; o0.y = carry; carry += v0.x; o0.x = carry;
        *(uint4*)(u_lds.suf + base + 0)  = o0;
        *(uint4*)(u_lds.suf + base + 4)  = o1;
        *(uint4*)(u_lds.suf + base + 8)  = o2;
        *(uint4*)(u_lds.suf + base + 12) = o3;
        __syncthreads();
    };

    /* In-place 4096-bin suffix sum (16 contiguous bins/thread), using hist[0..7] for wave totals. */
    suf4096();

    if (t == 0) {
        const uint32_t tot = u_lds.suf[0];
        sh_tot = tot;
        sh_b0 = 0;
        sh_ncand = tot;
        sh_cnt0 = 0u;
        sh_want0 = 0u;
        sh_tier = (rem_end <= topk || tot <= (uint32_t)topk) ? 1 : 4;
    }
    __syncthreads();

    if (sh_tier != 1) {
        const uint32_t want = (uint32_t)topk;
        for (int b = t; b < kSelSplitBins; b += kSelThreads) {
            const uint32_t s_cur = u_lds.suf[b];
            const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? u_lds.suf[b + 1] : 0u;
            if (s_cur >= want && s_nxt < want) {
                const uint32_t cnt0 = s_cur - s_nxt;
                sh_b0    = b;
                sh_ncand = s_cur;
                sh_cnt0  = cnt0;
                sh_want0 = want - s_nxt;
                sh_tier  = (s_cur <= (uint32_t)kSelPfCandCap)
                    ? 2
                    : ((cnt0 <= (uint32_t)kSelPfKeyCap) ? 3 : 4);
            }
        }
    }
    __syncthreads();

    const int tier     = sh_tier;
    const int b0_bin   = sh_b0;
    const uint32_t n_cand = sh_ncand;
    const uint32_t cnt0   = sh_cnt0;
    const uint32_t want0  = sh_want0;
    const uint32_t tot_v  = sh_tot;

    /* Helper: emit hi (k > T) and eq (k == T) directly from scores -> ou[0..topk-1].
     * Slot-identical ascending order with 1 packed barrier per 1024 tokens (double-buffered wsum2). */
    auto emit_from_scores = [&](uint32_t T, uint32_t need) {
        uint32_t cur_h = 0u, cur_e = 0u;
        int buf = 0;
        if (vec4_ok) {
            for (int c0 = 0; c0 < rem_end; c0 += 1024) {
                const int tok0 = c0 + t * 4;
                int32_t pg = -1;
                if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
                uint32_t kk[4] = {0u, 0u, 0u, 0u};
                bool hi[4] = {false, false, false, false};
                bool eq[4] = {false, false, false, false};
                if (pg >= 0) {
                    if (tok0 + 4 <= rem_end) {
                        const float4 v = *(const float4*)(sc + (size_t)tok0);
                        kk[0] = dsa_keyof(v.x, 0);
                        kk[1] = dsa_keyof(v.y, 0);
                        kk[2] = dsa_keyof(v.z, 0);
                        kk[3] = dsa_keyof(v.w, 0);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (tok0 + j < rem_end && kk[j] != 0u) {
                            hi[j] = (kk[j] > T);
                            eq[j] = (kk[j] == T);
                        }
                    }
                }
                const uint32_t ch = (uint32_t)hi[0] + (uint32_t)hi[1] + (uint32_t)hi[2] + (uint32_t)hi[3];
                const uint32_t ce = (uint32_t)eq[0] + (uint32_t)eq[1] + (uint32_t)eq[2] + (uint32_t)eq[3];
                const uint32_t inch = nc_wave_prefix_u32(ch, lane);
                const uint32_t ince = nc_wave_prefix_u32(ce, lane);
                if (lane == 31) wsum2[buf][wave] = (inch << 16) | ince;
                __syncthreads();
                uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
                for (int w = 0; w < kSelWaves; ++w) {
                    const uint32_t pk = wsum2[buf][w];
                    const uint32_t wh = pk >> 16;
                    const uint32_t we = pk & 0xFFFFu;
                    if (w < wave) { before_h += wh; before_e += we; }
                    tot_h += wh;
                    tot_e += we;
                }
                uint32_t dh = cur_h + before_h + (inch - ch);
                uint32_t de = cur_e + before_e + (ince - ce);
                const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (hi[j]) {
                        if (dh < (uint32_t)topk) ou[dh] = base_sl + j;
                        ++dh;
                    }
                    if (eq[j]) {
                        if (de < need) ou[(uint32_t)topk - need + de] = base_sl + j;
                        ++de;
                    }
                }
                cur_h += tot_h;
                cur_e += tot_e;
                buf ^= 1;
            }
            if (t == 0) sh_out = (uint32_t)topk;
            __syncthreads();
            return;
        }
        if (t == 0) sh_out = 0u;
        __syncthreads();
        uint32_t taken_eq = 0u;
        {
            for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                const int b = b0 + t;
                int32_t sl = -1;
                uint32_t k = 0u;
                if (b < rem_end) {
                    sl = slot_at(b);
                    k = dsa_keyof(sc[(size_t)b], sl);
                }
                const bool hi = (b < rem_end) && (k != 0u) && (k > T);
                const bool eq = (b < rem_end) && (k != 0u) && (k == T);
                const unsigned long long mh = __ballot(hi), me = __ballot(eq);
                const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
                const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
                __syncthreads();
                uint32_t before_h = 0u, tot_h = 0u;
                sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
                const uint32_t base_h = sh_out + before_h;
                __syncthreads();
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
                __syncthreads();
                uint32_t before_e = 0u, tot_e = 0u;
                sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
                const uint32_t base_e = taken_eq + before_e;
                if (hi) {
                    const uint32_t sl_idx = base_h + rh;
                    if (sl_idx < (uint32_t)topk) ou[sl_idx] = sl;
                }
                if (eq) {
                    const uint32_t rnk = base_e + re;
                    if (rnk < need) ou[(uint32_t)topk - need + rnk] = sl;
                }
                __syncthreads();
                if (t == 0) sh_out += tot_h;
                taken_eq += tot_e;
                __syncthreads();
            }
        }
        if (t == 0) sh_out = (uint32_t)topk;
        __syncthreads();
    };

    if (tier == 1) {
        /* Tier 1: every valid remote token fits in topk -> 1-barrier ordered coalesced emit. */
        if (t == 0) sh_out = 0u;
        __syncthreads();
        if (tot_v > 0u) {
            if (vec4_ok) {
                uint32_t cur_base = 0u;
                int buf = 0;
                for (int c0 = 0; c0 < rem_end && cur_base < tot_v; c0 += 1024) {
                    const int tok0 = c0 + t * 4;
                    int32_t pg = -1;
                    if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
                    bool keep[4] = {false, false, false, false};
                    if (pg >= 0) {
                        if (tok0 + 4 <= rem_end) {
                            const float4 v = *(const float4*)(sc + (size_t)tok0);
                            keep[0] = (dsa_keyof(v.x, 0) != 0u);
                            keep[1] = (dsa_keyof(v.y, 0) != 0u);
                            keep[2] = (dsa_keyof(v.z, 0) != 0u);
                            keep[3] = (dsa_keyof(v.w, 0) != 0u);
                        } else {
                            for (int j = 0; j < 4; ++j)
                                if (tok0 + j < rem_end)
                                    keep[j] = (dsa_keyof(sc[(size_t)(tok0 + j)], 0) != 0u);
                        }
                    }
                    const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                        + (uint32_t)keep[2] + (uint32_t)keep[3];
                    const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
                    if (lane == 31) wsum2[buf][wave] = inc;
                    __syncthreads();
                    uint32_t before_w = 0u, tot_c = 0u;
#pragma unroll
                    for (int w = 0; w < kSelWaves; ++w) {
                        const uint32_t wc = wsum2[buf][w];
                        if (w < wave) before_w += wc;
                        tot_c += wc;
                    }
                    uint32_t dst = cur_base + before_w + (inc - cnt4);
                    const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (keep[j]) {
                            if (dst < (uint32_t)topk) ou[dst] = base_sl + j;
                            ++dst;
                        }
                    }
                    cur_base += tot_c;
                    buf ^= 1;
                }
                if (t == 0) sh_out = cur_base;
                __syncthreads();
            } else {
                for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                    const uint32_t cur_base = sh_out;
                    if (cur_base >= tot_v) break;
                    const int b = b0 + t;
                    int32_t sl = -1;
                    uint32_t k = 0u;
                    if (b < rem_end) {
                        sl = slot_at(b);
                        k = dsa_keyof(sc[(size_t)b], sl);
                    }
                    const bool keep = (b < rem_end) && (k != 0u);
                    const unsigned long long mv = __ballot(keep);
                    const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
                    if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
                    __syncthreads();
                    uint32_t before_w = 0u, tot_c = 0u;
                    sel_counts_before(wsum, lane, wave, &before_w, &tot_c);
                    if (keep && cur_base + before_w + rv < (uint32_t)topk)
                        ou[cur_base + before_w + rv] = sl;
                    __syncthreads();
                    if (t == 0) sh_out = cur_base + tot_c;
                    __syncthreads();
                }
            }
        }
    } else if (tier == 2) {
        /* Tier 2 (2-scan hot path): 1-barrier ordered compact (k >> 20) >= b0_bin into u_lds.cand. */
        if (vec4_ok) {
            uint32_t cur_base = 0u;
            int buf = 0;
            for (int c0 = 0; c0 < rem_end && cur_base < n_cand; c0 += 1024) {
                const int tok0 = c0 + t * 4;
                int32_t pg = -1;
                if (tok0 < rem_end) pg = tb[(long)(tok0 >> 4)];
                uint32_t kk[4] = {0u, 0u, 0u, 0u};
                bool keep[4] = {false, false, false, false};
                if (pg >= 0) {
                    if (tok0 + 4 <= rem_end) {
                        const float4 v = *(const float4*)(sc + (size_t)tok0);
                        kk[0] = dsa_keyof(v.x, 0);
                        kk[1] = dsa_keyof(v.y, 0);
                        kk[2] = dsa_keyof(v.z, 0);
                        kk[3] = dsa_keyof(v.w, 0);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        keep[j] = (tok0 + j < rem_end) && (kk[j] != 0u) && ((kk[j] >> 20) >= (uint32_t)b0_bin);
                }
                const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                    + (uint32_t)keep[2] + (uint32_t)keep[3];
                const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
                if (lane == 31) wsum2[buf][wave] = inc;
                __syncthreads();
                uint32_t before_w = 0u, tot_c = 0u;
#pragma unroll
                for (int w = 0; w < kSelWaves; ++w) {
                    const uint32_t wc = wsum2[buf][w];
                    if (w < wave) before_w += wc;
                    tot_c += wc;
                }
                uint32_t dst = cur_base + before_w + (inc - cnt4);
                const int32_t base_sl = pg * 16 + (tok0 & 15);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (keep[j]) {
                        if (dst < (uint32_t)kSelPfCandCap) {
                            u_lds.cand.key[dst]  = kk[j];
                            u_lds.cand.slot[dst] = base_sl + j;
                        }
                        ++dst;
                    }
                }
                cur_base += tot_c;
                buf ^= 1;
            }
            __syncthreads();
        } else {
            if (t == 0) sh_out = 0u;
            __syncthreads();
            for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                const uint32_t cur_base = sh_out;
                if (cur_base >= n_cand) break;
                const int b = b0 + t;
                int32_t sl = -1;
                uint32_t k = 0u;
                if (b < rem_end) {
                    sl = slot_at(b);
                    k = dsa_keyof(sc[(size_t)b], sl);
                }
                const bool keep = (b < rem_end) && (k != 0u) && ((k >> 20) >= (uint32_t)b0_bin);
                const unsigned long long mv = __ballot(keep);
                const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
                __syncthreads();
                uint32_t before_w = 0u, tot_c = 0u;
                sel_counts_before(wsum, lane, wave, &before_w, &tot_c);
                const uint32_t dst = cur_base + before_w + rv;
                if (keep && dst < (uint32_t)kSelPfCandCap) {
                    u_lds.cand.key[dst]  = k;
                    u_lds.cand.slot[dst] = sl;
                }
                __syncthreads();
                if (t == 0) sh_out = cur_base + tot_c;
                __syncthreads();
            }
        }

        /* 3 in-LDS refinement passes over u_lds.cand.key[0..n_cand-1]. */
        const int nc = (int)n_cand;
        uint32_t fixed = (uint32_t)b0_bin << 20;
        uint32_t want  = want0;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
            const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
            const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < nc; b += kSelThreads) {
                const uint32_t k = u_lds.cand.key[b];
                if ((k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            fixed = sh_T;
            want  = sh_need;
        }
        const uint32_t T = fixed, need = want;

        /* 1-barrier ordered emit over u_lds.cand using double-buffered packed wsum2. */
        {
            uint32_t cur_h = 0u, cur_e = 0u;
            int buf = 0;
            for (int b0 = 0; b0 < nc; b0 += kSelThreads) {
                const int b = b0 + t;
                const uint32_t k = (b < nc) ? u_lds.cand.key[b] : 0u;
                const bool hi = (b < nc) && (k > T);
                const bool eq = (b < nc) && (k == T);
                const unsigned long long mh = __ballot(hi), me = __ballot(eq);
                const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
                const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
                if (lane == 0)
                    wsum2[buf][wave] = ((uint32_t)__popcll(mh) << 16) | (uint32_t)__popcll(me);
                __syncthreads();
                uint32_t before_h = 0u, tot_h = 0u, before_e = 0u, tot_e = 0u;
#pragma unroll
                for (int w = 0; w < kSelWaves; ++w) {
                    const uint32_t pk = wsum2[buf][w];
                    const uint32_t wh = pk >> 16;
                    const uint32_t we = pk & 0xFFFFu;
                    if (w < wave) { before_h += wh; before_e += we; }
                    tot_h += wh;
                    tot_e += we;
                }
                if (hi) {
                    const uint32_t sl_idx = cur_h + before_h + rh;
                    if (sl_idx < (uint32_t)topk) ou[sl_idx] = u_lds.cand.slot[b];
                }
                if (eq) {
                    const uint32_t rnk = cur_e + before_e + re;
                    if (rnk < need) ou[(uint32_t)topk - need + rnk] = u_lds.cand.slot[b];
                }
                cur_h += tot_h;
                cur_e += tot_e;
                buf ^= 1;
            }
            if (t == 0) sh_out = (uint32_t)topk;
            __syncthreads();
        }
    } else if (tier == 3) {
        /* Tier 3 (3-scan): barrier-free collect boundary bin (k >> 20) == b0_bin into u_lds.key_only. */
        if (t == 0) sh_out = 0u;
        __syncthreads();
        if (vec4_ok) {
            const int g4_hi = (rem_end + 3) >> 2;
            for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                uint32_t kk[4] = {0u, 0u, 0u, 0u};
                bool keep[4] = {false, false, false, false};
                if (pg >= 0) {
                    if (tok0 + 4 <= rem_end) {
                        const float4 v = *(const float4*)(sc + (size_t)tok0);
                        kk[0] = dsa_keyof(v.x, 0);
                        kk[1] = dsa_keyof(v.y, 0);
                        kk[2] = dsa_keyof(v.z, 0);
                        kk[3] = dsa_keyof(v.w, 0);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (tok0 + j < rem_end) kk[j] = dsa_keyof(sc[(size_t)(tok0 + j)], 0);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        keep[j] = (tok0 + j < rem_end) && (kk[j] != 0u) && ((kk[j] >> 20) == (uint32_t)b0_bin);
                }
                const uint32_t cnt4 = (uint32_t)keep[0] + (uint32_t)keep[1]
                                    + (uint32_t)keep[2] + (uint32_t)keep[3];
                const uint32_t inc = nc_wave_prefix_u32(cnt4, lane);
                const uint32_t w_tot = __shfl(inc, 31, 32);
                if (w_tot > 0u) {
                    uint32_t w_base = 0u;
                    if (lane == 31) w_base = atomicAdd(&sh_out, w_tot);
                    w_base = __shfl(w_base, 31, 32);
                    uint32_t dst = w_base + (inc - cnt4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (keep[j]) {
                            if (dst < (uint32_t)kSelPfKeyCap) u_lds.key_only[dst] = kk[j];
                            ++dst;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
                const uint32_t cur_base = sh_out;
                if (cur_base >= cnt0) break;
                const int b = b0 + t;
                uint32_t k = 0u;
                if (b < rem_end) {
                    const int32_t sl = slot_at(b);
                    k = dsa_keyof(sc[(size_t)b], sl);
                }
                const bool keep = (b < rem_end) && (k != 0u) && ((k >> 20) == (uint32_t)b0_bin);
                const unsigned long long mv = __ballot(keep);
                const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
                __syncthreads();
                uint32_t before_w = 0u, tot_c = 0u;
                sel_counts_before(wsum, lane, wave, &before_w, &tot_c);
                const uint32_t dst = cur_base + before_w + rv;
                if (keep && dst < (uint32_t)kSelPfKeyCap) u_lds.key_only[dst] = k;
                __syncthreads();
                if (t == 0) sh_out = cur_base + tot_c;
                __syncthreads();
            }
        }

        const int nc = (int)cnt0;
        uint32_t fixed = (uint32_t)b0_bin << 20;
        uint32_t want  = want0;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
            const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
            const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int b = t; b < nc; b += kSelThreads) {
                const uint32_t k = u_lds.key_only[b];
                if ((k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            fixed = sh_T;
            want  = sh_need;
        }
        emit_from_scores(fixed, want);
    } else {
        /* Tier 4 (clustered/repetitive scores): coalesced float4 12-bit pass (bits 19..8) +
         * coalesced float4 8-bit pass (bits 7..0), replacing 3 scalar scans. */
        if (vec4_ok) {
            const int g4_hi = (rem_end + 3) >> 2;
            const uint32_t b0_u = (uint32_t)b0_bin;
            for (int i = t; i < kSelSplitBins; i += kSelThreads) u_lds.suf[i] = 0u;
            __syncthreads();
            for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                if (pg < 0) continue;
                if (tok0 + 4 <= rem_end) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    const uint32_t k0 = dsa_keyof(v.x, 0);
                    const uint32_t k1 = dsa_keyof(v.y, 0);
                    const uint32_t k2 = dsa_keyof(v.z, 0);
                    const uint32_t k3 = dsa_keyof(v.w, 0);
                    if (k0 != 0u && (k0 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k0 >> 8) & 0xFFFu], 1u);
                    if (k1 != 0u && (k1 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k1 >> 8) & 0xFFFu], 1u);
                    if (k2 != 0u && (k2 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k2 >> 8) & 0xFFFu], 1u);
                    if (k3 != 0u && (k3 >> 20) == b0_u) atomicAdd(&u_lds.suf[(k3 >> 8) & 0xFFFu], 1u);
                } else {
                    for (int tok = tok0; tok < rem_end; ++tok) {
                        const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                        if (k != 0u && (k >> 20) == b0_u) atomicAdd(&u_lds.suf[(k >> 8) & 0xFFFu], 1u);
                    }
                }
            }
            __syncthreads();
            suf4096();
            if (t == 0) { sh_T = b0_u << 20; sh_need = want0; }
            __syncthreads();
            for (int b = t; b < kSelSplitBins; b += kSelThreads) {
                const uint32_t s_cur = u_lds.suf[b];
                const uint32_t s_nxt = (b + 1 < kSelSplitBins) ? u_lds.suf[b + 1] : 0u;
                if (s_cur >= want0 && s_nxt < want0) {
                    sh_T    = (b0_u << 20) | ((uint32_t)b << 8);
                    sh_need = want0 - s_nxt;
                }
            }
            __syncthreads();
            const uint32_t b24_fixed = sh_T;
            const uint32_t want24    = sh_need;
            const uint32_t b24_hi    = b24_fixed >> 8;
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
            __syncthreads();
            for (int g4 = t; g4 < g4_hi; g4 += kSelThreads) {
                const int tok0 = g4 << 2;
                const int32_t pg = tb[(long)(tok0 >> 4)];
                if (pg < 0) continue;
                if (tok0 + 4 <= rem_end) {
                    const float4 v = *(const float4*)(sc + (size_t)tok0);
                    const uint32_t k0 = dsa_keyof(v.x, 0);
                    const uint32_t k1 = dsa_keyof(v.y, 0);
                    const uint32_t k2 = dsa_keyof(v.z, 0);
                    const uint32_t k3 = dsa_keyof(v.w, 0);
                    if (k0 != 0u && (k0 >> 8) == b24_hi) atomicAdd(&hist[k0 & 255u], 1u);
                    if (k1 != 0u && (k1 >> 8) == b24_hi) atomicAdd(&hist[k1 & 255u], 1u);
                    if (k2 != 0u && (k2 >> 8) == b24_hi) atomicAdd(&hist[k2 & 255u], 1u);
                    if (k3 != 0u && (k3 >> 8) == b24_hi) atomicAdd(&hist[k3 & 255u], 1u);
                } else {
                    for (int tok = tok0; tok < rem_end; ++tok) {
                        const uint32_t k = dsa_keyof(sc[(size_t)tok], 0);
                        if (k != 0u && (k >> 8) == b24_hi) atomicAdd(&hist[k & 255u], 1u);
                    }
                }
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = b24_fixed; sh_need = want24 - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want24 && after < want24) {
                    sh_T    = b24_fixed | (uint32_t)t;
                    sh_need = want24 - after;
                }
            }
            __syncthreads();
            emit_from_scores(sh_T, sh_need);
        } else {
            uint32_t fixed = (uint32_t)b0_bin << 20;
            uint32_t want  = want0;
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = (pass == 0) ? 16 : ((pass == 1) ? 8 : 0);
                const uint32_t mask = (pass == 0) ? 0xFFF00000u : (0xFFFFFFFFu << (shift + 8));
                const uint32_t bin_mask = (pass == 0) ? 15u : 255u;
                for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0u;
                __syncthreads();
                for (int b = t; b < rem_end; b += kSelThreads) {
                    const int32_t sl = slot_at(b);
                    if (sl < 0) continue;
                    const uint32_t k = dsa_keyof(sc[(size_t)b], sl);
                    if (k != 0u && (k & mask) == (fixed & mask))
                        atomicAdd(&hist[(k >> shift) & bin_mask], 1u);
                }
                __syncthreads();
                sel_bin_suffix(hist, suf, wsum);
                if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
                __syncthreads();
                {
                    const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                    if (suf[t] >= want && after < want) {
                        sh_T    = fixed | ((uint32_t)t << shift);
                        sh_need = want - after;
                    }
                }
                __syncthreads();
                fixed = sh_T;
                want  = sh_need;
            }
            emit_from_scores(fixed, want);
        }
    }

    /* Common tail: append valid local window slots, pad -1, write length. */
    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0u, tot_v = 0u;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(kSelThreads) void dsa_token_select_prefill12_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_token_select_prefill12_body(scores, bt, pos, cu, slots, length,
                                    nb, bs, topk, win, nseq, s_cols,
                                    s_ld, bt_rs, bt_cs, o_ld, pos_s, cu_s, len_s);
    if constexpr (CH::on) r2d_chain_done();
}

/* Fused LayerNorm + pow2-E4M3 quant + paged index cache store (ported from libr4d/r4d_ernie_dsa.hip) */
__device__ __forceinline__ float dsa_isf_ceil_pow2(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t u = __float_as_uint(x);
    if ((u & 0x007fffffu) != 0u) u = (u & 0xff800000u) + 0x00800000u;
    return __uint_as_float(u);
}
__device__ __forceinline__ float dsa_isf_pow2_rcp(float sc) {
    if (sc <= 0.0f) return 0.0f;
    uint32_t u = __float_as_uint(sc);
    return __uint_as_float((254u << 23) - (u & 0x7f800000u));
}
__device__ __forceinline__ float dsa_isf_clamp448(float x) {
    return fminf(fmaxf(x, -448.0f), 448.0f);
}
__device__ __forceinline__ float dsa_isf_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return __uint_as_float(r);
}
/* Branchless bit-exact f32 -> E4M3FN RNE (verified 0 mismatches over all 2^31 magnitudes +
 * negative sign symmetry against r2d_fp8::f32_to_e4m3 / rad_f32_to_fp8e4m3). */
__device__ __forceinline__ uint32_t dsa_isf_f32_to_e4m3(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    const uint32_t n_u = a - (120u << 23);
    const uint32_t n_q = (n_u + 0x7ffffu + ((n_u >> 20) & 1u)) >> 20;
    const uint32_t sub = __builtin_bit_cast(uint32_t, __builtin_bit_cast(float, a) + 16384.0f) - 0x46800000u;
    uint32_t r = (a < 0x3c800000u) ? sub : n_q;
    r = (r > 0x7eu) ? 0x7eu : r;
    r = (a >= 0x43e00000u) ? 0x7eu : r;
    r = (a >  0x7f800000u) ? 0x7fu : r;
    return s | r;
}

__device__ __forceinline__ void dsa_index_store_fused_body(
    const uint16_t* __restrict__ k, const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    const float* __restrict__ norm_w, const float* __restrict__ norm_b,
    const uint16_t* __restrict__ gate_in, float* __restrict__ gate_out,
    int M, int bs, int gate_cols, float eps, long pages, long kp, long smp, long cp, long ct,
    long gip, long gop) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const float w0 = norm_w[lane * 4 + 0];
    const float w1 = norm_w[lane * 4 + 1];
    const float w2 = norm_w[lane * 4 + 2];
    const float w3 = norm_w[lane * 4 + 3];
    const bool has_b = norm_b != nullptr;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (has_b) {
        if ((((uintptr_t)norm_b) & 15u) == 0u) {
            const float4 bv = *(const float4*)(norm_b + lane * 4);
            b0 = bv.x; b1 = bv.y; b2 = bv.z; b3 = bv.w;
        } else {
            b0 = norm_b[lane * 4 + 0];
            b1 = norm_b[lane * 4 + 1];
            b2 = norm_b[lane * 4 + 2];
            b3 = norm_b[lane * 4 + 3];
        }
    }

    const int32_t slot = __builtin_amdgcn_readfirstlane(sm[(long)m * smp]);
    const uint16_t* xp = k + (long)m * kp + lane * 4;
    const float x0 = __uint_as_float((uint32_t)xp[0] << 16);
    const float x1 = __uint_as_float((uint32_t)xp[1] << 16);
    const float x2 = __uint_as_float((uint32_t)xp[2] << 16);
    const float x3 = __uint_as_float((uint32_t)xp[3] << 16);

    if (gate_in && gate_out) {
        const uint16_t* gp = gate_in + (long)m * gip;
        float* op          = gate_out + (long)m * gop;
        for (int j = lane; j < gate_cols; j += 32)
            op[j] = __uint_as_float((uint32_t)gp[j] << 16);
    }

    if (slot < 0 || (long)slot >= pages * bs) return;

    const float mean = r2d_wave_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
    const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
    const float var = r2d_wave_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);
    const float inv_std = rsqrtf(var + eps);

    float y0 = d0 * inv_std * w0 + b0;
    float y1 = d1 * inv_std * w1 + b1;
    float y2 = d2 * inv_std * w2 + b2;
    float y3 = d3 * inv_std * w3 + b3;

    y0 = dsa_isf_bf16_rne(y0);
    y1 = dsa_isf_bf16_rne(y1);
    y2 = dsa_isf_bf16_rne(y2);
    y3 = dsa_isf_bf16_rne(y3);

    const float amax = r2d_wave_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)),
                                          fmaxf(fabsf(y2), fabsf(y3))));
    const float sc  = dsa_isf_ceil_pow2(__fdiv_rn(amax, 448.0f));
    const float inv = dsa_isf_pow2_rcp(sc);

    const uint32_t pk = dsa_isf_f32_to_e4m3(dsa_isf_clamp448(y0 * inv))
                      | (dsa_isf_f32_to_e4m3(dsa_isf_clamp448(y1 * inv)) << 8)
                      | (dsa_isf_f32_to_e4m3(dsa_isf_clamp448(y2 * inv)) << 16)
                      | (dsa_isf_f32_to_e4m3(dsa_isf_clamp448(y3 * inv)) << 24);

    const long page = (long)(bs == 16 ? (slot >> 4) : (slot / bs));
    const long off  = (long)(bs == 16 ? (slot & 15) : (slot % bs));
    uint8_t* dst    = cache + page * cp + off * ct;
    *(uint32_t*)(dst + lane * 4) = (uint32_t)pk;
    if (lane == 0) *(float*)(dst + 128) = sc;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(128) void dsa_index_store_fused_kernel(
    const uint16_t* __restrict__ k, const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    const float* __restrict__ norm_w, const float* __restrict__ norm_b,
    const uint16_t* __restrict__ gate_in, float* __restrict__ gate_out,
    int M, int bs, int gate_cols, float eps, long pages, long kp, long smp, long cp, long ct,
    long gip, long gop) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    dsa_index_store_fused_body(k, sm, cache, norm_w, norm_b, gate_in, gate_out,
                               M, bs, gate_cols, eps, pages, kp, smp, cp, ct, gip, gop);
    if constexpr (CH::on) r2d_chain_done();
}

}  /* namespace */

/* ========================================================================== C ABI entry points */

extern "C" int r2d_rad_dsa_index_store(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor* k_t  = r2d_opt(a, 0);
    const RadTensor* ks_t = r2d_opt(a, 1);
    const RadTensor* sm_t = r2d_opt(a, 2);
    const RadTensor* ca_t = r2d_opt(a, 3);
    const RadTensor* nw_t = r2d_opt(a, 4);
    const RadTensor* nb_t = r2d_opt(a, 5);
    const RadTensor* gi_t = r2d_opt(a, 6);
    const RadTensor* go_t = r2d_opt(a, 7);
    if (k_t && k_t->dtype == RAD_BF16) {
        if (!sm_t || !ca_t || ks_t || !nw_t || ((gi_t != nullptr) != (go_t != nullptr)))
            return R2D_NO(RAD_E_INVAL);
        if (sm_t->dtype != RAD_I32 || ca_t->dtype != RAD_U8 || nw_t->dtype != RAD_F32 ||
            (nb_t && nb_t->dtype != RAD_F32) || (gi_t && (gi_t->dtype != RAD_BF16 || go_t->dtype != RAD_F32)))
            return R2D_NO(RAD_E_DTYPE);
        const long M_t = sm_t->rank >= 1 ? sm_t->shape[0] : 0;
        const long M_b = (long)r2d_geti_or(a, "M", M_t);
        const long M   = std::min(M_t, M_b);
        const long n   = (long)r2d_geti_or(a, "n", 0);
        const long bs  = (long)r2d_geti_or(a, "block_size", 0);
        const float eps = (float)r2d_getf(a, "eps", 1e-6);
        if (!std::isfinite(eps) || eps <= 0.0f) return R2D_NO(RAD_E_SHAPE);
        if (M_t < 1 || M_b < 1 || M < 1 || M > (long)INT_MAX - 3 || n != 128 || bs < 1 ||
            !k_t->data || !sm_t->data || !ca_t->data || !nw_t->data ||
            (nb_t && !nb_t->data) || (gi_t && (!gi_t->data || !go_t->data)) ||
            k_t->rank != 2 || k_t->shape[0] < M || k_t->shape[1] < 128 ||
            k_t->stride[1] != 1 || k_t->stride[0] < 128 ||
            sm_t->rank != 1 || sm_t->shape[0] < M || sm_t->stride[0] < 1 ||
            nw_t->rank != 1 || nw_t->shape[0] < 128 || nw_t->stride[0] != 1 ||
            (nb_t && (nb_t->rank != 1 || nb_t->shape[0] < 128 || nb_t->stride[0] != 1)) ||
            ca_t->rank != 4 || ca_t->shape[0] < 1 || ca_t->shape[1] != 1 ||
            ca_t->shape[2] != bs || ca_t->shape[3] < 132 || (ca_t->shape[3] % 4) != 0 ||
            ca_t->stride[3] != 1 || ca_t->stride[2] < 132 || (ca_t->stride[2] % 4) != 0 ||
            ca_t->stride[0] < bs * ca_t->stride[2] || (ca_t->stride[0] % 4) != 0 ||
            ((uintptr_t)ca_t->data & 3u) != 0)
            return R2D_NO(RAD_E_SHAPE);
        int gate_cols = 0; long gip = 0, gop = 0;
        if (gi_t) {
            if (gi_t->rank != 2 || go_t->rank != 2 ||
                gi_t->shape[0] < M || go_t->shape[0] < M ||
                gi_t->shape[1] < 1 || gi_t->shape[1] > INT_MAX - 32 ||
                gi_t->shape[1] != go_t->shape[1] ||
                gi_t->stride[1] != 1 || go_t->stride[1] != 1 ||
                gi_t->stride[0] < gi_t->shape[1] || go_t->stride[0] < go_t->shape[1])
                return R2D_NO(RAD_E_SHAPE);
            gate_cols = (int)gi_t->shape[1];
            gip = (long)gi_t->stride[0];
            gop = (long)go_t->stride[0];
        }
        const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
        const dim3 grid((unsigned)((M + 3) / 4));
        const unsigned blk_thr = (M <= 4) ? (unsigned)(M * 32) : 128u;
        return chain
            ? R2D_EMIT(stream, dsa_index_store_fused_kernel<r4dchain>, grid, dim3(blk_thr), 0,
                       (const uint16_t*)k_t->data, (const int32_t*)sm_t->data, (uint8_t*)ca_t->data,
                       (const float*)nw_t->data, nb_t ? (const float*)nb_t->data : nullptr,
                       gi_t ? (const uint16_t*)gi_t->data : nullptr,
                       go_t ? (float*)go_t->data : nullptr,
                       (int)M, (int)bs, gate_cols, eps, (long)ca_t->shape[0],
                       (long)k_t->stride[0], (long)sm_t->stride[0],
                       (long)ca_t->stride[0], (long)ca_t->stride[2], gip, gop)
            : R2D_EMIT(stream, dsa_index_store_fused_kernel<R2dUnchained>, grid, dim3(blk_thr), 0,
                       (const uint16_t*)k_t->data, (const int32_t*)sm_t->data, (uint8_t*)ca_t->data,
                       (const float*)nw_t->data, nb_t ? (const float*)nb_t->data : nullptr,
                       gi_t ? (const uint16_t*)gi_t->data : nullptr,
                       go_t ? (float*)go_t->data : nullptr,
                       (int)M, (int)bs, gate_cols, eps, (long)ca_t->shape[0],
                       (long)k_t->stride[0], (long)sm_t->stride[0],
                       (long)ca_t->stride[0], (long)ca_t->stride[2], gip, gop);
    }
    if (nw_t || nb_t || gi_t || go_t)
        return R2D_NO(RAD_E_UNSUPPORTED);
    const RadTensor &k = a->t[0], &ks = a->t[1], &sm = a->t[2], &cache = a->t[3];
    if (k.dtype != RAD_F8E4M3 || ks.dtype != RAD_F32 ||
        sm.dtype != RAD_I32 || cache.dtype != RAD_U8)
        return R2D_NO(RAD_E_DTYPE);
    const long M_t = sm.rank >= 1 ? sm.shape[0] : 0;
    const long M_b = (long)r2d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_b);
    const long n   = (long)r2d_geti_or(a, "n", 0);
    const long bs  = (long)r2d_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_b < 1 || M < 1 || n < 4 || (n % 4) != 0 || bs < 1 ||
        !k.data || !ks.data || !sm.data || !cache.data ||
        k.rank != 2 || k.shape[0] < M || k.shape[1] != n || k.stride[1] != 1 || k.stride[0] < n ||
        sm.rank != 1 || sm.shape[0] < M || sm.stride[0] < 1 ||
        cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3u) != 0)
        return R2D_NO(RAD_E_SHAPE);
    if (ks.rank == 1) {
        if (ks.shape[0] < M || ks.stride[0] < 1) return R2D_NO(RAD_E_SHAPE);
    } else if (ks.rank == 2) {
        if (ks.shape[0] < M || ks.shape[1] != 1 || ks.stride[0] < 1) return R2D_NO(RAD_E_SHAPE);
    } else {
        return R2D_NO(RAD_E_SHAPE);
    }
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const dim3 grid((unsigned)((M + 3) / 4));
    return chain
        ? R2D_EMIT(stream, dsa_index_store_kernel<r4dchain>, grid, dim3(128), 0,
                   (const uint8_t*)k.data, (const float*)ks.data, (const int32_t*)sm.data,
                   (uint8_t*)cache.data, (int)M, (int)n, (int)bs, (long)cache.shape[0],
                   (long)k.stride[0], (long)ks.stride[0], (long)sm.stride[0],
                   (long)cache.stride[0], (long)cache.stride[2])
        : R2D_EMIT(stream, dsa_index_store_kernel<R2dUnchained>, grid, dim3(128), 0,
                   (const uint8_t*)k.data, (const float*)ks.data, (const int32_t*)sm.data,
                   (uint8_t*)cache.data, (int)M, (int)n, (int)bs, (long)cache.shape[0],
                   (long)k.stride[0], (long)ks.stride[0], (long)sm.stride[0],
                   (long)cache.stride[0], (long)cache.stride[2]);
}

extern "C" int r2d_rad_dsa_token_score(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 8) return R2D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1];
    const RadTensor &gate = a->t[2], &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = (a->n_t > 8 && a->t[8].data) ? &a->t[8] : nullptr;

    const long n      = (long)r2d_geti_or(a, "n", 0);
    const long h      = (long)r2d_geti_or(a, "heads", 0);
    const long win    = (long)r2d_geti_or(a, "window", -1);
    const long bs     = (long)r2d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r2d_geti_or(a, "seqs", 0);
    const long part   = (long)r2d_geti_or(a, "row_part", -1);
    const long M_t    = out.rank == 2 ? (long)out.shape[0]
                                      : (out.rank == 1 && gate.rank >= 1 ? (long)gate.shape[0] : 0);
    const long M_b    = (long)r2d_geti_or(a, "M", M_t);
    const long rows   = std::min(M_t, M_b);
    const long row0   = part > 0 ? part * rows : 0;

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (q.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 || gate.dtype != RAD_F32 ||
        cache.dtype != RAD_U8 || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || out.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (cu_part && (part < 0 || cu_part->dtype != RAD_I32)) return R2D_NO(RAD_E_INVAL);
    if (M_t < 1 || M_b < 1 || rows < 1 || rows > 65535 || n < 4 || n > 256 || (n % 4) != 0 ||
        h < 1 || h > 64 || win < 0 || bs < 1 || seqs_p < 1 ||
        !q.data || !qs.data || !gate.data || !cache.data || !bt.data || !pos.data || !cu.data || !out.data ||
        (out.rank != 2 && out.rank != 1) ||
        (out.rank == 2 && (out.shape[0] < rows || out.shape[1] < 1 || out.stride[1] != 1 || out.stride[0] < out.shape[1])) ||
        (out.rank == 1 && (out.stride[0] != 1 || (long)out.shape[0] < rows * (long)bt.shape[1] * bs)) ||
        q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1] ||
        qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h ||
        qs.stride[1] < 1 || qs.stride[0] < h * qs.stride[1] ||
        gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1] ||
        pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1 ||
        cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3u) != 0 ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1 ||
        (out.rank == 2 && out.shape[1] > bt.shape[1] * bs))
        return R2D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R2D_NO(RAD_E_SHAPE);

    if (cu_part) {
        const int rc = R2D_EMIT(stream, dsa_rebase_cu_kernel, dim3(1), dim3(64), 0,
                                (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                (long)cu.stride[0], (long)cu_part->stride[0],
                                (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

    DsaScoreMeta meta{};
    meta.qr = q.stride[0]; meta.qh = q.stride[1];
    meta.qsr = qs.stride[0]; meta.qsc = qs.stride[1];
    meta.gr = gate.stride[0]; meta.gc = gate.stride[1];
    meta.kp = cache.stride[0]; meta.kt = cache.stride[2];
    meta.btr = bt.stride[0]; meta.btc = bt.stride[1];
    meta.cur = cu.stride[0]; meta.pos_s = pos.stride[0];
    const long out_cols   = out.rank == 2 ? (long)out.shape[1] : (long)bt.shape[1] * bs;
    const long out_stride = out.rank == 2 ? (long)out.stride[0] : out_cols;
    meta.op = out_stride;
    meta.rows = (int)rows; meta.cols = (int)out_cols;
    meta.seqs = (int)bt.shape[0]; meta.pages = (int)cache.shape[0];
    meta.bs = (int)bs; meta.window = (int)win; meta.row0 = (int)row0;
    meta.heads = (int)h; meta.n = (int)n;
    meta.norm = 1.0f / std::sqrt((float)(h * n));

    if (h == 4 && n == 128) {
        if (rows >= 16) {
            const dim3 grid((unsigned)((rows + 7) / 8), (unsigned)((out_cols + 511) / 512));
            return R2D_EMIT(stream, dsa_token_score_h4_n128_2d_kernel, grid, dim3(128), 0,
                            (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                            (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                            (const int32_t*)cu.data, (float*)out.data, meta);
        }
        if (rows >= 5) {
            const dim3 grid((unsigned)((rows + 7) / 8), (unsigned)((out_cols + 255) / 256));
            return R2D_EMIT(stream, (dsa_token_score_h4_n128_dec2d_kernel<8, 2>), grid, dim3(128), 0,
                            (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                            (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                            (const int32_t*)cu.data, (float*)out.data, meta);
        }
        if (rows >= 2) {
            const dim3 grid((unsigned)((rows + 3) / 4), (unsigned)((out_cols + 255) / 256));
            return R2D_EMIT(stream, (dsa_token_score_h4_n128_dec2d_kernel<4, 2>), grid, dim3(128), 0,
                            (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                            (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                            (const int32_t*)cu.data, (float*)out.data, meta);
        }
        const unsigned gx = (unsigned)((out_cols + 127) / 128);
        const dim3 grid(gx, (unsigned)rows);
        return R2D_EMIT(stream, dsa_token_score_h4_n128_1lpk_kernel<1>, grid, dim3(128), 0,
                        (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                        (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                        (const int32_t*)cu.data, (float*)out.data, meta);
    }
    const uint32_t shmem = (uint32_t)(h * n);
    const dim3 grid((unsigned)((out_cols + 31) / 32), (unsigned)rows);
    return R2D_EMIT(stream, dsa_token_score_kernel, grid, dim3(128), shmem,
                    (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                    (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                    (const int32_t*)cu.data, (float*)out.data, meta);
}

extern "C" int64_t r2d_rad_dsa_token_select_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long topk = (long)r2d_geti_or(a, "topk", 0);
    long M = (long)r2d_geti_or(a, "M", 0);
    if (M <= 0 && a->t && a->n_t > 4 && a->t[4].rank >= 2) M = (long)a->t[4].shape[0];
    if (M < 1 || topk < 1 || topk > kSelSplitMaxTopk) return 0;
    if (a->t && a->n_t >= 6) {
        if (!a->t[0].data || M > kSelSplitMaxM) return 0;
        const long bs = (long)r2d_geti_or(a, "block_size", 0);
        if (bs < 1) return 0;
        const long live_cols = (long)a->t[1].shape[1] * bs;
        const long s_cols = (a->t[0].rank == 2) ? (long)a->t[0].shape[1] : live_cols;
        const long max_rem = std::min(s_cols, live_cols);
        if (max_rem <= kSelLdsCap) return 0;
        const int S = dsa_sel_choose_splits((int)M, max_rem);
        if (S < 2) return 0;
        return (int64_t)dsa_sel_scratch_layout((int)M, S, (int)topk).total;
    }
    /* Engine Registry::scratch_size passes a->t == nullptr with bucket upper bound M.
     * Return the max across all 1 <= m <= min(M, kSelSplitMaxM) so every decode step fits. */
    const int m_cap = (int)std::min<long>(M, kSelSplitMaxM);
    size_t need = 0u;
    for (int m = 1; m <= m_cap; ++m) {
        const int S = dsa_sel_choose_splits(m, 524288L);
        if (S >= 2) {
            const size_t t = dsa_sel_scratch_layout(m, S, (int)topk).total;
            if (t > need) need = t;
        }
    }
    return (int64_t)need;
}

extern "C" int r2d_rad_dsa_token_select(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return R2D_NO(RAD_E_INVAL);
    const RadTensor* scores = a->t[0].data ? &a->t[0] : nullptr;
    const RadTensor &bt = a->t[1], &pos = a->t[2], &cu = a->t[3],
                    &slots = a->t[4], &length = a->t[5];
    if ((scores && scores->dtype != RAD_F32) || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || slots.dtype != RAD_I32 || length.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);

    const long topk   = (long)r2d_geti_or(a, "topk", 0);
    const long win    = (long)r2d_geti_or(a, "window", -1);
    const long bs     = (long)r2d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r2d_geti_or(a, "seqs", 0);
    const long M_t    = slots.rank >= 2 ? (long)slots.shape[0] : 0;
    const long M_b    = (long)r2d_geti_or(a, "M", M_t);
    const long M      = std::min(M_t, M_b);
    if (M_t < 1 || M_b < 1 || M < 1 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1 ||
        !bt.data || !pos.data || !cu.data || !slots.data || !length.data ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1 ||
        pos.rank != 1 || pos.shape[0] < M || pos.stride[0] < 1 ||
        slots.rank != 2 || slots.shape[0] < M || slots.shape[1] < topk + win ||
        slots.stride[1] != 1 || slots.stride[0] < slots.shape[1] ||
        length.rank != 1 || length.shape[0] < M || length.stride[0] < 1)
        return R2D_NO(RAD_E_SHAPE);
    const long live_cols = (long)bt.shape[1] * bs;
    if (scores) {
        if (scores->rank == 2) {
            if (scores->shape[0] < M || scores->shape[1] < 1 ||
                scores->stride[1] != 1 || scores->stride[0] < scores->shape[1])
                return R2D_NO(RAD_E_SHAPE);
        } else if (scores->rank == 1) {
            if (scores->stride[0] != 1 || (long)scores->shape[0] < M * live_cols)
                return R2D_NO(RAD_E_SHAPE);
        } else {
            return R2D_NO(RAD_E_SHAPE);
        }
    }

    const int cap = select_lds_cap();
    const int s_cols = scores ? (scores->rank == 2 ? (int)scores->shape[1] : (int)live_cols) : (int)live_cols;
    const long s_stride = scores ? (scores->rank == 2 ? (long)scores->stride[0] : live_cols) : 0L;
    const long max_rem_l = std::min<long>((long)s_cols, live_cols);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;

    const bool prefer_pf12 = (max_rem_l <= 16384L && topk <= kSelPfCandCap);
    if (scores && !prefer_pf12 && M <= kSelSplitMaxM && max_rem_l > kSelLdsCap && topk <= kSelSplitMaxTopk) {
        const int S = dsa_sel_choose_splits((int)M, max_rem_l);
        if (S >= 2 && a->scratch && a->scratch_bytes > 0) {
            const DsaSelScratchLayout L = dsa_sel_scratch_layout((int)M, S, (int)topk);
            if ((size_t)a->scratch_bytes >= L.total) {
                uint8_t* base = (uint8_t*)a->scratch;
                uint64_t* cand       = (uint64_t*)(base + L.cand_off);
                uint32_t* part_hist  = (uint32_t*)(base + L.hist_off);
                uint32_t* off_cand   = (uint32_t*)(base + L.off_cand_off);
                DsaSelSplitRow* rows = (DsaSelSplitRow*)(base + L.row_st_off);
                const dim3 g_sm((unsigned)S, (unsigned)M);
                const dim3 g_m((unsigned)M);
                const dim3 blk(kSelThreads);
                int rc;
                if (chain) {
                    rc = R2D_EMIT(stream, dsa_sel_split_p1_hist12<r4dchain>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  (const int32_t*)pos.data, (const int32_t*)cu.data,
                                  part_hist, rows,
                                  (int)bt.shape[1], (int)bs, (int)win, (int)bt.shape[0], s_cols, S,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                  (long)pos.stride[0], (long)cu.stride[0]);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p2_red12<r4dchain>, g_m, blk, 0,
                                  part_hist, off_cand, rows, (int)topk, S);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p3_collect<r4dchain>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  off_cand, rows, cand,
                                  (int)bt.shape[1], (int)bs, S, L.cand_stride,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1]);
                    if (rc != RAD_OK) return rc;
                    return R2D_EMIT(stream, dsa_sel_split_p4_finalize<r4dchain>, g_m, blk, 0,
                                    (const float*)scores->data, (const int32_t*)bt.data,
                                    (const int32_t*)pos.data, (const int32_t*)cu.data,
                                    cand, rows, (int32_t*)slots.data, (int32_t*)length.data,
                                    (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0],
                                    s_cols, L.cand_stride,
                                    s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                    (long)slots.stride[0], (long)pos.stride[0], (long)cu.stride[0],
                                    (long)length.stride[0]);
                } else {
                    rc = R2D_EMIT(stream, dsa_sel_split_p1_hist12<R2dUnchained>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  (const int32_t*)pos.data, (const int32_t*)cu.data,
                                  part_hist, rows,
                                  (int)bt.shape[1], (int)bs, (int)win, (int)bt.shape[0], s_cols, S,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                  (long)pos.stride[0], (long)cu.stride[0]);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p2_red12<R2dUnchained>, g_m, blk, 0,
                                  part_hist, off_cand, rows, (int)topk, S);
                    if (rc != RAD_OK) return rc;
                    rc = R2D_EMIT(stream, dsa_sel_split_p3_collect<R2dUnchained>, g_sm, blk, 0,
                                  (const float*)scores->data, (const int32_t*)bt.data,
                                  off_cand, rows, cand,
                                  (int)bt.shape[1], (int)bs, S, L.cand_stride,
                                  s_stride, (long)bt.stride[0], (long)bt.stride[1]);
                    if (rc != RAD_OK) return rc;
                    return R2D_EMIT(stream, dsa_sel_split_p4_finalize<R2dUnchained>, g_m, blk, 0,
                                    (const float*)scores->data, (const int32_t*)bt.data,
                                    (const int32_t*)pos.data, (const int32_t*)cu.data,
                                    cand, rows, (int32_t*)slots.data, (int32_t*)length.data,
                                    (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0],
                                    s_cols, L.cand_stride,
                                    s_stride, (long)bt.stride[0], (long)bt.stride[1],
                                    (long)slots.stride[0], (long)pos.stride[0], (long)cu.stride[0],
                                    (long)length.stride[0]);
                }
            }
        }
    }

    if (scores && max_rem_l > kSelLdsCap && topk <= kSelPfCandCap) {
        return chain
            ? R2D_EMIT(stream, dsa_token_select_prefill12_kernel<r4dchain>, dim3((unsigned)M), dim3(kSelThreads), 0,
                       (const float*)scores->data,
                       (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                       (int32_t*)slots.data, (int32_t*)length.data,
                       (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                       s_stride,
                       (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                       (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0])
            : R2D_EMIT(stream, dsa_token_select_prefill12_kernel<R2dUnchained>, dim3((unsigned)M), dim3(kSelThreads), 0,
                       (const float*)scores->data,
                       (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                       (int32_t*)slots.data, (int32_t*)length.data,
                       (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                       s_stride,
                       (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                       (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0]);
    }

    const int max_rem = (int)max_rem_l;
    const int use_cap = (cap > 0 && max_rem <= cap) ? max_rem : 0;
    const uint32_t shmem = (uint32_t)use_cap * (uint32_t)sizeof(uint32_t);
    return chain
        ? R2D_EMIT(stream, dsa_token_select_kernel<r4dchain>, dim3((unsigned)M), dim3(kSelThreads), shmem,
                   scores ? (const float*)scores->data : nullptr,
                   (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                   (int32_t*)slots.data, (int32_t*)length.data,
                   (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                   s_stride,
                   (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                   (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0], use_cap)
        : R2D_EMIT(stream, dsa_token_select_kernel<R2dUnchained>, dim3((unsigned)M), dim3(kSelThreads), shmem,
                   scores ? (const float*)scores->data : nullptr,
                   (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                   (int32_t*)slots.data, (int32_t*)length.data,
                   (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                   s_stride,
                   (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                   (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0], use_cap);
}
