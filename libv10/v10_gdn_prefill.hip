/* v10_gdn_prefill.hip -- Gated Delta Net (Qwen3.8-27B / Qwen3.5) prefill kernels for
 * Vega 10 (MI25, gfx900, strictly wave64, 0 VGPR spills, -ffp-contract=off).
 *
 * Exports two plugin ABI entry points (gdn_conv_prep and gdn_gated_rmsnorm are served by libgeneric):
 *   v10_rad_gdn_kkt_solve      -- A = (I + strict_lower(diag(beta) * K K^T * e^{g_i - g_j}))^{-1}
 *                                 computed in exact FP32 (blocked 16 -> 32 -> 64, no WMMA)
 *   v10_rad_gdn_chunk_scan     -- chunked delta-rule scan (K=128, V=128, chunk=64, FP32 & FP16
 *                                 state cache, state_idx 1D/2D, cu[0] > 0)
 *
 * Architectural notes (gfx900 / wave64):
 *   - Strictly wave64 (kWave == 64); no RDNA-only ROW_XMASK, v_permlanex16, or WMMA.
 *   - Every kernel respects cu[0] > 0 (mixed decode+prefill steps and checkpoint cuts).
 */
#include "v10_common.h"
#include "v10_args.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kGdnK     = 128;
constexpr int kGdnV     = 128;
constexpr int kGdnChunk = 64;

/* ================================================================== device / host helpers */

__device__ __forceinline__ int32_t ldg_i32(const int32_t* p) {
    return *(const __attribute__((address_space(1))) int32_t*)p;
}

static inline int gdn_seqs_of(const RadTensor* cu, int* out) {
    if (!cu || cu->rank != 1 || cu->shape[0] < 2) return RAD_E_SHAPE;
    if (cu->dtype != RAD_I32 && cu->dtype != RAD_U32) return RAD_E_DTYPE;
    if (!v10_contig(cu)) return RAD_E_STRIDE;
    *out = (int)(cu->shape[0] - 1);
    return RAD_OK;
}

/* ================================================================== 2. gdn_kkt_solve
 *
 * A = (I + strict_lower(diag(beta) * K K^T * exp(g_i - g_j)))^{-1} per 64-token chunk.
 *
 * Block = 256 threads (4 wave64s), 1 block per (chunk, K-head hg).
 *   1. Compute strictly lower triangle of P = K K^T ONCE into LDS P_tri[2016] (8,064 B).
 *   2. For each V-head hh in 0..G-1:
 *      - Populate strictly lower M into s.u.A[64][65] (FP32, 16,640 B).
 *      - Step 1: 4 waves solve the 4 diagonal 16x16 blocks in FP32 (unrolled d[16] in VGPRs).
 *      - Step 2: 2 x 128 threads compute the two 32-merges M10 = -D1 * A10 * D0 via s.TMP.
 *      - Step 3: 256 threads compute the 64-merge M[32:, :32] = -Q^-1 * (R * P^-1) via s.TMP.
 *      - Step 4: Store live rows [0..rows) of A as bf16.
 *
 * Total LDS: 8,064 + 16,896 + 4,224 + 512 = 29,696 B (~29.0 KiB) -> 2 blocks/CU (8 wave64s/CU).
 */
constexpr int kKktThr = 256;

struct KktSmem {
    float P_tri[kGdnChunk * (kGdnChunk - 1) / 2];  /* 2016 floats = 8,064 B */
    union {
        uint16_t K[kGdnChunk][kGdnK + 4];          /* 64 * 132 * 2 = 16,896 B */
        float    A[kGdnChunk][kGdnChunk + 1];      /* 64 * 65 * 4  = 16,640 B */
    } u;
    float TMP[32][33];                             /* 4,224 B */
    float g[kGdnChunk];                            /* 256 B */
    float bt[kGdnChunk];                           /* 256 B */
};

__device__ __forceinline__ int kkt_tri_idx(int i, int j) {
    return (i * (i - 1)) / 2 + j;
}

__global__ __launch_bounds__(kKktThr) void gdn_kkt_solve_kernel(
    const uint16_t* __restrict__ k,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    uint16_t* __restrict__ Ao,
    const int32_t* __restrict__ cu,
    int N, int H, int Hg) {
    __shared__ KktSmem s;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int hg   = (int)blockIdx.y;
    const int G    = H / Hg;

    int n = -1, bos = 0, t0 = 0, rows = 0;
    {
        int acc = 0;
        const int want = (int)blockIdx.x;
        for (int i = 0; i < N; ++i) {
            const int b = ldg_i32(cu + i);
            const int e = ldg_i32(cu + i + 1);
            const int sl = e - b;
            const int nc = (sl > 0) ? ((sl + kGdnChunk - 1) / kGdnChunk) : 0;
            if (want < acc + nc) {
                n    = i;
                bos  = b;
                t0   = (want - acc) * kGdnChunk;
                rows = (kGdnChunk < sl - t0) ? kGdnChunk : (sl - t0);
                break;
            }
            acc += nc;
        }
        if (n < 0) return;
    }

    /* ---- Stage K[0..rows-1][0..127] into LDS (32 bf16s/thread) ---- */
    {
        const uint16_t* kp = k + ((size_t)(bos + t0) * (size_t)Hg + (size_t)hg) * (size_t)kGdnK;
        const size_t krow  = (size_t)Hg * (size_t)kGdnK;
        const int r  = tid >> 2;          /* 0..63 */
        const int c0 = (tid & 3) * 32;    /* 0, 32, 64, 96 */
        if (r < rows) {
            const uint16_t* src = kp + (size_t)r * krow + (size_t)c0;
#pragma unroll
            for (int e = 0; e < 32; ++e) s.u.K[r][c0 + e] = (uint16_t)ldg_u16(src + e);
        } else {
#pragma unroll
            for (int e = 0; e < 32; ++e) s.u.K[r][c0 + e] = 0u;
        }
    }
    __syncthreads();

    /* ---- Compute strictly lower triangle of P = K @ K^T (272 tiles of 2x4) ---- */
    for (int idx = tid; idx < 272; idx += kKktThr) {
        const int u   = idx >> 1;
        const int sub = idx & 1;
        int r4 = (int)((sqrtf(8.0f * (float)u + 1.0f) - 1.0f) * 0.5f);
        while ((r4 + 1) * (r4 + 2) / 2 <= u) ++r4;
        while (r4 * (r4 + 1) / 2 > u) --r4;
        const int c4 = u - r4 * (r4 + 1) / 2;

        const int i0 = r4 * 4 + sub * 2;
        const int j0 = c4 * 4;

        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;

        if (i0 + 1 < rows && j0 < rows) {
            for (int d = 0; d < kGdnK; ++d) {
                const float a0 = bf16_to_f32(s.u.K[i0 + 0][d]);
                const float a1 = bf16_to_f32(s.u.K[i0 + 1][d]);
                const float b0 = bf16_to_f32(s.u.K[j0 + 0][d]);
                const float b1 = bf16_to_f32(s.u.K[j0 + 1][d]);
                const float b2 = bf16_to_f32(s.u.K[j0 + 2][d]);
                const float b3 = bf16_to_f32(s.u.K[j0 + 3][d]);
                acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
                acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
            }
        } else if (i0 < rows && j0 < rows) {
            for (int d = 0; d < kGdnK; ++d) {
                const float a0 = bf16_to_f32(s.u.K[i0 + 0][d]);
                const float b0 = bf16_to_f32(s.u.K[j0 + 0][d]);
                const float b1 = bf16_to_f32(s.u.K[j0 + 1][d]);
                const float b2 = bf16_to_f32(s.u.K[j0 + 2][d]);
                const float b3 = bf16_to_f32(s.u.K[j0 + 3][d]);
                acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
            }
        }

        const float rv[2][4] = {
            { acc00, acc01, acc02, acc03 },
            { acc10, acc11, acc12, acc13 }
        };
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            const int ii = i0 + dr;
#pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                const int jj = j0 + dc;
                if (ii > jj) s.P_tri[kkt_tri_idx(ii, jj)] = rv[dr][dc];
            }
        }
    }
    __syncthreads();  /* s.u.K is now dead; s.u.A takes over the union */

    /* ---- Solve (I + M)^{-1} for each V-head of this K-head ---- */
    for (int hh = 0; hh < G; ++hh) {
        const int hv = hg * G + hh;

        if (tid < kGdnChunk) {
            const bool live = (tid < rows);
            const size_t off = (size_t)(bos + t0 + (live ? tid : (rows - 1))) * (size_t)H + (size_t)hv;
            s.g[tid]  = live ? ldg_f32(g + off)    : 0.0f;
            s.bt[tid] = live ? ldg_f32(beta + off) : 0.0f;
        }
        __syncthreads();

        /* Populate strictly lower M into s.u.A (16 elements/thread, exact FP32). */
        for (int idx = tid; idx < kGdnChunk * kGdnChunk; idx += kKktThr) {
            const int i = idx >> 6;
            const int j = idx & 63;
            float val = 0.0f;
            if (i < rows && j < i) {
                val = s.bt[i] * expf(s.g[i] - s.g[j]) * s.P_tri[kkt_tri_idx(i, j)];
            }
            s.u.A[i][j] = val;
        }
        __syncthreads();

        /* Step 1: 4 diagonal 16x16 blocks, 1 wave per block, lanes 0..15 own columns 0..15. */
        {
            const int b0 = wave * 16;
            if (lane < 16) {
                float d[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j < i) acc += s.u.A[b0 + i][b0 + j] * d[j];
                    }
                    d[i] = ((lane == i) ? 1.0f : 0.0f) - acc;
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) s.u.A[b0 + i][b0 + lane] = d[i];
            }
        }
        __syncthreads();

        /* Step 2: 2 x 32-merges: M10 = -D1 * (A10 * D0), 128 threads per 16x16 block (2 elems/thr). */
        {
            const int blk   = tid >> 7;         /* 0 or 1 */
            const int local = tid & 127;        /* 0..127 */
            const int r0    = blk * 32;
            const int r     = local >> 3;       /* 0..15 */
            const int cbase = (local & 7) * 2;  /* 0, 2, ..., 14 */

            float x0 = 0.0f, x1 = 0.0f;
            for (int k_ = cbase; k_ < 16; ++k_) {
                const float aik = s.u.A[r0 + 16 + r][r0 + k_];
                x0 += aik * s.u.A[r0 + k_][r0 + cbase];
                if (k_ >= cbase + 1) x1 += aik * s.u.A[r0 + k_][r0 + cbase + 1];
            }
            s.TMP[blk * 16 + r][cbase]     = x0;
            s.TMP[blk * 16 + r][cbase + 1] = x1;
        }
        __syncthreads();
        {
            const int blk   = tid >> 7;
            const int local = tid & 127;
            const int r0    = blk * 32;
            const int r     = local >> 3;
            const int cbase = (local & 7) * 2;

            float y0 = 0.0f, y1 = 0.0f;
            for (int k_ = 0; k_ <= r; ++k_) {
                const float d1 = s.u.A[r0 + 16 + r][r0 + 16 + k_];
                y0 += d1 * s.TMP[blk * 16 + k_][cbase];
                y1 += d1 * s.TMP[blk * 16 + k_][cbase + 1];
            }
            s.u.A[r0 + 16 + r][r0 + cbase]     = -y0;
            s.u.A[r0 + 16 + r][r0 + cbase + 1] = -y1;
        }
        __syncthreads();

        /* Step 3: 64-merge: M[32:, :32] = -Q^-1 * (R * P^-1), 32x32 across 256 threads (4 elems/thr). */
        {
            const int r     = tid >> 3;         /* 0..31 */
            const int cbase = (tid & 7) * 4;    /* 0, 4, ..., 28 */

            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            for (int k_ = cbase; k_ < 32; ++k_) {
                const float rk = s.u.A[32 + r][k_];
                y0 += rk * s.u.A[k_][cbase + 0];
                if (k_ >= cbase + 1) y1 += rk * s.u.A[k_][cbase + 1];
                if (k_ >= cbase + 2) y2 += rk * s.u.A[k_][cbase + 2];
                if (k_ >= cbase + 3) y3 += rk * s.u.A[k_][cbase + 3];
            }
            s.TMP[r][cbase + 0] = y0;
            s.TMP[r][cbase + 1] = y1;
            s.TMP[r][cbase + 2] = y2;
            s.TMP[r][cbase + 3] = y3;
        }
        __syncthreads();
        {
            const int r     = tid >> 3;
            const int cbase = (tid & 7) * 4;

            float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
            for (int k_ = 0; k_ <= r; ++k_) {
                const float qk = s.u.A[32 + r][32 + k_];
                z0 += qk * s.TMP[k_][cbase + 0];
                z1 += qk * s.TMP[k_][cbase + 1];
                z2 += qk * s.TMP[k_][cbase + 2];
                z3 += qk * s.TMP[k_][cbase + 3];
            }
            s.u.A[32 + r][cbase + 0] = -z0;
            s.u.A[32 + r][cbase + 1] = -z1;
            s.u.A[32 + r][cbase + 2] = -z2;
            s.u.A[32 + r][cbase + 3] = -z3;
        }
        __syncthreads();

        /* Step 4: Store live rows [0..rows) of A as bf16. */
        {
            uint16_t* op = Ao + ((size_t)(bos + t0) * (size_t)H + (size_t)hv) * (size_t)kGdnChunk;
            const size_t orow = (size_t)H * (size_t)kGdnChunk;
            const int r  = tid >> 2;          /* 0..63 */
            const int c0 = (tid & 3) * 16;    /* 0, 16, 32, 48 */
            if (r < rows) {
                uint16_t* dst = op + (size_t)r * orow + (size_t)c0;
#pragma unroll
                for (int e = 0; e < 16; ++e) dst[e] = f32_to_bf16(s.u.A[r][c0 + e]);
            }
        }
        if (hh + 1 < G) __syncthreads();
    }
}

/* ================================================================== 3. gdn_chunk_scan
 *
 * Grid: (V/BV = 4, H, N), Block: 256 threads (4 wave64s), BV = 32 V-rows per workgroup.
 *   - Persistent state S[32][128] lives in registers: 16 floats/thread
 *     (vr = tid >> 3 in 0..31, kc = tid & 7 in 0..7, k0 = kc * 16).
 *   - All intermediate matrices stay in FP32 inside a 25.5 KiB LDS union (2 blocks/CU = 8 wave64s/CU).
 *   - Supports both RAD_F32 (SDT=0) and RAD_F16 (SDT=1) state caches, optional h0/ht,
 *     1D/2D state_idx, padded state slot/head strides, and cu[0] > 0.
 */
constexpr int kCsBV  = 32;
constexpr int kCsThr = 256;

template <int SDT> struct CsStateType { using T = float; };
template <>        struct CsStateType<1> { using T = _Float16; };

struct CsSmem {
    float ge[kGdnChunk];
    float gg[kGdnChunk];
    float gs[kGdnChunk];
    float bt[kGdnChunk];
    union {
        struct {
            float S[kCsBV][33];        /* 4,224 B */
            float K[kGdnChunk][33];    /* 8,448 B */
            float Q[kGdnChunk][33];    /* 8,448 B */
        } p1;                          /* 21,120 B */
        struct {
            float W[kGdnChunk][kCsBV + 1];          /* 8,448 B (W, then Vp) */
            union {
                float    sA[kGdnChunk][kGdnChunk + 1]; /* 16,640 B */
                uint16_t Kraw[kGdnChunk][kGdnK];       /* 16,384 B */
            };
        } p2;                          /* 25,088 B */
    };
};

template <int SDT, bool H0, bool HT>
__global__ __launch_bounds__(kCsThr) void gdn_chunk_scan_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ Amat,
    const float* __restrict__ gcs,
    const float* __restrict__ beta,
    const typename CsStateType<SDT>::T* __restrict__ h0,
    uint16_t* __restrict__ o,
    typename CsStateType<SDT>::T* __restrict__ ht,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ sidx, int64_t sidx_stride,
    int64_t st_slot, int64_t st_head,
    int H, int Hg, float scale) {
    using ST = typename CsStateType<SDT>::T;
    __shared__ CsSmem s;

    const int bv  = (int)blockIdx.x;
    const int hv  = (int)blockIdx.y;
    const int nq  = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;

    const int hq = hv / (H / Hg);
    const int v0 = bv * kCsBV;
    const int tb = ldg_i32(cu + nq);
    const int te = ldg_i32(cu + nq + 1);
    const int slen = te - tb;

    const int64_t si = sidx ? (int64_t)ldg_i32(sidx + (size_t)nq * (size_t)sidx_stride) : (int64_t)nq;
    if (si < 0) return;

    const size_t st_base = (size_t)si * (size_t)st_slot + (size_t)hv * (size_t)st_head;

    /* State ownership: vr in 0..31, kc in 0..7 -> k0 = kc * 16, 16 contiguous K-elements. */
    const int vr = tid >> 3;
    const int kc = tid & 7;
    const int k0 = kc * 16;

    /* Tile ownership for 64x32 (U, W, Vp, O) and 64x64 (P, sA):
     * m0 = (tid >> 4) * 4 in 0..60 (4 rows),
     * n0 = (tid & 15) * 2 in 0..30 (2 V-cols),
     * pc0 = (tid & 15) * 4 in 0..60 (4 K-token-cols for P / sA). */
    const int m0  = (tid >> 4) * 4;
    const int n0  = (tid & 15) * 2;
    const int pc0 = (tid & 15) * 4;

    float st[16];
    if constexpr (!H0) {
#pragma unroll
        for (int e = 0; e < 16; ++e) st[e] = 0.0f;
    } else {
        const ST* hp = h0 + st_base + (size_t)(v0 + vr) * (size_t)kGdnK + (size_t)k0;
        if constexpr (SDT) {
#pragma unroll
            for (int e = 0; e < 16; ++e) st[e] = (float)hp[e];
        } else {
#pragma unroll
            for (int e = 0; e < 16; ++e) st[e] = ldg_f32(hp + e);
        }
    }

    const int nchunk = (slen > 0) ? ((slen + kGdnChunk - 1) / kGdnChunk) : 0;

    for (int ci = 0; ci < nchunk; ++ci) {
        const int c0 = tb + ci * kGdnChunk;
        const int L  = (kGdnChunk < (te - c0)) ? kGdnChunk : (te - c0);
        const float gl = ldg_f32(gcs + (size_t)(c0 + L - 1) * (size_t)H + (size_t)hv);

        if (tid < kGdnChunk) {
            const bool live = (tid < L);
            const size_t off = (size_t)(c0 + (live ? tid : (L - 1))) * (size_t)H + (size_t)hv;
            const float gv = live ? ldg_f32(gcs + off)  : 0.0f;
            const float bv_ = live ? ldg_f32(beta + off) : 0.0f;
            s.gg[tid] = live ? gv : gl;
            s.ge[tid] = live ? expf(gv) : 0.0f;
            s.gs[tid] = live ? expf(gl - gv) : 0.0f;
            s.bt[tid] = bv_;
        }

        /* ---- Phase 1: U = K @ S^T, QS = Q @ S^T, P = Q @ K^T over 4 x 32-wide K-slabs ---- */
        float u_acc[4][2] = {};
        float o_acc[4][2] = {};
        float p_acc[4][4] = {};

        const uint16_t* qg = q + ((size_t)c0 * (size_t)Hg + (size_t)hq) * (size_t)kGdnK;
        const uint16_t* kg = k + ((size_t)c0 * (size_t)Hg + (size_t)hq) * (size_t)kGdnK;
        const size_t qk_rs = (size_t)Hg * (size_t)kGdnK;
        const int lr  = tid >> 2;         /* 0..63 */
        const int lc0 = (tid & 3) * 8;    /* 0, 8, 16, 24 */

        for (int ks = 0; ks < kGdnK; ks += 32) {
            /* Stage S[0..31][ks..ks+31] from st[16] registers. */
            if (k0 == ks || k0 == ks + 16) {
                const int dbase = k0 - ks;
#pragma unroll
                for (int e = 0; e < 16; ++e) s.p1.S[vr][dbase + e] = st[e];
            }
            /* Stage K and Q slabs [0..63][ks..ks+31] from global memory (zero-padded past L). */
            if (lr < L) {
                const uint16_t* kr = kg + (size_t)lr * qk_rs + (size_t)(ks + lc0);
                const uint16_t* qr = qg + (size_t)lr * qk_rs + (size_t)(ks + lc0);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.p1.K[lr][lc0 + e] = bf16_to_f32((uint16_t)ldg_u16(kr + e));
                    s.p1.Q[lr][lc0 + e] = bf16_to_f32((uint16_t)ldg_u16(qr + e));
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.p1.K[lr][lc0 + e] = 0.0f;
                    s.p1.Q[lr][lc0 + e] = 0.0f;
                }
            }
            __syncthreads();

            const bool do_p = (m0 + 3 >= pc0);
            for (int d = 0; d < 32; ++d) {
                const float q0 = s.p1.Q[m0 + 0][d], q1 = s.p1.Q[m0 + 1][d];
                const float q2 = s.p1.Q[m0 + 2][d], q3 = s.p1.Q[m0 + 3][d];
                const float k0_ = s.p1.K[m0 + 0][d], k1_ = s.p1.K[m0 + 1][d];
                const float k2_ = s.p1.K[m0 + 2][d], k3_ = s.p1.K[m0 + 3][d];
                const float s0 = s.p1.S[n0 + 0][d], s1 = s.p1.S[n0 + 1][d];

                u_acc[0][0] += k0_ * s0; u_acc[0][1] += k0_ * s1;
                u_acc[1][0] += k1_ * s0; u_acc[1][1] += k1_ * s1;
                u_acc[2][0] += k2_ * s0; u_acc[2][1] += k2_ * s1;
                u_acc[3][0] += k3_ * s0; u_acc[3][1] += k3_ * s1;

                o_acc[0][0] += q0 * s0; o_acc[0][1] += q0 * s1;
                o_acc[1][0] += q1 * s0; o_acc[1][1] += q1 * s1;
                o_acc[2][0] += q2 * s0; o_acc[2][1] += q2 * s1;
                o_acc[3][0] += q3 * s0; o_acc[3][1] += q3 * s1;

                if (do_p) {
                    const float p0 = s.p1.K[pc0 + 0][d], p1 = s.p1.K[pc0 + 1][d];
                    const float p2 = s.p1.K[pc0 + 2][d], p3 = s.p1.K[pc0 + 3][d];
                    p_acc[0][0] += q0 * p0; p_acc[0][1] += q0 * p1; p_acc[0][2] += q0 * p2; p_acc[0][3] += q0 * p3;
                    p_acc[1][0] += q1 * p0; p_acc[1][1] += q1 * p1; p_acc[1][2] += q1 * p2; p_acc[1][3] += q1 * p3;
                    p_acc[2][0] += q2 * p0; p_acc[2][1] += q2 * p1; p_acc[2][2] += q2 * p2; p_acc[2][3] += q2 * p3;
                    p_acc[3][0] += q3 * p0; p_acc[3][1] += q3 * p1; p_acc[3][2] += q3 * p2; p_acc[3][3] += q3 * p3;
                }
            }
            __syncthreads();
        }

        /* ---- Phase 2: W = beta * (V - ge * U), sA = scale * exp(g_i - g_j) * tril(P),
         *               scale o_acc by scale * ge ---- */
        {
            const uint16_t* vg = v + ((size_t)c0 * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)v0;
            const size_t v_rs  = (size_t)H * (size_t)kGdnV;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ii = m0 + r;
                const bool live = (ii < L);
                const float gei = live ? s.ge[ii] : 0.0f;
                const float bti = live ? s.bt[ii] : 0.0f;
                const float sgi = scale * gei;
                o_acc[r][0] *= sgi;
                o_acc[r][1] *= sgi;
                if (live) {
                    const uint16_t* vr_ptr = vg + (size_t)ii * v_rs + (size_t)n0;
                    const float vv0 = bf16_to_f32((uint16_t)ldg_u16(vr_ptr));
                    const float vv1 = bf16_to_f32((uint16_t)ldg_u16(vr_ptr + 1));
                    s.p2.W[ii][n0 + 0] = bti * (vv0 - gei * u_acc[r][0]);
                    s.p2.W[ii][n0 + 1] = bti * (vv1 - gei * u_acc[r][1]);
                } else {
                    s.p2.W[ii][n0 + 0] = 0.0f;
                    s.p2.W[ii][n0 + 1] = 0.0f;
                }

                const float gi = live ? s.gg[ii] : 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int jj = pc0 + c;
                    s.p2.sA[ii][jj] = (live && jj <= ii)
                        ? (scale * expf(gi - s.gg[jj]) * p_acc[r][c])
                        : 0.0f;
                }
            }
        }
        __syncthreads();

        /* ---- Phase 3: Vp = A @ W (A is unit lower triangular) ---- */
        {
            const uint16_t* ag = Amat + ((size_t)c0 * (size_t)H + (size_t)hv) * (size_t)kGdnChunk;
            const size_t a_rs  = (size_t)H * (size_t)kGdnChunk;
            float vp_acc[4][2] = {};
            const int jlim = (m0 + 4 < L) ? (m0 + 4) : L;
            for (int j = 0; j < jlim; ++j) {
                const float w0 = s.p2.W[j][n0 + 0];
                const float w1 = s.p2.W[j][n0 + 1];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ii = m0 + r;
                    if (ii < L && j <= ii) {
                        const float aij = bf16_to_f32((uint16_t)ldg_u16(ag + (size_t)ii * a_rs + (size_t)j));
                        vp_acc[r][0] += aij * w0;
                        vp_acc[r][1] += aij * w1;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s.p2.W[m0 + r][n0 + 0] = vp_acc[r][0];
                s.p2.W[m0 + r][n0 + 1] = vp_acc[r][1];
            }
        }
        __syncthreads();

        /* ---- Phase 4: O += sA @ Vp and store O as bf16 ---- */
        {
            const int jlim = (m0 + 4 < L) ? (m0 + 4) : L;
            for (int j = 0; j < jlim; ++j) {
                const float vp0 = s.p2.W[j][n0 + 0];
                const float vp1 = s.p2.W[j][n0 + 1];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float aij = s.p2.sA[m0 + r][j];
                    o_acc[r][0] += aij * vp0;
                    o_acc[r][1] += aij * vp1;
                }
            }
            uint16_t* og = o + ((size_t)c0 * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)v0;
            const size_t o_rs = (size_t)H * (size_t)kGdnV;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ii = m0 + r;
                if (ii < L) {
                    uint16_t* dst = og + (size_t)ii * o_rs + (size_t)n0;
                    dst[0] = f32_to_bf16(o_acc[r][0]);
                    dst[1] = f32_to_bf16(o_acc[r][1]);
                }
            }
        }
        __syncthreads();  /* s.p2.sA is now dead; reuse its union slot for s.p2.Kraw */

        /* ---- Phase 5: S = exp(gl) * S + Vp^T @ (gs * K) ---- */
        {
            const int kr_row = tid >> 2;        /* 0..63 */
            const int kc0    = (tid & 3) * 32;  /* 0, 32, 64, 96 */
            if (kr_row < L) {
                const uint16_t* src = kg + (size_t)kr_row * qk_rs + (size_t)kc0;
#pragma unroll
                for (int e = 0; e < 32; ++e) s.p2.Kraw[kr_row][kc0 + e] = (uint16_t)ldg_u16(src + e);
            }
        }
        __syncthreads();
        {
            const float el = expf(gl);
#pragma unroll
            for (int e = 0; e < 16; ++e) st[e] *= el;
            for (int j = 0; j < L; ++j) {
                const float vgs = s.p2.W[j][vr] * s.gs[j];
                const uint16_t* kr = &s.p2.Kraw[j][k0];
#pragma unroll
                for (int e = 0; e < 16; ++e) st[e] += vgs * bf16_to_f32(kr[e]);
            }
        }
        __syncthreads();
    }

    if constexpr (!HT) return;
    ST* dst = ht + st_base + (size_t)(v0 + vr) * (size_t)kGdnK + (size_t)k0;
    if constexpr (SDT) {
#pragma unroll
        for (int e = 0; e < 16; ++e) dst[e] = (_Float16)st[e];
    } else {
#pragma unroll
        for (int e = 0; e < 16; ++e) dst[e] = st[e];
    }
}

}  /* namespace */

/* ================================================================== plugin ABI entry points */

/* ------------------------------------------------------------------ kkt solve */

enum { KS_K = 0, KS_BETA, KS_G, KS_CU, KS_A };

extern "C" int v10_rad_gdn_kkt_solve(const RadArgs* a, RadStream stream) {
    const RadTensor* k  = v10_opt(a, KS_K);
    const RadTensor* bt = v10_opt(a, KS_BETA);
    const RadTensor* g  = v10_opt(a, KS_G);
    const RadTensor* cu = v10_opt(a, KS_CU);
    const RadTensor* A  = v10_opt(a, KS_A);
    if (!k || !bt || !g || !cu || !A) return V10_NO(RAD_E_INVAL);
    if (k->rank != 3 || bt->rank != 2 || g->rank != 2 || A->rank != 3) return V10_NO(RAD_E_SHAPE);
    if (!v10_contig(k) || !v10_contig(bt) || !v10_contig(g) || !v10_contig(A))
        return V10_NO(RAD_E_STRIDE);
    if (!v10_is_bf16(k) || !v10_is_bf16(A) || !v10_is_f32(bt) || !v10_is_f32(g))
        return V10_NO(RAD_E_DTYPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return V10_NO(rc);

    const long long T     = k->shape[0];
    const long long Hg    = k->shape[1];
    const long long K     = k->shape[2];
    const long long H     = bt->shape[1];
    const long long chunk = A->shape[2];
    if (T <= 0 || K != kGdnK || chunk != kGdnChunk) return V10_NO(RAD_E_UNSUPPORTED);
    if (g->shape[0] != T || g->shape[1] != H || bt->shape[0] != T) return V10_NO(RAD_E_SHAPE);
    if (A->shape[0] != T || A->shape[1] != H) return V10_NO(RAD_E_SHAPE);
    if (H <= 0 || Hg <= 0 || H % Hg != 0) return V10_NO(RAD_E_SHAPE);

    const int nchunk_ub = (int)((T + kGdnChunk - 1) / kGdnChunk) + N;
    const dim3 grid((uint32_t)nchunk_ub, (uint32_t)Hg);
    const dim3 blk((uint32_t)kKktThr);
    hipLaunchKernelGGL(gdn_kkt_solve_kernel, grid, blk, 0, (hipStream_t)stream,
                       (const uint16_t*)k->data, (const float*)bt->data, (const float*)g->data,
                       (uint16_t*)A->data, (const int32_t*)cu->data, N, (int)H, (int)Hg);
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ chunk scan */

enum { CS_Q = 0, CS_K, CS_V, CS_A, CS_G, CS_BETA, CS_H0, CS_CU, CS_O, CS_HT, CS_SIDX };

extern "C" int v10_rad_gdn_chunk_scan(const RadArgs* a, RadStream stream) {
    const RadTensor* q    = v10_opt(a, CS_Q);
    const RadTensor* k    = v10_opt(a, CS_K);
    const RadTensor* v    = v10_opt(a, CS_V);
    const RadTensor* A    = v10_opt(a, CS_A);
    const RadTensor* g    = v10_opt(a, CS_G);
    const RadTensor* bt   = v10_opt(a, CS_BETA);
    const RadTensor* h0   = v10_opt(a, CS_H0);
    const RadTensor* cu   = v10_opt(a, CS_CU);
    const RadTensor* o    = v10_opt(a, CS_O);
    const RadTensor* ht   = v10_opt(a, CS_HT);
    const RadTensor* sidx = v10_opt(a, CS_SIDX);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return V10_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return V10_NO(RAD_E_SHAPE);
    if (A->rank != 3 || g->rank != 2 || bt->rank != 2) return V10_NO(RAD_E_SHAPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return V10_NO(rc);

    if (!v10_contig(q) || !v10_contig(k) || !v10_contig(v) || !v10_contig(A) ||
        !v10_contig(g) || !v10_contig(bt) || !v10_contig(o))
        return V10_NO(RAD_E_STRIDE);

    if (!v10_is_bf16(q) || !v10_is_bf16(k) || !v10_is_bf16(v) || !v10_is_bf16(A) ||
        !v10_is_bf16(o) || !v10_is_f32(g) || !v10_is_f32(bt))
        return V10_NO(RAD_E_DTYPE);

    const uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : (uint32_t)RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return V10_NO(RAD_E_DTYPE);
    if (h0 && h0->dtype != st_dt) return V10_NO(RAD_E_DTYPE);
    if (ht && ht->dtype != st_dt) return V10_NO(RAD_E_DTYPE);

    const long long T     = q->shape[0];
    const long long Hg    = q->shape[1];
    const long long K     = q->shape[2];
    const long long H     = v->shape[1];
    const long long V     = v->shape[2];
    const long long chunk = A->shape[2];
    if (T <= 0 || K != kGdnK || V != kGdnV || chunk != kGdnChunk) return V10_NO(RAD_E_UNSUPPORTED);
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K) return V10_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || o->shape[0] != T || o->shape[1] != H || o->shape[2] != V)
        return V10_NO(RAD_E_SHAPE);
    if (A->shape[0] != T || A->shape[1] != H) return V10_NO(RAD_E_SHAPE);
    if (g->shape[0] != T || g->shape[1] != H) return V10_NO(RAD_E_SHAPE);
    if (bt->shape[0] != T || bt->shape[1] != H) return V10_NO(RAD_E_SHAPE);
    if (H <= 0 || Hg <= 0 || H % Hg != 0) return V10_NO(RAD_E_SHAPE);

    long long st_slot = H * V * K;
    long long st_head = V * K;
    if (h0) {
        if (h0->rank < 2) return V10_NO(RAD_E_SHAPE);
        if (h0->rank >= 4 && (h0->stride[h0->rank - 1] != 1 || h0->stride[h0->rank - 2] != K))
            return V10_NO(RAD_E_STRIDE);
        st_slot = h0->stride[0];
        st_head = h0->stride[1];
    }
    if (ht) {
        if (ht->rank < 2) return V10_NO(RAD_E_SHAPE);
        if (ht->rank >= 4 && (ht->stride[ht->rank - 1] != 1 || ht->stride[ht->rank - 2] != K))
            return V10_NO(RAD_E_STRIDE);
        if (h0 && (ht->stride[0] != st_slot || ht->stride[1] != st_head))
            return V10_NO(RAD_E_STRIDE);
        st_slot = ht->stride[0];
        st_head = ht->stride[1];
    }
    if (sidx) {
        if (sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return V10_NO(RAD_E_DTYPE);
        if (sidx->rank < 1 || sidx->shape[0] < N) return V10_NO(RAD_E_SHAPE);
        if (sidx->stride[sidx->rank - 1] != 1) return V10_NO(RAD_E_STRIDE);
    }

    const float scale = (float)v10_getf(a, "scale", 1.0);
    const int state_fp16 = (st_dt == RAD_F16) ? 1 : 0;
    const int64_t sidx_str = sidx ? (int64_t)sidx->stride[0] : 1;

    const dim3 grid((uint32_t)(kGdnV / kCsBV), (uint32_t)H, (uint32_t)N);
    const dim3 blk((uint32_t)kCsThr);
    const hipStream_t hs = (hipStream_t)stream;

#define V10_CS_LAUNCH(SDTC, H0C, HTC)                                                              \
    hipLaunchKernelGGL((gdn_chunk_scan_kernel<SDTC, H0C, HTC>), grid, blk, 0, hs,                  \
                       (const uint16_t*)q->data, (const uint16_t*)k->data,                         \
                       (const uint16_t*)v->data, (const uint16_t*)A->data,                         \
                       (const float*)g->data, (const float*)bt->data,                              \
                       h0 ? (const CsStateType<SDTC>::T*)h0->data : nullptr,                       \
                       (uint16_t*)o->data,                                                         \
                       ht ? (CsStateType<SDTC>::T*)ht->data : nullptr,                             \
                       (const int32_t*)cu->data,                                                   \
                       sidx ? (const int32_t*)sidx->data : nullptr, sidx_str,                      \
                       (int64_t)st_slot, (int64_t)st_head, (int)H, (int)Hg, scale)
#define V10_CS_PICK(SDTC)                                                                          \
    do {                                                                                           \
        if (h0 && ht)      V10_CS_LAUNCH(SDTC, true,  true);                                       \
        else if (h0)       V10_CS_LAUNCH(SDTC, true,  false);                                      \
        else if (ht)       V10_CS_LAUNCH(SDTC, false, true);                                       \
        else               V10_CS_LAUNCH(SDTC, false, false);                                      \
    } while (0)

    if (state_fp16) V10_CS_PICK(1);
    else            V10_CS_PICK(0);

#undef V10_CS_PICK
#undef V10_CS_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V10_NO(RAD_E_DEVICE);
}
