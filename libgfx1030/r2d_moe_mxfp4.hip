/* Derived from libr4d/r4d_moe_mxfp4.hip, then ported to gfx1151; see libr2d/README.md. */
// r2d_moe_mxfp4.hip - moe_gemm_mxfp4a8: the grouped MXFP4 expert GEMM at every routed height,
// gfx1151.
//
// The stored weight is the canonical one: an e2m1 code per nibble along K (element 2i in the low
// nibble of byte i), one E8M0 exponent byte per 32 values, both in their source layout -- stacked,
// or as a table of per-expert pointers (stride[0] == 0, experts live in VRAM and, at `pooled`, in
// host-mapped memory). The activation is E4M3 with an f32 scale per (row, 128 of K), the output
// bf16, and `sorted`/`offset` are moe_scatter's routing.
//
// libr4d decodes each code into an exact E4M3 byte and runs the fp8 WMMA, whose product is exact
// and whose 32-group sums it folds `sa * e8m0` into. gfx1151 has no fp8 matrix instruction (see
// r2d_fp8_wmma.h), so both operands dequantise to bf16 here and take r2d::mma, whose products
// are equally exact: an e2m1 value has one mantissa bit, an e4m3 value three, and both are exact
// in bf16, so each product is exact in f32 and the fold order of the numbers is libr4d's.
//
// The 2^-120 that r2d::deq16_e4m3 leaves in an e4m3 value (r2d_wmma.h) is not folded into a
// scale: the code table here is decoded by arithmetic with `ediff = +120`, so the weight fragment
// carries 2^120 and multiplies back to the exact product. Nothing is exponent-folded -- the E8M0
// byte is applied per 32 values as `(sub * sa) * sb`, exactly libref's quant_dot order -- which is
// what lets an E8M0 code of 255 produce the reference's NaN and a code of 0 its 2^-127.
//
// One thing does NOT carry over from gfx1201: the fp8 WMMA's product sum is exact (03 mantissa
// bits times 1 is 4, and f32 holds the sum), while gfx1151's bf16 WMMA rounds at about one ulp of
// its own result. Against a real block scale (the checkpoint spread r2d_gemm_mxfp4a8_nt_m64
// measured is E8M0 114..129) that is far inside any tolerance, but the format's ends are 2^-127
// and 2^128: a group there multiplies the last-bit residue by up to 2^128, and the selftest
// exercises exactly that (codes 0 and 255 beside 252..254). So the two 16-wide k steps accumulate
// separately and are added in F32 -- a pair that cancels cancels in the reference's terms -- and a
// group whose scale times this lane's activation scale exceeds 1 (the exact fold's gate, see
// mx_exact8) is summed in F32 software instead, which reproduces the reference's exact zero.
//
// One launch serves the whole band: a block is four waves over sixteen sorted rows and 64 output
// columns, a wave one 16x16 WMMA tile of them. A block's rows may belong to several experts (a
// run boundary, or a dropped slot inside one), so the block walks the expert runs its row range
// covers and recomputes per run; each row belongs to exactly one run, so it is written exactly
// once, zero when it is a dropped slot or a column past its class's width in this part.
//
// An expert is entry e/2 of the table for its parity (`w` for even experts, `w_odd` for odd), N/K
// differ by parity through N_odd/K_odd, and with `parts` > 1 output column n is column
// (n % (N/parts)) of part (n / (N/parts)), i.e. weight row part * (n_e/parts) + within.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_mxfp4.h"
#include "r2d_moe_sort.h"
#include "r2d_q8.h"
#include "r2d_wmma.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* The geometry libr4d's MxMeta carries, unchanged: two weight classes by expert parity, the
 * scale grids and the routing. */
struct MxMeta {
    long wstep[2], sstep[2];
    int wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr, qsr;
    int T, Arows, N, K, experts, topk, sorted_a, parts, no_zero_tail;
    float limit, inv_limit;
    int relu2_round, ue8m0;
};

/* An expert's weight or exponent plane: a table entry (stride[0] == 0, the shipped form) or its
 * slab of one stacked plane. */
__device__ __forceinline__ const uint8_t* mx_entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}

typedef __attribute__((address_space(1))) const uint8_t* mx_gptr_t;
__device__ __forceinline__ mx_gptr_t mx_entry_g(const void* base, long step, int e) {
    const uint8_t* p = step ? (const uint8_t*)base + (long)e * step
                            : ((const uint8_t* const*)base)[e];
    return (mx_gptr_t)p;
}
static __device__ __forceinline__ uint4 mx_ld_g_u4(mx_gptr_t p) {
    typedef uint32_t mx_u32x4 __attribute__((ext_vector_type(4)));
    typedef __attribute__((address_space(1))) const mx_u32x4* mx_gu4;
    const mx_u32x4 v = *(mx_gu4)p;
    return make_uint4(v[0], v[1], v[2], v[3]);
}
static __device__ __forceinline__ uint4 mx_ld_nt_g_u4(mx_gptr_t p) {
    typedef uint32_t mx_u32x4 __attribute__((ext_vector_type(4)));
    typedef __attribute__((address_space(1))) const mx_u32x4* mx_gu4;
    const mx_u32x4 v = __builtin_nontemporal_load((mx_gu4)p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
static __device__ __forceinline__ uint16_t mx_ld_g_u16(mx_gptr_t p) {
    typedef __attribute__((address_space(1))) const uint16_t* mx_gu16;
    return *(mx_gu16)p;
}
static __device__ __forceinline__ uint8_t mx_ld_g_u8(mx_gptr_t p) {
    return *p;
}

/* One e2m1 code and its block's exponent shift as an exact bf16 bit pattern: value (2+m) * 2^(E-2)
 * with E = mag>>1 and m = mag&1, times 2^ediff. Zero keeps its sign and stays zero. */
__device__ __forceinline__ unsigned mx_e2m1_bf16(unsigned code, int ediff) {
    const unsigned mag = code & 7u;
    if (!mag) return (code & 8u) << 12;
    unsigned e = mag >> 1, mm = mag & 1u;
    if (mag == 1) mm = 0;   /* 0.5 is (1 + 0) * 2^-1, not (1 + 1/2) * 2^-1 */
    const unsigned ef = e + (unsigned)(ediff + 126);
    return ((code & 8u) << 12) | (ef << 7) | (mm << 6);
}

/* 2^120, the factor that cancels r2d::deq16_e4m3's 2^-120 on the activation side. The largest
 * weight is 6 * 2^120, far inside bf16's range. */
#define MX_WSCALE 120

/* Sixteen consecutive k of this lane's column: the two packed dwords holding them, low nibble
 * first, to sixteen bf16. */
__device__ __forceinline__ v16bf mx_wfrag(unsigned dw0, unsigned dw1) {
    union { uint32_t u[8]; v16bf f; } q;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned dw = j < 8 ? dw0 : dw1;
        const unsigned code = (dw >> (4 * (j & 7))) & 15u;
        const unsigned w = mx_e2m1_bf16(code, MX_WSCALE);
        if ((j & 1) == 0)
            q.u[j >> 1] = w;
        else
            q.u[j >> 1] |= w << 16;
    }
    return q.f;
}

/* An E8M0 byte: 2^(e - 127), code 0 is 2^-127 (a subnormal f32), 255 is NaN -- libref's
 * e8m0_to_f32, and libr4d's bit pattern for both ends. */
__device__ __forceinline__ float mx_e8m0(unsigned e) {
    return __uint_as_float(e == 255u ? 0x7fc00000u : e ? (e << 23) : 0x00400000u);
}

static __device__ __forceinline__ uint4 mx_ld_nt_u4(const uint8_t* p) {
    typedef uint32_t mx_u32x4 __attribute__((ext_vector_type(4)));
    typedef __attribute__((address_space(1))) const mx_u32x4* mx_gu4;
    if (((uintptr_t)p & 15u) == 0u) {
        const mx_u32x4 v = __builtin_nontemporal_load((mx_gu4)p);
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    uint4 out;
    __builtin_memcpy(&out, p, 16);
    return out;
}

/* The bits of a bf16 half as f32: bf16 is an f32's top half, so the widening is a shift. */
__device__ __forceinline__ float mx_bf(uint32_t bits) {
    return __uint_as_float((bits & 0xFFFFu) << 16);
}

__device__ __forceinline__ void mx_exact8(const uint32_t fa[2][8], const uint32_t fw[2][8], int h,
                                          float* sub) {
    float wf[32];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[16 * c + j] = mx_bf(fw[c][j >> 1] >> (16 * (j & 1)));
#pragma unroll
    for (int ee = 0; ee < 8; ++ee) {
        const int r = 2 * ee + h;
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const uint32_t dw = __shfl_sync(0xFFFFFFFFFFFFFFFFull, fa[c][d], r);
                s = __fmaf_rn(mx_bf(dw), wf[16 * c + 2 * d], s);
                s = __fmaf_rn(mx_bf(dw >> 16), wf[16 * c + 2 * d + 1], s);
            }
        sub[ee] = s;
    }
}

/* Native gfx1030 F32 decodes for the wave32 decode and medium-batch kernels (bit-identical to
 * rad_fp8e4m3_to_f32 and OCP E2M1 without going through emulated BF16 WMMA). */
__device__ __forceinline__ float mx_e4m3_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t a = b & 0x7Fu;
    if ((b & 0x78u) == 0u) {
        const uint32_t m = b & 7u;
        return m ? __uint_as_float(__float_as_uint((float)(int)m * (1.0f / 512.0f)) | s)
                 : __uint_as_float(s);
    }
    if (a == 0x7Fu) return __uint_as_float(s | 0x7fc00000u);
    return __uint_as_float(s | ((a << 20) + 0x3C000000u));
}

__device__ __forceinline__ float mx_e2m1_f32(uint32_t code) {
    const uint32_t s = (code & 8u) << 28;
    const uint32_t mag = code & 7u;
    if (mag == 0u) return __uint_as_float(s);
    if (mag == 1u) return __uint_as_float(s | 0x3f000000u);
    return __uint_as_float(s | (((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
}

typedef _Float16 mx_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float mx_fdot2(float acc, uint32_t a, uint32_t b) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(mx_f16x2, a),
                                  __builtin_bit_cast(mx_f16x2, b), acc, false);
}

/* Branchless ALU decodes verified 0/256 mismatches vs mx_e2m1_f32 / mx_e4m3_f32. */
__device__ __forceinline__ uint32_t mx_e2m1_byte_f16x2(uint32_t b) {
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t lo_m = b & 7u;
    const uint32_t hi_m = (b >> 4) & 7u;
    const uint32_t mag_h2 = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u,
                                                  (lo_m << 8) | (hi_m << 24)) & 0xFF00FF00u;
    const uint32_t sgn_h2 = ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    return mag_h2 | sgn_h2;
#else
    return 0u;
#endif
}

__device__ __forceinline__ uint16_t mx_e4m3_to_f16(uint32_t b) {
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

__device__ __forceinline__ uint32_t mx_e4m3_pair_f16x2(uint32_t lo, uint32_t hi) {
    return (uint32_t)mx_e4m3_to_f16(lo) | ((uint32_t)mx_e4m3_to_f16(hi) << 16);
}

/* Exact E4M3 (4 packed bytes) -> 2 packed f16x2 dwords, bit-identical to mx_e4m3_to_f16 for
 * ALL 256 byte values (including 0x7F/0xFF -> +/-qNaN 0x7E00/0xFE00). Uses ONE v_perm_b32 for
 * all 4 subnormals instead of 4 separate lookups, and has zero FP16 denorm-mode dependency. */
__device__ __forceinline__ void mx_e4m3x4_to_f16x2_exact(uint32_t q, uint32_t& lo, uint32_t& hi) {
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t sub_hi = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, q & 0x07070707u);
    auto one = [](uint32_t b, uint32_t sh) -> uint32_t {
        const uint32_t s = (b & 0x80u) << 8;
        const uint32_t a = b & 0x7Fu;
        const uint32_t m = (a & 0x78u) ? ((a << 7) + 0x2000u) : (sh << 8);
        return s | ((a == 0x7Fu) ? 0x7E00u : m);
    };
    lo = one(q & 0xFFu, sub_hi & 0xFFu) | (one((q >> 8) & 0xFFu, (sub_hi >> 8) & 0xFFu) << 16);
    hi = one((q >> 16) & 0xFFu, (sub_hi >> 16) & 0xFFu) | (one(q >> 24, sub_hi >> 24) << 16);
#else
    lo = mx_e4m3_pair_f16x2(q & 0xFFu, (q >> 8) & 0xFFu);
    hi = mx_e4m3_pair_f16x2((q >> 16) & 0xFFu, q >> 24);
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t mx_pk_f16(float a, float b) {
    return __builtin_bit_cast(uint32_t, (mx_f16x2)__builtin_amdgcn_cvt_pkrtz(a, b));
}

constexpr int MX_AS_GROUP  = 128;            /* K per activation f32 scale      */
constexpr int MX_BN        = 64;             /* output columns a prefill block owns */
constexpr int MX_RM        = 16;             /* sorted rows for legacy mma fallback */
constexpr int MX_RM_FDOT2  = 32;             /* sorted rows a prefill fdot2 block owns */
constexpr int MX_WAVES     = MX_BN / 16;     /* one 16x16 tile a wave               */
constexpr int MX_RM_F32    = 8;              /* sorted rows a med-batch block owns  */
constexpr int MX_COLS_W    = 4;              /* output columns per wave (med-batch) */
constexpr int MX_WAVES_F32 = 4;              /* 4 waves (128 threads) per block     */
constexpr int MX_BN_F32    = MX_WAVES_F32 * MX_COLS_W; /* 16 output columns/block   */

__device__ __forceinline__ uint32_t mx_lut_pair(const uint16_t* lut, uint32_t lo, uint32_t hi) {
    return (uint32_t)lut[lo] | ((uint32_t)lut[hi] << 16);
}

/* Wave 5 v5: per-expert BM x 128 tile schedule (zero straddle waste), BK=64, 256 threads
 * (8 waves/WG), coalesced uint4 W loads + branchless r2d_mx_frag8_f16 (zero __shfl),
 * bank-conflict-free transposed LDS (sh_w[2][2064], sh_a[2][16*BM+8]), overlapped prefetch,
 * and split sub_acc[4][4] accumulator to target <=128 VGPRs (8 waves/SIMD). */
template <int BM, int AG>
__global__ __launch_bounds__(256)
void mx_moe_prefill_fdot2_v5_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int BN = 128;
    constexpr int SA_STR = 16 * BM + ((BM == 64) ? 8 : 0);
    constexpr int SW_STR = 16 * BN + 16; /* 2064: 16B aligned, shifts g=1 by 16 banks */

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[2][SA_STR];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[2][SW_STR];
    __shared__ float sh_act[2][BM];
    __shared__ float sh_sb[2][BN];
    __shared__ int   sh_ar[BM];
    __shared__ int   sh_expert, sh_rs, sh_re;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;   /* 0..7 */
    const int lane = tid & 31;   /* 0..31 */
    const int n0   = (int)blockIdx.y * BN;
    const int live = max(0, min(off[m.experts], m.T));

    if (!m.no_zero_tail) {
        const int rt0 = (int)blockIdx.x * BM;
        const int rt1 = min(rt0 + BM, m.T);
        if (rt0 < m.T && rt1 > live) {
            const int z0 = max(rt0, live);
            const int n_cols = min(BN, max(0, m.N - n0));
            const int total_z = (rt1 - z0) * n_cols;
            for (int idx = tid; idx < total_z; idx += 256) {
                const int rr = z0 + idx / n_cols;
                const int cc = n0 + idx % n_cols;
                y[(long)rr * m.yr + cc] = (uint16_t)0;
            }
        }
    }

    const int first_live = max(0, min(off[0], live));
    if (live <= first_live) return;

    /* Wave 0 scans expert counts with prefix sum to map blockIdx.x -> (e, sub-tile). */
    if (tid < 32) {
        int found_e = -1, found_rs = 0, found_re = 0;
        int base_tile = 0;
        const int bx = (int)blockIdx.x;
        for (int eb = 0; eb < m.experts; eb += 32) {
            const int ei = eb + lane;
            int nt = 0, es = 0, ee = 0;
            if (ei < m.experts) {
                es = max(0, off[ei]);
                ee = min(off[ei + 1], live);
                const int cnt = ee - es;
                if (cnt > 0) nt = (cnt + BM - 1) / BM;
            }
            int inc = nt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up(inc, d, 32);
                if (lane >= d) inc += up;
            }
            const int start = base_tile + inc - nt;
            const int end_t = base_tile + inc;
            if (nt > 0 && bx >= start && bx < end_t) {
                found_e  = ei;
                found_rs = es + (bx - start) * BM;
                found_re = min(ee, found_rs + BM);
            }
            base_tile += __shfl(inc, 31, 32);
            if (__any(found_e >= 0) || base_tile > bx) break;
        }
        const bool any_hit = __any(found_e >= 0);
        if (found_e >= 0) {
            sh_expert = found_e;
            sh_rs     = found_rs;
            sh_re     = found_re;
        } else if (!any_hit && lane == 0) {
            sh_expert = -1;
        }
    }
    lds_barrier();

    const int e = sh_expert;
    if (e < 0) return;
    const int rs = sh_rs;
    const int re = sh_re;
    const int nr = re - rs;

    /* Map tid -> sorted row -> activation row index. */
    if (tid < BM) {
        int t = -1;
        if (tid < nr) {
            const int r = rs + tid;
            const int sv = sorted[r];
            if (sv >= 0) {
                const int tt = m.sorted_a ? r : (sv / m.topk);
                if (tt < m.Arows) t = tt;
            }
        }
        sh_ar[tid] = t;
    }

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    /* W loader: 256 threads load W[128][64] = 4096B (1 uint4 = 32 weights = 1 full 32-K group/thread). */
    const int w_row = tid >> 1;   /* 0..127 */
    const int w_grp = tid & 1;    /* 0..1 */
    const int nw_g  = n0 + w_row;
    const bool cin_w = nw_g < m.N;
    const int part_w = cin_w ? (nw_g / fy) : 0;
    const int wth_w  = cin_w ? (nw_g % fy) : 0;
    const bool cok_w = cin_w && (wth_w < fc);
    const int wn_w   = cok_w ? (part_w * fc + wth_w) : 0;
    const uint8_t* wrow = wbase + (long)wn_w * m.wrow[cls] + 16 * w_grp;
    const uint8_t* srow = sbase + (long)wn_w * m.srow[cls] + w_grp;

    /* A loader: BM=64 -> 1 uint4/thread (a_row=tid>>2, a_sub=tid&3, 64B line/row).
     *           BM=32 -> 1 uint2/thread (a_row=tid>>3, a_sub=tid&7, 64B line/row). */
    const int a_row = (BM == 64) ? (tid >> 2) : (tid >> 3);
    const int a_sub = (BM == 64) ? (tid & 3)  : (tid & 7);
    const int a_grp = (BM == 64) ? (a_sub >> 1) : (a_sub >> 2);
    const int a_koff = a_sub * ((BM == 64) ? 16 : 8);
    const int a_lsub = (BM == 64) ? (a_sub & 1) : (a_sub & 3);
    const int a_k2_base = a_lsub * ((BM == 64) ? 8 : 4);

    lds_barrier();
    const int ar_a = sh_ar[a_row];
    const uint8_t* ap_a = (ar_a >= 0) ? (aq + (long)ar_a * m.ar + a_koff) : nullptr;
    const int ar_t = (tid < BM) ? sh_ar[tid] : -1;
    const int ar_t2 = (AG == 32 && tid >= BM && tid < 2 * BM) ? sh_ar[tid - BM] : -1;

    /* Wave / lane compute mapping. */
    const int wave_m = wave >> 2;  /* 0..1 */
    const int wave_n = wave & 3;   /* 0..3 */
    const bool m_active = (wave_m == 0) || (nr > (BM >> 1));

    const int lm = (BM == 64) ? (lane >> 2) : (lane >> 3);
    const int ln = (BM == 64) ? (lane & 3)  : (lane & 7);
    const int r_base  = wave_m * (BM >> 1) + lm * 4;
    const int c_base0 = wave_n * 32 + ln * 4;
    const int c_base1 = (BM == 64) ? (c_base0 + 16) : 0;

    constexpr int TN = (BM == 64) ? 8 : 4;
    float total[4][TN];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ci = 0; ci < TN; ++ci) total[ri][ci] = 0.f;

    auto load_w = [&](int kb, uint4& wv, uint8_t& sb) {
        wv = make_uint4(0u, 0u, 0u, 0u);
        sb = 0x7fu;
        if (cok_w) {
            __builtin_memcpy(&wv, wrow + (kb >> 1), 16);
            sb = srow[kb >> 5];
        }
    };
    auto load_a = [&](int kb, uint4& av) {
        av = make_uint4(0u, 0u, 0u, 0u);
        if (ap_a) {
            if constexpr (BM == 64) {
                __builtin_memcpy(&av, ap_a + kb, 16);
            } else {
                uint2 a8;
                __builtin_memcpy(&a8, ap_a + kb, 8);
                av.x = a8.x;
                av.y = a8.y;
            }
        }
    };
    auto load_act = [&](int kb, float& ac0, float& ac1) {
        ac0 = 0.f;
        ac1 = 0.f;
        if constexpr (AG == 32) {
            if (tid < BM && ar_t >= 0) ac0 = as[(long)ar_t * m.asr + (kb >> 5)];
            else if (tid >= BM && tid < 2 * BM && ar_t2 >= 0) ac1 = as[(long)ar_t2 * m.asr + (kb >> 5) + 1];
        } else {
            if (tid < BM && ar_t >= 0) ac0 = as[(long)ar_t * m.asr + (kb >> 7)];
        }
    };
    auto unpack_to_lds = [&](const uint4& wv, uint8_t sb, const uint4& av, float ac0, float ac1) {
        uint32_t wh[4];
        r2d_mx_frag8_f16(wv.x, wh);
        sh_w[w_grp][0 * BN + w_row] = wh[0];
        sh_w[w_grp][1 * BN + w_row] = wh[1];
        sh_w[w_grp][2 * BN + w_row] = wh[2];
        sh_w[w_grp][3 * BN + w_row] = wh[3];
        r2d_mx_frag8_f16(wv.y, wh);
        sh_w[w_grp][4 * BN + w_row] = wh[0];
        sh_w[w_grp][5 * BN + w_row] = wh[1];
        sh_w[w_grp][6 * BN + w_row] = wh[2];
        sh_w[w_grp][7 * BN + w_row] = wh[3];
        r2d_mx_frag8_f16(wv.z, wh);
        sh_w[w_grp][8 * BN + w_row] = wh[0];
        sh_w[w_grp][9 * BN + w_row] = wh[1];
        sh_w[w_grp][10 * BN + w_row] = wh[2];
        sh_w[w_grp][11 * BN + w_row] = wh[3];
        r2d_mx_frag8_f16(wv.w, wh);
        sh_w[w_grp][12 * BN + w_row] = wh[0];
        sh_w[w_grp][13 * BN + w_row] = wh[1];
        sh_w[w_grp][14 * BN + w_row] = wh[2];
        sh_w[w_grp][15 * BN + w_row] = wh[3];
        sh_sb[w_grp][w_row] = cok_w ? mx_e8m0(sb) : 0.f;

        sh_a[a_grp][(a_k2_base + 0) * BM + a_row] = mx_e4m3_pair_f16x2(av.x & 255u, (av.x >> 8) & 255u);
        sh_a[a_grp][(a_k2_base + 1) * BM + a_row] = mx_e4m3_pair_f16x2((av.x >> 16) & 255u, av.x >> 24);
        sh_a[a_grp][(a_k2_base + 2) * BM + a_row] = mx_e4m3_pair_f16x2(av.y & 255u, (av.y >> 8) & 255u);
        sh_a[a_grp][(a_k2_base + 3) * BM + a_row] = mx_e4m3_pair_f16x2((av.y >> 16) & 255u, av.y >> 24);
        if constexpr (BM == 64) {
            sh_a[a_grp][(a_k2_base + 4) * BM + a_row] = mx_e4m3_pair_f16x2(av.z & 255u, (av.z >> 8) & 255u);
            sh_a[a_grp][(a_k2_base + 5) * BM + a_row] = mx_e4m3_pair_f16x2((av.z >> 16) & 255u, av.z >> 24);
            sh_a[a_grp][(a_k2_base + 6) * BM + a_row] = mx_e4m3_pair_f16x2(av.w & 255u, (av.w >> 8) & 255u);
            sh_a[a_grp][(a_k2_base + 7) * BM + a_row] = mx_e4m3_pair_f16x2((av.w >> 16) & 255u, av.w >> 24);
        }

        if constexpr (AG == 32) {
            if (tid < BM) sh_act[0][tid] = ac0;
            else if (tid < 2 * BM) sh_act[1][tid - BM] = ac1;
        } else {
            if (tid < BM) {
                sh_act[0][tid] = ac0;
                sh_act[1][tid] = ac0;
            }
        }
    };

    uint4 w_cur, a_cur;
    uint8_t s_cur;
    float ac0_cur, ac1_cur;
    load_w(0, w_cur, s_cur);
    load_a(0, a_cur);
    load_act(0, ac0_cur, ac1_cur);

    for (int kb = 0; kb < kc; kb += 64) {
        unpack_to_lds(w_cur, s_cur, a_cur, ac0_cur, ac1_cur);
        lds_barrier();

        const bool has_nxt = (kb + 64 < kc);
        if (has_nxt) {
            load_w(kb + 64, w_cur, s_cur);
            load_a(kb + 64, a_cur);
            load_act(kb + 64, ac0_cur, ac1_cur);
        }

        if (m_active) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const float act0 = sh_act[g][r_base + 0];
                const float act1 = sh_act[g][r_base + 1];
                const float act2 = sh_act[g][r_base + 2];
                const float act3 = sh_act[g][r_base + 3];
                {
                    float sub_acc[4][4];
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) sub_acc[ri][ci] = 0.f;
#pragma unroll 2
                    for (int k2 = 0; k2 < 16; ++k2) {
                        const uint4 a4 = *reinterpret_cast<const uint4*>(&sh_a[g][k2 * BM + r_base]);
                        const uint4 w4 = *reinterpret_cast<const uint4*>(&sh_w[g][k2 * BN + c_base0]);
                        sub_acc[0][0] = mx_fdot2(sub_acc[0][0], a4.x, w4.x);
                        sub_acc[0][1] = mx_fdot2(sub_acc[0][1], a4.x, w4.y);
                        sub_acc[0][2] = mx_fdot2(sub_acc[0][2], a4.x, w4.z);
                        sub_acc[0][3] = mx_fdot2(sub_acc[0][3], a4.x, w4.w);
                        sub_acc[1][0] = mx_fdot2(sub_acc[1][0], a4.y, w4.x);
                        sub_acc[1][1] = mx_fdot2(sub_acc[1][1], a4.y, w4.y);
                        sub_acc[1][2] = mx_fdot2(sub_acc[1][2], a4.y, w4.z);
                        sub_acc[1][3] = mx_fdot2(sub_acc[1][3], a4.y, w4.w);
                        sub_acc[2][0] = mx_fdot2(sub_acc[2][0], a4.z, w4.x);
                        sub_acc[2][1] = mx_fdot2(sub_acc[2][1], a4.z, w4.y);
                        sub_acc[2][2] = mx_fdot2(sub_acc[2][2], a4.z, w4.z);
                        sub_acc[2][3] = mx_fdot2(sub_acc[2][3], a4.z, w4.w);
                        sub_acc[3][0] = mx_fdot2(sub_acc[3][0], a4.w, w4.x);
                        sub_acc[3][1] = mx_fdot2(sub_acc[3][1], a4.w, w4.y);
                        sub_acc[3][2] = mx_fdot2(sub_acc[3][2], a4.w, w4.z);
                        sub_acc[3][3] = mx_fdot2(sub_acc[3][3], a4.w, w4.w);
                    }
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const float sb = sh_sb[g][c_base0 + ci];
                        total[0][ci] += (sub_acc[0][ci] * act0) * sb;
                        total[1][ci] += (sub_acc[1][ci] * act1) * sb;
                        total[2][ci] += (sub_acc[2][ci] * act2) * sb;
                        total[3][ci] += (sub_acc[3][ci] * act3) * sb;
                    }
                }
                if constexpr (BM == 64) {
                    float sub_acc[4][4];
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) sub_acc[ri][ci] = 0.f;
#pragma unroll 2
                    for (int k2 = 0; k2 < 16; ++k2) {
                        const uint4 a4 = *reinterpret_cast<const uint4*>(&sh_a[g][k2 * BM + r_base]);
                        const uint4 w4 = *reinterpret_cast<const uint4*>(&sh_w[g][k2 * BN + c_base1]);
                        sub_acc[0][0] = mx_fdot2(sub_acc[0][0], a4.x, w4.x);
                        sub_acc[0][1] = mx_fdot2(sub_acc[0][1], a4.x, w4.y);
                        sub_acc[0][2] = mx_fdot2(sub_acc[0][2], a4.x, w4.z);
                        sub_acc[0][3] = mx_fdot2(sub_acc[0][3], a4.x, w4.w);
                        sub_acc[1][0] = mx_fdot2(sub_acc[1][0], a4.y, w4.x);
                        sub_acc[1][1] = mx_fdot2(sub_acc[1][1], a4.y, w4.y);
                        sub_acc[1][2] = mx_fdot2(sub_acc[1][2], a4.y, w4.z);
                        sub_acc[1][3] = mx_fdot2(sub_acc[1][3], a4.y, w4.w);
                        sub_acc[2][0] = mx_fdot2(sub_acc[2][0], a4.z, w4.x);
                        sub_acc[2][1] = mx_fdot2(sub_acc[2][1], a4.z, w4.y);
                        sub_acc[2][2] = mx_fdot2(sub_acc[2][2], a4.z, w4.z);
                        sub_acc[2][3] = mx_fdot2(sub_acc[2][3], a4.z, w4.w);
                        sub_acc[3][0] = mx_fdot2(sub_acc[3][0], a4.w, w4.x);
                        sub_acc[3][1] = mx_fdot2(sub_acc[3][1], a4.w, w4.y);
                        sub_acc[3][2] = mx_fdot2(sub_acc[3][2], a4.w, w4.z);
                        sub_acc[3][3] = mx_fdot2(sub_acc[3][3], a4.w, w4.w);
                    }
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const float sb = sh_sb[g][c_base1 + ci];
                        total[0][ci + 4] += (sub_acc[0][ci] * act0) * sb;
                        total[1][ci + 4] += (sub_acc[1][ci] * act1) * sb;
                        total[2][ci + 4] += (sub_acc[2][ci] * act2) * sb;
                        total[3][ci + 4] += (sub_acc[3][ci] * act3) * sb;
                    }
                }
            }
        }
        if (has_nxt) lds_barrier();
    }

    if (m_active) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = rs + r_base + ri;
            if (r >= re) continue;
            const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int col0 = n0 + c_base0 + ci;
                if (col0 < m.N) {
                    const bool cok = (col0 % fy) < fc;
                    y[(long)r * m.yr + col0] = (cok && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                }
                if constexpr (BM == 64) {
                    const int col1 = n0 + c_base1 + ci;
                    if (col1 < m.N) {
                        const bool cok = (col1 % fy) < fc;
                        y[(long)r * m.yr + col1] = (cok && a_ok) ? r2d::f32_to_bf16(total[ri][ci + 4]) : (uint16_t)0;
                    }
                }
            }
        }
    }
}

/* Wave 6 v6: per-expert BM=32 x BN=256 x BK=64, 256 threads, 4x8 un-split thread tile,
 * 512B sh_e4m3_h LUT, coalesced uint4 W loads + r2d_mx_frag8_f16 (zero __shfl),
 * bank-conflict-free transposed LDS (~39.0 KiB -> 3 WGs/WGP = 6 waves/SIMD). */
template <int AG>
__global__ __launch_bounds__(256)
void mx_moe_prefill_fdot2_v6_bn256_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int BM = 32;
    constexpr int BN = 256;
    constexpr int SW_STR = 16 * BN + 16; /* 4112: 16B aligned, shifts g=1 by 16 banks */

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[2][16 * BM];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[2][SW_STR];
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ float sh_act[2][BM];
    __shared__ float sh_sb[2][BN];
    __shared__ int   sh_ar[BM];
    __shared__ int   sh_expert, sh_rs, sh_re;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n0   = (int)blockIdx.y * BN;
    const int live = max(0, min(off[m.experts], m.T));
    sh_e4m3_h[tid] = mx_e4m3_to_f16((uint32_t)tid);

    if (!m.no_zero_tail) {
        const int rt0 = (int)blockIdx.x * BM;
        const int rt1 = min(rt0 + BM, m.T);
        if (rt0 < m.T && rt1 > live) {
            const int z0 = max(rt0, live);
            const int n_cols = min(BN, max(0, m.N - n0));
            const int total_z = (rt1 - z0) * n_cols;
            for (int idx = tid; idx < total_z; idx += 256) {
                const int rr = z0 + idx / n_cols;
                const int cc = n0 + idx % n_cols;
                y[(long)rr * m.yr + cc] = (uint16_t)0;
            }
        }
    }

    const int first_live = max(0, min(off[0], live));
    if (live <= first_live) return;

    if (tid < 32) {
        int found_e = -1, found_rs = 0, found_re = 0;
        int base_tile = 0;
        const int bx = (int)blockIdx.x;
        for (int eb = 0; eb < m.experts; eb += 32) {
            const int ei = eb + lane;
            int nt = 0, es = 0, ee = 0;
            if (ei < m.experts) {
                es = max(0, off[ei]);
                ee = min(off[ei + 1], live);
                const int cnt = ee - es;
                if (cnt > 0) nt = (cnt + BM - 1) / BM;
            }
            int inc = nt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up(inc, d, 32);
                if (lane >= d) inc += up;
            }
            const int start = base_tile + inc - nt;
            const int end_t = base_tile + inc;
            if (nt > 0 && bx >= start && bx < end_t) {
                found_e  = ei;
                found_rs = es + (bx - start) * BM;
                found_re = min(ee, found_rs + BM);
            }
            base_tile += __shfl(inc, 31, 32);
            if (__any(found_e >= 0) || base_tile > bx) break;
        }
        const bool any_hit = __any(found_e >= 0);
        if (found_e >= 0) {
            sh_expert = found_e;
            sh_rs     = found_rs;
            sh_re     = found_re;
        } else if (!any_hit && lane == 0) {
            sh_expert = -1;
        }
    }
    lds_barrier();

    const int e = sh_expert;
    if (e < 0) return;
    const int rs = sh_rs;
    const int re = sh_re;
    const int nr = re - rs;

    if (tid < BM) {
        int t = -1;
        if (tid < nr) {
            const int r = rs + tid;
            const int sv = sorted[r];
            if (sv >= 0) {
                const int tt = m.sorted_a ? r : (sv / m.topk);
                if (tt < m.Arows) t = tt;
            }
        }
        sh_ar[tid] = t;
    }

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    /* W loader: 256 threads load W[256][64] (2 rows/thread x 1 uint4 = 32B sectors). */
    const int w_row0 = tid >> 1;      /* 0..127 */
    const int w_row1 = w_row0 + 128;  /* 128..255 */
    const int w_grp  = tid & 1;       /* 0..1 */
    const int nw0 = n0 + w_row0, nw1 = n0 + w_row1;
    const bool cin0 = nw0 < m.N, cin1 = nw1 < m.N;
    const int part0 = cin0 ? (nw0 / fy) : 0, wth0 = cin0 ? (nw0 % fy) : 0;
    const int part1 = cin1 ? (nw1 / fy) : 0, wth1 = cin1 ? (nw1 % fy) : 0;
    const bool cok0 = cin0 && (wth0 < fc);
    const bool cok1 = cin1 && (wth1 < fc);
    const int wn0 = cok0 ? (part0 * fc + wth0) : 0;
    const int wn1 = cok1 ? (part1 * fc + wth1) : 0;
    const uint8_t* wptr0 = wbase + (long)wn0 * m.wrow[cls] + 16 * w_grp;
    const uint8_t* sptr0 = sbase + (long)wn0 * m.srow[cls] + w_grp;
    const uint8_t* wptr1 = wbase + (long)wn1 * m.wrow[cls] + 16 * w_grp;
    const uint8_t* sptr1 = sbase + (long)wn1 * m.srow[cls] + w_grp;

    /* A loader: BM=32 -> 1 uint2/thread (a_row=tid>>3, a_sub=tid&7, 64B line/row). */
    const int a_row = tid >> 3;
    const int a_sub = tid & 7;
    const int a_grp = a_sub >> 2;
    const int a_koff = a_sub * 8;
    const int a_k2_base = (a_sub & 3) * 4;

    lds_barrier();
    const int ar_a = sh_ar[a_row];
    const uint8_t* ap_a = (ar_a >= 0) ? (aq + (long)ar_a * m.ar + a_koff) : nullptr;
    const int ar_t  = (tid < BM) ? sh_ar[tid] : -1;
    const int ar_t2 = (AG == 32 && tid >= BM && tid < 2 * BM) ? sh_ar[tid - BM] : -1;

    /* Compute layout: 2x4 waves -> 4x8 thread tile (32x256 output tile). */
    const int wave_m = wave >> 2;  /* 0..1 -> 16 rows/wave */
    const int wave_n = wave & 3;   /* 0..3 -> 64 cols/wave */
    const bool m_active = (wave_m == 0) || (nr > 16);
    const int lm = lane >> 3;      /* 0..3 -> 4 rows */
    const int ln = lane & 7;       /* 0..7 -> 2x4 cols = 8 cols */
    const int r_base  = wave_m * 16 + lm * 4;
    const int c_base0 = wave_n * 64 + ln * 4;
    const int c_base1 = c_base0 + 32;

    float total[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) total[ri][ci] = 0.f;

    auto load_all = [&](int kb, uint4& w0v, uint4& w1v, uint8_t& sb0, uint8_t& sb1,
                        uint2& av, float& ac0, float& ac1) {
        w0v = make_uint4(0u, 0u, 0u, 0u);
        w1v = make_uint4(0u, 0u, 0u, 0u);
        sb0 = 0x7fu; sb1 = 0x7fu;
        if (cok0) { __builtin_memcpy(&w0v, wptr0 + (kb >> 1), 16); sb0 = sptr0[kb >> 5]; }
        if (cok1) { __builtin_memcpy(&w1v, wptr1 + (kb >> 1), 16); sb1 = sptr1[kb >> 5]; }
        av = make_uint2(0u, 0u);
        if (ap_a) __builtin_memcpy(&av, ap_a + kb, 8);
        ac0 = 0.f; ac1 = 0.f;
        if constexpr (AG == 32) {
            if (tid < BM && ar_t >= 0) ac0 = as[(long)ar_t * m.asr + (kb >> 5)];
            else if (tid >= BM && tid < 2 * BM && ar_t2 >= 0) ac1 = as[(long)ar_t2 * m.asr + (kb >> 5) + 1];
        } else {
            if (tid < BM && ar_t >= 0) ac0 = as[(long)ar_t * m.asr + (kb >> 7)];
        }
    };

    auto unpack_w = [&](const uint4& wv, int col) {
        uint32_t wh[4];
        r2d_mx_frag8_f16(wv.x, wh);
        sh_w[w_grp][0 * BN + col] = wh[0]; sh_w[w_grp][1 * BN + col] = wh[1];
        sh_w[w_grp][2 * BN + col] = wh[2]; sh_w[w_grp][3 * BN + col] = wh[3];
        r2d_mx_frag8_f16(wv.y, wh);
        sh_w[w_grp][4 * BN + col] = wh[0]; sh_w[w_grp][5 * BN + col] = wh[1];
        sh_w[w_grp][6 * BN + col] = wh[2]; sh_w[w_grp][7 * BN + col] = wh[3];
        r2d_mx_frag8_f16(wv.z, wh);
        sh_w[w_grp][8 * BN + col] = wh[0]; sh_w[w_grp][9 * BN + col] = wh[1];
        sh_w[w_grp][10 * BN + col] = wh[2]; sh_w[w_grp][11 * BN + col] = wh[3];
        r2d_mx_frag8_f16(wv.w, wh);
        sh_w[w_grp][12 * BN + col] = wh[0]; sh_w[w_grp][13 * BN + col] = wh[1];
        sh_w[w_grp][14 * BN + col] = wh[2]; sh_w[w_grp][15 * BN + col] = wh[3];
    };

    uint4 w0_cur, w1_cur;
    uint8_t s0_cur, s1_cur;
    uint2 a_cur;
    float ac0_cur, ac1_cur;
    load_all(0, w0_cur, w1_cur, s0_cur, s1_cur, a_cur, ac0_cur, ac1_cur);

    for (int kb = 0; kb < kc; kb += 64) {
        unpack_w(w0_cur, w_row0);
        unpack_w(w1_cur, w_row1);
        sh_sb[w_grp][w_row0] = cok0 ? mx_e8m0(s0_cur) : 0.f;
        sh_sb[w_grp][w_row1] = cok1 ? mx_e8m0(s1_cur) : 0.f;
        sh_a[a_grp][(a_k2_base + 0) * BM + a_row] = mx_lut_pair(sh_e4m3_h, a_cur.x & 255u, (a_cur.x >> 8) & 255u);
        sh_a[a_grp][(a_k2_base + 1) * BM + a_row] = mx_lut_pair(sh_e4m3_h, (a_cur.x >> 16) & 255u, a_cur.x >> 24);
        sh_a[a_grp][(a_k2_base + 2) * BM + a_row] = mx_lut_pair(sh_e4m3_h, a_cur.y & 255u, (a_cur.y >> 8) & 255u);
        sh_a[a_grp][(a_k2_base + 3) * BM + a_row] = mx_lut_pair(sh_e4m3_h, (a_cur.y >> 16) & 255u, a_cur.y >> 24);
        if constexpr (AG == 32) {
            if (tid < BM) sh_act[0][tid] = ac0_cur;
            else if (tid < 2 * BM) sh_act[1][tid - BM] = ac1_cur;
        } else {
            if (tid < BM) { sh_act[0][tid] = ac0_cur; sh_act[1][tid] = ac0_cur; }
        }
        lds_barrier();

        const bool has_nxt = (kb + 64 < kc);
        if (has_nxt) load_all(kb + 64, w0_cur, w1_cur, s0_cur, s1_cur, a_cur, ac0_cur, ac1_cur);

        if (m_active) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                float sub_acc[4][8];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ci = 0; ci < 8; ++ci) sub_acc[ri][ci] = 0.f;
#pragma unroll 2
                for (int k2 = 0; k2 < 16; ++k2) {
                    const uint4 a4  = *reinterpret_cast<const uint4*>(&sh_a[g][k2 * BM + r_base]);
                    const uint4 w0v = *reinterpret_cast<const uint4*>(&sh_w[g][k2 * BN + c_base0]);
                    const uint4 w1v = *reinterpret_cast<const uint4*>(&sh_w[g][k2 * BN + c_base1]);
                    sub_acc[0][0] = mx_fdot2(sub_acc[0][0], a4.x, w0v.x);
                    sub_acc[0][1] = mx_fdot2(sub_acc[0][1], a4.x, w0v.y);
                    sub_acc[0][2] = mx_fdot2(sub_acc[0][2], a4.x, w0v.z);
                    sub_acc[0][3] = mx_fdot2(sub_acc[0][3], a4.x, w0v.w);
                    sub_acc[0][4] = mx_fdot2(sub_acc[0][4], a4.x, w1v.x);
                    sub_acc[0][5] = mx_fdot2(sub_acc[0][5], a4.x, w1v.y);
                    sub_acc[0][6] = mx_fdot2(sub_acc[0][6], a4.x, w1v.z);
                    sub_acc[0][7] = mx_fdot2(sub_acc[0][7], a4.x, w1v.w);

                    sub_acc[1][0] = mx_fdot2(sub_acc[1][0], a4.y, w0v.x);
                    sub_acc[1][1] = mx_fdot2(sub_acc[1][1], a4.y, w0v.y);
                    sub_acc[1][2] = mx_fdot2(sub_acc[1][2], a4.y, w0v.z);
                    sub_acc[1][3] = mx_fdot2(sub_acc[1][3], a4.y, w0v.w);
                    sub_acc[1][4] = mx_fdot2(sub_acc[1][4], a4.y, w1v.x);
                    sub_acc[1][5] = mx_fdot2(sub_acc[1][5], a4.y, w1v.y);
                    sub_acc[1][6] = mx_fdot2(sub_acc[1][6], a4.y, w1v.z);
                    sub_acc[1][7] = mx_fdot2(sub_acc[1][7], a4.y, w1v.w);

                    sub_acc[2][0] = mx_fdot2(sub_acc[2][0], a4.z, w0v.x);
                    sub_acc[2][1] = mx_fdot2(sub_acc[2][1], a4.z, w0v.y);
                    sub_acc[2][2] = mx_fdot2(sub_acc[2][2], a4.z, w0v.z);
                    sub_acc[2][3] = mx_fdot2(sub_acc[2][3], a4.z, w0v.w);
                    sub_acc[2][4] = mx_fdot2(sub_acc[2][4], a4.z, w1v.x);
                    sub_acc[2][5] = mx_fdot2(sub_acc[2][5], a4.z, w1v.y);
                    sub_acc[2][6] = mx_fdot2(sub_acc[2][6], a4.z, w1v.z);
                    sub_acc[2][7] = mx_fdot2(sub_acc[2][7], a4.z, w1v.w);

                    sub_acc[3][0] = mx_fdot2(sub_acc[3][0], a4.w, w0v.x);
                    sub_acc[3][1] = mx_fdot2(sub_acc[3][1], a4.w, w0v.y);
                    sub_acc[3][2] = mx_fdot2(sub_acc[3][2], a4.w, w0v.z);
                    sub_acc[3][3] = mx_fdot2(sub_acc[3][3], a4.w, w0v.w);
                    sub_acc[3][4] = mx_fdot2(sub_acc[3][4], a4.w, w1v.x);
                    sub_acc[3][5] = mx_fdot2(sub_acc[3][5], a4.w, w1v.y);
                    sub_acc[3][6] = mx_fdot2(sub_acc[3][6], a4.w, w1v.z);
                    sub_acc[3][7] = mx_fdot2(sub_acc[3][7], a4.w, w1v.w);
                }
                const float act0 = sh_act[g][r_base + 0];
                const float act1 = sh_act[g][r_base + 1];
                const float act2 = sh_act[g][r_base + 2];
                const float act3 = sh_act[g][r_base + 3];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const float sb0 = sh_sb[g][c_base0 + ci];
                    const float sb1 = sh_sb[g][c_base1 + ci];
                    total[0][ci]     += (sub_acc[0][ci]     * act0) * sb0;
                    total[1][ci]     += (sub_acc[1][ci]     * act1) * sb0;
                    total[2][ci]     += (sub_acc[2][ci]     * act2) * sb0;
                    total[3][ci]     += (sub_acc[3][ci]     * act3) * sb0;
                    total[0][ci + 4] += (sub_acc[0][ci + 4] * act0) * sb1;
                    total[1][ci + 4] += (sub_acc[1][ci + 4] * act1) * sb1;
                    total[2][ci + 4] += (sub_acc[2][ci + 4] * act2) * sb1;
                    total[3][ci + 4] += (sub_acc[3][ci + 4] * act3) * sb1;
                }
            }
        }
        if (has_nxt) lds_barrier();
    }

    if (m_active) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = rs + r_base + ri;
            if (r >= re) continue;
            const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int col0 = n0 + c_base0 + ci;
                if (col0 < m.N) {
                    const bool cok = (col0 % fy) < fc;
                    y[(long)r * m.yr + col0] = (cok && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                }
                const int col1 = n0 + c_base1 + ci;
                if (col1 < m.N) {
                    const bool cok = (col1 % fy) < fc;
                    y[(long)r * m.yr + col1] = (cok && a_ok) ? r2d::f32_to_bf16(total[ri][ci + 4]) : (uint16_t)0;
                }
            }
        }
    }
}

__device__ __forceinline__ float mx_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

__device__ __forceinline__ float mx_ue8m0_inv(float sc) {
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

__device__ __forceinline__ float mx_fast_tanh_pos(float x) {
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    const float big_t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
    return x < 0.004f ? x : big_t;
}

__device__ __forceinline__ float mx_relu2c_bf16(float raw, float limit, float inv_limit, int round) {
    const float x = bf16_to_f32(r2d::f32_to_bf16(raw));
    const float vp = (x <= 0.0f) ? 0.0f : x;
    const float arg = (inv_limit != 0.0f) ? (vp * inv_limit) : (vp / limit);
    float t = limit * mx_fast_tanh_pos(arg);
    if (round) t = bf16w_hi(bf16_hi_rne_nan(t));
    return bf16w_hi(bf16_hi_rne_nan(t * t));
}

__device__ __forceinline__ float mx_amax8_shfl(float v) {
    v = fmaxf(v, r2d_xor_lane<4>(v));
    v = fmaxf(v, r2d_xor_lane<2>(v));
    v = fmaxf(v, r2d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ void mx_store_u32_e4m3(uint8_t* dst, uint32_t pk, bool aligned4) {
    if (aligned4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)(pk & 0xFFu);
        dst[1] = (uint8_t)((pk >> 8) & 0xFFu);
        dst[2] = (uint8_t)((pk >> 16) & 0xFFu);
        dst[3] = (uint8_t)(pk >> 24);
    }
}

__device__ __forceinline__ int mx_e2m1_i8x2_val(uint32_t code) {
    static constexpr int8_t kMag[8] = { 0, 1, 2, 3, 4, 6, 8, 12 };
    const int v = (int)kMag[code & 7u];
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float mx_relu2c_bf16_fast(float raw, float limit, float inv_lim, int round) {
    const float x = bf16_to_f32(r2d::f32_to_bf16(raw));
    const float vp = (x <= 0.0f) ? 0.0f : x;
    float t = limit * mx_fast_tanh_pos(vp * inv_lim);
    if (round) t = bf16w_hi(bf16_hi_rne_nan(t));
    return bf16w_hi(bf16_hi_rne_nan(t * t));
}

__device__ __forceinline__ uint32_t mx_pack_i8x4_rcp(float a, float b, float c, float d, float inv_q) {
    const int q0 = max(-127, min(127, __float2int_rn(a * inv_q)));
    const int q1 = max(-127, min(127, __float2int_rn(b * inv_q)));
    const int q2 = max(-127, min(127, __float2int_rn(c * inv_q)));
    const int q3 = max(-127, min(127, __float2int_rn(d * inv_q)));
    return (uint32_t)(uint8_t)q0 |
           ((uint32_t)(uint8_t)q1 << 8) |
           ((uint32_t)(uint8_t)q2 << 16) |
           ((uint32_t)(uint8_t)q3 << 24);
}

/* Wave 20 v9b: BK=64 (2x 32-K groups per outer step), coalesced 16B uint4 W/A loads,
 * 1-shuffle amax reduction, rcpf zero-div hot loop + hoisted inv_lim/rcpf epilogue.
 * Total LDS ~15.4 KiB (<=16 KiB -> 4 WGs/WGP on gfx1030). */
template <int AG, bool FUSE_RELU2_FP8 = false>
__global__ __launch_bounds__(256)
void mx_moe_prefill_idot4_v9b_bm64_bn128_bk64_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ y_or_q, float* __restrict__ qs, MxMeta m) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int BM = 64;
    constexpr int BN = 128;

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[2][8 * BM];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[2][8 * BN];
    __shared__ uint16_t sh_e2m1_i8x2[256];
    __shared__ float sh_e4m3_f32[256];
    __shared__ float sh_act[2][BM];
    __shared__ float sh_sb[2][BN];
    __shared__ int   sh_ar[BM];
    __shared__ int   sh_expert, sh_rs, sh_re;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n0   = (int)blockIdx.y * BN;
    const int live = max(0, min(off[m.experts], m.T));
    {
        const uint8_t lo = (uint8_t)mx_e2m1_i8x2_val((uint32_t)(tid & 15));
        const uint8_t hi = (uint8_t)mx_e2m1_i8x2_val((uint32_t)(tid >> 4));
        sh_e2m1_i8x2[tid] = (uint16_t)lo | ((uint16_t)hi << 8);
        sh_e4m3_f32[tid]  = mx_e4m3_f32((uint32_t)tid);
    }

    if (!m.no_zero_tail) {
        const int rt0 = (int)blockIdx.x * BM;
        const int rt1 = min(rt0 + BM, m.T);
        if (rt0 < m.T && rt1 > live) {
            const int z0 = max(rt0, live);
            const int n_cols = min(BN, max(0, m.N - n0));
            const int total_z = (rt1 - z0) * n_cols;
            for (int idx = tid; idx < total_z; idx += 256) {
                const int rr = z0 + idx / n_cols;
                const int cc = n0 + idx % n_cols;
                if constexpr (FUSE_RELU2_FP8) {
                    ((uint8_t*)y_or_q)[(long)rr * m.yr + cc] = (uint8_t)0;
                    if ((cc & 31) == 0) qs[(long)rr * m.qsr + (cc >> 5)] = 1.0f;
                } else {
                    ((uint16_t*)y_or_q)[(long)rr * m.yr + cc] = (uint16_t)0;
                }
            }
        }
    }

    const int first_live = max(0, min(off[0], live));
    if (live <= first_live) return;

    if (tid < 32) {
        int found_e = -1, found_rs = 0, found_re = 0;
        int base_tile = 0;
        const int bx = (int)blockIdx.x;
        for (int eb = 0; eb < m.experts; eb += 32) {
            const int ei = eb + lane;
            int nt = 0, es = 0, ee = 0;
            if (ei < m.experts) {
                es = max(0, off[ei]);
                ee = min(off[ei + 1], live);
                const int cnt = ee - es;
                if (cnt > 0) nt = (cnt + BM - 1) / BM;
            }
            int inc = nt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up(inc, d, 32);
                if (lane >= d) inc += up;
            }
            const int start = base_tile + inc - nt;
            const int end_t = base_tile + inc;
            if (nt > 0 && bx >= start && bx < end_t) {
                found_e  = ei;
                found_rs = es + (bx - start) * BM;
                found_re = min(ee, found_rs + BM);
            }
            base_tile += __shfl(inc, 31, 32);
            if (__any(found_e >= 0) || base_tile > bx) break;
        }
        const bool any_hit = __any(found_e >= 0);
        if (found_e >= 0) {
            sh_expert = found_e;
            sh_rs     = found_rs;
            sh_re     = found_re;
        } else if (!any_hit && lane == 0) {
            sh_expert = -1;
        }
    }
    lds_barrier();

    const int e = sh_expert;
    if (e < 0) return;
    const int rs = sh_rs;
    const int re = sh_re;
    const int nr = re - rs;

    if (tid < BM) {
        int t = -1;
        if (tid < nr) {
            const int r = rs + tid;
            const int sv = sorted[r];
            if (sv >= 0) {
                const int tt = m.sorted_a ? r : (sv / m.topk);
                if (tt < m.Arows) t = tt;
            }
        }
        sh_ar[tid] = t;
    }

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    /* W loader: W[128][64] = 4096 B -> 16 B (uint4 = 32 weights = 1 full 32-K group) per thread. */
    const int w_row = tid & 127;
    const int w_grp = tid >> 7;
    const int nw = n0 + w_row;
    const bool cin = nw < m.N;
    const int part = cin ? (nw / fy) : 0, wth = cin ? (nw % fy) : 0;
    const bool cok = cin && (wth < fc);
    const int wn = cok ? (part * fc + wth) : 0;
    const uint8_t* wptr = wbase + (long)wn * m.wrow[cls] + w_grp * 16;
    const uint8_t* sptr = sbase + (long)wn * m.srow[cls] + w_grp;

    /* A loader: A[64][64] = 4096 B -> 16 B (uint4) per thread, 2 threads per 32-K group. */
    const int a_row = tid >> 2;
    const int a_sub = tid & 3;
    const int a_grp = a_sub >> 1;
    const int a_h   = a_sub & 1;
    const int a_koff = a_grp * 32 + a_h * 16;
    const int a_k4_base = a_h * 4;

    lds_barrier();
    const int ar_a = sh_ar[a_row];
    const uint8_t* ap_a = (ar_a >= 0) ? (aq + (long)ar_a * m.ar + a_koff) : nullptr;

    /* Compute layout: 4x2 waves -> 4x8 thread tile (64x128 output tile). */
    const int wave_m = wave >> 1;
    const int wave_n = wave & 1;
    const bool m_active = (wave_m * 16 < nr);
    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int r_base  = wave_m * 16 + lm * 4;
    const int c_base0 = wave_n * 64 + ln * 4;
    const int c_base1 = c_base0 + 32;

    float total[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) total[ri][ci] = 0.f;

    auto load_all = [&](int kb, uint4& wv, uint8_t& sb, uint4& av, float& ac) {
        wv = make_uint4(0u, 0u, 0u, 0u);
        sb = 0x7fu;
        if (cok) {
            __builtin_memcpy(&wv, wptr + (kb >> 1), 16);
            sb = sptr[kb >> 5];
        }
        av = make_uint4(0u, 0u, 0u, 0u);
        if (ap_a) __builtin_memcpy(&av, ap_a + kb, 16);
        ac = 0.f;
        if (a_h == 0 && ar_a >= 0)
            ac = as[(long)ar_a * m.asr + ((AG == 32) ? ((kb >> 5) + a_grp) : (kb >> 7))];
    };

    uint4 w_cur, a_cur;
    uint8_t s_cur;
    float ac_cur;
    load_all(0, w_cur, s_cur, a_cur, ac_cur);

    for (int kb = 0; kb < kc; kb += 64) {
        /* Unpack 16 bytes (32 E2M1 weights) -> 8 uint32_t of 4x int8 (exact x2). */
        sh_w[w_grp][0 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[w_cur.x & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[(w_cur.x >> 8) & 255u] << 16);
        sh_w[w_grp][1 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[(w_cur.x >> 16) & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[w_cur.x >> 24] << 16);
        sh_w[w_grp][2 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[w_cur.y & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[(w_cur.y >> 8) & 255u] << 16);
        sh_w[w_grp][3 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[(w_cur.y >> 16) & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[w_cur.y >> 24] << 16);
        sh_w[w_grp][4 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[w_cur.z & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[(w_cur.z >> 8) & 255u] << 16);
        sh_w[w_grp][5 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[(w_cur.z >> 16) & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[w_cur.z >> 24] << 16);
        sh_w[w_grp][6 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[w_cur.w & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[(w_cur.w >> 8) & 255u] << 16);
        sh_w[w_grp][7 * BN + w_row] = (uint32_t)sh_e2m1_i8x2[(w_cur.w >> 16) & 255u] |
                                      ((uint32_t)sh_e2m1_i8x2[w_cur.w >> 24] << 16);
        sh_sb[w_grp][w_row] = cok ? mx_e8m0(s_cur) : 0.f;

        /* Decode 16 E4M3 activations -> 1-shuffle amax -> rcpf dynamic symmetric int8. */
        const float af0  = sh_e4m3_f32[a_cur.x & 255u];
        const float af1  = sh_e4m3_f32[(a_cur.x >> 8) & 255u];
        const float af2  = sh_e4m3_f32[(a_cur.x >> 16) & 255u];
        const float af3  = sh_e4m3_f32[a_cur.x >> 24];
        const float af4  = sh_e4m3_f32[a_cur.y & 255u];
        const float af5  = sh_e4m3_f32[(a_cur.y >> 8) & 255u];
        const float af6  = sh_e4m3_f32[(a_cur.y >> 16) & 255u];
        const float af7  = sh_e4m3_f32[a_cur.y >> 24];
        const float af8  = sh_e4m3_f32[a_cur.z & 255u];
        const float af9  = sh_e4m3_f32[(a_cur.z >> 8) & 255u];
        const float af10 = sh_e4m3_f32[(a_cur.z >> 16) & 255u];
        const float af11 = sh_e4m3_f32[a_cur.z >> 24];
        const float af12 = sh_e4m3_f32[a_cur.w & 255u];
        const float af13 = sh_e4m3_f32[(a_cur.w >> 8) & 255u];
        const float af14 = sh_e4m3_f32[(a_cur.w >> 16) & 255u];
        const float af15 = sh_e4m3_f32[a_cur.w >> 24];
        float m0 = fmaxf(fmaxf(fmaxf(fabsf(af0), fabsf(af1)), fmaxf(fabsf(af2), fabsf(af3))),
                         fmaxf(fmaxf(fabsf(af4), fabsf(af5)), fmaxf(fabsf(af6), fabsf(af7))));
        float m1 = fmaxf(fmaxf(fmaxf(fabsf(af8), fabsf(af9)), fmaxf(fabsf(af10), fabsf(af11))),
                         fmaxf(fmaxf(fabsf(af12), fabsf(af13)), fmaxf(fabsf(af14), fabsf(af15))));
        float amax = fmaxf(m0, m1);
        amax = fmaxf(amax, r2d_xor_lane<1>(amax));
        const float inv_q = (amax > 0.f) ? (127.f * __builtin_amdgcn_rcpf(amax)) : 0.f;
        sh_a[a_grp][(a_k4_base + 0) * BM + a_row] = mx_pack_i8x4_rcp(af0, af1, af2, af3, inv_q);
        sh_a[a_grp][(a_k4_base + 1) * BM + a_row] = mx_pack_i8x4_rcp(af4, af5, af6, af7, inv_q);
        sh_a[a_grp][(a_k4_base + 2) * BM + a_row] = mx_pack_i8x4_rcp(af8, af9, af10, af11, inv_q);
        sh_a[a_grp][(a_k4_base + 3) * BM + a_row] = mx_pack_i8x4_rcp(af12, af13, af14, af15, inv_q);
        if (a_h == 0) sh_act[a_grp][a_row] = ac_cur * (amax * (0.5f / 127.f));
        lds_barrier();

        const bool has_nxt = (kb + 64 < kc);
        if (has_nxt) load_all(kb + 64, w_cur, s_cur, a_cur, ac_cur);

        if (m_active) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                int32_t sub_acc[4][8];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ci = 0; ci < 8; ++ci) sub_acc[ri][ci] = 0;
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4) {
                    const uint4 a4  = *reinterpret_cast<const uint4*>(&sh_a[g][k4 * BM + r_base]);
                    const uint4 w0v = *reinterpret_cast<const uint4*>(&sh_w[g][k4 * BN + c_base0]);
                    const uint4 w1v = *reinterpret_cast<const uint4*>(&sh_w[g][k4 * BN + c_base1]);
                    sub_acc[0][0] = r2d_sdot4((int)a4.x, (int)w0v.x, sub_acc[0][0]);
                    sub_acc[0][1] = r2d_sdot4((int)a4.x, (int)w0v.y, sub_acc[0][1]);
                    sub_acc[0][2] = r2d_sdot4((int)a4.x, (int)w0v.z, sub_acc[0][2]);
                    sub_acc[0][3] = r2d_sdot4((int)a4.x, (int)w0v.w, sub_acc[0][3]);
                    sub_acc[0][4] = r2d_sdot4((int)a4.x, (int)w1v.x, sub_acc[0][4]);
                    sub_acc[0][5] = r2d_sdot4((int)a4.x, (int)w1v.y, sub_acc[0][5]);
                    sub_acc[0][6] = r2d_sdot4((int)a4.x, (int)w1v.z, sub_acc[0][6]);
                    sub_acc[0][7] = r2d_sdot4((int)a4.x, (int)w1v.w, sub_acc[0][7]);

                    sub_acc[1][0] = r2d_sdot4((int)a4.y, (int)w0v.x, sub_acc[1][0]);
                    sub_acc[1][1] = r2d_sdot4((int)a4.y, (int)w0v.y, sub_acc[1][1]);
                    sub_acc[1][2] = r2d_sdot4((int)a4.y, (int)w0v.z, sub_acc[1][2]);
                    sub_acc[1][3] = r2d_sdot4((int)a4.y, (int)w0v.w, sub_acc[1][3]);
                    sub_acc[1][4] = r2d_sdot4((int)a4.y, (int)w1v.x, sub_acc[1][4]);
                    sub_acc[1][5] = r2d_sdot4((int)a4.y, (int)w1v.y, sub_acc[1][5]);
                    sub_acc[1][6] = r2d_sdot4((int)a4.y, (int)w1v.z, sub_acc[1][6]);
                    sub_acc[1][7] = r2d_sdot4((int)a4.y, (int)w1v.w, sub_acc[1][7]);

                    sub_acc[2][0] = r2d_sdot4((int)a4.z, (int)w0v.x, sub_acc[2][0]);
                    sub_acc[2][1] = r2d_sdot4((int)a4.z, (int)w0v.y, sub_acc[2][1]);
                    sub_acc[2][2] = r2d_sdot4((int)a4.z, (int)w0v.z, sub_acc[2][2]);
                    sub_acc[2][3] = r2d_sdot4((int)a4.z, (int)w0v.w, sub_acc[2][3]);
                    sub_acc[2][4] = r2d_sdot4((int)a4.z, (int)w1v.x, sub_acc[2][4]);
                    sub_acc[2][5] = r2d_sdot4((int)a4.z, (int)w1v.y, sub_acc[2][5]);
                    sub_acc[2][6] = r2d_sdot4((int)a4.z, (int)w1v.z, sub_acc[2][6]);
                    sub_acc[2][7] = r2d_sdot4((int)a4.z, (int)w1v.w, sub_acc[2][7]);

                    sub_acc[3][0] = r2d_sdot4((int)a4.w, (int)w0v.x, sub_acc[3][0]);
                    sub_acc[3][1] = r2d_sdot4((int)a4.w, (int)w0v.y, sub_acc[3][1]);
                    sub_acc[3][2] = r2d_sdot4((int)a4.w, (int)w0v.z, sub_acc[3][2]);
                    sub_acc[3][3] = r2d_sdot4((int)a4.w, (int)w0v.w, sub_acc[3][3]);
                    sub_acc[3][4] = r2d_sdot4((int)a4.w, (int)w1v.x, sub_acc[3][4]);
                    sub_acc[3][5] = r2d_sdot4((int)a4.w, (int)w1v.y, sub_acc[3][5]);
                    sub_acc[3][6] = r2d_sdot4((int)a4.w, (int)w1v.z, sub_acc[3][6]);
                    sub_acc[3][7] = r2d_sdot4((int)a4.w, (int)w1v.w, sub_acc[3][7]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                const float act0 = sh_act[g][r_base + 0];
                const float act1 = sh_act[g][r_base + 1];
                const float act2 = sh_act[g][r_base + 2];
                const float act3 = sh_act[g][r_base + 3];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const float sb0 = sh_sb[g][c_base0 + ci];
                    const float sb1 = sh_sb[g][c_base1 + ci];
                    total[0][ci]     += ((float)sub_acc[0][ci]     * act0) * sb0;
                    total[1][ci]     += ((float)sub_acc[1][ci]     * act1) * sb0;
                    total[2][ci]     += ((float)sub_acc[2][ci]     * act2) * sb0;
                    total[3][ci]     += ((float)sub_acc[3][ci]     * act3) * sb0;
                    total[0][ci + 4] += ((float)sub_acc[0][ci + 4] * act0) * sb1;
                    total[1][ci + 4] += ((float)sub_acc[1][ci + 4] * act1) * sb1;
                    total[2][ci + 4] += ((float)sub_acc[2][ci + 4] * act2) * sb1;
                    total[3][ci + 4] += ((float)sub_acc[3][ci + 4] * act3) * sb1;
                }
            }
        }
        if (has_nxt) lds_barrier();
    }

    if (m_active) {
        if constexpr (FUSE_RELU2_FP8) {
            const bool q_al4 = ((m.yr & 3) == 0) && (((uintptr_t)y_or_q & 3u) == 0);
            const float inv_lim = (m.inv_limit != 0.f) ? m.inv_limit : __builtin_amdgcn_rcpf(m.limit);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r = rs + r_base + ri;
                if (r >= re) continue;
                const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int cb = (h == 0) ? c_base0 : c_base1;
                    const int gcol0 = n0 + wave_n * 64 + h * 32;
                    if (gcol0 < m.N) {
                        float v[4];
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            const int col = n0 + cb + ci;
                            v[ci] = (a_ok && col < fc)
                                        ? mx_relu2c_bf16_fast(total[ri][h * 4 + ci], m.limit,
                                                              inv_lim, m.relu2_round)
                                        : 0.f;
                        }
                        const float amax = mx_amax8_shfl(
                            fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])));
                        const float sc = (amax > 0.f)
                            ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                            : 1.f;
                        const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : __builtin_amdgcn_rcpf(sc);
                        const uint32_t pk = q8_pack4<false>(v[0], v[1], v[2], v[3], isc);
                        mx_store_u32_e4m3((uint8_t*)y_or_q + (long)r * m.yr + (n0 + cb), pk, q_al4);
                        if (ln == 0) qs[(long)r * m.qsr + (gcol0 >> 5)] = sc;
                    }
                }
            }
        } else {
            uint16_t* y = (uint16_t*)y_or_q;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r = rs + r_base + ri;
                if (r >= re) continue;
                const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const int col0 = n0 + c_base0 + ci;
                    if (col0 < m.N) {
                        const bool cok0 = (col0 % fy) < fc;
                        y[(long)r * m.yr + col0] = (cok0 && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                    }
                    const int col1 = n0 + c_base1 + ci;
                    if (col1 < m.N) {
                        const bool cok1 = (col1 % fy) < fc;
                        y[(long)r * m.yr + col1] = (cok1 && a_ok) ? r2d::f32_to_bf16(total[ri][ci + 4]) : (uint16_t)0;
                    }
                }
            }
        }
    }
}


/* Wave 24 v9c_prequant: pre-quantize E4M3 activations -> symmetric int8 + combined per-32 f32
 * scale (0.5f / 127.f * amax * a_scale) ONCE per launch instead of redundantly in every gy block
 * and every expert (80x redundancy on moe_gemm_q_relu2_fp8, 6x on moe_gemm_q). */
static inline int64_t mx_prequant_scratch_bytes(long arows, long K) {
    if (arows <= 0 || K <= 0 || (K % 64) != 0) return 0;
    const int64_t i8_bytes = ((int64_t)arows * (int64_t)K + 255LL) & ~255LL;
    const int64_t sc_bytes = ((int64_t)arows * (int64_t)(K / 32) * 4LL + 255LL) & ~255LL;
    const int64_t total = i8_bytes + sc_bytes;
    constexpr int64_t kCap = 256LL * 1024LL * 1024LL;
    return (total > 0 && total <= kCap) ? total : 0;
}

static inline int64_t mx_tilemap_max_t64(long T, int split_rem) {
    const long min_rows = (long)split_rem + 1L;
    const long by_split = (T + min_rows - 1L) / min_rows;
    const long by_zero = (T + 63L) / 64L;
    return by_split > by_zero ? by_split : by_zero;
}

static inline int64_t mx_tilemap_scratch_bytes(long T, long experts) {
    if (T <= 0 || experts <= 0) return 0;
    /* Reserve worst-case split_rem=16 so dispatch can tune threshold without reallocating. */
    const int64_t max64 = mx_tilemap_max_t64(T, 16);
    const int64_t max32 = experts;
    const int64_t hdr = 256LL;
    const int64_t t64_b = (max64 * 16LL + 255LL) & ~255LL;
    const int64_t t32_b = (max32 * 16LL + 255LL) & ~255LL;
    return hdr + t64_b + t32_b;
}

template <int BM_TILE = 64>
__global__ __launch_bounds__(256)
void mx_build_single_tiles_kernel(
    const int* __restrict__ off, int experts, int T,
    int4* __restrict__ tiles, int* __restrict__ counts) {
    __shared__ int sh_wt[8];
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int live = max(0, min(off[experts], T));
    const int first_live = max(0, min(off[0], live));
    if (live <= first_live) {
        if (tid == 0) counts[0] = 0;
        return;
    }
    int carry = 0;
    for (int base = 0; base < experts; base += 256) {
        const int ei = base + tid;
        int es = 0, ee = 0, nt = 0;
        if (ei < experts) {
            es = max(0, off[ei]);
            ee = min(off[ei + 1], live);
            const int cnt = ee - es;
            if (cnt > 0) nt = (cnt + BM_TILE - 1) / BM_TILE;
        }
        const int inc = r2d_moesort::wave_incl_scan_i32(nt, lane);
        if (lane == 31) sh_wt[wave] = inc;
        lds_barrier();
        int below = 0, tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int v = sh_wt[w];
            if (w < wave) below += v;
            tot += v;
        }
        if (ei < experts && nt > 0) {
            const int b = carry + below + inc - nt;
            for (int k = 0; k < nt; ++k) {
                const int rs = es + k * BM_TILE;
                const int re = min(ee, rs + BM_TILE);
                tiles[b + k] = make_int4(ei, rs, re, 0);
            }
        }
        carry += tot;
        lds_barrier();
    }
    if (tid == 0) counts[0] = carry;
}

static __device__ __forceinline__ float mx_e4m3_f32_fast(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t a = b & 0x7Fu;
    const uint32_t norm = (a << 20) + 0x3C000000u;
    const uint32_t sub = __float_as_uint((float)(int)(b & 7u) * (1.0f / 512.0f));
    uint32_t mag = (a < 8u) ? sub : norm;
    if (a == 0x7Fu) mag = 0x7fc00000u;
    return __uint_as_float(s | mag);
}

template <int AG>
__global__ __launch_bounds__(256)
void mx_prequant_e4m3_to_i8_g32_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as,
    uint8_t* __restrict__ a_i8, float* __restrict__ a_sc,
    int Arows, int K, long ar, long asr) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    const int tid = (int)threadIdx.x;
    const int r = (int)blockIdx.x * 4 + (tid >> 6);
    if (r >= Arows) return;
    const int sub = tid & 63;
    const int g_lane = sub >> 1;
    const int half = sub & 1;
    const int ng32 = K >> 5;
    mx_gptr_t aq_row = (mx_gptr_t)(aq + (long)r * ar);
    const float* __restrict__ as_row = as + (long)r * asr;
    uint8_t* __restrict__ q_row = a_i8 + (long)r * K;
    float* __restrict__ sc_row = a_sc + (long)r * ng32;

    for (int g32 = g_lane; g32 < ng32; g32 += 32) {
        const int off = g32 * 32 + half * 16;
        const uint4 a_cur = mx_ld_g_u4(aq_row + off);
        const float af0  = mx_e4m3_f32_fast(a_cur.x & 255u);
        const float af1  = mx_e4m3_f32_fast((a_cur.x >> 8) & 255u);
        const float af2  = mx_e4m3_f32_fast((a_cur.x >> 16) & 255u);
        const float af3  = mx_e4m3_f32_fast(a_cur.x >> 24);
        const float af4  = mx_e4m3_f32_fast(a_cur.y & 255u);
        const float af5  = mx_e4m3_f32_fast((a_cur.y >> 8) & 255u);
        const float af6  = mx_e4m3_f32_fast((a_cur.y >> 16) & 255u);
        const float af7  = mx_e4m3_f32_fast(a_cur.y >> 24);
        const float af8  = mx_e4m3_f32_fast(a_cur.z & 255u);
        const float af9  = mx_e4m3_f32_fast((a_cur.z >> 8) & 255u);
        const float af10 = mx_e4m3_f32_fast((a_cur.z >> 16) & 255u);
        const float af11 = mx_e4m3_f32_fast(a_cur.z >> 24);
        const float af12 = mx_e4m3_f32_fast(a_cur.w & 255u);
        const float af13 = mx_e4m3_f32_fast((a_cur.w >> 8) & 255u);
        const float af14 = mx_e4m3_f32_fast((a_cur.w >> 16) & 255u);
        const float af15 = mx_e4m3_f32_fast(a_cur.w >> 24);
        const float m0 = fmaxf(fmaxf(fmaxf(fabsf(af0), fabsf(af1)), fmaxf(fabsf(af2), fabsf(af3))),
                               fmaxf(fmaxf(fabsf(af4), fabsf(af5)), fmaxf(fabsf(af6), fabsf(af7))));
        const float m1 = fmaxf(fmaxf(fmaxf(fabsf(af8), fabsf(af9)), fmaxf(fabsf(af10), fabsf(af11))),
                               fmaxf(fmaxf(fabsf(af12), fabsf(af13)), fmaxf(fabsf(af14), fabsf(af15))));
        float amax = fmaxf(m0, m1);
        amax = fmaxf(amax, r2d_xor_lane<1>(amax));
        const float inv_q = (amax > 0.f) ? (127.f * __builtin_amdgcn_rcpf(amax)) : 0.f;
        const uint4 qo = make_uint4(
            mx_pack_i8x4_rcp(af0, af2, af4, af6, inv_q),
            mx_pack_i8x4_rcp(af1, af3, af5, af7, inv_q),
            mx_pack_i8x4_rcp(af8, af10, af12, af14, inv_q),
            mx_pack_i8x4_rcp(af9, af11, af13, af15, inv_q));
        *reinterpret_cast<uint4*>(q_row + off) = qo;
        if (half == 0) {
            const float ac = as_row[(AG == 32) ? g32 : (g32 >> 2)];
            sc_row[g32] = ac * (amax * (0.5f / 127.f));
        }
    }
}

/* Sprint 2 v9d: zero-mul 8-nibble E2M1 -> 2x i8x4 unpack using v_perm_b32 for sign mask. */
__device__ __forceinline__ void mx_e2m1_u32_to_i8x8(uint32_t w, uint32_t& out0, uint32_t& out1) {
    const uint32_t se = w & 0x07070707u;
    const uint32_t pe = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, se);
    const uint32_t ne = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, se);
    const uint32_t ge = __builtin_amdgcn_perm(0u, 0x0000ff00u, (w >> 3) & 0x01010101u);
    const uint32_t ve = (pe & ~ge) | (ne & ge);

    const uint32_t so = (w >> 4) & 0x07070707u;
    const uint32_t po = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, so);
    const uint32_t no = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, so);
    const uint32_t go = __builtin_amdgcn_perm(0u, 0x0000ff00u, (w >> 7) & 0x01010101u);
    const uint32_t vo = (po & ~go) | (no & go);

    out0 = ve;
    out1 = vo;
}

/* Sprint 2 v9d: BM=64, BN=128, BK=64 prequant INT8 v_dot4c kernel.
 * Same tile shape as v9c (2x W reuse max at M=4096, all 256 threads load both A and W coalesced),
 * plus: zero-mul mx_e2m1_u32_to_i8x8, r2d_sdot4_3op_zero on k4=0, sched_barrier(0) between k4
 * steps (keeps V<=120), __builtin_fmaf scale fold, packed uint2 (4x bf16) stores in down path,
 * compact #pragma unroll 1 loops on g & ri, and DPP16 mx_amax8_shfl. */
template <bool FUSE_RELU2_FP8 = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void mx_moe_prefill_idot4_v9d_bm64_bn128_bk64_kernel(
    const uint8_t* __restrict__ a_i8, const float* __restrict__ a_sc, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ y_or_q, float* __restrict__ qs, MxMeta m) {
    constexpr int BM = 64;
    constexpr int BN = 128;

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[2][2][8 * BM];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[2][2][8 * BN];
    __shared__ float sh_act[2][2][BM];
    __shared__ float sh_sb[2][2][BN];
    __shared__ int   sh_ar[BM];
    __shared__ int   sh_expert, sh_rs, sh_re;
    /* Wave totals for the 256-expert/pass parallel expert-tile scan. */
    __shared__ int   sh_tile_wt[8];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n0   = (int)blockIdx.y * BN;
    const int live = max(0, min(off[m.experts], m.T));

    if (!m.no_zero_tail) {
        const int rt0 = (int)blockIdx.x * BM;
        const int rt1 = min(rt0 + BM, m.T);
        if (rt0 < m.T && rt1 > live) {
            const int z0 = max(rt0, live);
            const int n_cols = min(BN, max(0, m.N - n0));
            const int total_z = (rt1 - z0) * n_cols;
            for (int idx = tid; idx < total_z; idx += 256) {
                const int rr = z0 + idx / n_cols;
                const int cc = n0 + idx % n_cols;
                if constexpr (FUSE_RELU2_FP8) {
                    ((uint8_t*)y_or_q)[(long)rr * m.yr + cc] = (uint8_t)0;
                    if ((cc & 31) == 0) qs[(long)rr * m.qsr + (cc >> 5)] = 1.0f;
                } else {
                    ((uint16_t*)y_or_q)[(long)rr * m.yr + cc] = (uint16_t)0;
                }
            }
        }
    }

    const int first_live = max(0, min(off[0], live));
    if (live <= first_live) return;

    /* Map the compact active-expert tile index to (expert, row range) with a
     * parallel 256-expert/pass scan and early exit once the target tile is hit. */
    if (tid == 0) {
        sh_expert = -1;
        sh_rs = 0;
        sh_re = 0;
    }
    int carry = 0;
    const int bx = (int)blockIdx.x;
    for (int base = 0; base < m.experts; base += 256) {
        const int ei = base + tid;
        int es = 0, ee = 0, nt = 0;
        if (ei < m.experts) {
            es = max(0, off[ei]);
            ee = min(off[ei + 1], live);
            const int cnt = ee - es;
            if (cnt > 0) nt = (cnt + BM - 1) / BM;
        }
        const int inc = r2d_moesort::wave_incl_scan_i32(nt, lane);
        if (lane == 31) sh_tile_wt[wave] = inc;
        lds_barrier();
        int below = 0, tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int v = sh_tile_wt[w];
            below += w < wave ? v : 0;
            tot += v;
        }
        if (ei < m.experts && nt > 0) {
            const int tile0 = carry + below + inc - nt;
            if (bx >= tile0 && bx < tile0 + nt) {
                sh_expert = ei;
                sh_rs = es + (bx - tile0) * BM;
                sh_re = min(ee, sh_rs + BM);
            }
        }
        carry += tot;
        if (carry > bx) break;
        lds_barrier();
    }
    lds_barrier();

    const int e = sh_expert;
    if (e < 0) return;
    const int rs = sh_rs;
    const int re = sh_re;
    const int nr = re - rs;

    if (tid < BM) {
        int t = -1;
        if (tid < nr) {
            const int r = rs + tid;
            const int sv = sorted[r];
            if (sv >= 0) {
                const int tt = m.sorted_a ? r : (sv / m.topk);
                if (tt < m.Arows) t = tt;
            }
        }
        sh_ar[tid] = t;
    }

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int ng32 = m.K >> 5;
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    mx_gptr_t wbase = mx_entry_g(cls ? w1 : w0, m.wstep[cls], e >> 1);
    mx_gptr_t sbase = mx_entry_g(cls ? s1 : s0, m.sstep[cls], e >> 1);

    const int w_row = tid & 127;
    const int w_grp = tid >> 7;
    const int nw = n0 + w_row;
    const bool cin = nw < m.N;
    const int part = cin ? (nw / fy) : 0, wth = cin ? (nw % fy) : 0;
    const bool cok = cin && (wth < fc);
    const int wn = cok ? (part * fc + wth) : 0;
    mx_gptr_t wptr = wbase + (long)wn * m.wrow[cls] + w_grp * 16;
    mx_gptr_t sptr = sbase + (long)wn * m.srow[cls] + w_grp;

    const int a_row = tid >> 2;
    const int a_sub = tid & 3;
    const int a_grp = a_sub >> 1;
    const int a_h   = a_sub & 1;
    const int a_koff = a_grp * 32 + a_h * 16;
    const int a_k4_base = a_h * 4;

    lds_barrier();
    const int ar_a = sh_ar[a_row];
    mx_gptr_t ap_a = (ar_a >= 0) ? (mx_gptr_t)(a_i8 + (long)ar_a * m.K + a_koff) : nullptr;
    const float*   sp_a = (a_h == 0 && ar_a >= 0) ? (a_sc + (long)ar_a * ng32 + a_grp) : nullptr;

    const int wave_m = wave >> 1;
    const int wave_n = wave & 1;
    const bool m_active = (wave_m * 16 < nr);
    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int r_base  = wave_m * 16 + lm * 4;
    const int c_base0 = wave_n * 64 + ln * 4;
    const int c_base1 = c_base0 + 32;

    float total[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) total[ri][ci] = 0.f;

    auto load_all = [&](int kb, uint4& wv, uint8_t& sb, uint4& av, float& ac) __attribute__((always_inline)) {
        wv = make_uint4(0u, 0u, 0u, 0u);
        sb = 0x7fu;
        if (cok) {
            wv = mx_ld_g_u4(wptr + (kb >> 1));
            sb = mx_ld_g_u8(sptr + (kb >> 5));
        }
        av = make_uint4(0u, 0u, 0u, 0u);
        if (ap_a) av = mx_ld_g_u4(ap_a + kb);
        ac = sp_a ? sp_a[kb >> 5] : 0.f;
    };

    uint4 w_cur, a_cur;
    uint8_t s_cur;
    float ac_cur;
    auto store_tile = [&](int buf) __attribute__((always_inline)) {
        uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
        mx_e2m1_u32_to_i8x8(w_cur.x, u0, u1);
        mx_e2m1_u32_to_i8x8(w_cur.y, u2, u3);
        mx_e2m1_u32_to_i8x8(w_cur.z, u4, u5);
        mx_e2m1_u32_to_i8x8(w_cur.w, u6, u7);
        sh_w[buf][w_grp][0 * BN + w_row] = u0;
        sh_w[buf][w_grp][1 * BN + w_row] = u1;
        sh_w[buf][w_grp][2 * BN + w_row] = u2;
        sh_w[buf][w_grp][3 * BN + w_row] = u3;
        sh_w[buf][w_grp][4 * BN + w_row] = u4;
        sh_w[buf][w_grp][5 * BN + w_row] = u5;
        sh_w[buf][w_grp][6 * BN + w_row] = u6;
        sh_w[buf][w_grp][7 * BN + w_row] = u7;
        sh_sb[buf][w_grp][w_row] = cok ? mx_e8m0(s_cur) : 0.f;

        sh_a[buf][a_grp][(a_k4_base + 0) * BM + a_row] = a_cur.x;
        sh_a[buf][a_grp][(a_k4_base + 1) * BM + a_row] = a_cur.y;
        sh_a[buf][a_grp][(a_k4_base + 2) * BM + a_row] = a_cur.z;
        sh_a[buf][a_grp][(a_k4_base + 3) * BM + a_row] = a_cur.w;
        if (a_h == 0) sh_act[buf][a_grp][a_row] = ac_cur;
    };

    load_all(0, w_cur, s_cur, a_cur, ac_cur);
    store_tile(0);
    lds_barrier();

    int buf = 0;
    for (int kb = 0; kb < kc; kb += 64) {
        const bool has_nxt = (kb + 64 < kc);
        if (has_nxt) load_all(kb + 64, w_cur, s_cur, a_cur, ac_cur);

        if (m_active) {
#pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                int32_t sub_acc[4][8];
                {
                    const uint4 a4  = *reinterpret_cast<const uint4*>(&sh_a[buf][g][r_base]);
                    const uint4 w0v = *reinterpret_cast<const uint4*>(&sh_w[buf][g][c_base0]);
                    const uint4 w1v = *reinterpret_cast<const uint4*>(&sh_w[buf][g][c_base1]);
                    const int av[4] = {(int)a4.x, (int)a4.y, (int)a4.z, (int)a4.w};
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        sub_acc[ri][0] = r2d_sdot4_3op_zero(av[ri], (int)w0v.x);
                        sub_acc[ri][1] = r2d_sdot4_3op_zero(av[ri], (int)w0v.y);
                        sub_acc[ri][2] = r2d_sdot4_3op_zero(av[ri], (int)w0v.z);
                        sub_acc[ri][3] = r2d_sdot4_3op_zero(av[ri], (int)w0v.w);
                        sub_acc[ri][4] = r2d_sdot4_3op_zero(av[ri], (int)w1v.x);
                        sub_acc[ri][5] = r2d_sdot4_3op_zero(av[ri], (int)w1v.y);
                        sub_acc[ri][6] = r2d_sdot4_3op_zero(av[ri], (int)w1v.z);
                        sub_acc[ri][7] = r2d_sdot4_3op_zero(av[ri], (int)w1v.w);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int k4 = 1; k4 < 8; ++k4) {
                    const uint4 a4  = *reinterpret_cast<const uint4*>(&sh_a[buf][g][k4 * BM + r_base]);
                    const uint4 w0v = *reinterpret_cast<const uint4*>(&sh_w[buf][g][k4 * BN + c_base0]);
                    const uint4 w1v = *reinterpret_cast<const uint4*>(&sh_w[buf][g][k4 * BN + c_base1]);
                    const int av[4] = {(int)a4.x, (int)a4.y, (int)a4.z, (int)a4.w};
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        sub_acc[ri][0] = r2d_sdot4(av[ri], (int)w0v.x, sub_acc[ri][0]);
                        sub_acc[ri][1] = r2d_sdot4(av[ri], (int)w0v.y, sub_acc[ri][1]);
                        sub_acc[ri][2] = r2d_sdot4(av[ri], (int)w0v.z, sub_acc[ri][2]);
                        sub_acc[ri][3] = r2d_sdot4(av[ri], (int)w0v.w, sub_acc[ri][3]);
                        sub_acc[ri][4] = r2d_sdot4(av[ri], (int)w1v.x, sub_acc[ri][4]);
                        sub_acc[ri][5] = r2d_sdot4(av[ri], (int)w1v.y, sub_acc[ri][5]);
                        sub_acc[ri][6] = r2d_sdot4(av[ri], (int)w1v.z, sub_acc[ri][6]);
                        sub_acc[ri][7] = r2d_sdot4(av[ri], (int)w1v.w, sub_acc[ri][7]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                const float act0 = sh_act[buf][g][r_base + 0];
                const float act1 = sh_act[buf][g][r_base + 1];
                const float act2 = sh_act[buf][g][r_base + 2];
                const float act3 = sh_act[buf][g][r_base + 3];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const float sb0 = sh_sb[buf][g][c_base0 + ci];
                    const float sb1 = sh_sb[buf][g][c_base1 + ci];
                    total[0][ci]     = __builtin_fmaf((float)sub_acc[0][ci]     * act0, sb0, total[0][ci]);
                    total[1][ci]     = __builtin_fmaf((float)sub_acc[1][ci]     * act1, sb0, total[1][ci]);
                    total[2][ci]     = __builtin_fmaf((float)sub_acc[2][ci]     * act2, sb0, total[2][ci]);
                    total[3][ci]     = __builtin_fmaf((float)sub_acc[3][ci]     * act3, sb0, total[3][ci]);
                    total[0][ci + 4] = __builtin_fmaf((float)sub_acc[0][ci + 4] * act0, sb1, total[0][ci + 4]);
                    total[1][ci + 4] = __builtin_fmaf((float)sub_acc[1][ci + 4] * act1, sb1, total[1][ci + 4]);
                    total[2][ci + 4] = __builtin_fmaf((float)sub_acc[2][ci + 4] * act2, sb1, total[2][ci + 4]);
                    total[3][ci + 4] = __builtin_fmaf((float)sub_acc[3][ci + 4] * act3, sb1, total[3][ci + 4]);
                }
            }
        }
        if (has_nxt) {
            buf ^= 1;
            store_tile(buf);
            lds_barrier();
        }
    }

    if (m_active) {
        if constexpr (FUSE_RELU2_FP8) {
            const bool q_al4 = ((m.yr & 3) == 0) && (((uintptr_t)y_or_q & 3u) == 0);
            const float inv_lim = (m.inv_limit != 0.f) ? m.inv_limit : __builtin_amdgcn_rcpf(m.limit);
#pragma unroll 1
            for (int ri = 0; ri < 4; ++ri) {
                const int r = rs + r_base + ri;
                if (r >= re) continue;
                const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int cb = (h == 0) ? c_base0 : c_base1;
                    const int gcol0 = n0 + wave_n * 64 + h * 32;
                    if (gcol0 < m.N) {
                        float v[4];
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            const int col = n0 + cb + ci;
                            v[ci] = (a_ok && col < fc)
                                        ? mx_relu2c_bf16_fast(total[ri][h * 4 + ci], m.limit,
                                                              inv_lim, m.relu2_round)
                                        : 0.f;
                        }
                        const float amax = mx_amax8_shfl(
                            fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])));
                        const float sc = (amax > 0.f)
                            ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                            : 1.f;
                        const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : __builtin_amdgcn_rcpf(sc);
                        const uint32_t pk = q8_pack4<false>(v[0], v[1], v[2], v[3], isc);
                        mx_store_u32_e4m3((uint8_t*)y_or_q + (long)r * m.yr + (n0 + cb), pk, q_al4);
                        if (ln == 0) qs[(long)r * m.qsr + (gcol0 >> 5)] = sc;
                    }
                }
            }
        } else {
            uint16_t* y = (uint16_t*)y_or_q;
            const bool y_al8 = ((m.yr & 3) == 0) && (((uintptr_t)y & 7u) == 0) && (m.parts == 1);
            if (y_al8 && n0 + c_base1 + 4 <= fc) {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = rs + r_base + ri;
                    if (r >= re) continue;
                    const bool a_ok = sh_ar[r_base + ri] >= 0;
                    uint16_t* yr = y + (long)r * m.yr;
                    if (a_ok) {
                        uint2 p0, p1;
                        p0.x = (uint32_t)r2d::f32_to_bf16(total[ri][0]) | ((uint32_t)r2d::f32_to_bf16(total[ri][1]) << 16);
                        p0.y = (uint32_t)r2d::f32_to_bf16(total[ri][2]) | ((uint32_t)r2d::f32_to_bf16(total[ri][3]) << 16);
                        p1.x = (uint32_t)r2d::f32_to_bf16(total[ri][4]) | ((uint32_t)r2d::f32_to_bf16(total[ri][5]) << 16);
                        p1.y = (uint32_t)r2d::f32_to_bf16(total[ri][6]) | ((uint32_t)r2d::f32_to_bf16(total[ri][7]) << 16);
                        *(uint2*)(yr + n0 + c_base0) = p0;
                        *(uint2*)(yr + n0 + c_base1) = p1;
                    } else {
                        *(uint2*)(yr + n0 + c_base0) = make_uint2(0u, 0u);
                        *(uint2*)(yr + n0 + c_base1) = make_uint2(0u, 0u);
                    }
                }
            } else {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = rs + r_base + ri;
                    if (r >= re) continue;
                    const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int col0 = n0 + c_base0 + ci;
                        if (col0 < m.N) {
                            const bool cok0 = (col0 % fy) < fc;
                            y[(long)r * m.yr + col0] = (cok0 && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                        }
                        const int col1 = n0 + c_base1 + ci;
                        if (col1 < m.N) {
                            const bool cok1 = (col1 % fy) < fc;
                            y[(long)r * m.yr + col1] = (cok1 && a_ok) ? r2d::f32_to_bf16(total[ri][ci + 4]) : (uint16_t)0;
                        }
                    }
                }
            }
        }
    }
}

/* Wave 10 v9e: BM=32, BN=256, BK=64 prequant INT8 v_dot4c kernel (~20.4 KiB single-buffered LDS
 * -> 3 WGs/CU = 24 waves/CU on gfx1030 vs 2 WGs/CU for v9d BM=64/BN=128). At 35-40 rows/expert
 * (live 4K prefill with prefill-span: 2 or M=2048), BM=32 eliminates ~45% wasted tile-row padding
 * and BN=256 halves A traffic & expert-tile scans. */
template <bool FUSE_RELU2_FP8 = false, bool USE_TILEMAP = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void mx_moe_prefill_idot4_v9e_bm32_bn256_bk64_kernel(
    const uint8_t* __restrict__ a_i8, const float* __restrict__ a_sc, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ y_or_q, float* __restrict__ qs, MxMeta m,
    const int4* __restrict__ d_tiles = nullptr, const int* __restrict__ d_ntiles = nullptr) {
    constexpr int BM = 32;
    constexpr int BM_PAD = BM + 4;
    constexpr int BN = 256;

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[2][8 * BM_PAD];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[2][8 * BN];
    __shared__ float sh_act[2][BM];
    __shared__ float sh_sb[2][BN];
    __shared__ int   sh_ar[BM];
    __shared__ int   sh_expert, sh_rs, sh_re;
    __shared__ int   sh_tile_wt[8];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int bx_g = USE_TILEMAP ? (int)blockIdx.y : (int)blockIdx.x;
    const int n0   = (USE_TILEMAP ? (int)blockIdx.x : (int)blockIdx.y) * BN;
    const int live = max(0, min(off[m.experts], m.T));

    if (!m.no_zero_tail) {
        const int rt0 = bx_g * BM;
        const int rt1 = min(rt0 + BM, m.T);
        if (rt0 < m.T && rt1 > live) {
            const int z0 = max(rt0, live);
            const int n_cols = min(BN, max(0, m.N - n0));
            const int total_z = (rt1 - z0) * n_cols;
            for (int idx = tid; idx < total_z; idx += 256) {
                const int rr = z0 + idx / n_cols;
                const int cc = n0 + idx % n_cols;
                if constexpr (FUSE_RELU2_FP8) {
                    ((uint8_t*)y_or_q)[(long)rr * m.yr + cc] = (uint8_t)0;
                    if ((cc & 31) == 0) qs[(long)rr * m.qsr + (cc >> 5)] = 1.0f;
                } else {
                    ((uint16_t*)y_or_q)[(long)rr * m.yr + cc] = (uint16_t)0;
                }
            }
        }
    }

    int e, rs, re;
    if constexpr (USE_TILEMAP) {
        if (bx_g >= *d_ntiles) return;
        const int4 td = d_tiles[bx_g];
        e = td.x;
        rs = td.y;
        re = td.z;
    } else {
        const int first_live = max(0, min(off[0], live));
        if (live <= first_live) return;

        if (tid == 0) {
            sh_expert = -1;
            sh_rs = 0;
            sh_re = 0;
        }
        int carry = 0;
        const int bx = (int)blockIdx.x;
        for (int base = 0; base < m.experts; base += 256) {
            const int ei = base + tid;
            int es = 0, ee = 0, nt = 0;
            if (ei < m.experts) {
                es = max(0, off[ei]);
                ee = min(off[ei + 1], live);
                const int cnt = ee - es;
                if (cnt > 0) nt = (cnt + BM - 1) / BM;
            }
            const int inc = r2d_moesort::wave_incl_scan_i32(nt, lane);
            if (lane == 31) sh_tile_wt[wave] = inc;
            lds_barrier();
            int below = 0, tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int v = sh_tile_wt[w];
                below += w < wave ? v : 0;
                tot += v;
            }
            if (ei < m.experts && nt > 0) {
                const int tile0 = carry + below + inc - nt;
                if (bx >= tile0 && bx < tile0 + nt) {
                    sh_expert = ei;
                    sh_rs = es + (bx - tile0) * BM;
                    sh_re = min(ee, sh_rs + BM);
                }
            }
            carry += tot;
            if (carry > bx) break;
            lds_barrier();
        }
        lds_barrier();

        e = sh_expert;
        if (e < 0) return;
        rs = sh_rs;
        re = sh_re;
    }
    const int nr = re - rs;

    if (tid < BM) {
        int t = -1;
        if (tid < nr) {
            const int r = rs + tid;
            const int sv = sorted[r];
            if (sv >= 0) {
                const int tt = m.sorted_a ? r : (sv / m.topk);
                if (tt < m.Arows) t = tt;
            }
        }
        sh_ar[tid] = t;
    }

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int ng32 = m.K >> 5;
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    mx_gptr_t wbase = mx_entry_g(cls ? w1 : w0, m.wstep[cls], e >> 1);
    mx_gptr_t sbase = mx_entry_g(cls ? s1 : s0, m.sstep[cls], e >> 1);

    const int w_row = tid;
    const int nw = n0 + w_row;
    const bool cin = nw < m.N;
    const int part = cin ? (nw / fy) : 0, wth = cin ? (nw % fy) : 0;
    const bool cok = cin && (wth < fc);
    const int wn = cok ? (part * fc + wth) : 0;
    mx_gptr_t wptr = wbase + (long)wn * m.wrow[cls];
    mx_gptr_t sptr = sbase + (long)wn * m.srow[cls];

    const int a_row = tid >> 2;
    const int a_sub = tid & 3;
    const int a_grp = a_sub >> 1;
    const int a_h   = a_sub & 1;
    const int a_koff = a_grp * 32 + a_h * 16;
    const int a_k4_base = a_h * 4;

    lds_barrier();
    const int ar_a = (tid < 128) ? sh_ar[a_row] : -1;
    mx_gptr_t ap_a = (ar_a >= 0) ? (mx_gptr_t)(a_i8 + (long)ar_a * m.K + a_koff) : nullptr;
    const float*   sp_a = (tid < 128 && a_h == 0 && ar_a >= 0) ? (a_sc + (long)ar_a * ng32 + a_grp) : nullptr;

    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const bool m_active = (wave_m * 16 < nr);
    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int r_base  = wave_m * 16 + lm * 4;
    const int c_base0 = wave_n * 64 + ln * 4;
    const int c_base1 = c_base0 + 32;

    float total[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) total[ri][ci] = 0.f;

    auto load_all = [&](int kb, uint4& w0v, uint4& w1v, uint16_t& sb01,
                        uint4& av, float& ac) __attribute__((always_inline)) {
        w0v = make_uint4(0u, 0u, 0u, 0u);
        w1v = make_uint4(0u, 0u, 0u, 0u);
        sb01 = 0x7f7fu;
        if (cok) {
            w0v = mx_ld_g_u4(wptr + (kb >> 1));
            w1v = mx_ld_g_u4(wptr + (kb >> 1) + 16);
            sb01 = mx_ld_g_u16(sptr + (kb >> 5));
        }
        av = make_uint4(0u, 0u, 0u, 0u);
        if (ap_a) av = mx_ld_g_u4(ap_a + kb);
        ac = sp_a ? sp_a[kb >> 5] : 0.f;
    };

    uint4 w0_cur, w1_cur, a_cur;
    uint16_t sb01_cur;
    float ac_cur;
    auto store_tile = [&]() __attribute__((always_inline)) {
        const uint8_t s0_cur = (uint8_t)(sb01_cur & 0xffu);
        const uint8_t s1_cur = (uint8_t)(sb01_cur >> 8);
        uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
        mx_e2m1_u32_to_i8x8(w0_cur.x, u0, u1);
        mx_e2m1_u32_to_i8x8(w0_cur.y, u2, u3);
        mx_e2m1_u32_to_i8x8(w0_cur.z, u4, u5);
        mx_e2m1_u32_to_i8x8(w0_cur.w, u6, u7);
        sh_w[0][0 * BN + w_row] = u0;
        sh_w[0][1 * BN + w_row] = u1;
        sh_w[0][2 * BN + w_row] = u2;
        sh_w[0][3 * BN + w_row] = u3;
        sh_w[0][4 * BN + w_row] = u4;
        sh_w[0][5 * BN + w_row] = u5;
        sh_w[0][6 * BN + w_row] = u6;
        sh_w[0][7 * BN + w_row] = u7;
        sh_sb[0][w_row] = cok ? mx_e8m0(s0_cur) : 0.f;

        mx_e2m1_u32_to_i8x8(w1_cur.x, u0, u1);
        mx_e2m1_u32_to_i8x8(w1_cur.y, u2, u3);
        mx_e2m1_u32_to_i8x8(w1_cur.z, u4, u5);
        mx_e2m1_u32_to_i8x8(w1_cur.w, u6, u7);
        sh_w[1][0 * BN + w_row] = u0;
        sh_w[1][1 * BN + w_row] = u1;
        sh_w[1][2 * BN + w_row] = u2;
        sh_w[1][3 * BN + w_row] = u3;
        sh_w[1][4 * BN + w_row] = u4;
        sh_w[1][5 * BN + w_row] = u5;
        sh_w[1][6 * BN + w_row] = u6;
        sh_w[1][7 * BN + w_row] = u7;
        sh_sb[1][w_row] = cok ? mx_e8m0(s1_cur) : 0.f;

        if (tid < 128) {
            sh_a[a_grp][(a_k4_base + 0) * BM_PAD + a_row] = a_cur.x;
            sh_a[a_grp][(a_k4_base + 1) * BM_PAD + a_row] = a_cur.y;
            sh_a[a_grp][(a_k4_base + 2) * BM_PAD + a_row] = a_cur.z;
            sh_a[a_grp][(a_k4_base + 3) * BM_PAD + a_row] = a_cur.w;
            if (a_h == 0) sh_act[a_grp][a_row] = ac_cur;
        }
    };

    load_all(0, w0_cur, w1_cur, sb01_cur, a_cur, ac_cur);
    for (int kb = 0; kb < kc; kb += 64) {
        if (kb > 0) lds_barrier();
        store_tile();
        lds_barrier();
        if (kb + 64 < kc) load_all(kb + 64, w0_cur, w1_cur, sb01_cur, a_cur, ac_cur);

        if (m_active) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                int32_t sub_acc[4][8];
                {
                    const uint4 a4  = *reinterpret_cast<const uint4*>(&sh_a[g][r_base]);
                    const uint4 w0v = *reinterpret_cast<const uint4*>(&sh_w[g][c_base0]);
                    const uint4 w1v = *reinterpret_cast<const uint4*>(&sh_w[g][c_base1]);
                    const int av[4] = {(int)a4.x, (int)a4.y, (int)a4.z, (int)a4.w};
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        sub_acc[ri][0] = r2d_sdot4_3op_zero(av[ri], (int)w0v.x);
                        sub_acc[ri][1] = r2d_sdot4_3op_zero(av[ri], (int)w0v.y);
                        sub_acc[ri][2] = r2d_sdot4_3op_zero(av[ri], (int)w0v.z);
                        sub_acc[ri][3] = r2d_sdot4_3op_zero(av[ri], (int)w0v.w);
                        sub_acc[ri][4] = r2d_sdot4_3op_zero(av[ri], (int)w1v.x);
                        sub_acc[ri][5] = r2d_sdot4_3op_zero(av[ri], (int)w1v.y);
                        sub_acc[ri][6] = r2d_sdot4_3op_zero(av[ri], (int)w1v.z);
                        sub_acc[ri][7] = r2d_sdot4_3op_zero(av[ri], (int)w1v.w);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int k4 = 1; k4 < 8; ++k4) {
                    const uint4 a4  = *reinterpret_cast<const uint4*>(&sh_a[g][k4 * BM_PAD + r_base]);
                    const uint4 w0v = *reinterpret_cast<const uint4*>(&sh_w[g][k4 * BN + c_base0]);
                    const uint4 w1v = *reinterpret_cast<const uint4*>(&sh_w[g][k4 * BN + c_base1]);
                    const int av[4] = {(int)a4.x, (int)a4.y, (int)a4.z, (int)a4.w};
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        sub_acc[ri][0] = r2d_sdot4(av[ri], (int)w0v.x, sub_acc[ri][0]);
                        sub_acc[ri][1] = r2d_sdot4(av[ri], (int)w0v.y, sub_acc[ri][1]);
                        sub_acc[ri][2] = r2d_sdot4(av[ri], (int)w0v.z, sub_acc[ri][2]);
                        sub_acc[ri][3] = r2d_sdot4(av[ri], (int)w0v.w, sub_acc[ri][3]);
                        sub_acc[ri][4] = r2d_sdot4(av[ri], (int)w1v.x, sub_acc[ri][4]);
                        sub_acc[ri][5] = r2d_sdot4(av[ri], (int)w1v.y, sub_acc[ri][5]);
                        sub_acc[ri][6] = r2d_sdot4(av[ri], (int)w1v.z, sub_acc[ri][6]);
                        sub_acc[ri][7] = r2d_sdot4(av[ri], (int)w1v.w, sub_acc[ri][7]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                const float act0 = sh_act[g][r_base + 0];
                const float act1 = sh_act[g][r_base + 1];
                const float act2 = sh_act[g][r_base + 2];
                const float act3 = sh_act[g][r_base + 3];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const float sb0 = sh_sb[g][c_base0 + ci];
                    const float sb1 = sh_sb[g][c_base1 + ci];
                    total[0][ci]     = __builtin_fmaf((float)sub_acc[0][ci]     * act0, sb0, total[0][ci]);
                    total[1][ci]     = __builtin_fmaf((float)sub_acc[1][ci]     * act1, sb0, total[1][ci]);
                    total[2][ci]     = __builtin_fmaf((float)sub_acc[2][ci]     * act2, sb0, total[2][ci]);
                    total[3][ci]     = __builtin_fmaf((float)sub_acc[3][ci]     * act3, sb0, total[3][ci]);
                    total[0][ci + 4] = __builtin_fmaf((float)sub_acc[0][ci + 4] * act0, sb1, total[0][ci + 4]);
                    total[1][ci + 4] = __builtin_fmaf((float)sub_acc[1][ci + 4] * act1, sb1, total[1][ci + 4]);
                    total[2][ci + 4] = __builtin_fmaf((float)sub_acc[2][ci + 4] * act2, sb1, total[2][ci + 4]);
                    total[3][ci + 4] = __builtin_fmaf((float)sub_acc[3][ci + 4] * act3, sb1, total[3][ci + 4]);
                }
            }
        }
    }

    if (m_active) {
        if constexpr (FUSE_RELU2_FP8) {
            const bool q_al4 = ((m.yr & 3) == 0) && (((uintptr_t)y_or_q & 3u) == 0);
            const float inv_lim = (m.inv_limit != 0.f) ? m.inv_limit : __builtin_amdgcn_rcpf(m.limit);
#pragma unroll 1
            for (int ri = 0; ri < 4; ++ri) {
                const int r = rs + r_base + ri;
                if (r >= re) continue;
                const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int cb = (h == 0) ? c_base0 : c_base1;
                    const int gcol0 = n0 + wave_n * 64 + h * 32;
                    if (gcol0 < m.N) {
                        float v[4];
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            const int col = n0 + cb + ci;
                            v[ci] = (a_ok && col < fc)
                                        ? mx_relu2c_bf16_fast(total[ri][h * 4 + ci], m.limit,
                                                              inv_lim, m.relu2_round)
                                        : 0.f;
                        }
                        const float amax = mx_amax8_shfl(
                            fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])));
                        const float sc = (amax > 0.f)
                            ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                            : 1.f;
                        const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : __builtin_amdgcn_rcpf(sc);
                        const uint32_t pk = q8_pack4<false>(v[0], v[1], v[2], v[3], isc);
                        mx_store_u32_e4m3((uint8_t*)y_or_q + (long)r * m.yr + (n0 + cb), pk, q_al4);
                        if (ln == 0) qs[(long)r * m.qsr + (gcol0 >> 5)] = sc;
                    }
                }
            }
        } else {
            uint16_t* y = (uint16_t*)y_or_q;
            const bool y_al8 = ((m.yr & 3) == 0) && (((uintptr_t)y & 7u) == 0) && (m.parts == 1);
            if (y_al8 && n0 + c_base1 + 4 <= fc) {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = rs + r_base + ri;
                    if (r >= re) continue;
                    const bool a_ok = sh_ar[r_base + ri] >= 0;
                    uint16_t* yr = y + (long)r * m.yr;
                    if (a_ok) {
                        uint2 p0, p1;
                        p0.x = (uint32_t)r2d::f32_to_bf16(total[ri][0]) | ((uint32_t)r2d::f32_to_bf16(total[ri][1]) << 16);
                        p0.y = (uint32_t)r2d::f32_to_bf16(total[ri][2]) | ((uint32_t)r2d::f32_to_bf16(total[ri][3]) << 16);
                        p1.x = (uint32_t)r2d::f32_to_bf16(total[ri][4]) | ((uint32_t)r2d::f32_to_bf16(total[ri][5]) << 16);
                        p1.y = (uint32_t)r2d::f32_to_bf16(total[ri][6]) | ((uint32_t)r2d::f32_to_bf16(total[ri][7]) << 16);
                        *(uint2*)(yr + n0 + c_base0) = p0;
                        *(uint2*)(yr + n0 + c_base1) = p1;
                    } else {
                        *(uint2*)(yr + n0 + c_base0) = make_uint2(0u, 0u);
                        *(uint2*)(yr + n0 + c_base1) = make_uint2(0u, 0u);
                    }
                }
            } else {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = rs + r_base + ri;
                    if (r >= re) continue;
                    const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int col0 = n0 + c_base0 + ci;
                        if (col0 < m.N) {
                            const bool cok0 = (col0 % fy) < fc;
                            y[(long)r * m.yr + col0] = (cok0 && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                        }
                        const int col1 = n0 + c_base1 + ci;
                        if (col1 < m.N) {
                            const bool cok1 = (col1 % fy) < fc;
                            y[(long)r * m.yr + col1] = (cok1 && a_ok) ? r2d::f32_to_bf16(total[ri][ci + 4]) : (uint16_t)0;
                        }
                    }
                }
            }
        }
    }
}

/* Wave 5 v9f: BM=64, BN=256, BK=64 prequant INT8 v_dot4c kernel (~22.8 KiB single-buffered LDS,
 * 8x8 thread tile, 1 WG/CU -> halves W unpacking vs v9e on heavy experts at large prefill chunks
 * while doubling A/W reuse vs v9d). */
template <bool FUSE_RELU2_FP8 = false, bool USE_TILEMAP = false>
__global__ __launch_bounds__(256)
void mx_moe_prefill_idot4_v9f_bm64_bn256_bk64_kernel(
    const uint8_t* __restrict__ a_i8, const float* __restrict__ a_sc, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ y_or_q, float* __restrict__ qs, MxMeta m,
    const int4* __restrict__ d_tiles = nullptr, const int* __restrict__ d_ntiles = nullptr) {
    constexpr int BM = 64;
    constexpr int BN = 256;

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[2][2][8 * BM];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[2][2][8 * BN];
    __shared__ float sh_act[2][2][BM];
    __shared__ float sh_sb[2][2][BN];
    __shared__ int   sh_ar[BM];
    __shared__ int   sh_expert, sh_rs, sh_re;
    __shared__ int   sh_tile_wt[8];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int bx_g = USE_TILEMAP ? (int)blockIdx.y : (int)blockIdx.x;
    const int n0   = (USE_TILEMAP ? (int)blockIdx.x : (int)blockIdx.y) * BN;
    const int live = max(0, min(off[m.experts], m.T));

    if (!m.no_zero_tail) {
        const int rt0 = bx_g * BM;
        const int rt1 = min(rt0 + BM, m.T);
        if (rt0 < m.T && rt1 > live) {
            const int z0 = max(rt0, live);
            const int n_cols = min(BN, max(0, m.N - n0));
            const int total_z = (rt1 - z0) * n_cols;
            for (int idx = tid; idx < total_z; idx += 256) {
                const int rr = z0 + idx / n_cols;
                const int cc = n0 + idx % n_cols;
                if constexpr (FUSE_RELU2_FP8) {
                    ((uint8_t*)y_or_q)[(long)rr * m.yr + cc] = (uint8_t)0;
                    if ((cc & 31) == 0) qs[(long)rr * m.qsr + (cc >> 5)] = 1.0f;
                } else {
                    ((uint16_t*)y_or_q)[(long)rr * m.yr + cc] = (uint16_t)0;
                }
            }
        }
    }

    int e, rs, re;
    if constexpr (USE_TILEMAP) {
        if (bx_g >= *d_ntiles) return;
        const int4 td = d_tiles[bx_g];
        e = td.x;
        rs = td.y;
        re = td.z;
    } else {
        const int first_live = max(0, min(off[0], live));
        if (live <= first_live) return;

        if (tid == 0) {
            sh_expert = -1;
            sh_rs = 0;
            sh_re = 0;
        }
        int carry = 0;
        const int bx = (int)blockIdx.x;
        for (int base = 0; base < m.experts; base += 256) {
            const int ei = base + tid;
            int es = 0, ee = 0, nt = 0;
            if (ei < m.experts) {
                es = max(0, off[ei]);
                ee = min(off[ei + 1], live);
                const int cnt = ee - es;
                if (cnt > 0) nt = (cnt + BM - 1) / BM;
            }
            const int inc = r2d_moesort::wave_incl_scan_i32(nt, lane);
            if (lane == 31) sh_tile_wt[wave] = inc;
            lds_barrier();
            int below = 0, tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int v = sh_tile_wt[w];
                below += w < wave ? v : 0;
                tot += v;
            }
            if (ei < m.experts && nt > 0) {
                const int tile0 = carry + below + inc - nt;
                if (bx >= tile0 && bx < tile0 + nt) {
                    sh_expert = ei;
                    sh_rs = es + (bx - tile0) * BM;
                    sh_re = min(ee, sh_rs + BM);
                }
            }
            carry += tot;
            if (carry > bx) break;
            lds_barrier();
        }
        lds_barrier();

        e = sh_expert;
        if (e < 0) return;
        rs = sh_rs;
        re = sh_re;
    }
    const int nr = re - rs;

    if (tid < BM) {
        int t = -1;
        if (tid < nr) {
            const int r = rs + tid;
            const int sv = sorted[r];
            if (sv >= 0) {
                const int tt = m.sorted_a ? r : (sv / m.topk);
                if (tt < m.Arows) t = tt;
            }
        }
        sh_ar[tid] = t;
    }

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int ng32 = m.K >> 5;
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    mx_gptr_t wbase = mx_entry_g(cls ? w1 : w0, m.wstep[cls], e >> 1);
    mx_gptr_t sbase = mx_entry_g(cls ? s1 : s0, m.sstep[cls], e >> 1);

    const int w_row = tid;
    const int nw = n0 + w_row;
    const bool cin = nw < m.N;
    const int part = cin ? (nw / fy) : 0, wth = cin ? (nw % fy) : 0;
    const bool cok = cin && (wth < fc);
    const int wn = cok ? (part * fc + wth) : 0;
    mx_gptr_t wptr = wbase + (long)wn * m.wrow[cls];
    mx_gptr_t sptr = sbase + (long)wn * m.srow[cls];

    const int a_row = tid >> 2;
    const int a_sub = tid & 3;
    const int a_grp = a_sub >> 1;
    const int a_h   = a_sub & 1;
    const int a_koff = a_grp * 32 + a_h * 16;
    const int a_k4_base = a_h * 4;

    lds_barrier();
    const int ar_a = sh_ar[a_row];
    mx_gptr_t ap_a = (ar_a >= 0) ? (mx_gptr_t)(a_i8 + (long)ar_a * m.K + a_koff) : nullptr;
    const float*   sp_a = (a_h == 0 && ar_a >= 0) ? (a_sc + (long)ar_a * ng32 + a_grp) : nullptr;

    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const bool m_active = (wave_m * 32 < nr);
    const bool m_hi_active = (wave_m * 32 + 16 < nr);
    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int r_base0 = wave_m * 32 + lm * 4;
    const int r_base1 = r_base0 + 16;
    const int c_base0 = wave_n * 64 + ln * 4;
    const int c_base1 = c_base0 + 32;

    float total[8][8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri)
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) total[ri][ci] = 0.f;

    auto load_all = [&](int kb, uint4& w0v, uint4& w1v, uint16_t& sb01,
                        uint4& av, float& ac) __attribute__((always_inline)) {
        w0v = make_uint4(0u, 0u, 0u, 0u);
        w1v = make_uint4(0u, 0u, 0u, 0u);
        sb01 = 0x7f7fu;
        if (cok) {
            w0v = mx_ld_g_u4(wptr + (kb >> 1));
            w1v = mx_ld_g_u4(wptr + (kb >> 1) + 16);
            sb01 = mx_ld_g_u16(sptr + (kb >> 5));
        }
        av = make_uint4(0u, 0u, 0u, 0u);
        if (ap_a) av = mx_ld_g_u4(ap_a + kb);
        ac = sp_a ? sp_a[kb >> 5] : 0.f;
    };

    uint4 w0_cur, w1_cur, a_cur;
    uint16_t sb01_cur;
    float ac_cur;
    auto store_tile = [&](int buf) __attribute__((always_inline)) {
        const uint8_t s0_cur = (uint8_t)(sb01_cur & 0xffu);
        const uint8_t s1_cur = (uint8_t)(sb01_cur >> 8);
        uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
        mx_e2m1_u32_to_i8x8(w0_cur.x, u0, u1);
        mx_e2m1_u32_to_i8x8(w0_cur.y, u2, u3);
        mx_e2m1_u32_to_i8x8(w0_cur.z, u4, u5);
        mx_e2m1_u32_to_i8x8(w0_cur.w, u6, u7);
        sh_w[buf][0][0 * BN + w_row] = u0;
        sh_w[buf][0][1 * BN + w_row] = u1;
        sh_w[buf][0][2 * BN + w_row] = u2;
        sh_w[buf][0][3 * BN + w_row] = u3;
        sh_w[buf][0][4 * BN + w_row] = u4;
        sh_w[buf][0][5 * BN + w_row] = u5;
        sh_w[buf][0][6 * BN + w_row] = u6;
        sh_w[buf][0][7 * BN + w_row] = u7;
        sh_sb[buf][0][w_row] = cok ? mx_e8m0(s0_cur) : 0.f;

        mx_e2m1_u32_to_i8x8(w1_cur.x, u0, u1);
        mx_e2m1_u32_to_i8x8(w1_cur.y, u2, u3);
        mx_e2m1_u32_to_i8x8(w1_cur.z, u4, u5);
        mx_e2m1_u32_to_i8x8(w1_cur.w, u6, u7);
        sh_w[buf][1][0 * BN + w_row] = u0;
        sh_w[buf][1][1 * BN + w_row] = u1;
        sh_w[buf][1][2 * BN + w_row] = u2;
        sh_w[buf][1][3 * BN + w_row] = u3;
        sh_w[buf][1][4 * BN + w_row] = u4;
        sh_w[buf][1][5 * BN + w_row] = u5;
        sh_w[buf][1][6 * BN + w_row] = u6;
        sh_w[buf][1][7 * BN + w_row] = u7;
        sh_sb[buf][1][w_row] = cok ? mx_e8m0(s1_cur) : 0.f;

        sh_a[buf][a_grp][(a_k4_base + 0) * BM + a_row] = a_cur.x;
        sh_a[buf][a_grp][(a_k4_base + 1) * BM + a_row] = a_cur.y;
        sh_a[buf][a_grp][(a_k4_base + 2) * BM + a_row] = a_cur.z;
        sh_a[buf][a_grp][(a_k4_base + 3) * BM + a_row] = a_cur.w;
        if (a_h == 0) sh_act[buf][a_grp][a_row] = ac_cur;
    };

    load_all(0, w0_cur, w1_cur, sb01_cur, a_cur, ac_cur);
    store_tile(0);
    lds_barrier();
    int buf = 0;
    for (int kb = 0; kb < kc; kb += 64) {
        const bool has_nxt = (kb + 64 < kc);
        if (has_nxt) load_all(kb + 64, w0_cur, w1_cur, sb01_cur, a_cur, ac_cur);

        if (m_active) {
            if (m_hi_active) {
                uint4 a4_0_cur = *reinterpret_cast<const uint4*>(&sh_a[buf][0][r_base0]);
                uint4 a4_1_cur = *reinterpret_cast<const uint4*>(&sh_a[buf][0][r_base1]);
                uint4 w0v_cur  = *reinterpret_cast<const uint4*>(&sh_w[buf][0][c_base0]);
                uint4 w1v_cur  = *reinterpret_cast<const uint4*>(&sh_w[buf][0][c_base1]);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    int32_t sub_acc[8][8];
                    uint4 a4_0_g1, a4_1_g1, w0v_g1, w1v_g1;
                    float act[8], sb0_v[4], sb1_v[4];
#pragma unroll
                    for (int k4 = 0; k4 < 8; ++k4) {
                        uint4 a4_0_nxt, a4_1_nxt, w0v_nxt, w1v_nxt;
                        if (k4 + 1 < 8) {
                            a4_0_nxt = *reinterpret_cast<const uint4*>(&sh_a[buf][g][(k4 + 1) * BM + r_base0]);
                            a4_1_nxt = *reinterpret_cast<const uint4*>(&sh_a[buf][g][(k4 + 1) * BM + r_base1]);
                            w0v_nxt  = *reinterpret_cast<const uint4*>(&sh_w[buf][g][(k4 + 1) * BN + c_base0]);
                            w1v_nxt  = *reinterpret_cast<const uint4*>(&sh_w[buf][g][(k4 + 1) * BN + c_base1]);
                        } else {
#pragma unroll
                            for (int ri = 0; ri < 4; ++ri) {
                                act[ri]     = sh_act[buf][g][r_base0 + ri];
                                act[ri + 4] = sh_act[buf][g][r_base1 + ri];
                            }
#pragma unroll
                            for (int ci = 0; ci < 4; ++ci) {
                                sb0_v[ci] = sh_sb[buf][g][c_base0 + ci];
                                sb1_v[ci] = sh_sb[buf][g][c_base1 + ci];
                            }
                            if (g == 0) {
                                a4_0_g1 = *reinterpret_cast<const uint4*>(&sh_a[buf][1][r_base0]);
                                a4_1_g1 = *reinterpret_cast<const uint4*>(&sh_a[buf][1][r_base1]);
                                w0v_g1  = *reinterpret_cast<const uint4*>(&sh_w[buf][1][c_base0]);
                                w1v_g1  = *reinterpret_cast<const uint4*>(&sh_w[buf][1][c_base1]);
                            }
                        }
                        const int av[8] = {(int)a4_0_cur.x, (int)a4_0_cur.y, (int)a4_0_cur.z, (int)a4_0_cur.w,
                                           (int)a4_1_cur.x, (int)a4_1_cur.y, (int)a4_1_cur.z, (int)a4_1_cur.w};
                        if (k4 == 0) {
#pragma unroll
                            for (int ri = 0; ri < 8; ++ri) {
                                sub_acc[ri][0] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.x);
                                sub_acc[ri][1] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.y);
                                sub_acc[ri][2] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.z);
                                sub_acc[ri][3] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.w);
                                sub_acc[ri][4] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.x);
                                sub_acc[ri][5] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.y);
                                sub_acc[ri][6] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.z);
                                sub_acc[ri][7] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.w);
                            }
                        } else {
#pragma unroll
                            for (int ri = 0; ri < 8; ++ri) {
                                sub_acc[ri][0] = r2d_sdot4(av[ri], (int)w0v_cur.x, sub_acc[ri][0]);
                                sub_acc[ri][1] = r2d_sdot4(av[ri], (int)w0v_cur.y, sub_acc[ri][1]);
                                sub_acc[ri][2] = r2d_sdot4(av[ri], (int)w0v_cur.z, sub_acc[ri][2]);
                                sub_acc[ri][3] = r2d_sdot4(av[ri], (int)w0v_cur.w, sub_acc[ri][3]);
                                sub_acc[ri][4] = r2d_sdot4(av[ri], (int)w1v_cur.x, sub_acc[ri][4]);
                                sub_acc[ri][5] = r2d_sdot4(av[ri], (int)w1v_cur.y, sub_acc[ri][5]);
                                sub_acc[ri][6] = r2d_sdot4(av[ri], (int)w1v_cur.z, sub_acc[ri][6]);
                                sub_acc[ri][7] = r2d_sdot4(av[ri], (int)w1v_cur.w, sub_acc[ri][7]);
                            }
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        if (k4 + 1 < 8) {
                            a4_0_cur = a4_0_nxt;
                            a4_1_cur = a4_1_nxt;
                            w0v_cur  = w0v_nxt;
                            w1v_cur  = w1v_nxt;
                        }
                    }
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const float sb0 = sb0_v[ci];
                        const float sb1 = sb1_v[ci];
#pragma unroll
                        for (int ri = 0; ri < 8; ++ri) {
                            total[ri][ci]     = __builtin_fmaf((float)sub_acc[ri][ci]     * act[ri], sb0, total[ri][ci]);
                            total[ri][ci + 4] = __builtin_fmaf((float)sub_acc[ri][ci + 4] * act[ri], sb1, total[ri][ci + 4]);
                        }
                    }
                    if (g == 0) {
                        a4_0_cur = a4_0_g1;
                        a4_1_cur = a4_1_g1;
                        w0v_cur  = w0v_g1;
                        w1v_cur  = w1v_g1;
                    }
                }
            } else {
                uint4 a4_0_cur = *reinterpret_cast<const uint4*>(&sh_a[buf][0][r_base0]);
                uint4 w0v_cur  = *reinterpret_cast<const uint4*>(&sh_w[buf][0][c_base0]);
                uint4 w1v_cur  = *reinterpret_cast<const uint4*>(&sh_w[buf][0][c_base1]);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    int32_t sub_acc[4][8];
                    uint4 a4_0_g1, w0v_g1, w1v_g1;
                    float act[4], sb0_v[4], sb1_v[4];
#pragma unroll
                    for (int k4 = 0; k4 < 8; ++k4) {
                        uint4 a4_0_nxt, w0v_nxt, w1v_nxt;
                        if (k4 + 1 < 8) {
                            a4_0_nxt = *reinterpret_cast<const uint4*>(&sh_a[buf][g][(k4 + 1) * BM + r_base0]);
                            w0v_nxt  = *reinterpret_cast<const uint4*>(&sh_w[buf][g][(k4 + 1) * BN + c_base0]);
                            w1v_nxt  = *reinterpret_cast<const uint4*>(&sh_w[buf][g][(k4 + 1) * BN + c_base1]);
                        } else {
#pragma unroll
                            for (int ri = 0; ri < 4; ++ri) act[ri] = sh_act[buf][g][r_base0 + ri];
#pragma unroll
                            for (int ci = 0; ci < 4; ++ci) {
                                sb0_v[ci] = sh_sb[buf][g][c_base0 + ci];
                                sb1_v[ci] = sh_sb[buf][g][c_base1 + ci];
                            }
                            if (g == 0) {
                                a4_0_g1 = *reinterpret_cast<const uint4*>(&sh_a[buf][1][r_base0]);
                                w0v_g1  = *reinterpret_cast<const uint4*>(&sh_w[buf][1][c_base0]);
                                w1v_g1  = *reinterpret_cast<const uint4*>(&sh_w[buf][1][c_base1]);
                            }
                        }
                        const int av[4] = {(int)a4_0_cur.x, (int)a4_0_cur.y, (int)a4_0_cur.z, (int)a4_0_cur.w};
                        if (k4 == 0) {
#pragma unroll
                            for (int ri = 0; ri < 4; ++ri) {
                                sub_acc[ri][0] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.x);
                                sub_acc[ri][1] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.y);
                                sub_acc[ri][2] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.z);
                                sub_acc[ri][3] = r2d_sdot4_3op_zero(av[ri], (int)w0v_cur.w);
                                sub_acc[ri][4] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.x);
                                sub_acc[ri][5] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.y);
                                sub_acc[ri][6] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.z);
                                sub_acc[ri][7] = r2d_sdot4_3op_zero(av[ri], (int)w1v_cur.w);
                            }
                        } else {
#pragma unroll
                            for (int ri = 0; ri < 4; ++ri) {
                                sub_acc[ri][0] = r2d_sdot4(av[ri], (int)w0v_cur.x, sub_acc[ri][0]);
                                sub_acc[ri][1] = r2d_sdot4(av[ri], (int)w0v_cur.y, sub_acc[ri][1]);
                                sub_acc[ri][2] = r2d_sdot4(av[ri], (int)w0v_cur.z, sub_acc[ri][2]);
                                sub_acc[ri][3] = r2d_sdot4(av[ri], (int)w0v_cur.w, sub_acc[ri][3]);
                                sub_acc[ri][4] = r2d_sdot4(av[ri], (int)w1v_cur.x, sub_acc[ri][4]);
                                sub_acc[ri][5] = r2d_sdot4(av[ri], (int)w1v_cur.y, sub_acc[ri][5]);
                                sub_acc[ri][6] = r2d_sdot4(av[ri], (int)w1v_cur.z, sub_acc[ri][6]);
                                sub_acc[ri][7] = r2d_sdot4(av[ri], (int)w1v_cur.w, sub_acc[ri][7]);
                            }
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        if (k4 + 1 < 8) {
                            a4_0_cur = a4_0_nxt;
                            w0v_cur  = w0v_nxt;
                            w1v_cur  = w1v_nxt;
                        }
                    }
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const float sb0 = sb0_v[ci];
                        const float sb1 = sb1_v[ci];
#pragma unroll
                        for (int ri = 0; ri < 4; ++ri) {
                            total[ri][ci]     = __builtin_fmaf((float)sub_acc[ri][ci]     * act[ri], sb0, total[ri][ci]);
                            total[ri][ci + 4] = __builtin_fmaf((float)sub_acc[ri][ci + 4] * act[ri], sb1, total[ri][ci + 4]);
                        }
                    }
                    if (g == 0) {
                        a4_0_cur = a4_0_g1;
                        w0v_cur  = w0v_g1;
                        w1v_cur  = w1v_g1;
                    }
                }
            }
        }
        if (has_nxt) {
            store_tile(buf ^ 1);
            lds_barrier();
            buf ^= 1;
        }
    }

    if (m_active) {
        if constexpr (FUSE_RELU2_FP8) {
            const bool q_al4 = ((m.yr & 3) == 0) && (((uintptr_t)y_or_q & 3u) == 0);
            const float inv_lim = (m.inv_limit != 0.f) ? m.inv_limit : __builtin_amdgcn_rcpf(m.limit);
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r_loc = (ri < 4) ? (r_base0 + ri) : (r_base1 + (ri - 4));
                const int r = rs + r_loc;
                if (r >= re) continue;
                const bool a_ok = sh_ar[r_loc] >= 0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int cb = (h == 0) ? c_base0 : c_base1;
                    const int gcol0 = n0 + wave_n * 64 + h * 32;
                    if (gcol0 < m.N) {
                        float v[4];
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            const int col = n0 + cb + ci;
                            v[ci] = (a_ok && col < fc)
                                        ? mx_relu2c_bf16_fast(total[ri][h * 4 + ci], m.limit,
                                                              inv_lim, m.relu2_round)
                                        : 0.f;
                        }
                        const float amax = mx_amax8_shfl(
                            fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])));
                        const float sc = (amax > 0.f)
                            ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                            : 1.f;
                        const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : __builtin_amdgcn_rcpf(sc);
                        const uint32_t pk = q8_pack4<false>(v[0], v[1], v[2], v[3], isc);
                        mx_store_u32_e4m3((uint8_t*)y_or_q + (long)r * m.yr + (n0 + cb), pk, q_al4);
                        if (ln == 0) qs[(long)r * m.qsr + (gcol0 >> 5)] = sc;
                    }
                }
            }
        } else {
            uint16_t* y = (uint16_t*)y_or_q;
            const bool y_al8 = ((m.yr & 3) == 0) && (((uintptr_t)y & 7u) == 0) && (m.parts == 1);
            if (y_al8 && n0 + c_base1 + 4 <= fc) {
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri == 4 && !m_hi_active) break;
                    const int r_loc = (ri < 4) ? (r_base0 + ri) : (r_base1 + (ri - 4));
                    const int r = rs + r_loc;
                    if (r >= re) continue;
                    const bool a_ok = sh_ar[r_loc] >= 0;
                    uint16_t* yr = y + (long)r * m.yr;
                    if (a_ok) {
                        uint2 p0, p1;
                        p0.x = (uint32_t)r2d::f32_to_bf16(total[ri][0]) | ((uint32_t)r2d::f32_to_bf16(total[ri][1]) << 16);
                        p0.y = (uint32_t)r2d::f32_to_bf16(total[ri][2]) | ((uint32_t)r2d::f32_to_bf16(total[ri][3]) << 16);
                        p1.x = (uint32_t)r2d::f32_to_bf16(total[ri][4]) | ((uint32_t)r2d::f32_to_bf16(total[ri][5]) << 16);
                        p1.y = (uint32_t)r2d::f32_to_bf16(total[ri][6]) | ((uint32_t)r2d::f32_to_bf16(total[ri][7]) << 16);
                        *(uint2*)(yr + n0 + c_base0) = p0;
                        *(uint2*)(yr + n0 + c_base1) = p1;
                    } else {
                        *(uint2*)(yr + n0 + c_base0) = make_uint2(0u, 0u);
                        *(uint2*)(yr + n0 + c_base1) = make_uint2(0u, 0u);
                    }
                }
            } else {
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri == 4 && !m_hi_active) break;
                    const int r_loc = (ri < 4) ? (r_base0 + ri) : (r_base1 + (ri - 4));
                    const int r = rs + r_loc;
                    if (r >= re) continue;
                    const bool a_ok = sh_ar[r_loc] >= 0;
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) {
                        const int col0 = n0 + c_base0 + ci;
                        if (col0 < m.N) {
                            const bool cok0 = (col0 % fy) < fc;
                            y[(long)r * m.yr + col0] = (cok0 && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                        }
                        const int col1 = n0 + c_base1 + ci;
                        if (col1 < m.N) {
                            const bool cok1 = (col1 % fy) < fc;
                            y[(long)r * m.yr + col1] = (cok1 && a_ok) ? r2d::f32_to_bf16(total[ri][ci + 4]) : (uint16_t)0;
                        }
                    }
                }
            }
        }
    }
}

/* Wave 9 v7: BM=32, BN=256, BK=32 (single 32-K group -> ~19.8 KiB LDS -> 3 WGs/WGP on gfx1030!),
 * 256 threads (8 waves/WG, 2x4 wave / 4x8 thread layout), 512B sh_e4m3_h LUT,
 * coalesced uint4 W loads + r2d_mx_frag8_f16 (zero __shfl), overlapped global prefetch. */
template <int AG>
__global__ __launch_bounds__(256)
void mx_moe_prefill_fdot2_v7_bn256_bk32_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int BM = 32;
    constexpr int BN = 256;

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[16 * BM];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[16 * BN];
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ float sh_act[BM];
    __shared__ float sh_sb[BN];
    __shared__ int   sh_ar[BM];
    __shared__ int   sh_expert, sh_rs, sh_re;

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n0   = (int)blockIdx.y * BN;
    const int live = max(0, min(off[m.experts], m.T));
    sh_e4m3_h[tid] = mx_e4m3_to_f16((uint32_t)tid);

    if (!m.no_zero_tail) {
        const int rt0 = (int)blockIdx.x * BM;
        const int rt1 = min(rt0 + BM, m.T);
        if (rt0 < m.T && rt1 > live) {
            const int z0 = max(rt0, live);
            const int n_cols = min(BN, max(0, m.N - n0));
            const int total_z = (rt1 - z0) * n_cols;
            for (int idx = tid; idx < total_z; idx += 256) {
                const int rr = z0 + idx / n_cols;
                const int cc = n0 + idx % n_cols;
                y[(long)rr * m.yr + cc] = (uint16_t)0;
            }
        }
    }

    const int first_live = max(0, min(off[0], live));
    if (live <= first_live) return;

    if (tid < 32) {
        int found_e = -1, found_rs = 0, found_re = 0;
        int base_tile = 0;
        const int bx = (int)blockIdx.x;
        for (int eb = 0; eb < m.experts; eb += 32) {
            const int ei = eb + lane;
            int nt = 0, es = 0, ee = 0;
            if (ei < m.experts) {
                es = max(0, off[ei]);
                ee = min(off[ei + 1], live);
                const int cnt = ee - es;
                if (cnt > 0) nt = (cnt + BM - 1) / BM;
            }
            int inc = nt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up(inc, d, 32);
                if (lane >= d) inc += up;
            }
            const int start = base_tile + inc - nt;
            const int end_t = base_tile + inc;
            if (nt > 0 && bx >= start && bx < end_t) {
                found_e  = ei;
                found_rs = es + (bx - start) * BM;
                found_re = min(ee, found_rs + BM);
            }
            base_tile += __shfl(inc, 31, 32);
            if (__any(found_e >= 0) || base_tile > bx) break;
        }
        const bool any_hit = __any(found_e >= 0);
        if (found_e >= 0) {
            sh_expert = found_e;
            sh_rs     = found_rs;
            sh_re     = found_re;
        } else if (!any_hit && lane == 0) {
            sh_expert = -1;
        }
    }
    lds_barrier();

    const int e = sh_expert;
    if (e < 0) return;
    const int rs = sh_rs;
    const int re = sh_re;
    const int nr = re - rs;

    if (tid < BM) {
        int t = -1;
        if (tid < nr) {
            const int r = rs + tid;
            const int sv = sorted[r];
            if (sv >= 0) {
                const int tt = m.sorted_a ? r : (sv / m.topk);
                if (tt < m.Arows) t = tt;
            }
        }
        sh_ar[tid] = t;
    }

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    /* W loader: 256 threads load W[256][32] (1 row/thread x 1 uint4 = 16 B). */
    const int w_row = tid;
    const int nw = n0 + w_row;
    const bool cin = nw < m.N;
    const int part = cin ? (nw / fy) : 0, wth = cin ? (nw % fy) : 0;
    const bool cok = cin && (wth < fc);
    const int wn = cok ? (part * fc + wth) : 0;
    const uint8_t* wptr = wbase + (long)wn * m.wrow[cls];
    const uint8_t* sptr = sbase + (long)wn * m.srow[cls];

    /* A loader: BM=32, BK=32 -> 1 uint32_t/thread (a_row=tid>>3, a_sub=tid&7, 32 B/row). */
    const int a_row = tid >> 3;
    const int a_sub = tid & 7;
    const int a_koff = a_sub * 4;
    const int a_k2_base = a_sub * 2;

    lds_barrier();
    const int ar_a = sh_ar[a_row];
    const uint8_t* ap_a = (ar_a >= 0) ? (aq + (long)ar_a * m.ar + a_koff) : nullptr;
    const int ar_t = (tid < BM) ? sh_ar[tid] : -1;

    /* Compute layout: 2x4 waves -> 4x8 thread tile (32x256 output tile). */
    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const bool m_active = (wave_m == 0) || (nr > 16);
    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int r_base  = wave_m * 16 + lm * 4;
    const int c_base0 = wave_n * 64 + ln * 4;
    const int c_base1 = c_base0 + 32;

    float total[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) total[ri][ci] = 0.f;

    auto load_all = [&](int kb, uint4& wv, uint8_t& sb, uint32_t& av, float& ac) {
        wv = make_uint4(0u, 0u, 0u, 0u);
        sb = 0x7fu;
        if (cok) { __builtin_memcpy(&wv, wptr + (kb >> 1), 16); sb = sptr[kb >> 5]; }
        av = 0u;
        if (ap_a) __builtin_memcpy(&av, ap_a + kb, 4);
        ac = 0.f;
        if (tid < BM && ar_t >= 0)
            ac = as[(long)ar_t * m.asr + ((AG == 32) ? (kb >> 5) : (kb >> 7))];
    };

    uint4 w_cur;
    uint8_t s_cur;
    uint32_t a_cur;
    float ac_cur;
    load_all(0, w_cur, s_cur, a_cur, ac_cur);

    for (int kb = 0; kb < kc; kb += 32) {
        uint32_t wh[4];
        r2d_mx_frag8_f16(w_cur.x, wh);
        sh_w[0 * BN + w_row] = wh[0]; sh_w[1 * BN + w_row] = wh[1];
        sh_w[2 * BN + w_row] = wh[2]; sh_w[3 * BN + w_row] = wh[3];
        r2d_mx_frag8_f16(w_cur.y, wh);
        sh_w[4 * BN + w_row] = wh[0]; sh_w[5 * BN + w_row] = wh[1];
        sh_w[6 * BN + w_row] = wh[2]; sh_w[7 * BN + w_row] = wh[3];
        r2d_mx_frag8_f16(w_cur.z, wh);
        sh_w[8 * BN + w_row] = wh[0]; sh_w[9 * BN + w_row] = wh[1];
        sh_w[10 * BN + w_row] = wh[2]; sh_w[11 * BN + w_row] = wh[3];
        r2d_mx_frag8_f16(w_cur.w, wh);
        sh_w[12 * BN + w_row] = wh[0]; sh_w[13 * BN + w_row] = wh[1];
        sh_w[14 * BN + w_row] = wh[2]; sh_w[15 * BN + w_row] = wh[3];
        sh_sb[w_row] = cok ? mx_e8m0(s_cur) : 0.f;
        sh_a[(a_k2_base + 0) * BM + a_row] = mx_lut_pair(sh_e4m3_h, a_cur & 255u, (a_cur >> 8) & 255u);
        sh_a[(a_k2_base + 1) * BM + a_row] = mx_lut_pair(sh_e4m3_h, (a_cur >> 16) & 255u, a_cur >> 24);
        if (tid < BM) sh_act[tid] = ac_cur;
        lds_barrier();

        const bool has_nxt = (kb + 32 < kc);
        if (has_nxt) load_all(kb + 32, w_cur, s_cur, a_cur, ac_cur);

        if (m_active) {
            float sub_acc[4][8];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                for (int ci = 0; ci < 8; ++ci) sub_acc[ri][ci] = 0.f;
#pragma unroll 4
            for (int k2 = 0; k2 < 16; ++k2) {
                const uint4 a4  = *reinterpret_cast<const uint4*>(&sh_a[k2 * BM + r_base]);
                const uint4 w0v = *reinterpret_cast<const uint4*>(&sh_w[k2 * BN + c_base0]);
                const uint4 w1v = *reinterpret_cast<const uint4*>(&sh_w[k2 * BN + c_base1]);
                sub_acc[0][0] = mx_fdot2(sub_acc[0][0], a4.x, w0v.x);
                sub_acc[0][1] = mx_fdot2(sub_acc[0][1], a4.x, w0v.y);
                sub_acc[0][2] = mx_fdot2(sub_acc[0][2], a4.x, w0v.z);
                sub_acc[0][3] = mx_fdot2(sub_acc[0][3], a4.x, w0v.w);
                sub_acc[0][4] = mx_fdot2(sub_acc[0][4], a4.x, w1v.x);
                sub_acc[0][5] = mx_fdot2(sub_acc[0][5], a4.x, w1v.y);
                sub_acc[0][6] = mx_fdot2(sub_acc[0][6], a4.x, w1v.z);
                sub_acc[0][7] = mx_fdot2(sub_acc[0][7], a4.x, w1v.w);

                sub_acc[1][0] = mx_fdot2(sub_acc[1][0], a4.y, w0v.x);
                sub_acc[1][1] = mx_fdot2(sub_acc[1][1], a4.y, w0v.y);
                sub_acc[1][2] = mx_fdot2(sub_acc[1][2], a4.y, w0v.z);
                sub_acc[1][3] = mx_fdot2(sub_acc[1][3], a4.y, w0v.w);
                sub_acc[1][4] = mx_fdot2(sub_acc[1][4], a4.y, w1v.x);
                sub_acc[1][5] = mx_fdot2(sub_acc[1][5], a4.y, w1v.y);
                sub_acc[1][6] = mx_fdot2(sub_acc[1][6], a4.y, w1v.z);
                sub_acc[1][7] = mx_fdot2(sub_acc[1][7], a4.y, w1v.w);

                sub_acc[2][0] = mx_fdot2(sub_acc[2][0], a4.z, w0v.x);
                sub_acc[2][1] = mx_fdot2(sub_acc[2][1], a4.z, w0v.y);
                sub_acc[2][2] = mx_fdot2(sub_acc[2][2], a4.z, w0v.z);
                sub_acc[2][3] = mx_fdot2(sub_acc[2][3], a4.z, w0v.w);
                sub_acc[2][4] = mx_fdot2(sub_acc[2][4], a4.z, w1v.x);
                sub_acc[2][5] = mx_fdot2(sub_acc[2][5], a4.z, w1v.y);
                sub_acc[2][6] = mx_fdot2(sub_acc[2][6], a4.z, w1v.z);
                sub_acc[2][7] = mx_fdot2(sub_acc[2][7], a4.z, w1v.w);

                sub_acc[3][0] = mx_fdot2(sub_acc[3][0], a4.w, w0v.x);
                sub_acc[3][1] = mx_fdot2(sub_acc[3][1], a4.w, w0v.y);
                sub_acc[3][2] = mx_fdot2(sub_acc[3][2], a4.w, w0v.z);
                sub_acc[3][3] = mx_fdot2(sub_acc[3][3], a4.w, w0v.w);
                sub_acc[3][4] = mx_fdot2(sub_acc[3][4], a4.w, w1v.x);
                sub_acc[3][5] = mx_fdot2(sub_acc[3][5], a4.w, w1v.y);
                sub_acc[3][6] = mx_fdot2(sub_acc[3][6], a4.w, w1v.z);
                sub_acc[3][7] = mx_fdot2(sub_acc[3][7], a4.w, w1v.w);
            }
            const float act0 = sh_act[r_base + 0];
            const float act1 = sh_act[r_base + 1];
            const float act2 = sh_act[r_base + 2];
            const float act3 = sh_act[r_base + 3];
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float sb0 = sh_sb[c_base0 + ci];
                const float sb1 = sh_sb[c_base1 + ci];
                total[0][ci]     += (sub_acc[0][ci]     * act0) * sb0;
                total[1][ci]     += (sub_acc[1][ci]     * act1) * sb0;
                total[2][ci]     += (sub_acc[2][ci]     * act2) * sb0;
                total[3][ci]     += (sub_acc[3][ci]     * act3) * sb0;
                total[0][ci + 4] += (sub_acc[0][ci + 4] * act0) * sb1;
                total[1][ci + 4] += (sub_acc[1][ci + 4] * act1) * sb1;
                total[2][ci + 4] += (sub_acc[2][ci + 4] * act2) * sb1;
                total[3][ci + 4] += (sub_acc[3][ci + 4] * act3) * sb1;
            }
        }
        if (has_nxt) lds_barrier();
    }

    if (m_active) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = rs + r_base + ri;
            if (r >= re) continue;
            const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int col0 = n0 + c_base0 + ci;
                if (col0 < m.N) {
                    const bool cok = (col0 % fy) < fc;
                    y[(long)r * m.yr + col0] = (cok && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                }
                const int col1 = n0 + c_base1 + ci;
                if (col1 < m.N) {
                    const bool cok = (col1 % fy) < fc;
                    y[(long)r * m.yr + col1] = (cok && a_ok) ? r2d::f32_to_bf16(total[ri][ci + 4]) : (uint16_t)0;
                }
            }
        }
    }
}

/* Zero-spill, branchless ALU, transposed-LDS, v_dot2c_f32_f16 prefill/batched MXFP4 MoE kernel
 * (gfx1030). Single-buffered sh_a[16][BM] + sh_w[16][BN] (<=8.5 KiB LDS) enables full occupancy
 * with conflict-free ds_read_b128 for W and 16-way broadcast ds_read_b128 for A, while keeping
 * exact per-32-K (sub_acc * act) * sb accumulation order for AG in {32, 128}. */
template <int BM, int AG>
__global__ __launch_bounds__(BM == 64 ? 256 : 128)
void mx_moe_prefill_fdot2_v2_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int BN = 64;

    __shared__ __attribute__((aligned(16))) uint32_t sh_a[16][BM];
    __shared__ __attribute__((aligned(16))) uint32_t sh_w[16][BN];
    __shared__ float    sh_act[BM];
    __shared__ float    sh_sb[BN];
    __shared__ int      sh_ar[BM];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int tx   = tid & 15;   /* 0..15 -> 4 cols each = 64 cols */
    const int ty   = tid >> 4;   /* 0..15 (BM=64) or 0..7 (BM=32) -> 4 rows each */

    const int r0    = (int)blockIdx.x * BM;
    const int rend  = min(r0 + BM, m.T);
    const int n0    = (int)blockIdx.y * BN;
    const int live  = max(0, min(off[m.experts], m.T));
    const int lrend = min(rend, live);

    if (!m.no_zero_tail && rend > lrend) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = r0 + ty * 4 + ri;
            if (r >= lrend && r < rend) {
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const int n = n0 + tx * 4 + ci;
                    if (n < m.N) y[(long)r * m.yr + n] = (uint16_t)0;
                }
            }
        }
    }
    const int first_live = max(0, min(off[0], live));
    if (lrend <= first_live) return;

    const int fy = m.N / m.parts;
    /* Coalesced 64B cache-line W loader: 4 consecutive lanes read uint4 (16B each) per row. */
    const int row_l = tid >> 2;
    const int sub_l = tid & 3;
    const int lbase = lane & ~3;

    const int n_w0 = n0 + row_l;
    const bool cin_w0 = n_w0 < m.N;
    const int part_w0 = cin_w0 ? (n_w0 / fy) : 0;
    const int wth_w0  = cin_w0 ? (n_w0 % fy) : 0;
    const int n_w1 = (BM == 32) ? (n0 + row_l + 32) : 0;
    const bool cin_w1 = (BM == 32) && (n_w1 < m.N);
    const int part_w1 = cin_w1 ? (n_w1 / fy) : 0;
    const int wth_w1  = cin_w1 ? (n_w1 % fy) : 0;

    int wn_w0[2], wn_w1[2];
    bool cok_w0[2], cok_w1[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int fc = m.n[q] / m.parts;
        wn_w0[q]  = part_w0 * fc + wth_w0;
        cok_w0[q] = cin_w0 && (wth_w0 < fc);
        wn_w1[q]  = part_w1 * fc + wth_w1;
        cok_w1[q] = cin_w1 && (wth_w1 < fc);
    }

    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r0) lo = mid; else hi = mid;
    }

    const int r_base = ty * 4;
    const int c_base = tx * 4;
    const int woff   = 4 * sub_l;

    for (int e = lo; e < m.experts; ++e) {
        const int s   = off[e];
        const int end = min(off[e + 1], live);
        if (s >= lrend) break;
        if (end <= r0) continue;
        const int rs = max(s, r0), re = min(end, lrend);
        if (re <= rs) continue;

        const int cls = e & 1;
        const int kc  = m.k[cls];
        const int fc  = m.n[cls] / m.parts;
        const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
        const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

        if (tid < BM) {
            const int r = r0 + tid;
            int t = -1;
            if (r >= rs && r < re) {
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? r : (sv / m.topk);
                    if (tt < m.Arows) t = tt;
                }
            }
            sh_ar[tid] = t;
        }
        __syncthreads();

        const uint8_t* wrow0 = wbase + (long)(cok_w0[cls] ? wn_w0[cls] : 0) * m.wrow[cls];
        const uint8_t* srow0 = sbase + (long)(cok_w0[cls] ? wn_w0[cls] : 0) * m.srow[cls];
        const uint8_t* wrow1 = (BM == 32) ? (wbase + (long)(cok_w1[cls] ? wn_w1[cls] : 0) * m.wrow[cls]) : nullptr;
        const uint8_t* srow1 = (BM == 32) ? (sbase + (long)(cok_w1[cls] ? wn_w1[cls] : 0) * m.srow[cls]) : nullptr;
        const int ar_a = sh_ar[row_l];
        const uint8_t* ap_a = (ar_a >= 0) ? (aq + (long)ar_a * m.ar) : nullptr;

        float total[4][4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri)
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) total[ri][ci] = 0.f;

        for (int kb = 0; kb < kc; kb += 128) {
            uint4 w0_16 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_16 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_4 = 0x7f7f7f7fu;
            uint32_t s1_4 = 0x7f7f7f7fu;
            if (cok_w0[cls]) {
                __builtin_memcpy(&w0_16, wrow0 + (kb >> 1) + 16 * sub_l, 16);
                if (sub_l == 0) __builtin_memcpy(&s0_4, srow0 + (kb >> 5), 4);
            }
            if constexpr (BM == 32) {
                if (cok_w1[cls]) {
                    __builtin_memcpy(&w1_16, wrow1 + (kb >> 1) + 16 * sub_l, 16);
                    if (sub_l == 0) __builtin_memcpy(&s1_4, srow1 + (kb >> 5), 4);
                }
            }
            if constexpr (AG == 128) {
                if (tid < BM) {
                    const int ar = sh_ar[tid];
                    sh_act[tid] = (ar >= 0) ? as[(long)ar * m.asr + (kb >> 7)] : 0.f;
                }
            }

            for (int g = 0; g < 4; ++g) {
                if constexpr (AG == 32) {
                    if (tid < BM) {
                        const int ar = sh_ar[tid];
                        sh_act[tid] = (ar >= 0) ? as[(long)ar * m.asr + (kb >> 5) + g] : 0.f;
                    }
                }
                uint2 a8 = make_uint2(0u, 0u);
                if (ap_a) __builtin_memcpy(&a8, ap_a + kb + 32 * g + 8 * sub_l, 8);
                sh_a[woff + 0][row_l] = mx_e4m3_pair_f16x2(a8.x & 255u, (a8.x >> 8) & 255u);
                sh_a[woff + 1][row_l] = mx_e4m3_pair_f16x2((a8.x >> 16) & 255u, a8.x >> 24);
                sh_a[woff + 2][row_l] = mx_e4m3_pair_f16x2(a8.y & 255u, (a8.y >> 8) & 255u);
                sh_a[woff + 3][row_l] = mx_e4m3_pair_f16x2((a8.y >> 16) & 255u, a8.y >> 24);

                const int src = lbase + g;
                const uint32_t x0 = (uint32_t)__shfl((int)w0_16.x, src, 32);
                const uint32_t y0 = (uint32_t)__shfl((int)w0_16.y, src, 32);
                const uint32_t z0 = (uint32_t)__shfl((int)w0_16.z, src, 32);
                const uint32_t w0v = (uint32_t)__shfl((int)w0_16.w, src, 32);
                const uint32_t b0 = (sub_l == 0) ? x0 : (sub_l == 1) ? y0 : (sub_l == 2) ? z0 : w0v;
                sh_w[woff + 0][row_l] = mx_e2m1_byte_f16x2(b0 & 255u);
                sh_w[woff + 1][row_l] = mx_e2m1_byte_f16x2((b0 >> 8) & 255u);
                sh_w[woff + 2][row_l] = mx_e2m1_byte_f16x2((b0 >> 16) & 255u);
                sh_w[woff + 3][row_l] = mx_e2m1_byte_f16x2(b0 >> 24);
                if (sub_l == 0)
                    sh_sb[row_l] = cok_w0[cls] ? mx_e8m0((s0_4 >> (8 * g)) & 0xFFu) : 0.f;

                if constexpr (BM == 32) {
                    const uint32_t x1 = (uint32_t)__shfl((int)w1_16.x, src, 32);
                    const uint32_t y1 = (uint32_t)__shfl((int)w1_16.y, src, 32);
                    const uint32_t z1 = (uint32_t)__shfl((int)w1_16.z, src, 32);
                    const uint32_t w1v = (uint32_t)__shfl((int)w1_16.w, src, 32);
                    const uint32_t b1 = (sub_l == 0) ? x1 : (sub_l == 1) ? y1 : (sub_l == 2) ? z1 : w1v;
                    sh_w[woff + 0][row_l + 32] = mx_e2m1_byte_f16x2(b1 & 255u);
                    sh_w[woff + 1][row_l + 32] = mx_e2m1_byte_f16x2((b1 >> 8) & 255u);
                    sh_w[woff + 2][row_l + 32] = mx_e2m1_byte_f16x2((b1 >> 16) & 255u);
                    sh_w[woff + 3][row_l + 32] = mx_e2m1_byte_f16x2(b1 >> 24);
                    if (sub_l == 0)
                        sh_sb[row_l + 32] = cok_w1[cls] ? mx_e8m0((s1_4 >> (8 * g)) & 0xFFu) : 0.f;
                }
                __syncthreads();

                float sub_acc[4][4];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) sub_acc[ri][ci] = 0.f;

#pragma unroll 2
                for (int k2 = 0; k2 < 16; ++k2) {
                    const uint4 a4 = *reinterpret_cast<const uint4*>(&sh_a[k2][r_base]);
                    const uint4 w4 = *reinterpret_cast<const uint4*>(&sh_w[k2][c_base]);
                    sub_acc[0][0] = mx_fdot2(sub_acc[0][0], a4.x, w4.x);
                    sub_acc[0][1] = mx_fdot2(sub_acc[0][1], a4.x, w4.y);
                    sub_acc[0][2] = mx_fdot2(sub_acc[0][2], a4.x, w4.z);
                    sub_acc[0][3] = mx_fdot2(sub_acc[0][3], a4.x, w4.w);
                    sub_acc[1][0] = mx_fdot2(sub_acc[1][0], a4.y, w4.x);
                    sub_acc[1][1] = mx_fdot2(sub_acc[1][1], a4.y, w4.y);
                    sub_acc[1][2] = mx_fdot2(sub_acc[1][2], a4.y, w4.z);
                    sub_acc[1][3] = mx_fdot2(sub_acc[1][3], a4.y, w4.w);
                    sub_acc[2][0] = mx_fdot2(sub_acc[2][0], a4.z, w4.x);
                    sub_acc[2][1] = mx_fdot2(sub_acc[2][1], a4.z, w4.y);
                    sub_acc[2][2] = mx_fdot2(sub_acc[2][2], a4.z, w4.z);
                    sub_acc[2][3] = mx_fdot2(sub_acc[2][3], a4.z, w4.w);
                    sub_acc[3][0] = mx_fdot2(sub_acc[3][0], a4.w, w4.x);
                    sub_acc[3][1] = mx_fdot2(sub_acc[3][1], a4.w, w4.y);
                    sub_acc[3][2] = mx_fdot2(sub_acc[3][2], a4.w, w4.z);
                    sub_acc[3][3] = mx_fdot2(sub_acc[3][3], a4.w, w4.w);
                }

                const float act0 = sh_act[r_base + 0];
                const float act1 = sh_act[r_base + 1];
                const float act2 = sh_act[r_base + 2];
                const float act3 = sh_act[r_base + 3];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const float sb = sh_sb[c_base + ci];
                    total[0][ci] += (sub_acc[0][ci] * act0) * sb;
                    total[1][ci] += (sub_acc[1][ci] * act1) * sb;
                    total[2][ci] += (sub_acc[2][ci] * act2) * sb;
                    total[3][ci] += (sub_acc[3][ci] * act3) * sb;
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = r0 + r_base + ri;
            if (r < rs || r >= re) continue;
            const bool a_ok = sh_ar[r_base + ri] >= 0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int n = n0 + c_base + ci;
                if (n < m.N) {
                    const int wth = n % fy;
                    const bool cok = (wth < fc);
                    y[(long)r * m.yr + n] = (cok && a_ok) ? r2d::f32_to_bf16(total[ri][ci]) : (uint16_t)0;
                }
            }
        }
        __syncthreads();
    }
}

/* Native gfx1030 32x64 LDS-tiled v_dot2_f32_f16 prefill/batched MXFP4 MoE kernel:
 * Every finite E4M3 activation and every E2M1 weight is 100% bit-exact in FP16, and v_dot2_f32_f16
 * accumulates pairs in exact FP32 at 2x FP32 FMA throughput.
 * Steps kb += 128 (exact MX_AS_GROUP) so 4 consecutive lanes load uint4 (64B = 1 full cache line)
 * per weight row with 100% coalescing on both HBM2 and zero-copy PCIe, halving weight re-reads
 * via 32-row tiling (4x4 outputs/thread, 8.4 KiB LDS) while preserving exact (sub * act) * sb
 * accumulation order per 32-K E8M0 scale group. */
template <int AG>
__global__ __launch_bounds__(128) void mx_moe_prefill_fdot2_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ uint32_t sh_e2m1_h2[256];
    __shared__ uint32_t sh_a[MX_RM_FDOT2][17];
    __shared__ uint32_t sh_w[MX_BN][17];
    __shared__ int      sh_ar[MX_RM_FDOT2];
    __shared__ float    sh_act[MX_RM_FDOT2];
    __shared__ float    sh_sb[MX_BN];
    __shared__ uint8_t  sh_cok[MX_BN];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int tx   = tid & 15;   /* 0..15 -> 4 cols each = 64 cols */
    const int ty   = tid >> 4;   /* 0..7  -> 4 rows each = 32 rows */

    const int r0   = (int)blockIdx.x * MX_RM_FDOT2;
    const int rend = min(r0 + MX_RM_FDOT2, m.T);
    const int n0   = (int)blockIdx.y * MX_BN;

    const int live  = max(0, min(off[m.experts], m.T));
    const int lrend = min(rend, live);
    if (!m.no_zero_tail && rend > lrend) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = r0 + ty * 4 + ri;
            if (r >= lrend && r < rend) {
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const int n = n0 + tx * 4 + ci;
                    if (n < m.N) y[(long)r * m.yr + n] = (uint16_t)0;
                }
            }
        }
    }
    const int first_live = max(0, min(off[0], live));
    if (lrend <= first_live) return;

    /* Populate bit-exact E4M3->f16 and packed 2xE2M1->f16x2 LUTs (1.5 KiB LDS). */
    sh_e4m3_h[tid]       = (uint16_t)(mx_pk_f16(mx_e4m3_f32((uint32_t)tid), 0.f) & 0xFFFFu);
    sh_e4m3_h[tid + 128] = (uint16_t)(mx_pk_f16(mx_e4m3_f32((uint32_t)(tid + 128)), 0.f) & 0xFFFFu);
    {
        const uint32_t b0 = (uint32_t)tid;
        const uint32_t b1 = (uint32_t)(tid + 128);
        sh_e2m1_h2[b0] = mx_pk_f16(mx_e2m1_f32(b0 & 15u), mx_e2m1_f32(b0 >> 4));
        sh_e2m1_h2[b1] = mx_pk_f16(mx_e2m1_f32(b1 & 15u), mx_e2m1_f32(b1 >> 4));
    }
    __syncthreads();

    const int fy = m.N / m.parts;
    /* Coalesced 64B cache-line W loader: 4 consecutive lanes (sub=0..3) read uint4 (16B each)
     * across 32 rows (row_w0 = 0..31) and 32 rows (row_w1 = 32..63). */
    const int row_w0 = tid >> 2;      /* 0..31 */
    const int row_w1 = row_w0 + 32;   /* 32..63 */
    const int sub    = tid & 3;       /* 0..3 */

    const int n_w0    = n0 + row_w0;
    const bool cin_w0 = n_w0 < m.N;
    const int part_w0 = cin_w0 ? (n_w0 / fy) : 0;
    const int wth_w0  = cin_w0 ? (n_w0 % fy) : 0;

    const int n_w1    = n0 + row_w1;
    const bool cin_w1 = n_w1 < m.N;
    const int part_w1 = cin_w1 ? (n_w1 / fy) : 0;
    const int wth_w1  = cin_w1 ? (n_w1 % fy) : 0;

    int wn_w0[2], wn_w1[2];
    bool cok_w0[2], cok_w1[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int fc = m.n[q] / m.parts;
        wn_w0[q]  = part_w0 * fc + wth_w0;
        cok_w0[q] = cin_w0 && (wth_w0 < fc);
        wn_w1[q]  = part_w1 * fc + wth_w1;
        cok_w1[q] = cin_w1 && (wth_w1 < fc);
    }

    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r0) lo = mid; else hi = mid;
    }

    for (int e = lo; e < m.experts; ++e) {
        const int s   = off[e];
        const int end = min(off[e + 1], live);
        if (s >= lrend) break;
        if (end <= r0) continue;
        const int rs = max(s, r0), re = min(end, lrend);
        if (re <= rs) continue;

        const int cls = e & 1;
        const int kc  = m.k[cls];
        const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
        const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

        if (tid < MX_RM_FDOT2) {
            const int r = r0 + tid;
            int t = -1;
            if (r >= rs && r < re) {
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? r : (sv / m.topk);
                    if (tt < m.Arows) t = tt;
                }
            }
            sh_ar[tid] = t;
        }
        if (sub == 0) {
            sh_cok[row_w0] = cok_w0[cls] ? (uint8_t)1 : (uint8_t)0;
            sh_cok[row_w1] = cok_w1[cls] ? (uint8_t)1 : (uint8_t)0;
        }
        __syncthreads();

        const uint8_t* wrow0 = wbase + (long)(cok_w0[cls] ? wn_w0[cls] : 0) * m.wrow[cls];
        const uint8_t* srow0 = sbase + (long)(cok_w0[cls] ? wn_w0[cls] : 0) * m.srow[cls];
        const uint8_t* wrow1 = wbase + (long)(cok_w1[cls] ? wn_w1[cls] : 0) * m.wrow[cls];
        const uint8_t* srow1 = sbase + (long)(cok_w1[cls] ? wn_w1[cls] : 0) * m.srow[cls];
        const int ar_a = sh_ar[row_w0];
        const uint8_t* ap_a = (ar_a >= 0) ? (aq + (long)ar_a * m.ar) : nullptr;

        float total[4][4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri)
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) total[ri][ci] = 0.f;

        const int r_base = ty * 4;
        const int c_base = tx * 4;
        const int lbase  = lane & ~3;
        const int woff   = 4 * sub;

        for (int kb = 0; kb < kc; kb += 128) {
            /* 100% coalesced 64B cache-line loads for W[64][128] + 4B E8M0 scales. */
            uint4 w0_16 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_16 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_4 = 0x7f7f7f7fu;
            uint32_t s1_4 = 0x7f7f7f7fu;
            if (cok_w0[cls]) {
                __builtin_memcpy(&w0_16, wrow0 + (kb >> 1) + 16 * sub, 16);
                if (sub == 0) __builtin_memcpy(&s0_4, srow0 + (kb >> 5), 4);
            }
            if (cok_w1[cls]) {
                __builtin_memcpy(&w1_16, wrow1 + (kb >> 1) + 16 * sub, 16);
                if (sub == 0) __builtin_memcpy(&s1_4, srow1 + (kb >> 5), 4);
            }
            if constexpr (AG == 128) {
                if (tid < MX_RM_FDOT2)
                    sh_act[tid] = (sh_ar[tid] >= 0) ? as[(long)sh_ar[tid] * m.asr + (kb >> 7)]
                                                    : 0.f;
            }

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                if constexpr (AG == 32) {
                    if (tid < MX_RM_FDOT2)
                        sh_act[tid] = (sh_ar[tid] >= 0)
                                          ? as[(long)sh_ar[tid] * m.asr + (kb >> 5) + g]
                                          : 0.f;
                }
                /* Coalesced 32B sector loads for A[32][32] -> sh_a[32][16] (f16x2). */
                uint2 a8 = make_uint2(0u, 0u);
                if (ap_a) __builtin_memcpy(&a8, ap_a + kb + 32 * g + 8 * sub, 8);
                sh_a[row_w0][woff + 0] = (uint32_t)sh_e4m3_h[a8.x & 255u] |
                                         ((uint32_t)sh_e4m3_h[(a8.x >> 8) & 255u] << 16);
                sh_a[row_w0][woff + 1] = (uint32_t)sh_e4m3_h[(a8.x >> 16) & 255u] |
                                         ((uint32_t)sh_e4m3_h[a8.x >> 24] << 16);
                sh_a[row_w0][woff + 2] = (uint32_t)sh_e4m3_h[a8.y & 255u] |
                                         ((uint32_t)sh_e4m3_h[(a8.y >> 8) & 255u] << 16);
                sh_a[row_w0][woff + 3] = (uint32_t)sh_e4m3_h[(a8.y >> 16) & 255u] |
                                         ((uint32_t)sh_e4m3_h[a8.y >> 24] << 16);

                /* Unpack group g (16B per row) from register-held uint4 into sh_w[64][16]. */
                const int src = lbase + g;
                const uint32_t x0 = (uint32_t)__shfl((int)w0_16.x, src, 32);
                const uint32_t y0 = (uint32_t)__shfl((int)w0_16.y, src, 32);
                const uint32_t z0 = (uint32_t)__shfl((int)w0_16.z, src, 32);
                const uint32_t w0v = (uint32_t)__shfl((int)w0_16.w, src, 32);
                const uint32_t b0 = (sub == 0) ? x0 : (sub == 1) ? y0 : (sub == 2) ? z0 : w0v;
                sh_w[row_w0][woff + 0] = sh_e2m1_h2[b0 & 255u];
                sh_w[row_w0][woff + 1] = sh_e2m1_h2[(b0 >> 8) & 255u];
                sh_w[row_w0][woff + 2] = sh_e2m1_h2[(b0 >> 16) & 255u];
                sh_w[row_w0][woff + 3] = sh_e2m1_h2[b0 >> 24];

                const uint32_t x1 = (uint32_t)__shfl((int)w1_16.x, src, 32);
                const uint32_t y1 = (uint32_t)__shfl((int)w1_16.y, src, 32);
                const uint32_t z1 = (uint32_t)__shfl((int)w1_16.z, src, 32);
                const uint32_t w1v = (uint32_t)__shfl((int)w1_16.w, src, 32);
                const uint32_t b1 = (sub == 0) ? x1 : (sub == 1) ? y1 : (sub == 2) ? z1 : w1v;
                sh_w[row_w1][woff + 0] = sh_e2m1_h2[b1 & 255u];
                sh_w[row_w1][woff + 1] = sh_e2m1_h2[(b1 >> 8) & 255u];
                sh_w[row_w1][woff + 2] = sh_e2m1_h2[(b1 >> 16) & 255u];
                sh_w[row_w1][woff + 3] = sh_e2m1_h2[b1 >> 24];

                if (sub == 0) {
                    sh_sb[row_w0] = cok_w0[cls] ? mx_e8m0((s0_4 >> (8 * g)) & 0xFFu) : 0.f;
                    sh_sb[row_w1] = cok_w1[cls] ? mx_e8m0((s1_4 >> (8 * g)) & 0xFFu) : 0.f;
                }
                __syncthreads();

                float sub_acc[4][4];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri)
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) sub_acc[ri][ci] = 0.f;

#pragma unroll
                for (int k2 = 0; k2 < 16; ++k2) {
                    const uint32_t a0  = sh_a[r_base + 0][k2];
                    const uint32_t a1  = sh_a[r_base + 1][k2];
                    const uint32_t a2  = sh_a[r_base + 2][k2];
                    const uint32_t a3  = sh_a[r_base + 3][k2];
                    const uint32_t wc0 = sh_w[c_base + 0][k2];
                    const uint32_t wc1 = sh_w[c_base + 1][k2];
                    const uint32_t wc2 = sh_w[c_base + 2][k2];
                    const uint32_t wc3 = sh_w[c_base + 3][k2];
                    sub_acc[0][0] = mx_fdot2(sub_acc[0][0], a0, wc0);
                    sub_acc[0][1] = mx_fdot2(sub_acc[0][1], a0, wc1);
                    sub_acc[0][2] = mx_fdot2(sub_acc[0][2], a0, wc2);
                    sub_acc[0][3] = mx_fdot2(sub_acc[0][3], a0, wc3);
                    sub_acc[1][0] = mx_fdot2(sub_acc[1][0], a1, wc0);
                    sub_acc[1][1] = mx_fdot2(sub_acc[1][1], a1, wc1);
                    sub_acc[1][2] = mx_fdot2(sub_acc[1][2], a1, wc2);
                    sub_acc[1][3] = mx_fdot2(sub_acc[1][3], a1, wc3);
                    sub_acc[2][0] = mx_fdot2(sub_acc[2][0], a2, wc0);
                    sub_acc[2][1] = mx_fdot2(sub_acc[2][1], a2, wc1);
                    sub_acc[2][2] = mx_fdot2(sub_acc[2][2], a2, wc2);
                    sub_acc[2][3] = mx_fdot2(sub_acc[2][3], a2, wc3);
                    sub_acc[3][0] = mx_fdot2(sub_acc[3][0], a3, wc0);
                    sub_acc[3][1] = mx_fdot2(sub_acc[3][1], a3, wc1);
                    sub_acc[3][2] = mx_fdot2(sub_acc[3][2], a3, wc2);
                    sub_acc[3][3] = mx_fdot2(sub_acc[3][3], a3, wc3);
                }

                const float act0 = sh_act[r_base + 0];
                const float act1 = sh_act[r_base + 1];
                const float act2 = sh_act[r_base + 2];
                const float act3 = sh_act[r_base + 3];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const float sb = sh_sb[c_base + ci];
                    total[0][ci] += (sub_acc[0][ci] * act0) * sb;
                    total[1][ci] += (sub_acc[1][ci] * act1) * sb;
                    total[2][ci] += (sub_acc[2][ci] * act2) * sb;
                    total[3][ci] += (sub_acc[3][ci] * act3) * sb;
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = r0 + ty * 4 + ri;
            if (r < rs || r >= re) continue;
            const bool a_ok = sh_ar[ty * 4 + ri] >= 0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int n = n0 + tx * 4 + ci;
                if (n < m.N)
                    y[(long)r * m.yr + n] = (sh_cok[tx * 4 + ci] && a_ok)
                        ? r2d::f32_to_bf16(total[ri][ci])
                        : (uint16_t)0;
            }
        }
        __syncthreads();
    }
}

/* Large-batch / prefill 16x64 r2d::mma kernel (kept for reference / fallback). */
[[maybe_unused]] __global__ __launch_bounds__(32 * MX_WAVES) void mx_moe_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int h = lane >> 4, c = lane & 15;
    const int r0 = blockIdx.x * MX_RM, rend = min(r0 + MX_RM, m.T);
    const int n = blockIdx.y * MX_BN + 16 * wave + c;
    const bool col_in = n < m.N;
    const int fy = m.N / m.parts;
    const int part = col_in ? n / fy : 0, within = col_in ? n % fy : 0;
    int fc[2], wn[2];
    bool cok[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        fc[q] = m.n[q] / m.parts;
        wn[q] = part * fc[q] + within;
        cok[q] = col_in && within < fc[q];
    }
    const int live = max(0, min(off[m.experts], m.T));
    const int lrend = min(rend, live);
    if (col_in && rend > lrend) {
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            const int r = r0 + 2 * ee + h;
            if (r >= lrend && r < rend) y[(long)r * m.yr + n] = (uint16_t)0;
        }
    }
    const int first_live = max(0, min(off[0], live));
    if (lrend <= first_live) return;
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r0) lo = mid; else hi = mid;
    }
    for (int e = lo; e < m.experts; ++e) {
        const int s = off[e];
        const int end = min(off[e + 1], live);
        if (s >= lrend) break;
        if (end <= r0) continue;
        const int rs = max(s, r0), re = min(end, lrend);
        if (re <= rs) continue;
        const int cls = e & 1, kc = m.k[cls];
        const int ra = r0 + c;
        int ar = -1;
        if (ra >= rs && ra < re) {
            const int sv = sorted[ra];
            if (sv >= 0) {
                const int t = m.sorted_a ? ra : sv / m.topk;
                if (t < m.Arows) ar = t;
            }
        }
        const uint8_t* ap = ar >= 0 ? aq + (long)ar * m.ar : nullptr;
        int asrow[8];
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            const int r = r0 + 2 * ee + h;
            int t = -1;
            if (r >= rs && r < re) {
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? r : sv / m.topk;
                    if (tt < m.Arows) t = tt;
                }
            }
            asrow[ee] = t;
        }
        const uint8_t* wrow = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1) +
                              (long)(cok[cls] ? wn[cls] : 0) * m.wrow[cls];
        const uint8_t* srow = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1) +
                              (long)(cok[cls] ? wn[cls] : 0) * m.srow[cls];
        float total[8];
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) total[ee] = 0.f;
        for (int kb = 0; kb < kc; kb += 128) {
            float act[8];
#pragma unroll
            for (int ee = 0; ee < 8; ++ee)
                act[ee] = asrow[ee] >= 0 ? as[(long)asrow[ee] * m.asr + kb / 128] : 1.f;
            unsigned exps = 0x7f7f7f7fu;
            __builtin_memcpy(&exps, srow + kb / 32, 4);
            float amax = 0.f;
#pragma unroll
            for (int ee = 0; ee < 8; ++ee) amax = max(amax, act[ee]);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t fa[2][8], fw[2][8];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int k = kb + 32 * g + 16 * t;
                    uint4 av = make_uint4(0, 0, 0, 0);
                    if (ap) __builtin_memcpy(&av, ap + k, 16);
                    const uint32_t a4[4] = { av.x, av.y, av.z, av.w };
                    unsigned dw0, dw1;
                    __builtin_memcpy(&dw0, wrow + (k >> 1), 4);
                    __builtin_memcpy(&dw1, wrow + (k >> 1) + 4, 4);
                    union { v16bf f; uint32_t u[8]; } qa, qw;
                    qa.f = r2d::deq16_e4m3(a4);
                    qw.f = mx_wfrag(dw0, dw1);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        fa[t][d] = qa.u[d];
                        fw[t][d] = qw.u[d];
                    }
                }
                const float sb = mx_e8m0((exps >> (8 * g)) & 0xFFu);
                v8f sub;
                if (__any(sb * amax > 1.f)) {
                    union { float f[8]; v8f v; } q;
                    mx_exact8(fa, fw, h, q.f);
                    sub = q.v;
                } else {
                    union { float f[8]; v8f v; } q;
                    q.v = (v8f)(0.f);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        union { uint32_t u[8]; v16bf f; } ua, uw;
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            ua.u[d] = fa[t][d];
                            uw.u[d] = fw[t][d];
                        }
                        q.v += r2d::mma(ua.f, uw.f, (v8f)(0.f));
                    }
                    sub = q.v;
                }
#pragma unroll
                for (int ee = 0; ee < 8; ++ee) total[ee] += (sub[ee] * act[ee]) * sb;
            }
        }
#pragma unroll
        for (int ee = 0; ee < 8; ++ee) {
            const int r = r0 + 2 * ee + h;
            if (r < rs || r >= re || !col_in) continue;
            y[(long)r * m.yr + n] = (cok[cls] && asrow[ee] >= 0) ? r2d::f32_to_bf16(total[ee])
                                                                 : (uint16_t)0;
        }
    }
}

/* Native gfx1030 F32 tiled prefill/batched MXFP4 MoE kernel (replaces emulated BF16 WMMA):
 * 4 waves x 32 lanes = 128 threads own MX_RM_F32 (8) sorted rows by MX_BN_F32 (16) output cols.
 * Each 32-K E8M0 scale group cooperatively loads the 8 activation rows once into LDS (sh_a[8][32])
 * via a 256-entry E4M3 LUT, then each wave multiplies against 4 weight columns decoded via a
 * 16-entry E2M1 LUT in native F32 with exact (sub * act) * sb order. */
[[maybe_unused]] __global__ __launch_bounds__(128) void mx_moe_tiled_f32_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m) {
    __shared__ float sh_e4m3[256];
    __shared__ float sh_e2m1[16];
    __shared__ float sh_a[MX_RM_F32][32];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    sh_e4m3[tid]       = mx_e4m3_f32((uint32_t)tid);
    sh_e4m3[tid + 128] = mx_e4m3_f32((uint32_t)(tid + 128));
    if (tid < 16) sh_e2m1[tid] = mx_e2m1_f32((uint32_t)tid);
    __syncthreads();

    const int r0 = (int)blockIdx.x * MX_RM_F32;
    const int rend = min(r0 + MX_RM_F32, m.T);
    const int n_base = (int)blockIdx.y * MX_BN_F32 + wave * MX_COLS_W;

    const int live = max(0, min(off[m.experts], m.T));
    const int lrend = min(rend, live);
    if (rend > lrend && lane == 0) {
        for (int r = lrend; r < rend; ++r) {
#pragma unroll
            for (int nc = 0; nc < MX_COLS_W; ++nc) {
                const int n = n_base + nc;
                if (n < m.N) y[(long)r * m.yr + n] = (uint16_t)0;
            }
        }
    }
    const int first_live = max(0, min(off[0], live));
    if (lrend <= first_live) return;

    const int fy = m.N / m.parts;
    int fc[2];
    fc[0] = m.n[0] / m.parts;
    fc[1] = m.n[1] / m.parts;

    int wn[2][MX_COLS_W];
    bool cok[2][MX_COLS_W];
#pragma unroll
    for (int nc = 0; nc < MX_COLS_W; ++nc) {
        const int n = n_base + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            wn[q][nc] = part * fc[q] + within;
            cok[q][nc] = cin && within < fc[q];
        }
    }

    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (off[mid] <= r0) lo = mid; else hi = mid;
    }

    for (int e = lo; e < m.experts; ++e) {
        const int s = off[e];
        const int end = min(off[e + 1], live);
        if (s >= lrend) break;
        if (end <= r0) continue;
        const int rs = max(s, r0), re = min(end, lrend);
        if (re <= rs) continue;

        const int cls = e & 1;
        const int kc = m.k[cls];
        const int ee0 = rs - r0;
        const int ee1 = re - r0;

        int asrow[MX_RM_F32];
        const uint8_t* ap[MX_RM_F32];
#pragma unroll
        for (int ee = 0; ee < MX_RM_F32; ++ee) {
            int t = -1;
            if (ee >= ee0 && ee < ee1) {
                const int r = r0 + ee;
                const int sv = sorted[r];
                if (sv >= 0) {
                    const int tt = m.sorted_a ? r : (sv / m.topk);
                    if (tt < m.Arows) t = tt;
                }
            }
            asrow[ee] = t;
            ap[ee] = t >= 0 ? (aq + (long)t * m.ar) : nullptr;
        }

        const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
        const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);
        const uint8_t* wrow[MX_COLS_W];
        const uint8_t* srow[MX_COLS_W];
#pragma unroll
        for (int nc = 0; nc < MX_COLS_W; ++nc) {
            const int wi = cok[cls][nc] ? wn[cls][nc] : 0;
            wrow[nc] = wbase + (long)wi * m.wrow[cls];
            srow[nc] = sbase + (long)wi * m.srow[cls];
        }

        float total[MX_RM_F32][MX_COLS_W];
#pragma unroll
        for (int ee = 0; ee < MX_RM_F32; ++ee)
#pragma unroll
            for (int nc = 0; nc < MX_COLS_W; ++nc) total[ee][nc] = 0.0f;

        for (int kb = 0; kb < kc; kb += 128) {
            float act[MX_RM_F32];
#pragma unroll
            for (int ee = 0; ee < MX_RM_F32; ++ee)
                act[ee] = asrow[ee] >= 0 ? as[(long)asrow[ee] * m.asr + (kb >> 7)] : 0.0f;

            unsigned exps[MX_COLS_W];
            uint32_t wword[MX_COLS_W];
#pragma unroll
            for (int nc = 0; nc < MX_COLS_W; ++nc) {
                exps[nc] = 0x7f7f7f7fu;
                wword[nc] = 0u;
                if (cok[cls][nc]) {
                    __builtin_memcpy(&exps[nc], srow[nc] + (kb >> 5), 4);
                    if (lane < 16) __builtin_memcpy(&wword[nc], wrow[nc] + (kb >> 1) + 4 * lane, 4);
                }
            }

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                /* 4 waves cooperatively load 8 activation rows x 32 K-elements into LDS. */
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int ee = wave * 2 + u;
                    sh_a[ee][lane] = ap[ee] ? sh_e4m3[ap[ee][kb + 32 * g + lane]] : 0.0f;
                }
                __syncthreads();

                float af_row[MX_RM_F32];
#pragma unroll
                for (int ee = 0; ee < MX_RM_F32; ++ee)
                    af_row[ee] = (ee >= ee0 && ee < ee1) ? sh_a[ee][lane] : 0.0f;

#pragma unroll
                for (int nc = 0; nc < MX_COLS_W; ++nc) {
                    if (!cok[cls][nc]) continue;
                    const uint32_t wg = (uint32_t)__shfl((int)wword[nc], 4 * g + (lane >> 3), 32);
                    const float wf = sh_e2m1[(wg >> (4u * (lane & 7))) & 15u];
                    const float sb = mx_e8m0((exps[nc] >> (8 * g)) & 0xFFu);
                    for (int ee = ee0; ee < ee1; ++ee) {
                        if (asrow[ee] >= 0) {
                            const float sub = r2d_wave_sum(wf * af_row[ee]);
                            total[ee][nc] += (sub * act[ee]) * sb;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (lane == 0) {
            for (int ee = ee0; ee < ee1; ++ee) {
                const int r = r0 + ee;
#pragma unroll
                for (int nc = 0; nc < MX_COLS_W; ++nc) {
                    const int n = n_base + nc;
                    if (n < m.N)
                        y[(long)r * m.yr + n] = (cok[cls][nc] && asrow[ee] >= 0)
                            ? r2d::f32_to_bf16(total[ee][nc])
                            : (uint16_t)0;
                }
            }
        }
    }
}

/* Specialized K=768 MXFP4 decode kernel: 8 lanes cooperate per column (sub = lane & 7),
 * 4 sub-waves x 2 cols = 8 cols/wave = 32 cols/block (2x fewer blocks & 0 idle lanes vs
 * the 32-lane general kernel's 25% wasted lanes on K=768). Each lane owns 3 contiguous
 * 128B-coalesced 32-K groups (koff = (sub + 8*g)*32, g=0..2), preloaded once per expert
 * and unpacked with branchless r2d_mx_frag8_f16. */
// Active-expert compaction helpers supporting up to 512 experts (EP=4: 128, width-split: 512).
// Fast-path when experts <= 256 avoids extra off[] loads and keeps 8-entry prefix sum.
static __device__ __forceinline__ int mx_compact_expert_128(
    const int* __restrict__ off, int experts, int live, int target,
    int tid, int wave, int lane, uint16_t sh_wbase[16], int& sh_expert) {
    const int e0 = tid;
    const int e1 = tid + 128;
    const bool act0 = (e0 < experts) && (min(off[e0 + 1], live) > max(0, off[e0]));
    const bool act1 = (e1 < experts) && (min(off[e1 + 1], live) > max(0, off[e1]));
    const uint32_t bm0 = (uint32_t)__ballot(act0);
    const uint32_t bm1 = (uint32_t)__ballot(act1);
    bool act2 = false, act3 = false;
    uint32_t bm2 = 0u, bm3 = 0u;
    const bool hi_half = (experts > 256);
    const int e2 = tid + 256;
    const int e3 = tid + 384;
    if (hi_half) {
        act2 = (e2 < experts) && (min(off[e2 + 1], live) > max(0, off[e2]));
        act3 = (e3 < experts) && (min(off[e3 + 1], live) > max(0, off[e3]));
        bm2 = (uint32_t)__ballot(act2);
        bm3 = (uint32_t)__ballot(act3);
    }
    if (lane == 0) {
        sh_wbase[wave]      = (uint16_t)__popc(bm0);
        sh_wbase[wave + 4]  = (uint16_t)__popc(bm1);
        if (hi_half) {
            sh_wbase[wave + 8]  = (uint16_t)__popc(bm2);
            sh_wbase[wave + 12] = (uint16_t)__popc(bm3);
        }
    }
    if (tid == 0) sh_expert = -1;
    __syncthreads();

    int p0 = (wave > 0 ? sh_wbase[0] : 0) + (wave > 1 ? sh_wbase[1] : 0) +
             (wave > 2 ? sh_wbase[2] : 0);
    int b1 = sh_wbase[0] + sh_wbase[1] + sh_wbase[2] + sh_wbase[3];
    int p1 = b1 + (wave > 0 ? sh_wbase[4] : 0) + (wave > 1 ? sh_wbase[5] : 0) +
             (wave > 2 ? sh_wbase[6] : 0);
    int total_act = b1 + sh_wbase[4] + sh_wbase[5] + sh_wbase[6] + sh_wbase[7];
    int p2 = 0, p3 = 0;
    if (hi_half) {
        int b2 = total_act;
        p2 = b2 + (wave > 0 ? sh_wbase[8] : 0) + (wave > 1 ? sh_wbase[9] : 0) +
             (wave > 2 ? sh_wbase[10] : 0);
        int b3 = b2 + sh_wbase[8] + sh_wbase[9] + sh_wbase[10] + sh_wbase[11];
        p3 = b3 + (wave > 0 ? sh_wbase[12] : 0) + (wave > 1 ? sh_wbase[13] : 0) +
             (wave > 2 ? sh_wbase[14] : 0);
        total_act = b3 + sh_wbase[12] + sh_wbase[13] + sh_wbase[14] + sh_wbase[15];
    }
    if (target >= total_act) return -1;
    const uint32_t mask = (1u << lane) - 1u;
    if (act0 && (p0 + (int)__popc(bm0 & mask) == target)) sh_expert = e0;
    if (act1 && (p1 + (int)__popc(bm1 & mask) == target)) sh_expert = e1;
    if (hi_half) {
        if (act2 && (p2 + (int)__popc(bm2 & mask) == target)) sh_expert = e2;
        if (act3 && (p3 + (int)__popc(bm3 & mask) == target)) sh_expert = e3;
    }
    __syncthreads();
    return sh_expert;
}

static __device__ __forceinline__ int mx_compact_expert_256(
    const int* __restrict__ off, int experts, int live, int target,
    int tid, int wave, int lane, uint16_t sh_wbase[16], int& sh_expert) {
    // Single-pass compaction for up to 512 experts using all 16 entries of sh_wbase[]:
    // 2 barriers (1 for empty/tail WGs) instead of 4 barriers across 2 serialized passes.
    const int e0 = tid;
    const int e1 = tid + 256;
    const bool act0 = (e0 < experts) && (min(off[e0 + 1], live) > max(0, off[e0]));
    const bool hi_half = (experts > 256);
    const bool act1 = hi_half && (e1 < experts) && (min(off[e1 + 1], live) > max(0, off[e1]));
    const uint32_t bm0 = (uint32_t)__ballot(act0);
    const uint32_t bm1 = hi_half ? (uint32_t)__ballot(act1) : 0u;
    if (lane == 0) {
        sh_wbase[wave] = (uint16_t)__popc(bm0);
        if (hi_half) sh_wbase[wave + 8] = (uint16_t)__popc(bm1);
    }
    lds_barrier();

    int p0 = 0, b1 = 0, p1 = 0, total_act = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int v = sh_wbase[i];
        if (i < wave) p0 += v;
        b1 += v;
    }
    total_act = b1;
    if (hi_half) {
        p1 = b1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = sh_wbase[i + 8];
            if (i < wave) p1 += v;
            total_act += v;
        }
    }
    if (target < 0 || target >= total_act) return -1;
    const uint32_t mask = (1u << lane) - 1u;
    if (act0 && (p0 + (int)__popc(bm0 & mask) == target)) sh_expert = e0;
    if (hi_half && act1 && (p1 + (int)__popc(bm1 & mask) == target)) sh_expert = e1;
    lds_barrier();
    return sh_expert;
}

template <int AG, bool MULTI_ROW = false, bool FUSE_RELU2_FP8 = false, bool NT_W = false>
__global__ __launch_bounds__(128) void mx_moe_decode_k768_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ y_or_q, float* __restrict__ qs, MxMeta m, int max_act) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int COLS_W = 2;
    __shared__ uint16_t sh_wbase[16];
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ float    sh_amax[16];
    __shared__ int      sh_expert;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub  = lane & 7;    /* 0..7 -> 3 groups of 32 K = 96 K/lane */
    const int grp  = lane >> 3;   /* 0..3 -> 2 cols each = 8 cols/wave */
    const int n0   = (int)blockIdx.y * 32 + wave * 8 + grp * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == max_act) {
        if (m.no_zero_tail) return;
        if constexpr (FUSE_RELU2_FP8) {
            for (int r = live + tid; r < m.T; r += 128)
                qs[(long)r * m.qsr + (int)blockIdx.y] = 1.0f;
#pragma unroll
            for (int nc = 0; nc < COLS_W; ++nc) {
                const int n = n0 + nc;
                if (n < m.N) {
                    for (int r = live + sub; r < m.T; r += 8)
                        ((uint8_t*)y_or_q)[(long)r * m.yr + n] = (uint8_t)0;
                }
            }
        } else {
#pragma unroll
            for (int nc = 0; nc < COLS_W; ++nc) {
                const int n = n0 + nc;
                if (n < m.N) {
                    for (int r = live + sub; r < m.T; r += 8)
                        ((uint16_t*)y_or_q)[(long)r * m.yr + n] = (uint16_t)0;
                }
            }
        }
        return;
    }

    sh_e4m3_h[tid]       = mx_e4m3_to_f16((uint32_t)tid);
    sh_e4m3_h[tid + 128] = mx_e4m3_to_f16((uint32_t)(tid + 128));
    const int e = mx_compact_expert_128(off, m.experts, live, (int)blockIdx.x,
                                        tid, wave, lane, sh_wbase, sh_expert);
    if (e < 0) return;
    const int s = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s) return;
    if constexpr (!FUSE_RELU2_FP8) {
        if (n0 >= m.N) return;
    }

    const int cls = e & 1;
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    bool cok[COLS_W];
    const uint8_t* wrow[COLS_W];
    const uint8_t* srow[COLS_W];
    bool any_col = false;
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
        cok[nc] = cin && (within < fc);
        if constexpr (!FUSE_RELU2_FP8) {
            if (cin && !cok[nc]) {
                for (int r = s + sub; r < end; r += 8)
                    ((uint16_t*)y_or_q)[(long)r * m.yr + n] = (uint16_t)0;
            }
        }
        any_col = any_col || cok[nc];
        const int wn = cok[nc] ? (part * fc + within) : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }
    if constexpr (!FUSE_RELU2_FP8) {
        if (!any_col) return;
    }

    /* Keep W+S inside the g loop when nr==1 (or preload per g) to stay <=128 VGPRs (8 waves/SIMD). */
    auto dot_a4 = [&](float& sub0, float& sub1, const uint4& a0, const uint4& a1,
                      const uint4& w0v, const uint4& w1v) {
        uint32_t ah0, ah1, wh[4];
        ah0 = mx_lut_pair(sh_e4m3_h, a0.x & 255u, (a0.x >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a0.x >> 16) & 255u, a0.x >> 24);
        const uint32_t bh0 = mx_lut_pair(sh_e4m3_h, a0.y & 255u, (a0.y >> 8) & 255u);
        const uint32_t bh1 = mx_lut_pair(sh_e4m3_h, (a0.y >> 16) & 255u, a0.y >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.x, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), bh0, wh[2]), bh1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.x, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), bh0, wh[2]), bh1, wh[3]); }

        ah0 = mx_lut_pair(sh_e4m3_h, a0.z & 255u, (a0.z >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a0.z >> 16) & 255u, a0.z >> 24);
        const uint32_t ch0 = mx_lut_pair(sh_e4m3_h, a0.w & 255u, (a0.w >> 8) & 255u);
        const uint32_t ch1 = mx_lut_pair(sh_e4m3_h, (a0.w >> 16) & 255u, a0.w >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.y, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), ch0, wh[2]), ch1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.y, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), ch0, wh[2]), ch1, wh[3]); }

        ah0 = mx_lut_pair(sh_e4m3_h, a1.x & 255u, (a1.x >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a1.x >> 16) & 255u, a1.x >> 24);
        const uint32_t dh0 = mx_lut_pair(sh_e4m3_h, a1.y & 255u, (a1.y >> 8) & 255u);
        const uint32_t dh1 = mx_lut_pair(sh_e4m3_h, (a1.y >> 16) & 255u, a1.y >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.z, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), dh0, wh[2]), dh1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.z, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), dh0, wh[2]), dh1, wh[3]); }

        ah0 = mx_lut_pair(sh_e4m3_h, a1.z & 255u, (a1.z >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a1.z >> 16) & 255u, a1.z >> 24);
        const uint32_t eh0 = mx_lut_pair(sh_e4m3_h, a1.w & 255u, (a1.w >> 8) & 255u);
        const uint32_t eh1 = mx_lut_pair(sh_e4m3_h, (a1.w >> 16) & 255u, a1.w >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.w, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), eh0, wh[2]), eh1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.w, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), eh0, wh[2]), eh1, wh[3]); }
    };

    auto dot_row = [&](int br_tag, const int* ar_b, float* tot0, float* tot1) {
        const uint8_t* ap0 = (ar_b[0] >= 0) ? (aq + (long)ar_b[0] * m.ar) : nullptr;
        const uint8_t* ap1 = (br_tag >= 2 && ar_b[1] >= 0) ? (aq + (long)ar_b[1] * m.ar) : nullptr;
        const uint8_t* ap2 = (br_tag >= 3 && ar_b[2] >= 0) ? (aq + (long)ar_b[2] * m.ar) : nullptr;
        const uint8_t* ap3 = (br_tag >= 4 && ar_b[3] >= 0) ? (aq + (long)ar_b[3] * m.ar) : nullptr;
#pragma unroll 1
        for (int g = 0; g < 3; ++g) {
            const int koff = (sub + 8 * g) * 32;
            uint4 w0v = make_uint4(0u, 0u, 0u, 0u), w1v = make_uint4(0u, 0u, 0u, 0u);
            float s0f = 0.f, s1f = 0.f;
            if (cok[0]) { w0v = mx_ld_nt_u4(wrow[0] + (koff >> 1)); s0f = mx_e8m0((uint32_t)srow[0][koff >> 5]); }
            if (cok[1]) { w1v = mx_ld_nt_u4(wrow[1] + (koff >> 1)); s1f = mx_e8m0((uint32_t)srow[1][koff >> 5]); }
            const int as_col = (AG == 32) ? (koff >> 5) : (koff >> 7);
            if (ap0) {
                uint4 a0, a1; __builtin_memcpy(&a0, ap0 + koff, 16); __builtin_memcpy(&a1, ap0 + koff + 16, 16);
                float sub0 = 0.f, sub1 = 0.f; dot_a4(sub0, sub1, a0, a1, w0v, w1v);
                const float ai = as[(long)ar_b[0] * m.asr + as_col];
                if (cok[0]) tot0[0] += (sub0 * ai) * s0f;
                if (cok[1]) tot1[0] += (sub1 * ai) * s1f;
            }
            if (br_tag >= 2 && ap1) {
                uint4 a0, a1; __builtin_memcpy(&a0, ap1 + koff, 16); __builtin_memcpy(&a1, ap1 + koff + 16, 16);
                float sub0 = 0.f, sub1 = 0.f; dot_a4(sub0, sub1, a0, a1, w0v, w1v);
                const float ai = as[(long)ar_b[1] * m.asr + as_col];
                if (cok[0]) tot0[1] += (sub0 * ai) * s0f;
                if (cok[1]) tot1[1] += (sub1 * ai) * s1f;
            }
            if (br_tag >= 3 && ap2) {
                uint4 a0, a1; __builtin_memcpy(&a0, ap2 + koff, 16); __builtin_memcpy(&a1, ap2 + koff + 16, 16);
                float sub0 = 0.f, sub1 = 0.f; dot_a4(sub0, sub1, a0, a1, w0v, w1v);
                const float ai = as[(long)ar_b[2] * m.asr + as_col];
                if (cok[0]) tot0[2] += (sub0 * ai) * s0f;
                if (cok[1]) tot1[2] += (sub1 * ai) * s1f;
            }
            if (br_tag >= 4 && ap3) {
                uint4 a0, a1; __builtin_memcpy(&a0, ap3 + koff, 16); __builtin_memcpy(&a1, ap3 + koff + 16, 16);
                float sub0 = 0.f, sub1 = 0.f; dot_a4(sub0, sub1, a0, a1, w0v, w1v);
                const float ai = as[(long)ar_b[3] * m.asr + as_col];
                if (cok[0]) tot0[3] += (sub0 * ai) * s0f;
                if (cok[1]) tot1[3] += (sub1 * ai) * s1f;
            }
        }
    };

    if constexpr (MULTI_ROW) {
    for (int r = s; r < end; ) {
        const int rem = end - r;
        const int br = (rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1);
        int ar_b[4] = { -1, -1, -1, -1 };
        float tot0[4] = { 0.f, 0.f, 0.f, 0.f };
        float tot1[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int bi = 0; bi < br; ++bi) {
            const int sv = sorted[r + bi];
            const int t = (sv >= 0) ? (m.sorted_a ? (r + bi) : (sv / m.topk)) : -1;
            ar_b[bi] = (t >= 0 && t < m.Arows) ? t : -1;
        }
        if (br == 4)      dot_row(4, ar_b, tot0, tot1);
        else if (br == 2) dot_row(2, ar_b, tot0, tot1);
        else              dot_row(1, ar_b, tot0, tot1);
        for (int bi = 0; bi < br; ++bi) {
            float t0 = tot0[bi], t1 = tot1[bi];
#pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                t0 += __shfl_xor(t0, d, 8);
                t1 += __shfl_xor(t1, d, 8);
            }
            if constexpr (FUSE_RELU2_FP8) {
                float v0 = 0.f, v1 = 0.f;
                if (sub == 0) {
                    const bool ar_ok = ar_b[bi] >= 0;
                    v0 = (cok[0] && ar_ok) ? mx_relu2c_bf16(t0, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                    v1 = (cok[1] && ar_ok) ? mx_relu2c_bf16(t1, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                    sh_amax[wave * 4 + grp] = fmaxf(v0, v1);
                }
                lds_barrier();
                if (sub == 0) {
                    float amax = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, sh_amax[i]);
                    const float sc = (amax > 0.f)
                        ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                        : 1.f;
                    const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.f / sc);
                    const int pk = r2d_fp8::cvt_pk_fp8_f32(
                        fminf(fmaxf(v0 * isc, -448.f), 448.f),
                        fminf(fmaxf(v1 * isc, -448.f), 448.f), 0, false);
                    uint8_t* qp = (uint8_t*)y_or_q + (long)(r + bi) * m.yr + n0;
                    qp[0] = (uint8_t)(pk & 0xFFu);
                    qp[1] = (uint8_t)((pk >> 8) & 0xFFu);
                    if (wave == 0 && grp == 0)
                        qs[(long)(r + bi) * m.qsr + (int)blockIdx.y] = sc;
                }
                if (bi + 1 < br || r + br < end) lds_barrier();
            } else {
                if (sub == 0) {
                    uint16_t* y = (uint16_t*)y_or_q;
                    if (cok[0]) y[(long)(r + bi) * m.yr + n0 + 0] = (ar_b[bi] >= 0) ? r2d::f32_to_bf16(t0) : (uint16_t)0;
                    if (cok[1]) y[(long)(r + bi) * m.yr + n0 + 1] = (ar_b[bi] >= 0) ? r2d::f32_to_bf16(t1) : (uint16_t)0;
                }
            }
        }
        r += br;
    }
    } else {
    for (int r = s; r < end; ++r) {
        const int sv = sorted[r];
        const int t = (sv >= 0) ? (m.sorted_a ? r : (sv / m.topk)) : -1;
        const int ar = (t >= 0 && t < m.Arows) ? t : -1;
        float tot0 = 0.f, tot1 = 0.f;
        if (ar >= 0) {
            const uint8_t* ap = aq + (long)ar * m.ar;
#pragma unroll 1
            for (int g = 0; g < 3; ++g) {
                const int koff = (sub + 8 * g) * 32;
                uint4 w0v = make_uint4(0u, 0u, 0u, 0u), w1v = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s0b = 0x7fu, s1b = 0x7fu;
                if (cok[0]) {
                    if constexpr (NT_W) w0v = mx_ld_nt_u4(wrow[0] + (koff >> 1));
                    else __builtin_memcpy(&w0v, wrow[0] + (koff >> 1), 16);
                    s0b = (uint32_t)srow[0][koff >> 5];
                }
                if (cok[1]) {
                    if constexpr (NT_W) w1v = mx_ld_nt_u4(wrow[1] + (koff >> 1));
                    else __builtin_memcpy(&w1v, wrow[1] + (koff >> 1), 16);
                    s1b = (uint32_t)srow[1][koff >> 5];
                }
                uint4 a0, a1;
                __builtin_memcpy(&a0, ap + koff, 16);
                __builtin_memcpy(&a1, ap + koff + 16, 16);
                const float ai = (AG == 32)
                    ? as[(long)ar * m.asr + (koff >> 5)]
                    : as[(long)ar * m.asr + (koff >> 7)];
                float sub0 = 0.f, sub1 = 0.f;
                dot_a4(sub0, sub1, a0, a1, w0v, w1v);
                if (cok[0]) tot0 += (sub0 * ai) * mx_e8m0(s0b);
                if (cok[1]) tot1 += (sub1 * ai) * mx_e8m0(s1b);
            }
        }
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            tot0 += __shfl_xor(tot0, d, 8);
            tot1 += __shfl_xor(tot1, d, 8);
        }
        if constexpr (FUSE_RELU2_FP8) {
            float v0 = 0.f, v1 = 0.f;
            if (sub == 0) {
                const bool ar_ok = ar >= 0;
                v0 = (cok[0] && ar_ok) ? mx_relu2c_bf16(tot0, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                v1 = (cok[1] && ar_ok) ? mx_relu2c_bf16(tot1, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                sh_amax[wave * 4 + grp] = fmaxf(v0, v1);
            }
            lds_barrier();
            if (sub == 0) {
                float amax = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) amax = fmaxf(amax, sh_amax[i]);
                const float sc = (amax > 0.f)
                    ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                    : 1.f;
                const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.f / sc);
                const int pk = r2d_fp8::cvt_pk_fp8_f32(
                    fminf(fmaxf(v0 * isc, -448.f), 448.f),
                    fminf(fmaxf(v1 * isc, -448.f), 448.f), 0, false);
                uint8_t* qp = (uint8_t*)y_or_q + (long)r * m.yr + n0;
                qp[0] = (uint8_t)(pk & 0xFFu);
                qp[1] = (uint8_t)((pk >> 8) & 0xFFu);
                if (wave == 0 && grp == 0)
                    qs[(long)r * m.qsr + (int)blockIdx.y] = sc;
            }
            if (r + 1 < end) lds_barrier();
        } else {
            if (sub == 0) {
                uint16_t* y = (uint16_t*)y_or_q;
                if (cok[0]) y[(long)r * m.yr + n0 + 0] = (ar >= 0) ? r2d::f32_to_bf16(tot0) : (uint16_t)0;
                if (cok[1]) y[(long)r * m.yr + n0 + 1] = (ar >= 0) ? r2d::f32_to_bf16(tot1) : (uint16_t)0;
            }
        }
    }
    }
}

/* General-K 32-col decode kernel for moe_gemm_q_relu2_fp8 when K != 768. */
template <int AG>
__global__ __launch_bounds__(128) void mx_moe_decode_gen_relu2_fp8_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint8_t* __restrict__ q, float* __restrict__ qs, MxMeta m, int max_act) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int COLS_W = 2;
    __shared__ uint16_t sh_wbase[16];
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ float    sh_amax[16];
    __shared__ int      sh_expert;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub  = lane & 7;
    const int grp  = lane >> 3;
    const int n0   = (int)blockIdx.y * 32 + wave * 8 + grp * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == max_act) {
        if (m.no_zero_tail) return;
        for (int r = live + tid; r < m.T; r += 128)
            qs[(long)r * m.qsr + (int)blockIdx.y] = 1.0f;
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            const int n = n0 + nc;
            if (n < m.N) {
                for (int r = live + sub; r < m.T; r += 8)
                    q[(long)r * m.yr + n] = (uint8_t)0;
            }
        }
        return;
    }

    const int e = mx_compact_expert_128(off, m.experts, live, (int)blockIdx.x,
                                        tid, wave, lane, sh_wbase, sh_expert);
    if (e < 0) return;
    const int s = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s) return;
    sh_e4m3_h[tid]       = mx_e4m3_to_f16((uint32_t)tid);
    sh_e4m3_h[tid + 128] = mx_e4m3_to_f16((uint32_t)(tid + 128));
    __syncthreads();

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int fc  = m.n[cls];
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    bool cok[COLS_W];
    const uint8_t* wrow[COLS_W];
    const uint8_t* srow[COLS_W];
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        cok[nc] = (n < m.N) && (n < fc);
        const int wn = cok[nc] ? n : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }

    auto dot_a4 = [&](float& sub0, float& sub1, const uint4& a0, const uint4& a1,
                      const uint4& w0v, const uint4& w1v) {
        uint32_t ah0, ah1, wh[4];
        ah0 = mx_lut_pair(sh_e4m3_h, a0.x & 255u, (a0.x >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a0.x >> 16) & 255u, a0.x >> 24);
        const uint32_t bh0 = mx_lut_pair(sh_e4m3_h, a0.y & 255u, (a0.y >> 8) & 255u);
        const uint32_t bh1 = mx_lut_pair(sh_e4m3_h, (a0.y >> 16) & 255u, a0.y >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.x, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), bh0, wh[2]), bh1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.x, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), bh0, wh[2]), bh1, wh[3]); }

        ah0 = mx_lut_pair(sh_e4m3_h, a0.z & 255u, (a0.z >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a0.z >> 16) & 255u, a0.z >> 24);
        const uint32_t ch0 = mx_lut_pair(sh_e4m3_h, a0.w & 255u, (a0.w >> 8) & 255u);
        const uint32_t ch1 = mx_lut_pair(sh_e4m3_h, (a0.w >> 16) & 255u, a0.w >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.y, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), ch0, wh[2]), ch1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.y, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), ch0, wh[2]), ch1, wh[3]); }

        ah0 = mx_lut_pair(sh_e4m3_h, a1.x & 255u, (a1.x >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a1.x >> 16) & 255u, a1.x >> 24);
        const uint32_t dh0 = mx_lut_pair(sh_e4m3_h, a1.y & 255u, (a1.y >> 8) & 255u);
        const uint32_t dh1 = mx_lut_pair(sh_e4m3_h, (a1.y >> 16) & 255u, a1.y >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.z, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), dh0, wh[2]), dh1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.z, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), dh0, wh[2]), dh1, wh[3]); }

        ah0 = mx_lut_pair(sh_e4m3_h, a1.z & 255u, (a1.z >> 8) & 255u);
        ah1 = mx_lut_pair(sh_e4m3_h, (a1.z >> 16) & 255u, a1.z >> 24);
        const uint32_t eh0 = mx_lut_pair(sh_e4m3_h, a1.w & 255u, (a1.w >> 8) & 255u);
        const uint32_t eh1 = mx_lut_pair(sh_e4m3_h, (a1.w >> 16) & 255u, a1.w >> 24);
        if (cok[0]) { r2d_mx_frag8_f16(w0v.w, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0, wh[0]), ah1, wh[1]), eh0, wh[2]), eh1, wh[3]); }
        if (cok[1]) { r2d_mx_frag8_f16(w1v.w, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0, wh[0]), ah1, wh[1]), eh0, wh[2]), eh1, wh[3]); }
    };

    for (int r = s; r < end; ++r) {
        const int sv = sorted[r];
        const int t = (sv >= 0) ? (m.sorted_a ? r : (sv / m.topk)) : -1;
        const int ar = (t >= 0 && t < m.Arows) ? t : -1;
        float tot0 = 0.f, tot1 = 0.f;
        if (ar >= 0) {
            const uint8_t* ap = aq + (long)ar * m.ar;
            for (int koff = sub * 32; koff < kc; koff += 256) {
                uint4 w0v = make_uint4(0u, 0u, 0u, 0u), w1v = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s0b = 0x7fu, s1b = 0x7fu;
                if (cok[0]) { __builtin_memcpy(&w0v, wrow[0] + (koff >> 1), 16); s0b = (uint32_t)srow[0][koff >> 5]; }
                if (cok[1]) { __builtin_memcpy(&w1v, wrow[1] + (koff >> 1), 16); s1b = (uint32_t)srow[1][koff >> 5]; }
                uint4 a0, a1;
                __builtin_memcpy(&a0, ap + koff, 16);
                __builtin_memcpy(&a1, ap + koff + 16, 16);
                const float ai = (AG == 32)
                    ? as[(long)ar * m.asr + (koff >> 5)]
                    : as[(long)ar * m.asr + (koff >> 7)];
                float sub0 = 0.f, sub1 = 0.f;
                dot_a4(sub0, sub1, a0, a1, w0v, w1v);
                if (cok[0]) tot0 += (sub0 * ai) * mx_e8m0(s0b);
                if (cok[1]) tot1 += (sub1 * ai) * mx_e8m0(s1b);
            }
        }
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            tot0 += __shfl_xor(tot0, d, 8);
            tot1 += __shfl_xor(tot1, d, 8);
        }
        float v0 = 0.f, v1 = 0.f;
        if (sub == 0) {
            const bool ar_ok = ar >= 0;
            v0 = (cok[0] && ar_ok) ? mx_relu2c_bf16(tot0, m.limit, m.inv_limit, m.relu2_round) : 0.f;
            v1 = (cok[1] && ar_ok) ? mx_relu2c_bf16(tot1, m.limit, m.inv_limit, m.relu2_round) : 0.f;
            sh_amax[wave * 4 + grp] = fmaxf(v0, v1);
        }
        lds_barrier();
        if (sub == 0) {
            float amax = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, sh_amax[i]);
            const float sc = (amax > 0.f)
                ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                : 1.f;
            const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.f / sc);
            const int pk = r2d_fp8::cvt_pk_fp8_f32(
                fminf(fmaxf(v0 * isc, -448.f), 448.f),
                fminf(fmaxf(v1 * isc, -448.f), 448.f), 0, false);
            uint8_t* qp = q + (long)r * m.yr + n0;
            qp[0] = (uint8_t)(pk & 0xFFu);
            qp[1] = (uint8_t)((pk >> 8) & 0xFFu);
            if (wave == 0 && grp == 0)
                qs[(long)r * m.qsr + (int)blockIdx.y] = sc;
        }
        if (r + 1 < end) lds_barrier();
    }
}

/* Wave 11B: LDS-A + multi-row (BR<=4) decode kernel for N<2048, K%1024==0 (768x4096):
 * 256 threads (8 waves x 2 cols = 16 N-rows/WG, 48 WGs/expert). Cooperatively stages up to 4
 * unpacked FP16 activation rows (1024 cols/iter) in 8 KiB LDS (8x fewer A global loads & LUT
 * lookups!), then each wave streams 512B coalesced W chunks per group and unpacks W once for all
 * br rows in the batch. */
template <int AG>
__global__ __launch_bounds__(256) void mx_moe_decode_n768_k4096_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m, int max_act) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    constexpr int COLS_W = 2;
    __shared__ uint16_t sh_wbase[16];
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ int      sh_expert;
    __shared__ __attribute__((aligned(16))) uint32_t sh_a[4][512];
    __shared__ float    sh_as[4][32];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int n0   = (int)blockIdx.y * (8 * COLS_W) + wave * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == max_act) {
        if (m.no_zero_tail) return;
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            const int n = n0 + nc;
            if (n < m.N) {
                for (int r = live + lane; r < m.T; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
            }
        }
        return;
    }

    const int e = mx_compact_expert_256(off, m.experts, live, (int)blockIdx.x,
                                        tid, wave, lane, sh_wbase, sh_expert);
    if (e < 0) return;
    const int s   = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s) return;
    sh_e4m3_h[tid] = mx_e4m3_to_f16((uint32_t)tid);
    lds_barrier();

    const int cls = e & 1;
    const int kc  = m.k[cls];
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    bool cok[COLS_W];
    const uint8_t* wrow[COLS_W];
    const uint8_t* srow[COLS_W];
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        const bool cin = n < m.N;
        const int within = cin ? (n % fy) : 0;
        const int part = cin ? (n / fy) : 0;
        cok[nc] = cin && (within < fc);
        if (cin && !cok[nc]) {
            for (int r = s + lane; r < end; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
        }
        const int wn = cok[nc] ? (part * fc + within) : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }

    for (int r = s; r < end; ) {
        const int br = min(4, end - r);
        int ar_b[4] = { -1, -1, -1, -1 };
        const uint8_t* ap_b[4] = { nullptr, nullptr, nullptr, nullptr };
        for (int bi = 0; bi < br; ++bi) {
            const int sv = sorted[r + bi];
            const int t = (sv >= 0) ? (m.sorted_a ? (r + bi) : (sv / m.topk)) : -1;
            if (t >= 0 && t < m.Arows) {
                ar_b[bi] = t;
                ap_b[bi] = aq + (long)t * m.ar;
            }
        }
        float tot0[4] = { 0.f, 0.f, 0.f, 0.f };
        float tot1[4] = { 0.f, 0.f, 0.f, 0.f };

        for (int kb = 0; kb < kc; kb += 1024) {
            for (int bi = 0; bi < br; ++bi) {
                uint32_t a4b = 0u;
                if (ap_b[bi]) __builtin_memcpy(&a4b, ap_b[bi] + kb + tid * 4, 4);
                sh_a[bi][tid * 2 + 0] = mx_lut_pair(sh_e4m3_h, a4b & 255u, (a4b >> 8) & 255u);
                sh_a[bi][tid * 2 + 1] = mx_lut_pair(sh_e4m3_h, (a4b >> 16) & 255u, a4b >> 24);
                if (tid < 32) {
                    const int gcol = (AG == 32) ? ((kb >> 5) + tid) : ((kb >> 7) + (tid >> 2));
                    sh_as[bi][tid] = (ar_b[bi] >= 0) ? as[(long)ar_b[bi] * m.asr + gcol] : 0.f;
                }
            }
            lds_barrier();

            if (n0 < m.N) {
                const int woff = (kb >> 1) + lane * 16;
                const int soff = (kb >> 5) + lane;
                uint4 w0v = make_uint4(0u, 0u, 0u, 0u), w1v = make_uint4(0u, 0u, 0u, 0u);
                float s0f = 0.f, s1f = 0.f;
                if (cok[0]) { __builtin_memcpy(&w0v, wrow[0] + woff, 16); s0f = mx_e8m0((uint32_t)srow[0][soff]); }
                if (cok[1]) { __builtin_memcpy(&w1v, wrow[1] + woff, 16); s1f = mx_e8m0((uint32_t)srow[1][soff]); }
                const uint32_t w0q[4] = { w0v.x, w0v.y, w0v.z, w0v.w };
                const uint32_t w1q[4] = { w1v.x, w1v.y, w1v.z, w1v.w };
                float sub0[4] = { 0.f, 0.f, 0.f, 0.f };
                float sub1[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t wh0[4], wh1[4];
                    if (cok[0]) r2d_mx_frag8_f16(w0q[q], wh0);
                    if (cok[1]) r2d_mx_frag8_f16(w1q[q], wh1);
                    const int a_off = lane * 16 + q * 4;
                    for (int bi = 0; bi < br; ++bi) {
                        const uint4 av = *reinterpret_cast<const uint4*>(&sh_a[bi][a_off]);
                        if (cok[0]) sub0[bi] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0[bi], av.x, wh0[0]), av.y, wh0[1]), av.z, wh0[2]), av.w, wh0[3]);
                        if (cok[1]) sub1[bi] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1[bi], av.x, wh1[0]), av.y, wh1[1]), av.z, wh1[2]), av.w, wh1[3]);
                    }
                }
                for (int bi = 0; bi < br; ++bi) {
                    const float ai = sh_as[bi][lane];
                    if (cok[0]) tot0[bi] += (sub0[bi] * ai) * s0f;
                    if (cok[1]) tot1[bi] += (sub1[bi] * ai) * s1f;
                }
            }
            if (kb + 1024 < kc) lds_barrier();
        }

        if (n0 < m.N) {
            for (int bi = 0; bi < br; ++bi) {
                const float t0 = r2d_wave_sum(tot0[bi]);
                const float t1 = r2d_wave_sum(tot1[bi]);
                if (lane == 0) {
                    if (cok[0]) y[(long)(r + bi) * m.yr + n0 + 0] = (ar_b[bi] >= 0) ? r2d::f32_to_bf16(t0) : (uint16_t)0;
                    if (cok[1]) y[(long)(r + bi) * m.yr + n0 + 1] = (ar_b[bi] >= 0) ? r2d::f32_to_bf16(t1) : (uint16_t)0;
                }
            }
        }
        r += br;
        if (r < end) lds_barrier();
    }
}

/* Wave 37H axis 1 bit 2: cooperative LDS A + inline e4m3->f16 (zero sh_e4m3_h LUT) for
 * K=768, FUSE_RELU2_FP8=true, AG=32, THR=128. */
template <int AG>
__global__ __launch_bounds__(128) void mx_moe_decode_k768_ldsa_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ y_or_q, float* __restrict__ qs, MxMeta m, int max_act) {
    static_assert(AG == 32, "a_group must be 32");
    constexpr int COLS_W = 2;
    __shared__ uint16_t sh_wbase[16];
    __shared__ float    sh_amax[16];
    __shared__ int      sh_expert;
    __shared__ __attribute__((aligned(16))) uint32_t sh_a[4][384];
    __shared__ float    sh_as[4][24];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub  = lane & 7;
    const int grp  = lane >> 3;
    const int n0   = (int)blockIdx.y * 32 + wave * 8 + grp * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == max_act) {
        if (m.no_zero_tail) return;
        if ((int)blockIdx.y * 32 < m.N) {
            for (int r = live + tid; r < m.T; r += 128)
                qs[(long)r * m.qsr + (int)blockIdx.y] = 1.0f;
        }
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            const int n = n0 + nc;
            if (n < m.N) {
                for (int r = live + sub; r < m.T; r += 8)
                    ((uint8_t*)y_or_q)[(long)r * m.yr + n] = (uint8_t)0;
            }
        }
        return;
    }

    const int e = mx_compact_expert_128(off, m.experts, live, (int)blockIdx.x,
                                        tid, wave, lane, sh_wbase, sh_expert);
    if (e < 0) return;
    const int s = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s) return;

    const int cls = e & 1;
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    bool cok[COLS_W];
    const uint8_t* wrow[COLS_W];
    const uint8_t* srow[COLS_W];
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
        cok[nc] = cin && (within < fc);
        const int wn = cok[nc] ? (part * fc + within) : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }

    for (int r = s; r < end; ) {
        const int rem = end - r;
        const int br = (rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1);
        int ar_b[4] = { -1, -1, -1, -1 };
        float tot0[4] = { 0.f, 0.f, 0.f, 0.f };
        float tot1[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int bi = 0; bi < br; ++bi) {
            const int sv = sorted[r + bi];
            const int t = (sv >= 0) ? (m.sorted_a ? (r + bi) : (sv / m.topk)) : -1;
            const int ar = (t >= 0 && t < m.Arows) ? t : -1;
            ar_b[bi] = ar;
            if (ar >= 0) {
                if (tid < 96) {
                    uint2 a8b;
                    __builtin_memcpy(&a8b, aq + (long)ar * m.ar + tid * 8, 8);
                    sh_a[bi][tid * 4 + 0] = mx_e4m3_pair_f16x2(a8b.x & 255u, (a8b.x >> 8) & 255u);
                    sh_a[bi][tid * 4 + 1] = mx_e4m3_pair_f16x2((a8b.x >> 16) & 255u, a8b.x >> 24);
                    sh_a[bi][tid * 4 + 2] = mx_e4m3_pair_f16x2(a8b.y & 255u, (a8b.y >> 8) & 255u);
                    sh_a[bi][tid * 4 + 3] = mx_e4m3_pair_f16x2((a8b.y >> 16) & 255u, a8b.y >> 24);
                }
                if (tid < 24) {
                    sh_as[bi][tid] = as[(long)ar * m.asr + tid];
                }
            }
        }
        lds_barrier();

#pragma unroll 1
        for (int g = 0; g < 3; ++g) {
            const int grp_k = sub + 8 * g;
            const int koff = grp_k * 32;
            uint4 w0v = make_uint4(0u, 0u, 0u, 0u), w1v = make_uint4(0u, 0u, 0u, 0u);
            float s0f = 0.f, s1f = 0.f;
            if (cok[0]) { w0v = mx_ld_nt_u4(wrow[0] + (koff >> 1)); s0f = mx_e8m0((uint32_t)srow[0][grp_k]); }
            if (cok[1]) { w1v = mx_ld_nt_u4(wrow[1] + (koff >> 1)); s1f = mx_e8m0((uint32_t)srow[1][grp_k]); }
            for (int bi = 0; bi < br; ++bi) {
                if (ar_b[bi] < 0) continue;
                const uint4* sap = reinterpret_cast<const uint4*>(sh_a[bi]) + grp_k * 4;
                const uint4 ah0 = sap[0], ah1 = sap[1], ah2 = sap[2], ah3 = sap[3];
                float sub0 = 0.f, sub1 = 0.f;
                uint32_t wh[4];
                if (cok[0]) {
                    r2d_mx_frag8_f16(w0v.x, wh);
                    sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah0.x, wh[0]), ah0.y, wh[1]), ah0.z, wh[2]), ah0.w, wh[3]);
                }
                if (cok[1]) {
                    r2d_mx_frag8_f16(w1v.x, wh);
                    sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah0.x, wh[0]), ah0.y, wh[1]), ah0.z, wh[2]), ah0.w, wh[3]);
                }
                if (cok[0]) {
                    r2d_mx_frag8_f16(w0v.y, wh);
                    sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah1.x, wh[0]), ah1.y, wh[1]), ah1.z, wh[2]), ah1.w, wh[3]);
                }
                if (cok[1]) {
                    r2d_mx_frag8_f16(w1v.y, wh);
                    sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah1.x, wh[0]), ah1.y, wh[1]), ah1.z, wh[2]), ah1.w, wh[3]);
                }
                if (cok[0]) {
                    r2d_mx_frag8_f16(w0v.z, wh);
                    sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah2.x, wh[0]), ah2.y, wh[1]), ah2.z, wh[2]), ah2.w, wh[3]);
                }
                if (cok[1]) {
                    r2d_mx_frag8_f16(w1v.z, wh);
                    sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah2.x, wh[0]), ah2.y, wh[1]), ah2.z, wh[2]), ah2.w, wh[3]);
                }
                if (cok[0]) {
                    r2d_mx_frag8_f16(w0v.w, wh);
                    sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah3.x, wh[0]), ah3.y, wh[1]), ah3.z, wh[2]), ah3.w, wh[3]);
                }
                if (cok[1]) {
                    r2d_mx_frag8_f16(w1v.w, wh);
                    sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah3.x, wh[0]), ah3.y, wh[1]), ah3.z, wh[2]), ah3.w, wh[3]);
                }
                const float ai = sh_as[bi][grp_k];
                if (cok[0]) tot0[bi] += (sub0 * ai) * s0f;
                if (cok[1]) tot1[bi] += (sub1 * ai) * s1f;
            }
        }

        for (int bi = 0; bi < br; ++bi) {
            float t0 = tot0[bi], t1 = tot1[bi];
            t0 += r2d_xor_lane<4>(t0); t1 += r2d_xor_lane<4>(t1);
            t0 += r2d_xor_lane<2>(t0); t1 += r2d_xor_lane<2>(t1);
            t0 += r2d_xor_lane<1>(t0); t1 += r2d_xor_lane<1>(t1);
            float v0 = 0.f, v1 = 0.f;
            if (sub == 0) {
                const bool ar_ok = ar_b[bi] >= 0;
                v0 = (cok[0] && ar_ok) ? mx_relu2c_bf16(t0, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                v1 = (cok[1] && ar_ok) ? mx_relu2c_bf16(t1, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                sh_amax[wave * 4 + grp] = fmaxf(v0, v1);
            }
            lds_barrier();
            if (sub == 0) {
                float amax = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) amax = fmaxf(amax, sh_amax[i]);
                const float sc = (amax > 0.f)
                    ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                    : 1.f;
                const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.f / sc);
                const int pk = r2d_fp8::cvt_pk_fp8_f32(
                    fminf(fmaxf(v0 * isc, -448.f), 448.f),
                    fminf(fmaxf(v1 * isc, -448.f), 448.f), 0, false);
                uint8_t* qp = (uint8_t*)y_or_q + (long)(r + bi) * m.yr + n0;
                qp[0] = (uint8_t)(pk & 0xFFu);
                qp[1] = (uint8_t)((pk >> 8) & 0xFFu);
                if (wave == 0 && grp == 0)
                    qs[(long)(r + bi) * m.qsr + (int)blockIdx.y] = sc;
            }
            if (bi + 1 < br || r + br < end) lds_barrier();
        }
        r += br;
    }
}

/* Dedicated K=1024 decode kernel (e.g. Mistral-5-Nano TP4 down N=768, K=1024):
 * - Hoists W + E8M0 scale loads out of the token loop (zero redundant NT DRAM re-reads on
 *   multi-token experts).
 * - Streams activation uint4 halves sequentially (a0 then a1) to keep live VGPRs low (no spill,
 *   full occupancy on both unif and skew routing).
 * - Uses gfx1030 ds_read_u16 + ds_read_u16_d16_hi (with memory clobber so LLVM never hoists
 *   above lds_barrier) to pack 2x E4M3->FP16 LUT lookups directly into 1 VGPR. */
__device__ __forceinline__ uint32_t mx_lut_pair_d16(const uint16_t* lut, uint32_t lo, uint32_t hi) {
    return (uint32_t)lut[lo] | ((uint32_t)lut[hi] << 16);
}

/* Prevents LLVM LICM from hoisting 32..64 unpacked FP16 weight VGPRs out of row loops
 * (zero emitted instructions; keeps w packed as 4 VGPRs/col for max wave occupancy). */
__device__ __forceinline__ void mx_frag8_f16_local(uint32_t dw, uint32_t* wh) {
#ifdef __HIP_DEVICE_COMPILE__
    __asm__ volatile("" : "+v"(dw));
#endif
    r2d_mx_frag8_f16(dw, wh);
}

template <int COLS_W, int AG, bool NT_W = false, int THR = 256>
__global__ __launch_bounds__(THR)
void mx_moe_decode_k1024_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m, int max_act) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    __shared__ uint16_t sh_wbase[16];
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ int      sh_expert;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int n0 = (int)blockIdx.y * ((THR / 32) * COLS_W) + wave * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == max_act) {
        if (m.no_zero_tail) return;
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            const int n = n0 + nc;
            if (n < m.N) {
                for (int r = live + lane; r < m.T; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
            }
        }
        return;
    }

    if constexpr (THR == 128) {
        sh_e4m3_h[tid]       = mx_e4m3_to_f16((uint32_t)tid);
        sh_e4m3_h[tid + 128] = mx_e4m3_to_f16((uint32_t)(tid + 128));
    } else {
        sh_e4m3_h[tid] = mx_e4m3_to_f16((uint32_t)tid);
    }
    const int e = (THR == 128)
        ? mx_compact_expert_128(off, m.experts, live, (int)blockIdx.x,
                                tid, wave, lane, sh_wbase, sh_expert)
        : mx_compact_expert_256(off, m.experts, live, (int)blockIdx.x,
                                tid, wave, lane, sh_wbase, sh_expert);
    if (e < 0) return;
    const int s = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s || n0 >= m.N) return;

    const int cls = e & 1, kc = m.k[cls];
    const int fy = m.N / m.parts;
    const int fc = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    bool cok[COLS_W];
    const uint8_t* wrow[COLS_W];
    const uint8_t* srow[COLS_W];
    bool any_col = false;
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
        cok[nc] = cin && (within < fc);
        if (cin && !cok[nc]) {
            for (int r = s + lane; r < end; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
        }
        any_col = any_col || cok[nc];
        const int wn = cok[nc] ? (part * fc + within) : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }
    if (!any_col) return;

    const int koff = 32 * lane;
    // Issue first row's activation loads in parallel with hoisted W/scale loads!
    uint4 w_hoist[COLS_W];
    uint32_t s_hoist[COLS_W];
    float sb_hoist[COLS_W];
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        w_hoist[nc] = make_uint4(0u, 0u, 0u, 0u);
        s_hoist[nc] = 0x7fu;
        sb_hoist[nc] = 0.f;
    }
    bool w_loaded = false;
    (void)kc;
    for (int r = s; r < end; ++r) {
        const int sv = sorted[r];
        const int t = (sv >= 0) ? (m.sorted_a ? r : (sv / m.topk)) : -1;
        const int ar = (t >= 0 && t < m.Arows) ? t : -1;
        float tot[COLS_W];
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) tot[nc] = 0.f;
        if (ar >= 0) {
            const uint8_t* ap = aq + (long)ar * m.ar + koff;
            uint4 a0, a1;
            __builtin_memcpy(&a0, ap, 16);
            __builtin_memcpy(&a1, ap + 16, 16);
            const float ai = (AG == 32)
                ? as[(long)ar * m.asr + (koff >> 5)]
                : as[(long)ar * m.asr + (koff >> 7)];
            if (!w_loaded) {
#pragma unroll
                for (int nc = 0; nc < COLS_W; ++nc) {
                    if (cok[nc]) {
                        if constexpr (NT_W) w_hoist[nc] = mx_ld_nt_u4(wrow[nc] + (koff >> 1));
                        else __builtin_memcpy(&w_hoist[nc], wrow[nc] + (koff >> 1), 16);
                        s_hoist[nc] = (uint32_t)srow[nc][koff >> 5];
                    }
                }
            }
            float sub[COLS_W];
#pragma unroll
            for (int nc = 0; nc < COLS_W; ++nc) sub[nc] = 0.f;
            {
                const uint32_t ah_x0 = mx_lut_pair_d16(sh_e4m3_h, a0.x & 255u, (a0.x >> 8) & 255u);
                const uint32_t ah_x1 = mx_lut_pair_d16(sh_e4m3_h, (a0.x >> 16) & 255u, a0.x >> 24);
                const uint32_t ah_y0 = mx_lut_pair_d16(sh_e4m3_h, a0.y & 255u, (a0.y >> 8) & 255u);
                const uint32_t ah_y1 = mx_lut_pair_d16(sh_e4m3_h, (a0.y >> 16) & 255u, a0.y >> 24);
#pragma unroll
                for (int nc = 0; nc < COLS_W; ++nc) {
                    if (!cok[nc]) continue;
                    uint32_t wh[4]; r2d_mx_frag8_f16(w_hoist[nc].x, wh);
                    sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                }
            }
            {
                const uint32_t ah_x0 = mx_lut_pair_d16(sh_e4m3_h, a0.z & 255u, (a0.z >> 8) & 255u);
                const uint32_t ah_x1 = mx_lut_pair_d16(sh_e4m3_h, (a0.z >> 16) & 255u, a0.z >> 24);
                const uint32_t ah_y0 = mx_lut_pair_d16(sh_e4m3_h, a0.w & 255u, (a0.w >> 8) & 255u);
                const uint32_t ah_y1 = mx_lut_pair_d16(sh_e4m3_h, (a0.w >> 16) & 255u, a0.w >> 24);
#pragma unroll
                for (int nc = 0; nc < COLS_W; ++nc) {
                    if (!cok[nc]) continue;
                    uint32_t wh[4]; r2d_mx_frag8_f16(w_hoist[nc].y, wh);
                    sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                }
            }
            {
                const uint32_t ah_x0 = mx_lut_pair_d16(sh_e4m3_h, a1.x & 255u, (a1.x >> 8) & 255u);
                const uint32_t ah_x1 = mx_lut_pair_d16(sh_e4m3_h, (a1.x >> 16) & 255u, a1.x >> 24);
                const uint32_t ah_y0 = mx_lut_pair_d16(sh_e4m3_h, a1.y & 255u, (a1.y >> 8) & 255u);
                const uint32_t ah_y1 = mx_lut_pair_d16(sh_e4m3_h, (a1.y >> 16) & 255u, a1.y >> 24);
#pragma unroll
                for (int nc = 0; nc < COLS_W; ++nc) {
                    if (!cok[nc]) continue;
                    uint32_t wh[4]; r2d_mx_frag8_f16(w_hoist[nc].z, wh);
                    sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                }
            }
            {
                const uint32_t ah_x0 = mx_lut_pair_d16(sh_e4m3_h, a1.z & 255u, (a1.z >> 8) & 255u);
                const uint32_t ah_x1 = mx_lut_pair_d16(sh_e4m3_h, (a1.z >> 16) & 255u, a1.z >> 24);
                const uint32_t ah_y0 = mx_lut_pair_d16(sh_e4m3_h, a1.w & 255u, (a1.w >> 8) & 255u);
                const uint32_t ah_y1 = mx_lut_pair_d16(sh_e4m3_h, (a1.w >> 16) & 255u, a1.w >> 24);
#pragma unroll
                for (int nc = 0; nc < COLS_W; ++nc) {
                    if (!cok[nc]) continue;
                    uint32_t wh[4]; r2d_mx_frag8_f16(w_hoist[nc].w, wh);
                    sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                }
            }
            if (!w_loaded) {
#pragma unroll
                for (int nc = 0; nc < COLS_W; ++nc) sb_hoist[nc] = mx_e8m0(s_hoist[nc]);
                w_loaded = true;
            }
#pragma unroll
            for (int nc = 0; nc < COLS_W; ++nc) {
                if (cok[nc]) tot[nc] = (sub[nc] * ai) * sb_hoist[nc];
            }
        }
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            if (!cok[nc]) continue;
            const float sum = r2d_wave_sum(tot[nc]);
            if (lane == 0)
                y[(long)r * m.yr + n0 + nc] = (ar >= 0) ? r2d::f32_to_bf16(sum) : (uint16_t)0;
        }
    }
}

/* Native gfx1030 wave32 4-lane sub-grouped v_dot2_f32_f16 decode kernel for small/decode batches
 * ((long)m.T <= 4L * m.experts && m.experts <= 256):
 * 4 waves x 32 lanes = 128 threads; each wave computes COLS_W output columns (COLS_W=2 for N<2048,
 * COLS_W=4 for N>=2048 to halve empty-expert blocks and activation loads).
 * Within each wave32, 8 groups of 4 consecutive lanes process 8 E8M0 blocks (256 K-elements) in
 * parallel: each lane loads 1 coalesced uint32_t of W (128B/wave, ZERO weight shuffles) and 1
 * coalesced uint2 of A (256B/wave), runs 4x bit-exact FP16 v_dot2_f32_f16, reduces its 32-K group
 * with just 2 xor-shuffles (<2>, <1>), and folds (sub * act) * sb once per group with only a single
 * 3-shuffle reduction (<16>, <8>, <4>) at the end of K. Double-buffers 256-K W+scales across steps. */
template <int COLS_W, int AG, bool NT_W = false, int THR = 128>
__global__ __launch_bounds__(THR) void mx_moe_decode_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    uint16_t* __restrict__ y, MxMeta m, int max_act) {
    static_assert(AG == 32 || AG == 128, "a_group must be 32 or 128");
    static_assert(THR == 128 || THR == 256, "supported THR");
    __shared__ uint16_t sh_wbase[16];
    __shared__ uint16_t sh_e4m3_h[256];
    __shared__ int      sh_expert;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int n0 = (int)blockIdx.y * ((THR / 32) * COLS_W) + wave * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == max_act) {
        if (m.no_zero_tail) return;
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            const int n = n0 + nc;
            if (n < m.N) {
                for (int r = live + lane; r < m.T; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
            }
        }
        return;
    }

    if constexpr (THR == 128) {
        sh_e4m3_h[tid]       = mx_e4m3_to_f16((uint32_t)tid);
        sh_e4m3_h[tid + 128] = mx_e4m3_to_f16((uint32_t)(tid + 128));
    } else {
        sh_e4m3_h[tid] = mx_e4m3_to_f16((uint32_t)tid);
    }
    const int e = (THR == 128)
        ? mx_compact_expert_128(off, m.experts, live, (int)blockIdx.x,
                                tid, wave, lane, sh_wbase, sh_expert)
        : mx_compact_expert_256(off, m.experts, live, (int)blockIdx.x,
                                tid, wave, lane, sh_wbase, sh_expert);
    if (e < 0) return;
    const int s = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s) return;
    if (n0 >= m.N) return;

    const int cls = e & 1, kc = m.k[cls];
    const int fy = m.N / m.parts;
    const int fc = m.n[cls] / m.parts;
    const uint8_t* wbase = mx_entry(cls ? w1 : w0, m.wstep[cls], e >> 1);
    const uint8_t* sbase = mx_entry(cls ? s1 : s0, m.sstep[cls], e >> 1);

    bool cok[COLS_W];
    const uint8_t* wrow[COLS_W];
    const uint8_t* srow[COLS_W];
    bool any_col = false;
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
        cok[nc] = cin && (within < fc);
        if (cin && !cok[nc]) {
            for (int r = s + lane; r < end; r += 32) y[(long)r * m.yr + n] = (uint16_t)0;
        }
        any_col = any_col || cok[nc];
        const int wn = cok[nc] ? (part * fc + within) : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }
    if (!any_col) return;

    /* Single-row loop with 512B sh_e4m3_h LUT: cuts VGPRs from 158 -> <=112 (8 waves/SIMD)
     * for full HBM2 MLP on decode. */
    for (int r = s; r < end; ++r) {
        const int sv = sorted[r];
        const int t = (sv >= 0) ? (m.sorted_a ? r : (sv / m.topk)) : -1;
        const int ar = (t >= 0 && t < m.Arows) ? t : -1;
        float tot[COLS_W];
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) tot[nc] = 0.f;
        if (ar >= 0) {
            const uint8_t* ap = aq + (long)ar * m.ar;
#pragma unroll 1
            for (int kb = 0; kb < kc; kb += 1024) {
                const int koff = kb + 32 * lane;
                if (koff < kc) {
                    uint4 a0, a1;
                    __builtin_memcpy(&a0, ap + koff, 16);
                    __builtin_memcpy(&a1, ap + koff + 16, 16);
                    const float ai = (AG == 32)
                        ? as[(long)ar * m.asr + (koff >> 5)]
                        : as[(long)ar * m.asr + (koff >> 7)];
                    uint4 w_cur[COLS_W];
                    uint32_t s_cur[COLS_W];
#pragma unroll
                    for (int nc = 0; nc < COLS_W; ++nc) {
                        w_cur[nc] = make_uint4(0u, 0u, 0u, 0u);
                        s_cur[nc] = 0x7fu;
                        if (cok[nc]) {
                            if constexpr (NT_W) w_cur[nc] = mx_ld_nt_u4(wrow[nc] + (koff >> 1));
                            else __builtin_memcpy(&w_cur[nc], wrow[nc] + (koff >> 1), 16);
                            s_cur[nc] = (uint32_t)srow[nc][koff >> 5];
                        }
                    }
                    float sub[COLS_W];
#pragma unroll
                    for (int nc = 0; nc < COLS_W; ++nc) sub[nc] = 0.f;
                    {
                        const uint32_t ah_x0 = mx_lut_pair(sh_e4m3_h, a0.x & 255u, (a0.x >> 8) & 255u);
                        const uint32_t ah_x1 = mx_lut_pair(sh_e4m3_h, (a0.x >> 16) & 255u, a0.x >> 24);
                        const uint32_t ah_y0 = mx_lut_pair(sh_e4m3_h, a0.y & 255u, (a0.y >> 8) & 255u);
                        const uint32_t ah_y1 = mx_lut_pair(sh_e4m3_h, (a0.y >> 16) & 255u, a0.y >> 24);
#pragma unroll
                        for (int nc = 0; nc < COLS_W; ++nc) {
                            if (!cok[nc]) continue;
                            uint32_t wh[4];
                            r2d_mx_frag8_f16(w_cur[nc].x, wh);
                            sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                        }
                    }
                    {
                        const uint32_t ah_x0 = mx_lut_pair(sh_e4m3_h, a0.z & 255u, (a0.z >> 8) & 255u);
                        const uint32_t ah_x1 = mx_lut_pair(sh_e4m3_h, (a0.z >> 16) & 255u, a0.z >> 24);
                        const uint32_t ah_y0 = mx_lut_pair(sh_e4m3_h, a0.w & 255u, (a0.w >> 8) & 255u);
                        const uint32_t ah_y1 = mx_lut_pair(sh_e4m3_h, (a0.w >> 16) & 255u, a0.w >> 24);
#pragma unroll
                        for (int nc = 0; nc < COLS_W; ++nc) {
                            if (!cok[nc]) continue;
                            uint32_t wh[4];
                            r2d_mx_frag8_f16(w_cur[nc].y, wh);
                            sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                        }
                    }
                    {
                        const uint32_t ah_x0 = mx_lut_pair(sh_e4m3_h, a1.x & 255u, (a1.x >> 8) & 255u);
                        const uint32_t ah_x1 = mx_lut_pair(sh_e4m3_h, (a1.x >> 16) & 255u, a1.x >> 24);
                        const uint32_t ah_y0 = mx_lut_pair(sh_e4m3_h, a1.y & 255u, (a1.y >> 8) & 255u);
                        const uint32_t ah_y1 = mx_lut_pair(sh_e4m3_h, (a1.y >> 16) & 255u, a1.y >> 24);
#pragma unroll
                        for (int nc = 0; nc < COLS_W; ++nc) {
                            if (!cok[nc]) continue;
                            uint32_t wh[4];
                            r2d_mx_frag8_f16(w_cur[nc].z, wh);
                            sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                        }
                    }
                    {
                        const uint32_t ah_x0 = mx_lut_pair(sh_e4m3_h, a1.z & 255u, (a1.z >> 8) & 255u);
                        const uint32_t ah_x1 = mx_lut_pair(sh_e4m3_h, (a1.z >> 16) & 255u, a1.z >> 24);
                        const uint32_t ah_y0 = mx_lut_pair(sh_e4m3_h, a1.w & 255u, (a1.w >> 8) & 255u);
                        const uint32_t ah_y1 = mx_lut_pair(sh_e4m3_h, (a1.w >> 16) & 255u, a1.w >> 24);
#pragma unroll
                        for (int nc = 0; nc < COLS_W; ++nc) {
                            if (!cok[nc]) continue;
                            uint32_t wh[4];
                            r2d_mx_frag8_f16(w_cur[nc].w, wh);
                            sub[nc] = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub[nc], ah_x0, wh[0]), ah_x1, wh[1]), ah_y0, wh[2]), ah_y1, wh[3]);
                        }
                    }
#pragma unroll
                    for (int nc = 0; nc < COLS_W; ++nc) {
                        if (cok[nc]) tot[nc] += (sub[nc] * ai) * mx_e8m0(s_cur[nc]);
                    }
                }
            }
        }
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            if (!cok[nc]) continue;
            const float sum = r2d_wave_sum(tot[nc]);
            if (lane == 0)
                y[(long)r * m.yr + n0 + nc] = (ar >= 0) ? r2d::f32_to_bf16(sum) : (uint16_t)0;
        }
    }
}


/* E40 (W37P mxu3): THR=256 (64 cols/WG = 2 FP8 scale groups, halving mx_compact_expert scans
 * and doubling sh_a reuse), br<=2 weight reuse, streaming ah 1 uint4 at a time (V=80, 12 w/SIMD,
 * LDS=3428B, SCR=0, VS=0, SS=0). Beats k768_ldsa (V=95, 10 w/SIMD) by -38 us/vs (-40 us d3). */
template <int AG>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 16)))
void mx_moe_decode_k768_ldsa_r2_256_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const void* w0, const void* s0,
    const void* w1, const void* s1, const int* __restrict__ sorted, const int* __restrict__ off,
    void* __restrict__ y_or_q, float* __restrict__ qs, MxMeta m, int max_act) {
    static_assert(AG == 32, "a_group must be 32");
    constexpr int COLS_W = 2;
    __shared__ uint16_t sh_wbase[16];
    __shared__ float    sh_amax[2][16];
    __shared__ int      sh_expert;
    __shared__ __attribute__((aligned(16))) uint32_t sh_a[2][384];
    __shared__ float    sh_as[2][24];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int g32  = wave >> 2;
    const int lw   = wave & 3;
    const int sub  = lane & 7;
    const int grp  = lane >> 3;
    const int n0   = (int)blockIdx.y * 64 + wave * 8 + grp * COLS_W;
    const int live = max(0, min(off[m.experts], m.T));
    if ((int)blockIdx.x == max_act) {
        if (m.no_zero_tail) return;
#pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            const int gidx = (int)blockIdx.y * 2 + gi;
            if (gidx * 32 < m.N) {
                for (int r = live + tid; r < m.T; r += 256)
                    qs[(long)r * m.qsr + gidx] = 1.0f;
            }
        }
#pragma unroll
        for (int nc = 0; nc < COLS_W; ++nc) {
            const int n = n0 + nc;
            if (n < m.N) {
                for (int r = live + sub; r < m.T; r += 8)
                    ((uint8_t*)y_or_q)[(long)r * m.yr + n] = (uint8_t)0;
            }
        }
        return;
    }

    const int e = mx_compact_expert_256(off, m.experts, live, (int)blockIdx.x,
                                        tid, wave, lane, sh_wbase, sh_expert);
    if (e < 0) return;
    const int s = max(0, off[e]);
    const int end = min(off[e + 1], live);
    if (end <= s) return;

    const int cls = e & 1;
    const int fy  = m.N / m.parts;
    const int fc  = m.n[cls] / m.parts;
    mx_gptr_t wbase = mx_entry_g(cls ? w1 : w0, m.wstep[cls], e >> 1);
    mx_gptr_t sbase = mx_entry_g(cls ? s1 : s0, m.sstep[cls], e >> 1);
    const bool w_al = (((uintptr_t)wbase | (uintptr_t)m.wrow[cls]) & 15u) == 0u;

    bool cok[COLS_W];
    mx_gptr_t wrow[COLS_W];
    mx_gptr_t srow[COLS_W];
#pragma unroll
    for (int nc = 0; nc < COLS_W; ++nc) {
        const int n = n0 + nc;
        const bool cin = n < m.N;
        const int part = cin ? (n / fy) : 0;
        const int within = cin ? (n % fy) : 0;
        cok[nc] = cin && (within < fc);
        const int wn = cok[nc] ? (part * fc + within) : 0;
        wrow[nc] = wbase + (long)wn * m.wrow[cls];
        srow[nc] = sbase + (long)wn * m.srow[cls];
    }

    auto ld_w = [&](mx_gptr_t p) __attribute__((always_inline)) -> uint4 {
        if (w_al) return mx_ld_nt_g_u4(p);
        uint4 out;
        __builtin_memcpy(&out, (const uint8_t*)p, 16);
        return out;
    };

    for (int r = s; r < end; ) {
        const int br = (end - r >= 2) ? 2 : 1;
        int ar_b[2] = { -1, -1 };
        float tot0[2] = { 0.f, 0.f };
        float tot1[2] = { 0.f, 0.f };
        // Overlap g=0 weight + scale DRAM loads with activation load, E4M3->FP16, and lds_barrier!
        uint4 w0_cur = make_uint4(0u, 0u, 0u, 0u), w1_cur = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_cur = 0x7fu, s1_cur = 0x7fu;
        if (cok[0]) { w0_cur = ld_w(wrow[0] + (sub * 16)); s0_cur = (uint32_t)mx_ld_g_u8(srow[0] + sub); }
        if (cok[1]) { w1_cur = ld_w(wrow[1] + (sub * 16)); s1_cur = (uint32_t)mx_ld_g_u8(srow[1] + sub); }
        for (int bi = 0; bi < br; ++bi) {
            const int sv = sorted[r + bi];
            const int t = (sv >= 0) ? (m.sorted_a ? (r + bi) : (sv / m.topk)) : -1;
            const int ar = (t >= 0 && t < m.Arows) ? t : -1;
            ar_b[bi] = ar;
            if (ar >= 0) {
                if (tid < 96) {
                    uint2 a8b;
                    __builtin_memcpy(&a8b, aq + (long)ar * m.ar + tid * 8, 8);
                    uint32_t ah0, ah1;
                    mx_e4m3x4_to_f16x2_exact(a8b.x, ah0, ah1);
                    sh_a[bi][tid * 4 + 0] = ah0;
                    sh_a[bi][tid * 4 + 1] = ah1;
                    mx_e4m3x4_to_f16x2_exact(a8b.y, ah0, ah1);
                    sh_a[bi][tid * 4 + 2] = ah0;
                    sh_a[bi][tid * 4 + 3] = ah1;
                }
                if (tid < 24) sh_as[bi][tid] = as[(long)ar * m.asr + tid];
            }
        }
        lds_barrier();

#pragma unroll 1
        for (int g = 0; g < 3; ++g) {
            const int grp_k = sub + 8 * g;
            const uint4 w0v = w0_cur, w1v = w1_cur;
            const float s0f = mx_e8m0(s0_cur), s1f = mx_e8m0(s1_cur);
            if (g + 1 < 3) {
                const int nxt_k = grp_k + 8;
                if (cok[0]) { w0_cur = ld_w(wrow[0] + (nxt_k * 16)); s0_cur = (uint32_t)mx_ld_g_u8(srow[0] + nxt_k); }
                if (cok[1]) { w1_cur = ld_w(wrow[1] + (nxt_k * 16)); s1_cur = (uint32_t)mx_ld_g_u8(srow[1] + nxt_k); }
            }
            for (int bi = 0; bi < br; ++bi) {
                if (ar_b[bi] < 0) continue;
                const uint4* sap = reinterpret_cast<const uint4*>(sh_a[bi]) + grp_k * 4;
                float sub0 = 0.f, sub1 = 0.f;
                uint4 ah_a = sap[0], ah_b;
                {
                    uint32_t wh[4];
                    if (cok[0]) { mx_frag8_f16_local(w0v.x, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah_a.x, wh[0]), ah_a.y, wh[1]), ah_a.z, wh[2]), ah_a.w, wh[3]); }
                    if (cok[1]) { mx_frag8_f16_local(w1v.x, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah_a.x, wh[0]), ah_a.y, wh[1]), ah_a.z, wh[2]), ah_a.w, wh[3]); }
                }
                ah_b = sap[1];
                {
                    uint32_t wh[4];
                    if (cok[0]) { mx_frag8_f16_local(w0v.y, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah_b.x, wh[0]), ah_b.y, wh[1]), ah_b.z, wh[2]), ah_b.w, wh[3]); }
                    if (cok[1]) { mx_frag8_f16_local(w1v.y, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah_b.x, wh[0]), ah_b.y, wh[1]), ah_b.z, wh[2]), ah_b.w, wh[3]); }
                }
                ah_a = sap[2];
                {
                    uint32_t wh[4];
                    if (cok[0]) { mx_frag8_f16_local(w0v.z, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah_a.x, wh[0]), ah_a.y, wh[1]), ah_a.z, wh[2]), ah_a.w, wh[3]); }
                    if (cok[1]) { mx_frag8_f16_local(w1v.z, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah_a.x, wh[0]), ah_a.y, wh[1]), ah_a.z, wh[2]), ah_a.w, wh[3]); }
                }
                ah_b = sap[3];
                {
                    uint32_t wh[4];
                    if (cok[0]) { mx_frag8_f16_local(w0v.w, wh); sub0 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub0, ah_b.x, wh[0]), ah_b.y, wh[1]), ah_b.z, wh[2]), ah_b.w, wh[3]); }
                    if (cok[1]) { mx_frag8_f16_local(w1v.w, wh); sub1 = mx_fdot2(mx_fdot2(mx_fdot2(mx_fdot2(sub1, ah_b.x, wh[0]), ah_b.y, wh[1]), ah_b.z, wh[2]), ah_b.w, wh[3]); }
                }
                const float ai = sh_as[bi][grp_k];
                if (cok[0]) tot0[bi] += (sub0 * ai) * s0f;
                if (cok[1]) tot1[bi] += (sub1 * ai) * s1f;
            }
        }

        for (int bi = 0; bi < br; ++bi) {
            float t0 = tot0[bi], t1 = tot1[bi];
            t0 += r2d_xor_lane<4>(t0); t1 += r2d_xor_lane<4>(t1);
            t0 += r2d_xor_lane<2>(t0); t1 += r2d_xor_lane<2>(t1);
            t0 += r2d_xor_lane<1>(t0); t1 += r2d_xor_lane<1>(t1);
            float v0 = 0.f, v1 = 0.f;
            if (sub == 0) {
                const bool ar_ok = ar_b[bi] >= 0;
                v0 = (cok[0] && ar_ok) ? mx_relu2c_bf16(t0, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                v1 = (cok[1] && ar_ok) ? mx_relu2c_bf16(t1, m.limit, m.inv_limit, m.relu2_round) : 0.f;
                sh_amax[g32][lw * 4 + grp] = fmaxf(v0, v1);
            }
            lds_barrier();
            if (sub == 0) {
                float amax = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) amax = fmaxf(amax, sh_amax[g32][i]);
                const float sc = (amax > 0.f)
                    ? (m.ue8m0 ? mx_ue8m0_ceil(amax * (1.f / 448.f)) : amax * (1.f / 448.f))
                    : 1.f;
                const float isc = m.ue8m0 ? mx_ue8m0_inv(sc) : (1.f / sc);
                const int pk = r2d_fp8::cvt_pk_fp8_f32(
                    fminf(fmaxf(v0 * isc, -448.f), 448.f),
                    fminf(fmaxf(v1 * isc, -448.f), 448.f), 0, false);
                if (n0 < m.N)
                    *(uint16_t*)((uint8_t*)y_or_q + (long)(r + bi) * m.yr + n0) = (uint16_t)pk;
                const int gidx = (int)blockIdx.y * 2 + g32;
                if (lw == 0 && grp == 0 && gidx * 32 < m.N)
                    qs[(long)(r + bi) * m.qsr + gidx] = sc;
            }
            if (bi + 1 < br || r + br < end) lds_barrier();
        }
        r += br;
    }
}

/* The expert-parity table a weight or exponent plane is stored in: [e][n][k] with the parity's
 * own n and k, `bits` wide, and either a pointer table or one plane per (ne + 1 - q) / 2 experts. */
int mx_table(const RadTensor* t, uint32_t dtype, int bits, long experts, long n, long k,
             long* step, int* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > INT_MAX)
        return R2D_NO(RAD_E_SHAPE);
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return R2D_NO(RAD_E_STRIDE);
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}

int mx_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R2D_NO(RAD_E_INVAL);
    const RadTensor* aq = rad_arg_in(a, 0);
    const RadTensor* as = rad_arg_in(a, 1);
    const RadTensor* sorted = rad_arg_in(a, 4);
    const RadTensor* off = rad_arg_in(a, 5);
    const RadTensor* y = rad_arg_in(a, 8);
    if (!aq || !as || !sorted || !off || !y) return R2D_NO(RAD_E_INVAL);
    MxMeta m{};
    const long n0 = r2d_geti_or(a, "N", 0), k0 = r2d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r2d_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, r2d_geti_or(a, "K_odd", k0) };
    const long ne = r2d_geti_or(a, "n_expert", 0), top = r2d_geti_or(a, "top_k", 0),
               parts = r2d_geti_or(a, "parts", 1);
    /* `group` is the weight/outer scale parameter (128); `a_group` is the activation scale's block
     * along K (128 or 32 for MXFP8). The weight E8M0 exponent group is fixed at 32. */
    const long a_group = r2d_geti_or(a, "a_group", MX_AS_GROUP);
    if (a_group != 128 && a_group != 32) return R2D_NO(RAD_E_SHAPE);
    if (ne < 2 || ne > 512 || top < 1 || top > ne || parts < 1 || parts > INT_MAX ||
        r2d_geti_or(a, "group", 0) != MX_AS_GROUP)
        return R2D_NO(RAD_E_SHAPE);
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts)
            return R2D_NO(RAD_E_SHAPE);
        m.n[q] = (int)nn[q];
        m.k[q] = (int)kk[q];
        int rc = mx_table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &m.wstep[q],
                          &m.wrow[q]);
        if (rc < 0) return rc;
        const uint32_t dt = s[q] ? s[q]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return R2D_NO(RAD_E_DTYPE);
        rc = mx_table(s[q], dt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &m.sstep[q], &m.srow[q]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    const long as_cols = m.K / a_group;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != as_cols || as->stride[1] != 1 || as->stride[0] < as_cols ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] != m.N ||
        y->stride[1] != 1 || y->stride[0] < m.N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return R2D_NO(RAD_E_SHAPE);
    const char* ord = r2d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return R2D_NO(RAD_E_INVAL);
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)y->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return R2D_NO(RAD_E_SHAPE);
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.no_zero_tail = r2d_geti_or(a, "no_zero_tail", 0) != 0 ? 1 : 0;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = y->stride[0];
    hipStream_t st = (hipStream_t)stream;
    const bool dec_k768 = (m.k[0] == 768 && m.k[1] == 768);
    const bool dec_n768_k4k = (m.N < 2048 && (m.k[0] % 1024) == 0 && (m.k[1] % 1024) == 0 &&
                               m.k[0] >= 2048 && m.k[1] >= 2048 && m.T >= 160);
    const bool dec_narrow = m.N < 2048;
    const bool dec_narrow_256 = (dec_narrow && !dec_k768 && !dec_n768_k4k && a_group == 32);
    const long gy_dec = dec_k768 ? (((long)m.N + 31) / 32)
                      : dec_n768_k4k ? (((long)m.N + 15) / 16)
                      : (dec_narrow ? (dec_narrow_256 ? (((long)m.N + 15) / 16) : (((long)m.N + 7) / 8))
                                    : (((long)m.N + 15) / 16));
    if ((long)m.T <= 4L * (long)m.experts && m.T <= 512 && m.experts <= 512 && gy_dec >= 1 && gy_dec <= 65535L) {
        const int max_act = (m.T < m.experts) ? m.T : m.experts;
        const unsigned gx_dec = (unsigned)(m.no_zero_tail ? max_act : (max_act + 1));
        if (dec_k768) {
            const bool multi_k768 = (m.T >= 20);
            if (multi_k768) {
                if (a_group == 32) {
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<32, true, false, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, y->data, nullptr, m, max_act);
                } else {
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<128, true, false, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, y->data, nullptr, m, max_act);
                }
            } else {
                if (a_group == 32) {
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<32, false, false, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, y->data, nullptr, m, max_act);
                } else {
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<128, false, false, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, y->data, nullptr, m, max_act);
                }
            }
        } else if (dec_n768_k4k) {
            if (a_group == 32) {
                hipLaunchKernelGGL((mx_moe_decode_n768_k4096_kernel<32>),
                                   dim3(gx_dec, (unsigned)gy_dec), dim3(256), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                   s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                   (const int*)off->data, (uint16_t*)y->data, m, max_act);
            } else {
                hipLaunchKernelGGL((mx_moe_decode_n768_k4096_kernel<128>),
                                   dim3(gx_dec, (unsigned)gy_dec), dim3(256), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                   s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                   (const int*)off->data, (uint16_t*)y->data, m, max_act);
            }
        } else if (dec_narrow) {
            if (a_group == 32) {
                if (m.k[0] == 1024 && m.k[1] == 1024) {
                    hipLaunchKernelGGL((mx_moe_decode_k1024_kernel<2, 32, true, 256>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(256), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, (uint16_t*)y->data, m, max_act);
                } else {
                    hipLaunchKernelGGL((mx_moe_decode_kernel<2, 32, true, 256>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(256), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, (uint16_t*)y->data, m, max_act);
                }
            } else {
                hipLaunchKernelGGL((mx_moe_decode_kernel<2, 128, true, 128>),
                                   dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                   s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                   (const int*)off->data, (uint16_t*)y->data, m, max_act);
            }
        } else {
            if (a_group == 32) {
                hipLaunchKernelGGL((mx_moe_decode_kernel<4, 32>),
                                   dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                   s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                   (const int*)off->data, (uint16_t*)y->data, m, max_act);
            } else {
                hipLaunchKernelGGL((mx_moe_decode_kernel<4, 128>),
                                   dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                   s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                   (const int*)off->data, (uint16_t*)y->data, m, max_act);
            }
        }
    } else {
        if (m.N >= 128) {
            const bool use_v8 = (m.N >= 768 && m.N <= 1024 && m.k[0] <= 1024 && m.k[1] <= 1024 && m.T >= 2048);
            const bool use_v7 = !use_v8 && ((m.N >= 2048) || (m.N >= 768 && m.k[0] <= 1024 && m.k[1] <= 1024)) && (m.T >= 2048);
            const bool use_v6 = !use_v8 && !use_v7 && (m.N >= 256) && (m.T >= 4096 || (m.N >= 2048 && m.T >= 2048));
            if (use_v8) {
                const long gx = ((long)m.T + 63) / 64 + m.experts;
                const long gy = ((long)m.N + 127) / 128;
                if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return R2D_NO(RAD_E_SHAPE);
                const int64_t need = mx_prequant_scratch_bytes(m.Arows, m.K);
                if (need > 0 && a->scratch && a->scratch_bytes >= need &&
                    (m.K % 64) == 0 && (m.k[0] % 64) == 0 && (m.k[1] % 64) == 0) {
                    uint8_t* a_i8 = (uint8_t*)a->scratch;
                    float* a_sc = (float*)((uint8_t*)a->scratch + (((int64_t)m.Arows * m.K + 255LL) & ~255LL));
                    const unsigned gq = (unsigned)((m.Arows + 3) / 4);
                    if (a_group == 32)
                        hipLaunchKernelGGL((mx_prequant_e4m3_to_i8_g32_kernel<32>), dim3(gq), dim3(256), 0, st,
                                           (const uint8_t*)aq->data, (const float*)as->data, a_i8, a_sc,
                                           m.Arows, m.K, m.ar, m.asr);
                    else
                        hipLaunchKernelGGL((mx_prequant_e4m3_to_i8_g32_kernel<128>), dim3(gq), dim3(256), 0, st,
                                           (const uint8_t*)aq->data, (const float*)as->data, a_i8, a_sc,
                                           m.Arows, m.K, m.ar, m.asr);
                    if ((m.N % 256) == 0 && a->scratch_bytes >= need + mx_tilemap_scratch_bytes(m.T, m.experts) &&
                        ((long)m.T + 63) / 64 + m.experts <= 65535L) {
                        const int64_t t_base = ((int64_t)m.Arows * m.K + 255LL) & ~255LL;
                        const int64_t sc_b = ((int64_t)m.Arows * (m.K / 32) * 4LL + 255LL) & ~255LL;
                        uint8_t* tm = (uint8_t*)a->scratch + t_base + sc_b;
                        int* d_counts = (int*)tm;
                        int4* d_t64 = (int4*)(tm + 256LL);
                        const long gx64 = ((long)m.T + 63) / 64 + m.experts;
                        const long gy_h = ((long)m.N + 255) / 256;
                        hipLaunchKernelGGL((mx_build_single_tiles_kernel<64>), dim3(1), dim3(256), 0, st,
                                           (const int*)off->data, m.experts, m.T, d_t64, d_counts);
                        hipLaunchKernelGGL((mx_moe_prefill_idot4_v9f_bm64_bn256_bk64_kernel<false, true>),
                                           dim3((unsigned)gy_h, (unsigned)gx64), dim3(256), 0, st,
                                           a_i8, a_sc, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                           (const int*)sorted->data, (const int*)off->data, y->data, nullptr, m,
                                           d_t64, d_counts);
                    } else if ((m.N % 256) == 0 && m.T <= 25600) {
                        const long gx_e = ((long)m.T + 31) / 32 + m.experts;
                        const long gy_e = ((long)m.N + 255) / 256;
                        hipLaunchKernelGGL((mx_moe_prefill_idot4_v9e_bm32_bn256_bk64_kernel<false>),
                                           dim3((unsigned)gx_e, (unsigned)gy_e), dim3(256), 0, st,
                                           a_i8, a_sc, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                           (const int*)sorted->data, (const int*)off->data, y->data, nullptr, m);
                    } else if ((m.N % 256) == 0) {
                        const long gx_f = ((long)m.T + 63) / 64 + m.experts;
                        const long gy_f = ((long)m.N + 255) / 256;
                        hipLaunchKernelGGL((mx_moe_prefill_idot4_v9f_bm64_bn256_bk64_kernel<false>),
                                           dim3((unsigned)gx_f, (unsigned)gy_f), dim3(256), 0, st,
                                           a_i8, a_sc, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                           (const int*)sorted->data, (const int*)off->data, y->data, nullptr, m);
                    } else {
                        hipLaunchKernelGGL((mx_moe_prefill_idot4_v9d_bm64_bn128_bk64_kernel<false>),
                                           dim3((unsigned)gx, (unsigned)gy), dim3(256), 0, st,
                                           a_i8, a_sc, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                           (const int*)sorted->data, (const int*)off->data, y->data, nullptr, m);
                    }
                } else if (a_group == 32)
                    hipLaunchKernelGGL((mx_moe_prefill_idot4_v9b_bm64_bn128_bk64_kernel<32, false>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, y->data, nullptr, m);
                else
                    hipLaunchKernelGGL((mx_moe_prefill_idot4_v9b_bm64_bn128_bk64_kernel<128, false>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, y->data, nullptr, m);
            } else if (use_v7) {
                const long gx = ((long)m.T + 31) / 32 + m.experts;
                const long gy = ((long)m.N + 255) / 256;
                if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return R2D_NO(RAD_E_SHAPE);
                if (a_group == 32)
                    hipLaunchKernelGGL((mx_moe_prefill_fdot2_v7_bn256_bk32_kernel<32>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
                else
                    hipLaunchKernelGGL((mx_moe_prefill_fdot2_v7_bn256_bk32_kernel<128>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
            } else if (use_v6) {
                const long gx = ((long)m.T + 31) / 32 + m.experts;
                const long gy = ((long)m.N + 255) / 256;
                if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return R2D_NO(RAD_E_SHAPE);
                if (a_group == 32)
                    hipLaunchKernelGGL((mx_moe_prefill_fdot2_v6_bn256_kernel<32>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
                else
                    hipLaunchKernelGGL((mx_moe_prefill_fdot2_v6_bn256_kernel<128>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
            } else {
                const long gx = ((long)m.T + 31) / 32 + m.experts;
                const long gy = ((long)m.N + 127) / 128;
                if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return R2D_NO(RAD_E_SHAPE);
                if (a_group == 32)
                    hipLaunchKernelGGL((mx_moe_prefill_fdot2_v5_kernel<32, 32>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
                else
                    hipLaunchKernelGGL((mx_moe_prefill_fdot2_v5_kernel<32, 128>), dim3((unsigned)gx, (unsigned)gy),
                                       dim3(256), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                       w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                       (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
            }
        } else {
            const long gx = ((long)m.T + 31) / 32;
            const long gy = ((long)m.N + MX_BN - 1) / MX_BN;
            if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return R2D_NO(RAD_E_SHAPE);
            if (a_group == 32)
                hipLaunchKernelGGL((mx_moe_prefill_fdot2_v2_kernel<32, 32>), dim3((unsigned)gx, (unsigned)gy),
                                   dim3(128), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                   w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                   (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
            else
                hipLaunchKernelGGL((mx_moe_prefill_fdot2_v2_kernel<32, 128>), dim3((unsigned)gx, (unsigned)gy),
                                   dim3(128), 0, st, (const uint8_t*)aq->data, (const float*)as->data,
                                   w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                   (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
        }
    }
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
    return RAD_OK;
}

int mx_body_relu2_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 10) return R2D_NO(RAD_E_INVAL);
    const RadTensor* aq = rad_arg_in(a, 0);
    const RadTensor* as = rad_arg_in(a, 1);
    const RadTensor* sorted = rad_arg_in(a, 4);
    const RadTensor* off = rad_arg_in(a, 5);
    const RadTensor* q = rad_arg_in(a, 8);
    const RadTensor* qs = rad_arg_in(a, 9);
    if (!aq || !as || !sorted || !off || !q || !qs) return R2D_NO(RAD_E_INVAL);
    MxMeta m{};
    const long n0 = r2d_geti_or(a, "N", 0), k0 = r2d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r2d_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, r2d_geti_or(a, "K_odd", k0) };
    const long ne = r2d_geti_or(a, "n_expert", 0), top = r2d_geti_or(a, "top_k", 0),
               parts = r2d_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > 32 || parts != 1 ||
        r2d_geti_or(a, "group", 0) != MX_AS_GROUP)
        return R2D_NO(RAD_E_SHAPE);
    const long a_group = r2d_geti_or(a, "a_group", MX_AS_GROUP);
    if (a_group != 128 && a_group != 32) return R2D_NO(RAD_E_SHAPE);
    const long out_group = r2d_geti_or(a, "out_group", 32);
    if (out_group != 32) return R2D_NO(RAD_E_SHAPE);
    const double limit = r2d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R2D_NO(RAD_E_SHAPE);
    m.limit = (float)limit;
    int ex = 0;
    m.inv_limit = std::frexp(m.limit, &ex) == 0.5f && ex > -125 && ex < 126
                      ? std::ldexp(1.0f, 1 - ex)
                      : 0.0f;
    m.relu2_round = r2d_geti_or(a, "round", 1) != 0 ? 1 : 0;
    m.ue8m0 = r2d_geti_or(a, "ue8m0", 1) != 0 ? 1 : 0;
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int qi = 0; qi < 2; ++qi) {
        if (nn[qi] < 1 || nn[qi] > INT_MAX - 16 || kk[qi] < 128 || kk[qi] > INT_MAX ||
            kk[qi] % 128)
            return R2D_NO(RAD_E_SHAPE);
        m.n[qi] = (int)nn[qi];
        m.k[qi] = (int)kk[qi];
        int rc = mx_table(w[qi], RAD_FP4E2M1, 4, (ne + 1 - qi) / 2, nn[qi], kk[qi], &m.wstep[qi],
                          &m.wrow[qi]);
        if (rc < 0) return rc;
        const uint32_t dt = s[qi] ? s[qi]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return R2D_NO(RAD_E_DTYPE);
        rc = mx_table(s[qi], dt, 8, (ne + 1 - qi) / 2, nn[qi], kk[qi] / 32, &m.sstep[qi],
                      &m.srow[qi]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (m.N % 32) return R2D_NO(RAD_E_SHAPE);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || q->dtype != RAD_F8E4M3 ||
        qs->dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    const long as_cols = m.K / a_group;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] < m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] < as_cols || as->stride[1] != 1 || as->stride[0] < as_cols ||
        q->rank != 2 || q->shape[0] < 1 || q->shape[0] > INT_MAX || q->shape[1] < m.N ||
        q->stride[1] != 1 || q->stride[0] < m.N || qs->rank != 2 || qs->shape[0] != q->shape[0] ||
        qs->shape[1] < m.N / 32 || qs->stride[1] != 1 || qs->stride[0] < m.N / 32 ||
        sorted->rank != 1 || sorted->stride[0] != 1 || sorted->shape[0] < q->shape[0] ||
        off->rank != 1 || off->stride[0] != 1 || off->shape[0] < ne + 1)
        return R2D_NO(RAD_E_SHAPE);
    const char* ord = r2d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return R2D_NO(RAD_E_INVAL);
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)q->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return R2D_NO(RAD_E_SHAPE);
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = 1;
    m.no_zero_tail = r2d_geti_or(a, "no_zero_tail", 0) != 0 ? 1 : 0;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = q->stride[0];
    m.qsr = qs->stride[0];
    hipStream_t st = (hipStream_t)stream;
    const long gy_dec = (long)m.N / 32;
    if ((long)m.T <= 4L * (long)m.experts && m.T <= 512 && m.experts <= 512 && gy_dec >= 1 && gy_dec <= 65535L) {
        const int max_act = (m.T < m.experts) ? m.T : m.experts;
        const unsigned gx_dec = (unsigned)(m.no_zero_tail ? max_act : (max_act + 1));
        if (m.k[0] == 768 && m.k[1] == 768) {
            const bool multi_k768 = (m.T >= 20);
            if (m.N <= 1024 && a_group == 32) {
                if ((m.N % 64) == 0)
                    hipLaunchKernelGGL((mx_moe_decode_k768_ldsa_r2_256_kernel<32>),
                                       dim3(gx_dec, (unsigned)(m.N / 64)), dim3(256), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, q->data, (float*)qs->data, m, max_act);
                else
                    hipLaunchKernelGGL((mx_moe_decode_k768_ldsa_kernel<32>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, q->data, (float*)qs->data, m, max_act);
            } else if (multi_k768) {
                if (a_group == 32)
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<32, true, true, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, q->data, (float*)qs->data, m, max_act);
                else
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<128, true, true, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, q->data, (float*)qs->data, m, max_act);
            } else {
                if (a_group == 32)
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<32, false, true, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, q->data, (float*)qs->data, m, max_act);
                else
                    hipLaunchKernelGGL((mx_moe_decode_k768_kernel<128, false, true, true>),
                                       dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                       s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                       (const int*)off->data, q->data, (float*)qs->data, m, max_act);
            }
        } else {
            if (a_group == 32)
                hipLaunchKernelGGL((mx_moe_decode_gen_relu2_fp8_kernel<32>),
                                   dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                   s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                   (const int*)off->data, (uint8_t*)q->data, (float*)qs->data, m, max_act);
            else
                hipLaunchKernelGGL((mx_moe_decode_gen_relu2_fp8_kernel<128>),
                                   dim3(gx_dec, (unsigned)gy_dec), dim3(128), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                                   s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                                   (const int*)off->data, (uint8_t*)q->data, (float*)qs->data, m, max_act);
        }
    } else {
        const long gx = ((long)m.T + 63) / 64 + m.experts;
        const long gy = ((long)m.N + 127) / 128;
        if (gx < 1 || gx > 2147483647L || gy < 1 || gy > 65535L) return R2D_NO(RAD_E_SHAPE);
        const int64_t need = mx_prequant_scratch_bytes(m.Arows, m.K);
        if (need > 0 && a->scratch && a->scratch_bytes >= need &&
            (m.K % 64) == 0 && (m.k[0] % 64) == 0 && (m.k[1] % 64) == 0) {
            uint8_t* a_i8 = (uint8_t*)a->scratch;
            float* a_sc = (float*)((uint8_t*)a->scratch + (((int64_t)m.Arows * m.K + 255LL) & ~255LL));
            const unsigned gq = (unsigned)((m.Arows + 3) / 4);
            if (a_group == 32)
                hipLaunchKernelGGL((mx_prequant_e4m3_to_i8_g32_kernel<32>), dim3(gq), dim3(256), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, a_i8, a_sc,
                                   m.Arows, m.K, m.ar, m.asr);
            else
                hipLaunchKernelGGL((mx_prequant_e4m3_to_i8_g32_kernel<128>), dim3(gq), dim3(256), 0, st,
                                   (const uint8_t*)aq->data, (const float*)as->data, a_i8, a_sc,
                                   m.Arows, m.K, m.ar, m.asr);
            if ((m.N % 256) == 0 && m.T <= 96L * (long)m.experts &&
                a->scratch_bytes >= need + mx_tilemap_scratch_bytes(m.T, m.experts) &&
                ((long)m.T + 31) / 32 + m.experts <= 65535L) {
                const int64_t t_base = ((int64_t)m.Arows * m.K + 255LL) & ~255LL;
                const int64_t sc_b = ((int64_t)m.Arows * (m.K / 32) * 4LL + 255LL) & ~255LL;
                uint8_t* tm = (uint8_t*)a->scratch + t_base + sc_b;
                int* d_counts = (int*)tm;
                int4* d_t32 = (int4*)(tm + 256LL);
                const long gx32 = ((long)m.T + 31) / 32 + m.experts;
                const long gy_h = ((long)m.N + 255) / 256;
                hipLaunchKernelGGL((mx_build_single_tiles_kernel<32>), dim3(1), dim3(256), 0, st,
                                   (const int*)off->data, m.experts, m.T, d_t32, d_counts);
                hipLaunchKernelGGL((mx_moe_prefill_idot4_v9e_bm32_bn256_bk64_kernel<true, true>),
                                   dim3((unsigned)gy_h, (unsigned)gx32), dim3(256), 0, st,
                                   a_i8, a_sc, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                   (const int*)sorted->data, (const int*)off->data, q->data, (float*)qs->data, m,
                                   d_t32, d_counts);
            } else if ((m.N % 256) == 0 && m.T <= 96L * (long)m.experts) {
                const long gx_e = ((long)m.T + 31) / 32 + m.experts;
                const long gy_e = ((long)m.N + 255) / 256;
                hipLaunchKernelGGL((mx_moe_prefill_idot4_v9e_bm32_bn256_bk64_kernel<true>),
                                   dim3((unsigned)gx_e, (unsigned)gy_e), dim3(256), 0, st,
                                   a_i8, a_sc, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                   (const int*)sorted->data, (const int*)off->data, q->data, (float*)qs->data, m);
            } else {
                hipLaunchKernelGGL((mx_moe_prefill_idot4_v9d_bm64_bn128_bk64_kernel<true>),
                                   dim3((unsigned)gx, (unsigned)gy), dim3(256), 0, st,
                                   a_i8, a_sc, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                                   (const int*)sorted->data, (const int*)off->data, q->data, (float*)qs->data, m);
            }
        } else if (a_group == 32)
            hipLaunchKernelGGL((mx_moe_prefill_idot4_v9b_bm64_bn128_bk64_kernel<32, true>),
                               dim3((unsigned)gx, (unsigned)gy), dim3(256), 0, st,
                               (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                               s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                               (const int*)off->data, q->data, (float*)qs->data, m);
        else
            hipLaunchKernelGGL((mx_moe_prefill_idot4_v9b_bm64_bn128_bk64_kernel<128, true>),
                               dim3((unsigned)gx, (unsigned)gy), dim3(256), 0, st,
                               (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                               s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                               (const int*)off->data, q->data, (float*)qs->data, m);
    }
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
    return RAD_OK;
}

}  // namespace

extern "C" int64_t r2d_rad_moe_mxfp4_scratch(const RadArgs* a) {
    if (!a) return 0;
    long K = (long)r2d_geti_or(a, "K", 0);
    const long Ko = (long)r2d_geti_or(a, "K_odd", K);
    if (Ko > K) K = Ko;
    if (K <= 0 && a->n_t > 0 && a->t && a->t[0].rank >= 2) K = (long)a->t[0].shape[1];
    const long top_k = (long)r2d_geti_or(a, "top_k", 1);
    const long M = (long)r2d_geti_or(a, "M", 0);
    const char* ord = r2d_gets(a, "a_order");
    const bool is_sorted = (ord && std::strcmp(ord, "sorted") == 0);
    long arows = 0;
    if (a->n_t > 0 && a->t && a->t[0].rank >= 2 && a->t[0].shape[0] > 0) {
        arows = (long)a->t[0].shape[0];
    } else if (M > 0) {
        arows = is_sorted ? (M * top_k) : M;
    }
    const long T = is_sorted ? arows : (arows * top_k);
    if (T < 2048) return 0;
    const long ne = (long)r2d_geti_or(a, "n_expert", 512);
    return mx_prequant_scratch_bytes(arows, K) + mx_tilemap_scratch_bytes(T, ne);
}
extern "C" int r2d_rad_moe_mxfp4(const RadArgs* a, RadStream stream) { return mx_body(a, stream); }
extern "C" int r2d_rad_moe_mxfp4_relu2_fp8(const RadArgs* a, RadStream stream) {
    return mx_body_relu2_fp8(a, stream);
}
