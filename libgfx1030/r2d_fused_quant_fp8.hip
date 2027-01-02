/* Derived from libr4d/r4d_fused_quant_fp8.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_fused_quant_fp8.hip - producers that already hold an activation row in registers, fused with
// r2d_quant_act_fp8's per-(row, 128) E4M3 quantisation.
//
// The fp8a8 GEMMs need a quantised activation before every linear (`activation_scheme: dynamic`,
// so no shipped scale). A decode step issues ~300 quantisers; each costs a launch, a grid fill and
// a second pass over a row another kernel just had in registers, not bandwidth. Fused producers:
//
//   rmsnorm -> quant   the input of every attention, GDN and MLP linear
//   silu_mul -> quant  down_proj's input
//
// A GEMM output feeding the next linear stays a separate launch. The int8 path has the same fusion
// (r2d_rmsnorm_had_quant_i8, r2d_gated_had_quant_i8), where the rotation is required to survive one
// scale per row; a 128-wide block scale does not need it.
//
// Bit-identical to the unfused pair it replaces (generated text is compared byte for byte across
// builds). The pair writes a bf16 norm output and the quantiser reads it back, so amax and codes
// are taken over bf16-rounded values; these kernels round to bf16 first and quantise the
// round-tripped float.
//
// The norm re-reads its row for the second pass, with or without the residual. Unlike
// r2d_rmsnorm_had_quant_i8 (which normalises the f32 sum), the sum is rounded to bf16 and stored
// first, matching `add` writing a bf16 residual that `rmsnorm` reads back; the re-read is L1-hot.
//
// The residual may alias `out_bf16`, and every caller here does so: a block reads the previous
// block's delta from the shared `h` buffer and writes its norm output back into it. Pass one reads
// every `x` element before the block_sum barrier and pass two writes `y` after it, so they never
// race.
//
// `wadd` is added to every gain in f32 (see r2d_rmsnorm_had_quant_i8): Qwen3.5's GemmaRMSNorm uses
// a zero-centred gamma, and forming `1 + w` in bf16 is a systematic 0.3% error. Pass 0 for a plain
// RMS norm.
//
// Returns a negative code rather than throwing, for the reason given in r2d_gemm_fp8a8.hip.

#include "r2d.h"
#include "r2d_ar_seq.h"   // the all-reduce sequence step the fused all-reduce + norm takes
#include "r2d_ar_wide.h"  // 4-rank wide one-shot transport for ar_rmsnorm_had_quant_i8g_4rank
#include "r2d_ar_wres.h"  // 4-rank wide-residual write+read fusion
#include "r2d_fp8_args.h"
#include "r2d_emit.h"
#include "r2d_chain.h"    // the chained forms of the rotated int8 producers
#include "r2d_common.h"   // r2d_act_threads: the workgroup width, shared with the int8 path
#include <cstdlib>
#include "r2d_fwht.h"     // the in-register rotation the `_had_` forms put before the absmax

template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r2d_ar_await_rank(const R2dArWidePeers<S, NPEERS>& peers,
                                                  unsigned int* __restrict__ my_flags, int b,
                                                  int rank, unsigned int val, int acq) {
    const int tid = threadIdx.x;
    const bool shared_mb = (peers.flags[0] == my_flags);
    if (tid < NPEERS) {
        const int prank = (tid < rank) ? tid : (tid + 1);
        const unsigned int* f = shared_mb
            ? &my_flags[((size_t)b * WS + prank) * 16]
            : &my_flags[(size_t)b * WS + prank];
        unsigned long long z = 0;
        while ((int)(r2d_ar_load_sys_rlx(f) - val) < 0) {
            if (z >= 8) __builtin_amdgcn_s_sleep(1);
            if (++z > R2D_AR_SPIN_MAX) __builtin_trap();
        }
    }
    if (!shared_mb && acq == 2) {
        __syncthreads();
    } else {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
    r2d_ar_acquire(acq);
}
#include "r2d_q8.h"       // the 8-bit codes: E4M3, or int8 for an int8 trunk linear

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kGroup = 128;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Both reductions use DPP and permlanex16 (r2d_xor_lane, r2d_wave_sum) rather than `__shfl_xor`,
// which gfx1201 lowers to ds_bpermute_b32, an LDS round trip per stage. Same partners in the same
// order, so the same bits.
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r2d_xor_lane<16>(v));
    v = fmaxf(v, r2d_xor_lane<8>(v));
    v = fmaxf(v, r2d_xor_lane<4>(v));
    v = fmaxf(v, r2d_xor_lane<2>(v));
    v = fmaxf(v, r2d_xor_lane<1>(v));
    return v;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r2d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

// Quantise one 128-column group from the four bf16-rounded values a lane owns. The clamp in
// q8_pack4 is required (see r2d_q8.h): v_cvt_pk_fp8_f32 returns NaN out of range, and
// `amax * (1/scale)` can land an ulp above 448.
//
// I8 writes int8 codes at amax / 127 instead (r2d_q8.h), the same codes quant_act_i8g produces.
template <bool I8 = false>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                            uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    // A ragged last group is written zero-padded, as in r2d_quant_act_fp8; the caller owns `n`
    // rounded up to 4 bytes of `q`.
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

// One scale group of SUB 128-column blocks (SUB 2: IQ8R's 256-wide group, int8 only): `v[h]` are
// the lane's four values of block h, already rotated where the form rotates (the rotation stays 128
// wide). One amax over the whole group, one scale, then each block's codes at its own `c0[h]`.
// libr4d's helper, by the rename transform.
template <bool I8, uint32_t SUB>
__device__ __forceinline__ void quant_groups(const float (&v)[SUB][4], float* __restrict__ s,
                                             uint8_t* __restrict__ q, size_t s_at,
                                             const uint32_t (&c0)[SUB], uint32_t n, uint32_t lane) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if constexpr (SUB == 1) {
        quant_group<I8>(v[0], s, q, s_at, c0[0], n, lane);
    } else {
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3]))));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0) s[s_at] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t pk = q8_pack4<I8>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            if (c0[h] < n) *(uint32_t*)(q + c0[h]) = pk;
        }
    }
}

// Pass two of every norm kernel here: each wave takes a 128-column group and each lane four
// consecutive columns, so the group's amax is a wave reduction and the store a single dword. `nr`
// is the row the norm is taken of, already in memory (see the bit-identity note above). Shared so
// the fused all-reduce cannot drift from the standalone norm.
//
// HI8 is had_quant_act_i8g's form (the `_had_quant_i8g` ops): the width-128 Hadamard between the
// bf16-rounded norm output and the absmax, then int8 codes, as gated_quant_fp8_kernel's ROT and I8
// together. r2d_quant_act_fp8's kernel has the same mapping, rotation and rounding, so the codes
// are the norm + had_quant_act_i8g pair's bytes. `y` still receives the unrotated norm output.
// The launchers require n % 128 == 0, so no rotated group contains padding.
// SUB 2 (with HI8) is IQ8R's group: a wave takes both 128-column blocks of a 256-wide group and
// `nkb` counts groups.
template <bool WF32, uint32_t THR, bool HI8 = false, uint32_t SUB = 1,
          uint32_t WAVE_OFF = 0u, uint32_t NW_EFF = THR / kWave>
__device__ __forceinline__ void norm_quant_row(
    const uint16_t* __restrict__ nr, const void* __restrict__ w, uint16_t* __restrict__ yr,
    uint8_t* __restrict__ qr, float* __restrict__ s, size_t s_row, uint32_t n, uint32_t nkb,
    float rs, float wadd) {
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const bool w_vec = (((uintptr_t)w & (WF32 ? 15u : 7u)) == 0u);
    const bool n_vec = (((uintptr_t)nr & 7u) == 0u);
    const bool y_vec = (!yr || ((uintptr_t)yr & 7u) == 0u);
    for (uint32_t kb = wave - WAVE_OFF; kb < nkb; kb += NW_EFF) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns: every launcher requires n % 4 == 0, so a lane's
            // columns are all in or all out. Per-column guards would serialise the loads.
            if (c0[b] < n) {
                float g[4];
                uint16_t x[4];
                if (w_vec && n_vec) {
                    if constexpr (WF32) {
                        const float4 gf = *reinterpret_cast<const float4*>((const float*)w + c0[b]);
                        g[0] = gf.x; g[1] = gf.y; g[2] = gf.z; g[3] = gf.w;
                    } else {
                        const uint2 gw = *reinterpret_cast<const uint2*>((const uint16_t*)w + c0[b]);
                        g[0] = bf2f((uint16_t)gw.x);       g[1] = bf2f((uint16_t)(gw.x >> 16));
                        g[2] = bf2f((uint16_t)gw.y);       g[3] = bf2f((uint16_t)(gw.y >> 16));
                    }
                    const uint2 xw = *reinterpret_cast<const uint2*>(nr + c0[b]);
                    x[0] = (uint16_t)xw.x;       x[1] = (uint16_t)(xw.x >> 16);
                    x[2] = (uint16_t)xw.y;       x[3] = (uint16_t)(xw.y >> 16);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        g[j] = WF32 ? ((const float*)w)[c0[b] + j]
                                    : bf2f(((const uint16_t*)w)[c0[b] + j]);
                        x[j] = nr[c0[b] + j];
                    }
                }
                uint16_t h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // The bf16 round trip is deliberate: the unfused quantiser reads these bytes.
                    h[j] = f2bf(bf2f(x[j]) * rs * (g[j] + wadd));
                    v[b][j] = bf2f(h[j]);
                }
                if (yr) {
                    if (y_vec) {
                        *reinterpret_cast<uint2*>(yr + c0[b]) =
                            make_uint2((uint32_t)h[0] | ((uint32_t)h[1] << 16),
                                       (uint32_t)h[2] | ((uint32_t)h[3] << 16));
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) yr[c0[b] + j] = h[j];
                    }
                }
            }
            if constexpr (HI8) r2d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<HI8, SUB>(v, s, qr, s_row + kb, c0, n, lane);
    }
}

// ---------------------------------------------------------------------------- rmsnorm -> quant
// One block per row. Pass one is the block-wide sum of squares; pass two is norm_quant_row.
// CH r4dchain is the chained form (r2d_chain.h) the rotated int8 rows take at decode heights;
// no block returns early, so the body is bracketed in place.
template <bool WF32, bool RES, uint32_t THR, bool HI8 = false, uint32_t SUB = 1,
          class CH = R2dUnchained>
__global__ __launch_bounds__(THR) void rmsnorm_quant_fp8_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint8_t* __restrict__ q, float* __restrict__ s, uint32_t n,
    uint32_t nkb, float eps, float wadd, uint32_t x_ld, uint32_t r_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    __shared__ float lds[THR / kWave];
    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
    // The norm is taken of the residual when there is one, else of the input.
    const uint16_t* __restrict__ nr = RES ? rr : xr;

    // Four strides are loaded before any is used, avoiding one round trip per stride. A stride past
    // the row reloads this thread's first column and is skipped below. The summation order is still
    // that of `i = tid; i += THR`, shared by every kernel using r2d_act_threads' partition.
    constexpr uint32_t kU = 4;
    float ss = 0.0f;
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += kU * THR) {
        uint16_t xa[kU], ra[kU];
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            const uint32_t i = i0 + u * THR < n ? i0 + u * THR : i0;
            xa[u] = xr[i];
            if (RES) ra[u] = rr[i];
        }
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            const uint32_t i = i0 + u * THR;
            if (i < n) {
                float v;
                if (RES) {
                    const uint16_t h = f2bf(bf2f(ra[u]) + bf2f(xa[u]));
                    rr[i] = h;
                    v = bf2f(h);
                } else {
                    v = bf2f(xa[u]);
                }
                ss += v * v;
            }
        }
    }
    const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);

    norm_quant_row<WF32, THR, HI8, SUB>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                        q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb, rs,
                                        wadd);
    if constexpr (CH::on) r2d_chain_done();
}

// ---------------------------------------------------------------------------- gate -> quant
// silu(gate) * up, sigmoid(gate) * up or gelu_tanh(gate) * up, then the same quantiser. No row
// reduction, so no first pass and no barrier: one wave per group.
//
// ACT 2, the tanh GELU (Gemma's GeGLU), is gelu_mul_kernel's expression with its constants and one
// bf16 rounding (of the product), as libref's ref_gated_quant_fp8 and libr4d's gelu_tanh arm: the
// bf16 product, and the codes over it, are byte-identical to gelu_mul followed by the quantiser.
// act_mul (act gelu_tanh) also rounds the activation before the product, so it may differ by that
// rounding.
//
// ROT inserts the width-128 Hadamard between the product and the absmax, in registers, since this
// mapping (one wave per group, four values per lane) is r2d_fwht_wave<128>'s. `y` still receives
// the unrotated product: it is for a bf16 consumer, and the rotation belongs to the quantised pair
// only.
//
// The launcher sizes the workgroup to the row's groups (capped at r2d_act_threads' width) and the
// kernel reads the width from blockDim, so a narrow row does not leave most waves idle.
// SUB 2 (rotated int8 only) is IQ8R's 256-wide group, as in norm_quant_row.
template <int ACT, bool ROT = false, bool I8 = false, uint32_t SUB = 1, class CH = R2dUnchained>
__global__ __launch_bounds__(1024) void gated_quant_fp8_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, uint32_t n, uint32_t nkb, uint32_t gu_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;

    const uint32_t wpb = blockDim.x / kWave;
    for (uint32_t kb = blockIdx.y * wpb + wave; kb < nkb; kb += gridDim.y * wpb) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns; see norm_quant_row.
            if (c0[b] < n) {
                const uint2 gv2 = *(const uint2*)(gr + c0[b]);
                const uint2 uv2 = *(const uint2*)(gr + n + c0[b]);
                const uint16_t gb[4] = { (uint16_t)(gv2.x & 0xffffu), (uint16_t)(gv2.x >> 16),
                                         (uint16_t)(gv2.y & 0xffffu), (uint16_t)(gv2.y >> 16) };
                const uint16_t ub[4] = { (uint16_t)(uv2.x & 0xffffu), (uint16_t)(uv2.x >> 16),
                                         (uint16_t)(uv2.y & 0xffffu), (uint16_t)(uv2.y >> 16) };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g = bf2f(gb[j]);
                    float a;
                    if constexpr (ACT == 0) a = g / (1.0f + __expf(-g));
                    else if constexpr (ACT == 1) a = 1.0f / (1.0f + __expf(-g));
                    else {
                        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
                        a = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
                    }
                    const uint16_t h = f2bf(a * bf2f(ub[j]));
                    if (yr) yr[c0[b] + j] = h;
                    v[b][j] = bf2f(h);
                }
            }
            // The rotated launcher requires n % 128 == 0, so no rotated group contains padding.
            if constexpr (ROT) r2d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<I8, SUB>(v, s, qr, (size_t)row * s_ld + kb, c0, n, lane);
    }
    if constexpr (CH::on) r2d_chain_done();
}

// -------------------------------------------------- gate . x -> quant, two source buffers
//
// The same epilogue with the gate in a separate buffer. For gated attention, `x` is the attention
// output [T, n_head * head_dim] and the gate is a column slice of the [q|gate] projection,
// [T * n_head, 2 * head_dim] with the gate half at `g_off`. A row is a (token, head) pair: `x` is
// then contiguous, the gate a fixed stride apart, and the scale plane [T * n_head, head_dim / 128]
// is byte-identical to the [T, n_head * head_dim / 128] the out projection reads. Replaces three
// launches (sigmoid, multiply, quantise) per attention layer.
//
// ROT (with I8: gate_had_quant_i8g) puts the width-128 Hadamard between the bf16-rounded product
// and the absmax, as gated_quant_fp8_kernel's ROT, for an out projection stored rotated: the codes
// are had_quant_act_i8g's over `y`. SUB 2 (rotated int8 only) is IQ8R's 256-wide group, as in
// norm_quant_row; a row (one head) is then whole 256s. libr4d's form, by the rename transform.
template <int ACT, bool I8 = false, bool ROT = false, uint32_t SUB = 1, class CH = R2dUnchained>
__global__ __launch_bounds__(1024) void gate_quant_fp8_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t n, uint32_t nkb, uint32_t g_ld,
    uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;

    const uint32_t wpb = blockDim.x / kWave;
    for (uint32_t kb = blockIdx.y * wpb + wave; kb < nkb; kb += gridDim.y * wpb) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns; see norm_quant_row.
            if (c0[b] < n) {
                uint16_t gb[4], xb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gb[j] = gr[c0[b] + j];
                    xb[j] = xr[c0[b] + j];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gv = bf2f(gb[j]);
                    // The activation is rounded to bf16 before the multiply, unlike
                    // gated_quant_fp8: the unfused reference here is `sigmoid` then `mul` with a
                    // bf16 buffer between them (silu_mul_bf16 keeps f32). Skipping the round trip
                    // changes the output.
                    const uint16_t ab =
                        f2bf(ACT == 0 ? gv / (1.0f + expf(-gv)) : 1.0f / (1.0f + expf(-gv)));
                    const uint16_t h = f2bf(bf2f(ab) * bf2f(xb[j]));
                    if (yr) yr[c0[b] + j] = h;
                    v[b][j] = bf2f(h);
                }
            }
            // The rotated launcher requires n % 128 == 0, so no rotated group contains padding.
            if constexpr (ROT) r2d_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<I8, SUB>(v, s, qr, (size_t)row * s_ld + kb, c0, n, lane);
    }
    if constexpr (CH::on) r2d_chain_done();
}

// -------------------------------------------------------- all-reduce -> rmsnorm -> quant
//
// The same norm with the tensor-parallel all-reduce that always precedes it folded in (o_proj,
// out_proj and down_proj outputs are all-reduced, then normalised). Saves a launch, a dispatch gap
// and a round trip through memory. The int8 path has the same fusion (r2d_ar_ln_had_quant_i8).
//
// Partitioned by row: r2d_ar_oneshot_2rank_exact gives block b a contiguous range of 16B words with
// its own flag and no grid barrier, but a sum of squares needs whole rows. Rows are contiguous, so a
// row range is a word range; both ranks derive it from (M, gridDim.x), keeping the handshake
// per block.
//
// Bit-identical to the pair it replaces. Pass two is norm_quant_row. Pass one reproduces the
// all-reduce's arithmetic (an f32 sum stored as bf16, as in r2d_ar_oneshot_2rank_exact's vadd) and
// stores it back into `x`, as the replaced kernel did, so other readers of `x` see the same bytes.
// Both sum the squares in r2d_act_threads' `i = tid; i += THR` order.
//
// Both wires are served. Above --tp-wire-min-kb the message is sent 6-bit rotated; a step carries
// n_seq * (1 + n_spec) rows, so it crosses that floor from the second concurrent sequence on, and
// an exact-wire-only fusion would rarely apply.
//
// The compressed wire is r2d_ar_oneshot_2rank_wht6's format (orthonormal Walsh-Hadamard over 64,
// amax-scaled, 6 uniform bits plus a bf16 scale) packed in chunks of 512 elements instead of 2048.
// Rotation and amax close over a 64-element group, so the bytes are identical; the chunk size only
// sets ownership. A chunk may not straddle a row (both ranks must agree on a block's bytes), and a
// wave owns a whole chunk, so a smaller chunk employs more waves (see r2d_ar_ln_had_quant_i8.hip).
//
// The reduced row goes back to global `x`, not LDS: unlike the int8 twin this norm needs no
// in-place rotation, and pass two re-reads the row L1-hot as the standalone norm does.
//
// This rank's own packed half also goes to global, in the standalone kernel's side buffer
// (`loc_pack`). LDS (64 KiB) holds only ~15 rows of ~4 KiB packed halves at n = 5120, while one op
// serves M = 8 through a 2048-row prefill chunk; a refused launch would abort the step. The side
// buffer costs 0.75 bytes per element, written and read back from L2.
#define R2D_ARQ_SPIN_MAX 4000000000ULL

#define ARQ_GROUP 64
#define ARQ_BITS 6
#define ARQ_EPL 8
#define ARQ_LPG (ARQ_GROUP / ARQ_EPL)                    /* 8 lanes span one group */
#define ARQ_WV 32
#define ARQ_GPW (ARQ_WV * ARQ_EPL / ARQ_GROUP)           /* 4 groups a wave-iteration */
#define ARQ_CG 8                                         /* groups a chunk */
#define ARQ_CE (ARQ_CG * ARQ_GROUP)                      /* 512 elements a chunk */
#define ARQ_ITERS (ARQ_CE / (ARQ_WV * ARQ_EPL))          /* 2 iterations to cover a chunk */
#define ARQ_NWORD (ARQ_ITERS * ARQ_EPL * ARQ_BITS / 32)  /* 3 dwords a lane holds for a chunk */
#define ARQ_CBYTES (ARQ_CE * ARQ_BITS / 8)               /* 384 wire bytes a chunk */
#define ARQ_QMAX ((1 << (ARQ_BITS - 1)) - 1)
#define ARQ_QMIN (-(1 << (ARQ_BITS - 1)))
#define ARQ_MASK ((1u << ARQ_BITS) - 1u)

// `lo ? (v + o) : (o - v)` written as `o + (lo ? v : -v)`: the sign flip is one XOR with a mask
// uniform over the stage, removing the select. Bit-identical, since IEEE negation is exact.
template <int M>
__device__ __forceinline__ void arq_xstage(float* v, int lig) {
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) {
        const float o = r2d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

// Orthonormal Walsh-Hadamard over one group; its own inverse, so this also undoes it.
__device__ __forceinline__ void arq_wht(float* v, int lig) {
    static_assert(ARQ_LPG == 8, "the cross-lane stages are unrolled for a group of 8 lanes");
#pragma unroll
    for (int h = 1; h < ARQ_EPL; h <<= 1)
#pragma unroll
        for (int i = 0; i < ARQ_EPL; ++i)
            if ((i & h) == 0) { const float a = v[i], c = v[i ^ h]; v[i] = a + c; v[i ^ h] = a - c; }
    arq_xstage<1>(v, lig);
    arq_xstage<2>(v, lig);
    arq_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)ARQ_GROUP);
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) v[i] *= nrm;
}

__device__ __forceinline__ void arq_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int arq_load_acq(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// POST: a sandwich-norm junction (Gemma 3): the reduced sum is post-normed against `wp` before the
// residual add, `v = bf16(sum * s1 * (wp + wadd))` with s1 the sum's own rms, as rmsnorm_quant_i8's
// POST computes it. `x` still receives the reduced sum. Exact wire and a residual only.
//
// HI8: ar_rmsnorm_had_quant_i8g, pass two in norm_quant_row's rotated int8 form. The reduction and
// the norm are untouched, so `x`, the residual and `y` are ar_rmsnorm_quant_fp8's bytes. SUB 2
// (with HI8) is IQ8R's 256-wide scale group, as norm_quant_row's; `nkb` then counts groups.
template <bool WF32, bool RES, uint32_t THR, int WIRE, bool POST = false, bool HI8 = false,
          uint32_t SUB = 1>
__global__ __launch_bounds__(THR) void ar_rmsnorm_quant_fp8_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp,
    uint16_t* __restrict__ y, uint8_t* __restrict__ q, float* __restrict__ s,
    int4* peer_base, const int4* my_base, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, char* loc_pack, long loc_scale_off, int M, uint32_t n, uint32_t nkb,
    float eps, float wadd, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int slot_stride16, int drain, int acq, unsigned int nbw) {
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    /* Integer arithmetic only, so both ranks land on the same split. */
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    /* Chunks per row and this block's window into the global chunk numbering, derived identically
     * on both ranks from (M, nb, n). */
    const int cpr = WIRE ? (int)(n / ARQ_CE) : 0;
    const int c00 = r0 * cpr, cpb = (r1 - r0) * cpr;
    const uint32_t lane = tid & (ARQ_WV - 1), wave = tid / ARQ_WV;
    const int lig = (int)(lane & (ARQ_LPG - 1)), gw = (int)(lane / ARQ_LPG);

    r2d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   /* device-resident, replay-safe */
    const unsigned int sq = s_seq;
    int4* const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base + (size_t)s_slot * slot_stride16;
    /* The slot is split as in the standalone compressed all-reduce: packed symbols from the base,
     * bf16 group scales from half way up. Group indices are global over the [M][n] message. */
    char* const p_pay = (char*)ps;
    const char* const m_pay = (const char*)ms;
    unsigned short* const p_sc =
        (unsigned short*)((char*)ps + (size_t)(slot_stride16 >> 1) * 16);
    const unsigned short* const m_sc =
        (const unsigned short*)((const char*)ms + (size_t)(slot_stride16 >> 1) * 16);
    /* This rank's own packed half, laid out like the peer slot (symbols from the base, scales from
     * `loc_scale_off`) and indexed by global chunk and group, so blocks never overlap. */
    unsigned int* const Lpk = (unsigned int*)loc_pack;
    float* const Lsc = (float*)(loc_pack + loc_scale_off);

    unsigned int hck = 0u;   // the push check (r2d_ar_seq.h)
    if constexpr (WIRE == 0) {
        /* Push my rows into the peer's slot. `x` is a tight [M][n] of bf16 (the launcher refuses a
         * pitched one), so a row range is a 16B-word range. */
        const int wpr = (int)(n >> 3);
        const int wend = r1 * wpr;
        const int4* const in4 = (const int4*)x;
        for (int k = r0 * wpr + (int)tid; k < wend; k += (int)THR) {
            const int4 v = in4[k];
            ps[k] = v;
            hck += r2d_archk_u4(v, 4u * (unsigned)k);
        }
    } else {
        /* Rotate, amax, quantise and pack straight into the peer's slot. A wave owns whole chunks,
         * so every lane emits ARQ_NWORD dwords per chunk and the flush is lane-uniform. No group is
         * partial (n is whole chunks, a block owns whole rows), so the standalone kernel's `live`
         * guard is unnecessary and every cross-lane stage is fully active. */
        for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
            const int c = c00 + ci;
            unsigned int acc[ARQ_NWORD];
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi) acc[wi] = 0u;
#pragma unroll
            for (int t = 0; t < ARQ_ITERS; ++t) {
                const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
                float v[ARQ_EPL];
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) v[i] = bf2f(x[off + i]);
                arq_wht(v, lig);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) a = fmaxf(a, fabsf(v[i]));
                a = fmaxf(a, r2d_xor_lane<1>(a));
                a = fmaxf(a, r2d_xor_lane<2>(a));
                a = fmaxf(a, r2d_xor_lane<4>(a));
                float sc = (a > 0.0f) ? bf2f(f2bf(a * (1.0f / (float)ARQ_QMAX))) : 1.0f;
                if (!(sc > 0.0f)) sc = 1.0f;
                if (lig == 0) {
                    const unsigned short sc16 = (unsigned short)(__float_as_uint(sc) >> 16);
                    p_sc[g] = sc16;
                    Lsc[g] = sc;
                    hck += r2d_archk_mix(sc16, R2D_ARCHK_U16 + (unsigned)g);
                }
                const float inv = 1.0f / sc;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) {
                    const unsigned int sym = (unsigned int)(
                        min(max((int)rintf(v[i] * inv), ARQ_QMIN), ARQ_QMAX) - ARQ_QMIN);
                    const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                    acc[wi] |= sym << bo;
                    if (bo + ARQ_BITS > 32) acc[wi + 1] |= sym >> (32 - bo);
                }
            }
            /* Flush lane-contiguously, widest region first, so each is one coalesced store. */
            char* const pb = p_pay + (size_t)c * ARQ_CBYTES;
            const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);   // the chunk's first dword
#pragma unroll
            for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                *(uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16) =
                    make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]);
                hck += r2d_archk_u4(make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]),
                                    cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
            }
            if constexpr (ARQ_NWORD % 4 >= 2) {
                *(uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8) =
                    make_uint2(acc[ARQ_NWORD & ~3], acc[(ARQ_NWORD & ~3) + 1]);
                const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                hck += r2d_archk_mix(acc[ARQ_NWORD & ~3], e) +
                       r2d_archk_mix(acc[(ARQ_NWORD & ~3) + 1], e + 1u);
            }
            if constexpr (ARQ_NWORD % 2 == 1) {
                *(unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4) =
                    acc[ARQ_NWORD - 1];
                hck += r2d_archk_mix(acc[ARQ_NWORD - 1],
                                     cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
            }
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi)
                Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane] = acc[wi];
        }
    }
    r2d_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)b, sq);
    /* The drain modes are r2d_ar_oneshot_2rank_exact's, selected by the same variant table. */
    if (drain == 1) __threadfence_system();
    else if (drain == 3) asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");  // RDNA2 vector store wait
    __syncthreads();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        arq_store_rel(&peer_flags[b], sq);
        unsigned long long z = 0;
        /* A handshake that cannot complete is a lockstep violation; trap rather than sum a slot the
         * peer never filled. */
        while (r2d_ar_seq_behind(arq_load_acq(&my_flags[b]), sq)) {
            if (++z > R2D_ARQ_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    if (acq) __threadfence_system();
    r2d_archk_wait(my_flags, nbw, s_slot, (unsigned)b, sq, [&](unsigned int& h) {
        if constexpr (WIRE == 0) {
            const int wpr = (int)(n >> 3);
            const int4* const m4 = (const int4*)ms;
            for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR)
                h += r2d_archk_u4(m4[k], 4u * (unsigned)k);
        } else {
            for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
                const int c = c00 + ci;
                const char* const pb = m_pay + (size_t)c * ARQ_CBYTES;
                const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);
#pragma unroll
                for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4)
                    h += r2d_archk_u4(*(const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16),
                                      cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
                if constexpr (ARQ_NWORD % 4 >= 2) {
                    const uint2 u = *(const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8);
                    const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                    h += r2d_archk_mix(u.x, e) + r2d_archk_mix(u.y, e + 1u);
                }
                if constexpr (ARQ_NWORD % 2 == 1)
                    h += r2d_archk_mix(*(const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4),
                                       cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
#pragma unroll
                for (int t = 0; t < ARQ_ITERS; ++t) {
                    const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                    if (lig == 0) h += r2d_archk_mix(m_sc[g], R2D_ARCHK_U16 + (unsigned)g);
                }
            }
        }
    });

    if constexpr (WIRE == 6) {
        /* Reduce: unpack both halves of every chunk this block owns, add in fp32, inverse-rotate,
         * and store the bf16 sum into `x`, as the standalone compressed all-reduce does. */
        for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
            const int c = c00 + ci;
            const char* const pb = m_pay + (size_t)c * ARQ_CBYTES;
            unsigned int pac[ARQ_NWORD], lac[ARQ_NWORD];
#pragma unroll
            for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                const uint4 pq = *(const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16);
                pac[w4] = pq.x; pac[w4 + 1] = pq.y; pac[w4 + 2] = pq.z; pac[w4 + 3] = pq.w;
            }
            if constexpr (ARQ_NWORD % 4 >= 2) {
                const uint2 pu = *(const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8);
                pac[ARQ_NWORD & ~3] = pu.x; pac[(ARQ_NWORD & ~3) + 1] = pu.y;
            }
            if constexpr (ARQ_NWORD % 2 == 1)
                pac[ARQ_NWORD - 1] =
                    *(const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4);
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi)
                lac[wi] = Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane];
#pragma unroll
            for (int t = 0; t < ARQ_ITERS; ++t) {
                const int gl = t * ARQ_GPW + gw;
                const int g = c * ARQ_CG + gl;
                const float psc = __uint_as_float((unsigned int)m_sc[g] << 16);
                const float lsc = Lsc[g];
                float v[ARQ_EPL];
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) {
                    const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                    unsigned int psy = pac[wi] >> bo, lsy = lac[wi] >> bo;
                    if (bo + ARQ_BITS > 32) {
                        psy |= pac[wi + 1] << (32 - bo);
                        lsy |= lac[wi + 1] << (32 - bo);
                    }
                    /* The two ranks add the pair in opposite order; fp32 add commutes exactly, so
                     * they agree bit for bit as long as neither product is contracted into an FMA
                     * (libr2d/CMakeLists.txt passes -ffp-contract=off for this). */
                    v[i] = (float)((int)(psy & ARQ_MASK) + ARQ_QMIN) * psc
                         + (float)((int)(lsy & ARQ_MASK) + ARQ_QMIN) * lsc;
                }
                arq_wht(v, lig);
                const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) x[off + i] = f2bf(v[i]);
            }
        }
        /* Pass two reads all of `x`'s row; each wave wrote only its own chunks. */
        __syncthreads();
    }

    /* WIRE == 0: the peer's rows are now in this rank's scratch, in x's [M][n] layout. */
    const uint16_t* __restrict__ P = (const uint16_t*)ms;

    for (int row = r0; row < r1; ++row) {
        uint16_t* __restrict__ xr = x + (size_t)row * n;
        const uint16_t* __restrict__ pr = P + (size_t)row * n;
        uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
        const uint16_t* __restrict__ nr = RES ? rr : xr;

        (void)pr;
        float ss = 0.0f;
        if constexpr (POST && WIRE == 0 && RES) {
            /* Pass one reduces and takes the sum's sum of squares; pass two post-norms it, adds it
             * into the stream and takes the stream's. Each thread reads back only its own columns. */
            float s1s = 0.0f;
            for (uint32_t i = tid; i < n; i += THR) {
                const uint16_t a = f2bf(bf2f(xr[i]) + bf2f(pr[i]));
                xr[i] = a;
                const float av = bf2f(a);
                s1s += av * av;
            }
            const float s1 = rsqrtf(block_sum<THR / kWave>(s1s, lds) / (float)n + eps);
            __syncthreads();   // lds is reused by the second sum
            for (uint32_t i = tid; i < n; i += THR) {
                const float g = WF32 ? ((const float*)wp)[i] : bf2f(((const uint16_t*)wp)[i]);
                const uint16_t pv = f2bf(bf2f(xr[i]) * s1 * (g + wadd));
                const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(pv));
                rr[i] = h;
                const float v = bf2f(h);
                ss += v * v;
            }
        } else
        for (uint32_t i = tid; i < n; i += THR) {
            /* The exact wire reduces here, in the norm's first pass; the compressed one already
             * reduced into `x`. */
            uint16_t a;
            if constexpr (WIRE == 0) { a = f2bf(bf2f(xr[i]) + bf2f(pr[i])); xr[i] = a; }
            else                     { a = xr[i]; }
            float v;
            if (RES) { const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(a)); rr[i] = h; v = bf2f(h); }
            else     { v = bf2f(a); }
            ss += v * v;
        }
        /* block_sum's barrier is also what publishes pass one's stores to pass two's reads. */
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
        norm_quant_row<WF32, THR, HI8, SUB>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                            q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb,
                                            rs, wadd);
        /* lds is reused by this block's next row; without the barrier a thread still reading it
         * would race the next row's write. */
        __syncthreads();
    }
}

// Post-norm + residual add + next centered norm + rotated int8 quantiser in one kernel:
// a is the branch output, w_a its post-norm gain (centered by wadd_post), x the residual stream
// (updated), w the next norm's gain (centered by wadd), q/s the rotated int8 codes and scales.
// The intermediate post-norm, the residual sum and the norm output are each rounded to bf16
// exactly where the unfused rmsnorm + add + rmsnorm_had_quant_i8g chain rounds them.
template <uint32_t THR, int PER, bool WF32, class CH = R2dUnchained>
__global__ __launch_bounds__(THR) void rmsnorm_post_had_quant_i8g_kernel(
    const uint16_t* __restrict__ a, const void* __restrict__ wa, uint16_t* __restrict__ x,
    const void* __restrict__ w, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t n, uint32_t nkb, float eps_post, float eps, float wadd_post, float wadd,
    uint32_t a_ld, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    __shared__ float lds[2][THR / kWave];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const uint16_t* __restrict__ ar = a + (size_t)row * a_ld;
    uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    float ss = 0.0f;
    if constexpr (PER > 0) {
        float av[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const uint32_t i = tid + (uint32_t)k * THR;
            av[k] = bf2f(ar[i]);
            ss += av[k] * av[k];
        }
        const float rs_post = rsqrtf(block_sum<THR / kWave>(ss, lds[0]) / (float)n + eps_post);
        float sx = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const uint32_t i = tid + (uint32_t)k * THR;
            const float wav = WF32 ? ((const float*)wa)[i] : bf2f(((const uint16_t*)wa)[i]);
            const uint16_t t = f2bf(av[k] * rs_post * (wav + wadd_post));
            const uint16_t h = f2bf(bf2f(xr[i]) + bf2f(t));
            xr[i] = h;
            const float v = bf2f(h);
            sx += v * v;
        }
        const float rs = rsqrtf(block_sum<THR / kWave>(sx, lds[1]) / (float)n + eps);
        norm_quant_row<WF32, THR, true, 1u>(xr, w, nullptr, q + (size_t)row * q_ld,
                                            s, (size_t)row * s_ld, n, nkb, rs, wadd);
    } else {
        for (uint32_t i = tid; i < n; i += THR) {
            const float v = bf2f(ar[i]);
            ss += v * v;
        }
        const float rs_post = rsqrtf(block_sum<THR / kWave>(ss, lds[0]) / (float)n + eps_post);
        float sx = 0.0f;
        for (uint32_t i = tid; i < n; i += THR) {
            const float wav = WF32 ? ((const float*)wa)[i] : bf2f(((const uint16_t*)wa)[i]);
            const uint16_t t = f2bf(bf2f(ar[i]) * rs_post * (wav + wadd_post));
            const uint16_t h = f2bf(bf2f(xr[i]) + bf2f(t));
            xr[i] = h;
            const float v = bf2f(h);
            sx += v * v;
        }
        const float rs = rsqrtf(block_sum<THR / kWave>(sx, lds[1]) / (float)n + eps);
        norm_quant_row<WF32, THR, true, 1u>(xr, w, nullptr, q + (size_t)row * q_ld,
                                            s, (size_t)row * s_ld, n, nkb, rs, wadd);
    }
    if constexpr (CH::on) r2d_chain_done();
}

}  // namespace

// `w` is the norm gain, f32 when `w_f32` and bf16 otherwise (see r2d_model_bf16's rmsnorm). `y`
// may be null when nothing reads the bf16 post-norm tensor; every current caller has a reader (the
// fp8a16 matvec at M = 1).
//
// `res`, when given, is the fused_add_rms_norm form: `res += x` in f32, rounded to bf16 and stored,
// and the norm is taken of the stored value, bit-identical to `add` + `rmsnorm`. Pass 0 for the
// plain form. It may alias `y`; see the note at the top of the file.
//
//   x    [M][n]              bf16, `x_ld` elements a row (0 = n)
//   res  [M][n]              bf16, `r_ld` elements a row (0 = n), optional, read and written
//   w    [n]                 f32 or bf16
//   y    [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q    [M][n]              E4M3 (rotated int8 when `hi8`), `q_ld` bytes a row (0 = n), rounded
//                            up to 4
//   s    [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
//
// `hi8` additionally requires n % 128 == 0, as gated_quant_fp8_launch's `rot`. `wide` (with hi8):
// IQ8R's scale per 256 columns, n % 256 == 0 and `s` [M][n/256].
static int rmsnorm_quant_launch(long x, long res, long w, long y, long q, long s, int M, int n,
                                float eps, float wadd, int w_f32, int x_ld, int r_ld, int y_ld,
                                int q_ld, int s_ld, long stream, bool hi8, bool wide = false,
                                bool chain = false) {
    if (!x || !w || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;              // a lane owns four columns; see the kernel
    if (hi8 && (n % (int)kGroup)) return -6;
    if (wide && (!hi8 || n % (2 * (int)kGroup))) return -6;
    if (!x_ld) x_ld = n;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;

    // One workgroup per row, so a decode batch is 8-72 workgroups and the kernel is latency bound;
    // the workgroup width is the parallelism knob (crossover table in r2d_act_threads).
    //
    // rmsnorm_bf16 must pick the same width from the same function: the width decides which
    // columns a thread sums, so a different width changes the last bits and breaks bit identity.
    const int thr = r2d_act_threads(M, n);
    /* The chained form at decode heights, the rotated int8 forms only (libr4d's rule). */
    const bool ch = chain && hi8 && M <= 64;
#define R2D_RQ_HS(wf, rs, T, H, SUB)                                                            \
    do { if (ch) R2D_RQ_HSC(wf, rs, T, H, SUB, r4dchain);                                      \
         else    R2D_RQ_HSC(wf, rs, T, H, SUB, R2dUnchained); } while (0)
#define R2D_RQ_HSC(wf, rs, T, H, SUB, CH_)                                                      \
    hipLaunchKernelGGL((rmsnorm_quant_fp8_kernel<wf, rs, T, H, SUB, CH_>), dim3((uint32_t)M),    \
                       dim3(T), 0, \
                       (hipStream_t)stream, (const uint16_t*)x, (uint16_t*)res, (const void*)w,  \
                       (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)n, (uint32_t)nkb, eps,    \
                       wadd, (uint32_t)x_ld, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld,     \
                       (uint32_t)s_ld)
#define R2D_RQ_T(wf, rs, T)                                                                     \
    do { if (wide) R2D_RQ_HS(wf, rs, T, true, 2u);                                              \
         else if (hi8) R2D_RQ_HS(wf, rs, T, true, 1u);                                          \
         else R2D_RQ_HS(wf, rs, T, false, 1u); } while (0)
#define R2D_RQ(wf, rs)                                                                          \
    do { if (thr == 1024)     R2D_RQ_T(wf, rs, 1024);                                           \
         else if (thr == 512) R2D_RQ_T(wf, rs, 512);                                            \
         else                 R2D_RQ_T(wf, rs, 256); } while (0)
    if (w_f32) { if (res) R2D_RQ(true, true);  else R2D_RQ(true, false); }
    else       { if (res) R2D_RQ(false, true); else R2D_RQ(false, false); }
#undef R2D_RQ
#undef R2D_RQ_T
#undef R2D_RQ_HS
#undef R2D_RQ_HSC
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r2d_rmsnorm_quant_fp8(long x, long res, long w, long y, long q, long s, int M, int n,
                                     float eps, float wadd, int w_f32, int x_ld, int r_ld,
                                     int y_ld, int q_ld, int s_ld, long stream) {
    return rmsnorm_quant_launch(x, res, w, y, q, s, M, n, eps, wadd, w_f32, x_ld, r_ld, y_ld,
                                q_ld, s_ld, stream, false);
}

// The same norm with had_quant_act_i8g's quantiser on its pass: the width-128 Hadamard, then int8
// codes at amax / 127 per (row, 128). For a rotated int8 linear (dtype i8a8h); `q` is int8.
extern "C" int r2d_rmsnorm_had_quant_i8g(long x, long res, long w, long y, long q, long s, int M,
                                         int n, float eps, float wadd, int w_f32, int x_ld,
                                         int r_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return rmsnorm_quant_launch(x, res, w, y, q, s, M, n, eps, wadd, w_f32, x_ld, r_ld, y_ld,
                                q_ld, s_ld, stream, true);
}

// `mode` is 0 for silu (down_proj's input), 1 for sigmoid (a gated attention o_proj's), as in
// r2d_gated_had_quant_i8, and 2 for gelu_tanh (Gemma's GeGLU down_proj input).
//
//   gu [M][2n]             bf16, gate first then up, `gu_ld` elements a row (0 = 2n)
//   y  [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q  [M][n]              E4M3 (int8 when `i8`), `q_ld` bytes a row (0 = n), rounded up to 4
//   s  [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
//
// `rot` additionally requires n % 128 == 0: a ragged last group is fine unrotated (zero-padded,
// masked by the GEMM) but a butterfly mixing real values with padding has no matching weight block.
// `rot` with `i8` is had_quant_act_i8g's form (gated_had_quant_i8g), for a rotated int8 down
// projection; `rot` alone pairs with a rotated four-bit expert, which reads E4M3.
// `wide` (with rot and i8): IQ8R's scale per 256 columns, as rmsnorm_quant_launch's.
static int gated_quant_fp8_launch(long gu, long y, long q, long s, int M, int n, int mode,
                                  int gu_ld, int y_ld, int q_ld, int s_ld, RadStream stream,
                                  bool rot, bool i8 = false, bool wide = false,
                                  bool chain = false) {
    int emit_rc = RAD_OK;
    if (!gu || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;
    if (mode < 0 || mode > 2) return -5;
    if (rot && (n % (int)kGroup)) return -6;
    if (wide && (!rot || !i8 || n % (2 * (int)kGroup))) return -6;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;
    // One wave per group, capped at r2d_act_threads' width. For small M, split across grid.y
    // so decode/draft passes saturate all WGPs (zero LDS, zero cross-wave dependency).
    int thr = std::min(nkb, r2d_act_threads(M, n) / (int)kWave) * (int)kWave;
    int gblocks = 1;
    if (M < 36 && nkb > 1) {
        const int wpb = (M <= 2) ? 1 : (M <= 8 ? 2 : 4);
        thr = std::min(nkb, wpb) * (int)kWave;
        gblocks = (nkb + wpb - 1) / wpb;
    }
    /* The chained form at decode heights, the rotated forms only (libr4d's rule). */
    const bool ch = chain && rot && M <= (wide ? 64 : 64 * 16);
#define R2D_GQ_R(a, R, I) R2D_GQ_RS(a, R, I, 1u)
#define R2D_GQ_RS(a, R, I, SUB)                                                                 \
    do { if (ch) R2D_GQ_RSC(a, R, I, SUB, r4dchain);                                           \
         else    R2D_GQ_RSC(a, R, I, SUB, R2dUnchained); } while (0)
#define R2D_GQ_RSC(a, R, I, SUB, CH_)                                                           \
    emit_rc = R2D_EMIT(stream, (gated_quant_fp8_kernel<a, R, I, SUB, CH_>),                     \
                       dim3((uint32_t)M, (uint32_t)gblocks), dim3(thr), \
                       0, (const uint16_t*)gu, (uint16_t*)y, (uint8_t*)q,                      \
                       (float*)s, (uint32_t)n, (uint32_t)nkb, (uint32_t)gu_ld, (uint32_t)y_ld,  \
                       (uint32_t)q_ld, (uint32_t)s_ld)
#define R2D_GQ(a)                                                                               \
    do { if (wide) R2D_GQ_RS(a, true, true, 2u);                                                \
         else if (rot && i8) R2D_GQ_R(a, true, true);                                           \
         else if (rot) R2D_GQ_R(a, true, false);                                                \
         else if (i8) R2D_GQ_R(a, false, true);                                                 \
         else R2D_GQ_R(a, false, false); } while (0)
    if (mode == 0)      R2D_GQ(0);
    else if (mode == 1) R2D_GQ(1);
    else                R2D_GQ(2);
#undef R2D_GQ
#undef R2D_GQ_R
#undef R2D_GQ_RS
#undef R2D_GQ_RSC
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

extern "C" int r2d_gated_quant_fp8(long gu, long y, long q, long s, int M, int n, int mode,
                                   int gu_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, false);
}

extern "C" int r2d_gated_had_quant_fp8(long gu, long y, long q, long s, int M, int n, int mode,
                                       int gu_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, true);
}

// The same product with had_quant_act_i8g's quantiser: `q` is int8.
extern "C" int r2d_gated_had_quant_i8g(long gu, long y, long q, long s, int M, int n, int mode,
                                       int gu_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, true, true);
}

// act . x with the gate and x in separate buffers; see the kernel for why a row is a (token, head)
// pair and why the activation is rounded to bf16 before the product. `mode` 0 silu or 1 sigmoid, as
// in r2d_gated_quant_fp8; this form has no gelu_tanh arm.
//
//   g  [M][.]              bf16, `g_ld` elements a row; the gate starts at element 0 of the row,
//                          so a caller with a [q|gate] projection passes g already offset
//   x  [M][n]              bf16, `x_ld` elements a row (0 = n)
//   y  [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q  [M][n]              E4M3 (int8 when `i8`), `q_ld` bytes a row (0 = n), rounded up to 4
//   s  [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
//
// `rot` (int8 only): gate_had_quant_i8g, the 128-wide Hadamard before the absmax, n % 128 == 0;
// `wide` (with rot): IQ8R's scale per 256 columns, n % 256 == 0.
static int gate_quant_fp8_emit(long g, long x, long y, long q, long s, int M, int n, int mode,
                               int g_ld, int x_ld, int y_ld, int q_ld, int s_ld,
                               RadStream stream, bool i8 = false, bool rot = false,
                               bool wide = false, bool chain = false) {
    int emit_rc = RAD_OK;
    if (!g || !x || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;
    if (rot && (!i8 || n % (int)kGroup)) return -3;
    if (wide && (!rot || n % (2 * (int)kGroup))) return -3;
    if (mode != 0 && mode != 1) return -5;
    if (!g_ld) g_ld = n;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;
    // A wave a group, capped at r2d_act_threads' width, split across grid.y for small M.
    int thr = std::min(nkb, r2d_act_threads(M, n) / (int)kWave) * (int)kWave;
    int gblocks = 1;
    if (M < 36 && nkb > 1) {
        const int wpb = (M <= 2) ? 1 : (M <= 8 ? 2 : 4);
        thr = std::min(nkb, wpb) * (int)kWave;
        gblocks = (nkb + wpb - 1) / wpb;
    }
    /* A row is a (token, head) pair: decode heights are 64 tokens of up to 32 heads. The chained
     * form for the rotated forms only (libr4d's rule). */
    const bool ch = chain && rot && M <= 64 * 32;
#define R2D_GTQ_I(a, I) R2D_GTQ_K(a, I, false, 1u)
#define R2D_GTQ_K(a, I, R, SUB)                                                                 \
    do { if (ch) R2D_GTQ_KC(a, I, R, SUB, r4dchain);                                           \
         else    R2D_GTQ_KC(a, I, R, SUB, R2dUnchained); } while (0)
#define R2D_GTQ_KC(a, I, R, SUB, CH_)                                                           \
    emit_rc = R2D_EMIT(stream, (gate_quant_fp8_kernel<a, I, R, SUB, CH_>),                      \
                       dim3((uint32_t)M, (uint32_t)gblocks), dim3(thr), 0, \
                       (const uint16_t*)g, (const uint16_t*)x,                                 \
                       (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)n, (uint32_t)nkb,        \
                       (uint32_t)g_ld, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)q_ld,          \
                       (uint32_t)s_ld)
#define R2D_GTQ(a)                                                                              \
    do { if (wide) R2D_GTQ_K(a, true, true, 2u);                                                \
         else if (rot) R2D_GTQ_K(a, true, true, 1u);                                            \
         else if (i8) R2D_GTQ_I(a, true);                                                       \
         else R2D_GTQ_I(a, false); } while (0)
    if (mode == 0) R2D_GTQ(0);
    else           R2D_GTQ(1);
#undef R2D_GTQ
#undef R2D_GTQ_I
#undef R2D_GTQ_K
#undef R2D_GTQ_KC
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

extern "C" int r2d_gate_quant_fp8(long g, long x, long y, long q, long s, int M, int n, int mode,
                                  int g_ld, int x_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gate_quant_fp8_emit(g, x, y, q, s, M, n, mode, g_ld, x_ld, y_ld, q_ld, s_ld,
                               (RadStream)(uintptr_t)stream);
}

// The fused all-reduce. The IPC arguments are r2d_ar_oneshot_2rank_exact's (double-buffered
// scratch, per-block flags, device-resident sequence counters); the rest are r2d_rmsnorm_quant_fp8's,
// except:
//
//   * `x` has no pitch: it is also the all-reduce message, pushed as a range of 16B words, and a
//     pitch would make the ranks disagree about a block's bytes.
//   * `nblocks` is clamped to M, since a block owns whole rows.
//
// `res` behaves as in r2d_rmsnorm_quant_fp8. Returns 0, or a negative code for an unserved shape.
extern "C" int r2d_ar_rmsnorm_quant_fp8_chunk_elems(void) { return ARQ_CE; }

// `hi8` is the rotated int8 form (ar_rmsnorm_had_quant_i8g): `q` is int8, n % 128 == 0, and there
// is no post-norm.
static int ar_rmsnorm_quant_launch(long peer_scratch, long my_scratch, long peer_flags,
                                   long my_flags, long seq_ctrs, long slot_stride16,
                                   long x, long res, long w, long y, long q, long s,
                                   int M, int n, float eps, float wadd, int w_f32,
                                   int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                   int nblocks, int nthreads, int drain, int acq, int wire,
                                   long loc_pack, long loc_scale_off, long wp, bool hi8,
                                   bool wide = false) {
    if (!x || !w || !q || !s) return -1;
    if (wp && (!res || wire != 0)) return -10;   // a post-norm needs the stream and the exact wire
    if (hi8 && wp) return -11;
    if (hi8 && (n % (int)kGroup)) return -12;
    if (wide && (!hi8 || n % (2 * (int)kGroup))) return -12;
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (M <= 0 || n <= 0) return -2;
    // n % 8: n bf16 is a whole number of 16B words (see the push), which also gives every lane its
    // four columns (see norm_quant_row).
    if (n % 8) return -5;
    if (wire != 0 && wire != 6) return -7;
    // A chunk may not straddle a row, or the ranks would disagree about a block's bytes.
    if (wire == 6 && (n % ARQ_CE)) return -8;
    if (wire == 6 && (!loc_pack || loc_scale_off <= 0)) return -9;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int nbw = r2d_ar_max_blocks();       // the counter capacity; see r2d_ar_seq.h
    if (nb > nbw) nb = nbw;
    // The width must be r2d_act_threads', as for the standalone norm (it fixes the summation order).
    const int thr = nthreads ? nthreads : r2d_act_threads(M, n);
    if (thr != 256 && thr != 512 && thr != 1024) return -6;
#define R2D_ARQ_H(wf, rs, T, W, PO, H) R2D_ARQ_HS(wf, rs, T, W, PO, H, 1u)
#define R2D_ARQ_HS(wf, rs, T, W, PO, H, SUB)                                                    \
    hipLaunchKernelGGL((ar_rmsnorm_quant_fp8_kernel<wf, rs, T, W, PO, H, SUB>),                  \
                       dim3((uint32_t)nb), \
                       dim3(T), 0,                                                               \
                       (hipStream_t)stream, (uint16_t*)x, (uint16_t*)res, (const void*)w,        \
                       (const void*)wp,                                                          \
                       (uint16_t*)y, (uint8_t*)q, (float*)s, (int4*)peer_scratch,                \
                       (const int4*)my_scratch, (unsigned int*)peer_flags,                       \
                       (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (char*)loc_pack,        \
                       (long)loc_scale_off, M, (uint32_t)n,                                      \
                       (uint32_t)nkb, eps, wadd, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld, \
                       (uint32_t)s_ld, (int)slot_stride16, drain, acq, (unsigned)nbw)
#define R2D_ARQ_P(wf, rs, T, W, PO) R2D_ARQ_H(wf, rs, T, W, PO, false)
#define R2D_ARQ_T(wf, rs, T, W)                                                                  \
    do { if (wide) R2D_ARQ_HS(wf, rs, T, W, false, true, 2u);                                    \
         else if (hi8) R2D_ARQ_H(wf, rs, T, W, false, true);                                     \
         else R2D_ARQ_P(wf, rs, T, W, false); } while (0)
#define R2D_ARQ_W(wf, rs, T)                                                                     \
    do { if (wire == 6) R2D_ARQ_T(wf, rs, T, 6);                                                 \
         else if (rs && wp) R2D_ARQ_P(wf, rs, T, 0, true);                                       \
         else R2D_ARQ_T(wf, rs, T, 0); } while (0)
#define R2D_ARQ(wf, rs)                                                                          \
    do { if (thr == 1024)     R2D_ARQ_W(wf, rs, 1024);                                           \
         else if (thr == 512) R2D_ARQ_W(wf, rs, 512);                                            \
         else                 R2D_ARQ_W(wf, rs, 256); } while (0)
    if (w_f32) { if (res) R2D_ARQ(true, true);  else R2D_ARQ(true, false); }
    else       { if (res) R2D_ARQ(false, true); else R2D_ARQ(false, false); }
#undef R2D_ARQ
#undef R2D_ARQ_W
#undef R2D_ARQ_T
#undef R2D_ARQ_P
#undef R2D_ARQ_H
#undef R2D_ARQ_HS
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r2d_ar_rmsnorm_quant_fp8(long peer_scratch, long my_scratch, long peer_flags,
                                        long my_flags, long seq_ctrs, long slot_stride16,
                                        long x, long res, long w, long y, long q, long s,
                                        int M, int n, float eps, float wadd, int w_f32,
                                        int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                        int nblocks, int nthreads, int drain, int acq, int wire,
                                        long loc_pack, long loc_scale_off, long wp) {
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, wp, false);
}

// The same with had_quant_act_i8g's quantiser on the norm's pass (no post-norm).
extern "C" int r2d_ar_rmsnorm_had_quant_i8g(long peer_scratch, long my_scratch, long peer_flags,
                                            long my_flags, long seq_ctrs, long slot_stride16,
                                            long x, long res, long w, long y, long q, long s,
                                            int M, int n, float eps, float wadd, int w_f32,
                                            int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                            int nblocks, int nthreads, int drain, int acq,
                                            int wire, long loc_pack, long loc_scale_off,
                                            int group) {
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -12;
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, 0, true,
                                   group == 2 * (int)kGroup);
}

/* 4-rank exact all-reduce + residual add + RMSNorm + WHT-128 + per-(row, group) INT8 quant in one
 * chained kernel (DFly2.1 TP4 attention/FFN junctions). Byte-identical to all_reduce(exact, 4rank)
 * -> add_bf16 -> rmsnorm_had_quant_i8g (same ascending-rank fp32 fold, same r2d_act_threads width,
 * same norm_quant_row epilogue). */
struct ArHq4Peers {
    int4* scratch[3];
    unsigned int* flags[3];
    int rank[3];
    int pad;
};

__device__ __forceinline__ int4 arw4_fold4_exact(int4 v0, int4 v1, int4 v2, int4 v3) {
    const uint32_t x[4][4] = {
        { (uint32_t)v0.x, (uint32_t)v0.y, (uint32_t)v0.z, (uint32_t)v0.w },
        { (uint32_t)v1.x, (uint32_t)v1.y, (uint32_t)v1.z, (uint32_t)v1.w },
        { (uint32_t)v2.x, (uint32_t)v2.y, (uint32_t)v2.z, (uint32_t)v2.w },
        { (uint32_t)v3.x, (uint32_t)v3.y, (uint32_t)v3.z, (uint32_t)v3.w },
    };
    uint32_t o[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            a0 += bf16w_lo(x[r][q]);
            a1 += bf16w_hi(x[r][q]);
        }
        o[q] = bf16x2_rne_nan(a0, a1);
    }
    return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

__device__ __forceinline__ int4 arw4_fold4_base(const int4* __restrict__ my_base,
                                                int parity, int slot_stride16, size_t gk,
                                                int4 my_v, int rank) {
    const size_t s0 = (size_t)parity * 4u * (size_t)slot_stride16 + gk;
    const size_t st = (size_t)slot_stride16;
    switch (rank) {
        case 0: return arw4_fold4_exact(my_v, my_base[s0 + st], my_base[s0 + 2u * st], my_base[s0 + 3u * st]);
        case 1: return arw4_fold4_exact(my_base[s0], my_v, my_base[s0 + 2u * st], my_base[s0 + 3u * st]);
        case 2: return arw4_fold4_exact(my_base[s0], my_base[s0 + st], my_v, my_base[s0 + 3u * st]);
        default: return arw4_fold4_exact(my_base[s0], my_base[s0 + st], my_base[s0 + 2u * st], my_v);
    }
}

__device__ __forceinline__ float arw4_bf16x8_ss(int4 w) {
    const uint32_t u[4] = { (uint32_t)w.x, (uint32_t)w.y, (uint32_t)w.z, (uint32_t)w.w };
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float lo = bf16w_lo(u[q]), hi = bf16w_hi(u[q]);
        ss += lo * lo;
        ss += hi * hi;
    }
    return ss;
}

__device__ __forceinline__ int4 arhq4_fold4(const int4* const* src4, size_t k) {
    return arw4_fold4_exact(src4[0][k], src4[1][k], src4[2][k], src4[3][k]);
}

template <bool WF32, bool RES, bool POST, uint32_t THR, uint32_t SUB, class CH>
__global__ __launch_bounds__(THR) void ar_rmsnorm_had_quant_i8g_4rank_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, ArHq4Peers pa, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs, int M, uint32_t n,
    uint32_t nkb, float eps, float post_eps, float wadd, uint32_t r_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld, int slot_stride16, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr) {
    constexpr int WS = 4, NPEERS = 3;
    if constexpr (CH::on) r2d_chain_wait_vec();
    R2dArWidePeers<int4, NPEERS> peers;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        peers.scratch[p] = pa.scratch[p];
        peers.flags[p] = pa.flags[p];
        peers.rank[p] = pa.rank[p];
    }
    extern __shared__ uint16_t sh_x[];
    __shared__ float lds[2][THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)bk * M) / nb), r1 = (int)(((long)(bk + 1) * M) / nb);
    const int wpr = (int)(n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    int4* const a4 = (int4*)x;
    int4* const sh_x4 = reinterpret_cast<int4*>(sh_x);
    const bool use_lds = (!RES && !POST && n <= 4096u);

    const long long gate_word = r2d_ar_link_word(gate, tid);
    r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
    const bool shared_mb = (peers.scratch[0] == my_base);
    if (!POST && (r1 - r0) == 1 && wpr <= (int)THR && n <= 4096u) {
        const bool active = ((int)tid < wpr);
        const int gk = k0 + (int)tid;
        int4 r_pre = make_int4(0, 0, 0, 0);
        if (active) {
            const int4 v = a4[gk];
            sh_x4[tid] = v;
            if (shared_mb) {
                ps[0][gk] = v;
            } else {
                const int kOff[NPEERS] = { 1, 3, 2 };
#pragma unroll
                for (int i = 0; i < NPEERS; ++i) {
                    const int dst_rank = (rank + kOff[i]) & 3;
                    const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
                    int4* const dst = p == 0 ? ps[0] : (p == 1 ? ps[1] : ps[2]);
                    r2d_ar_store_nt_i4(&dst[gk], v);
                }
            }
        }
        r2d_ar_publish<WS>(peers, bk, rank, 2u * sq, drain, pub);
        if (active && RES)
            r_pre = *reinterpret_cast<const int4*>(res + (size_t)r0 * r_ld + (size_t)tid * 8u);
        r2d_ar_await_rank<WS>(peers, my_flags, bk, rank, 2u * sq, acq);
        r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);
        float ss = 0.0f;
        if (active) {
            const int4 my_v = sh_x4[tid];
            const int4 folded = arw4_fold4_base(my_base, parity, slot_stride16, (size_t)gk, my_v, rank);
            a4[gk] = folded;
            if constexpr (RES) {
                const uint32_t fu[4] = { (uint32_t)folded.x, (uint32_t)folded.y,
                                         (uint32_t)folded.z, (uint32_t)folded.w };
                const uint32_t ru[4] = { (uint32_t)r_pre.x, (uint32_t)r_pre.y,
                                         (uint32_t)r_pre.z, (uint32_t)r_pre.w };
                uint32_t ho[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint16_t h0 = f2bf(bf2f((uint16_t)(ru[q] & 0xffffu)) + bf2f((uint16_t)(fu[q] & 0xffffu)));
                    const uint16_t h1 = f2bf(bf2f((uint16_t)(ru[q] >> 16)) + bf2f((uint16_t)(fu[q] >> 16)));
                    ho[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                const int4 h_vec = make_int4((int)ho[0], (int)ho[1], (int)ho[2], (int)ho[3]);
                *reinterpret_cast<int4*>(res + (size_t)r0 * r_ld + (size_t)tid * 8u) = h_vec;
                sh_x4[tid] = h_vec;
            } else {
                sh_x4[tid] = folded;
                ss += arw4_bf16x8_ss(folded);
            }
        }
        __syncthreads();
        if constexpr (RES) {
            ss = 0.0f;
            for (uint32_t i = tid; i < n; i += THR) {
                const float v = bf2f(sh_x[i]);
                ss += v * v;
            }
        }
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds[1]) / (float)n + eps);
        norm_quant_row<WF32, THR, true, SUB>(sh_x, w, y ? y + (size_t)r0 * y_ld : nullptr,
                                             q + (size_t)r0 * q_ld, s, (size_t)r0 * s_ld,
                                             n, nkb, rs, wadd);
        if constexpr (CH::on) r2d_chain_done();
        return;
    }
    if (shared_mb) {
        int4* const dst = ps[0];
        for (int k = k0 + (int)tid; k < k1; k += (int)THR) dst[k] = a4[k];
    } else {
        const int kOff[NPEERS] = { 1, 3, 2 };
        int4* dsts[NPEERS];
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
            const int dst_rank = (rank + kOff[i]) & 3;
            const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
            dsts[i] = p == 0 ? ps[0] : (p == 1 ? ps[1] : ps[2]);
        }
        for (int k = k0 + (int)tid; k < k1; k += (int)THR) {
            const int4 v = a4[k];
#pragma unroll
            for (int i = 0; i < NPEERS; ++i) r2d_ar_store_nt_i4(&dsts[i][k], v);
        }
    }
    r2d_ar_handshake<WS>(peers, my_flags, bk, rank, 2u * sq, drain, acq, pub);
    r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

    const int4* src4[WS];
#pragma unroll
    for (int q_r = 0; q_r < WS; ++q_r)
        src4[q_r] = q_r == rank ? (const int4*)a4
                                : my_base + ((size_t)parity * WS + q_r) * (size_t)slot_stride16;

    for (int row = r0; row < r1; ++row) {
        const int rk0 = row * wpr;
        if constexpr (!RES && !POST) {
            if (use_lds) {
                float ss = 0.0f;
                for (int q_w = (int)tid; q_w < wpr; q_w += (int)THR) {
                    const int4 folded = arhq4_fold4(src4, (size_t)(rk0 + q_w));
                    a4[rk0 + q_w] = folded;
                    sh_x4[q_w] = folded;
                    ss += arw4_bf16x8_ss(folded);
                }
                __syncthreads();
                const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds[1]) / (float)n + eps);
                norm_quant_row<WF32, THR, true, SUB>(sh_x, w, y ? y + (size_t)row * y_ld : nullptr,
                                                     q + (size_t)row * q_ld, s, (size_t)row * s_ld,
                                                     n, nkb, rs, wadd);
                if (row + 1 < r1) __syncthreads();
                continue;
            }
        }
        for (int q_w = (int)tid; q_w < wpr; q_w += (int)THR)
            a4[rk0 + q_w] = arhq4_fold4(src4, (size_t)(rk0 + q_w));
        __syncthreads();

        uint16_t* __restrict__ xr = x + (size_t)row * n;
        uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
        const uint16_t* __restrict__ nr = RES ? rr : xr;

        float rs_post = 0.0f;
        if constexpr (POST) {
            float ss_p = 0.0f;
            for (uint32_t i = tid; i < n; i += THR) {
                const float v = bf2f(xr[i]);
                ss_p += v * v;
            }
            rs_post = rsqrtf(block_sum<THR / kWave>(ss_p, lds[0]) / (float)n + post_eps);
        }

        float ss = 0.0f;
        for (uint32_t i = tid; i < n; i += THR) {
            uint16_t a = xr[i];
            if constexpr (POST) {
                const float gp = WF32 ? ((const float*)wp)[i] : bf2f(((const uint16_t*)wp)[i]);
                a = f2bf(bf2f(a) * rs_post * (gp + wadd));
            }
            float v;
            if constexpr (RES) {
                const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(a));
                rr[i] = h;
                v = bf2f(h);
            } else {
                v = bf2f(a);
            }
            ss += v * v;
        }
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds[1]) / (float)n + eps);
        norm_quant_row<WF32, THR, true, SUB>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                             q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb,
                                             rs, wadd);
        if (row + 1 < r1) __syncthreads();
    }
    if constexpr (CH::on) r2d_chain_done();
}

static inline void r2d_fused_ar_fence(RadStream rs_st, int chain) {
    if (chain) r2d_ar_aql_next_fence((hipStream_t)rs_st, kR2dArFenceAgent);
}

static int ar_rmsnorm_had_quant_i8g_4rank_launch(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long x, long res, long w, long wp, long y, long q, long s,
    int M, int n, float eps, float post_eps, float wadd, int w_f32,
    int r_ld, int y_ld, int q_ld, int s_ld,
    int rank, long stream, int nblocks, int drain, int acq, int pub,
    int group, int chain, long gate, long gate_ctr) {
    constexpr int WS = 4, NPEERS = 3;
    if (!x || !w || !q || !s || !my_scratch || !my_flags || !seq_ctrs) return -1;
    if (wp && !res) return -10;
    if (!peer_scratch0 || !peer_scratch1 || !peer_scratch2 ||
        !peer_flags0 || !peer_flags1 || !peer_flags2) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -12;
    if (n % group) return -3;
    if ((long)M * n / 8 > slot_stride16) return -7;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int nkb = n / group;
    if (!s_ld) s_ld = nkb;

    ArHq4Peers pa{};
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    for (int i = 0; i < NPEERS; ++i) {
        pa.scratch[i] = (int4*)ps[i];
        pa.flags[i] = (unsigned int*)pf[i];
        pa.rank[i] = i < rank ? i : i + 1;
    }
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;
    try {
        const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
        const bool shared_mb = (pf[0] == my_flags);
        const long flag_bytes = (long)nb * WS * (shared_mb ? 64L : (long)sizeof(unsigned int));
        r2d_ar_check_extent(my_scratch, slot_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "my_scratch");
        r2d_ar_check_extent(my_flags, flag_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "my_flags");
        r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_rmsnorm_had_quant_i8g_4rank", "seq_ctrs");
        for (int i = 0; i < NPEERS; ++i) {
            r2d_ar_check_extent(ps[i], slot_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "peer scratch");
            r2d_ar_check_extent(pf[i], flag_bytes, "ar_rmsnorm_had_quant_i8g_4rank", "peer flags");
        }
    } catch (...) {
        return -8;
    }

    const int thr = r2d_act_threads(M, n);
    if (thr != 256 && thr != 512 && thr != 1024) return -6;
    const bool wide = (group == 2 * (int)kGroup);
    const size_t sh_bytes = (!wp && n <= 4096) ? (size_t)n * sizeof(uint16_t) : 0u;
    RadStream rs_st = (RadStream)(uintptr_t)stream;
    int rc = RAD_OK;
    r2d_fused_ar_fence(rs_st, chain);

#define R2D_ARHQ4_E(WF, RS, PO, T, SUB)                                                            \
    do {                                                                                           \
        rc = chain ? R2D_EMIT(rs_st, (ar_rmsnorm_had_quant_i8g_4rank_kernel<WF, RS, PO, T, SUB, r4dchain>), \
                              dim3((uint32_t)nb), dim3(T), sh_bytes, (uint16_t*)x, (uint16_t*)res, \
                              (const void*)w, (const void*)wp, (uint16_t*)y, (uint8_t*)q,          \
                              (float*)s, pa, (const int4*)my_scratch, (unsigned int*)my_flags,     \
                              (unsigned int*)seq_ctrs, M, (uint32_t)n, (uint32_t)nkb, eps,         \
                              post_eps, wadd, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld,      \
                              (uint32_t)s_ld, (int)slot_stride16, rank, drain, acq, pub,           \
                              (long long*)gate, (unsigned int*)gate_ctr)                           \
                   : R2D_EMIT(rs_st, (ar_rmsnorm_had_quant_i8g_4rank_kernel<WF, RS, PO, T, SUB, R2dUnchained>), \
                              dim3((uint32_t)nb), dim3(T), sh_bytes, (uint16_t*)x, (uint16_t*)res, \
                              (const void*)w, (const void*)wp, (uint16_t*)y, (uint8_t*)q,          \
                              (float*)s, pa, (const int4*)my_scratch, (unsigned int*)my_flags,     \
                              (unsigned int*)seq_ctrs, M, (uint32_t)n, (uint32_t)nkb, eps,         \
                              post_eps, wadd, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld,      \
                              (uint32_t)s_ld, (int)slot_stride16, rank, drain, acq, pub,           \
                              (long long*)gate, (unsigned int*)gate_ctr);                          \
    } while (0)
#define R2D_ARHQ4_S(WF, RS, PO, T) do { if (wide) R2D_ARHQ4_E(WF, RS, PO, T, 2u); else R2D_ARHQ4_E(WF, RS, PO, T, 1u); } while (0)
#define R2D_ARHQ4_T(WF, RS, PO)                                                                    \
    do { if (thr == 1024)     R2D_ARHQ4_S(WF, RS, PO, 1024);                                       \
         else if (thr == 512) R2D_ARHQ4_S(WF, RS, PO, 512);                                        \
         else                 R2D_ARHQ4_S(WF, RS, PO, 256); } while (0)
    if (wp) {
        if (w_f32) R2D_ARHQ4_T(true,  true, true);
        else       R2D_ARHQ4_T(false, true, true);
    } else if (w_f32) {
        if (res) R2D_ARHQ4_T(true, true,  false);
        else     R2D_ARHQ4_T(true, false, false);
    } else {
        if (res) R2D_ARHQ4_T(false, true,  false);
        else     R2D_ARHQ4_T(false, false, false);
    }
#undef R2D_ARHQ4_T
#undef R2D_ARHQ4_S
#undef R2D_ARHQ4_E
    return (rc == RAD_OK && hipGetLastError() == hipSuccess) ? 0 : -4;
}

extern "C" int r2d_ar_rmsnorm_had_quant_i8g_4rank(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long x, long res, long w, long y, long q, long s,
    int M, int n, float eps, float wadd, int w_f32,
    int r_ld, int y_ld, int q_ld, int s_ld,
    int rank, long stream, int nblocks, int drain, int acq, int pub,
    int group, int chain, long gate, long gate_ctr) {
    return ar_rmsnorm_had_quant_i8g_4rank_launch(
        peer_scratch0, peer_scratch1, peer_scratch2,
        peer_flags0, peer_flags1, peer_flags2,
        my_scratch, my_flags, seq_ctrs, slot_stride16,
        x, res, w, 0L, y, q, s, M, n, eps, eps, wadd, w_f32,
        r_ld, y_ld, q_ld, s_ld, rank, stream, nblocks, drain, acq, pub,
        group, chain, gate, gate_ctr);
}

extern "C" int r2d_ar_rmsnorm_post_had_quant_i8g_4rank(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long x, long res, long w, long wp, long y, long q, long s,
    int M, int n, float eps, float post_eps, float wadd, int w_f32,
    int r_ld, int y_ld, int q_ld, int s_ld,
    int rank, long stream, int nblocks, int drain, int acq, int pub,
    int group, int chain, long gate, long gate_ctr) {
    if (!wp || !res) return -10;
    return ar_rmsnorm_had_quant_i8g_4rank_launch(
        peer_scratch0, peer_scratch1, peer_scratch2,
        peer_flags0, peer_flags1, peer_flags2,
        my_scratch, my_flags, seq_ctrs, slot_stride16,
        x, res, w, wp, y, q, s, M, n, eps, post_eps, wadd, w_f32,
        r_ld, y_ld, q_ld, s_ld, rank, stream, nblocks, drain, acq, pub,
        group, chain, gate, gate_ctr);
}

// ----------------------------------------------------------------------------
// 4-rank exact all-reduce + optional residual add + RMSNorm (BF16 out, SCR=0).
// Byte-identical to all_reduce(exact, 4rank) -> add_rmsnorm (or rmsnorm if res==nullptr).
template <bool WF32, bool RES, uint32_t THR, class CH>
__global__ __launch_bounds__(THR) void ar_rmsnorm_4rank_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res,
    const void* __restrict__ w, uint16_t* __restrict__ y,
    ArHq4Peers pa, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int M, uint32_t n, float eps, float wadd,
    uint32_t r_ld, uint32_t y_ld,
    int slot_stride16, int rank, int drain, int acq, int pub,
    long long* __restrict__ gate, unsigned int* __restrict__ gate_ctr) {
    constexpr int WS = 4, NPEERS = 3;
    if constexpr (CH::on) r2d_chain_wait_vec();
    R2dArWidePeers<int4, NPEERS> peers;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        peers.scratch[p] = pa.scratch[p];
        peers.flags[p] = pa.flags[p];
        peers.rank[p] = pa.rank[p];
    }
    extern __shared__ uint16_t sh_x[];
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)bk * M) / nb), r1 = (int)(((long)(bk + 1) * M) / nb);
    const int wpr = (int)(n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    int4* const a4 = (int4*)x;
    int4* const sh_x4 = reinterpret_cast<int4*>(sh_x);
    const bool use_lds = (n <= 4096u);

    const long long gate_word = r2d_ar_link_word(gate, tid);
    r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
    const bool shared_mb = (peers.scratch[0] == my_base);

    // Single-row fast path: stage my_v in LDS across the P2P handshake to skip re-reading x/scratch.
    if (use_lds && (r1 - r0) == 1 && wpr <= (int)THR) {
        const bool active = ((int)tid < wpr);
        const int gk = k0 + (int)tid;
        int4 r_pre = make_int4(0, 0, 0, 0);
        if (active) {
            const int4 v = a4[gk];
            sh_x4[tid] = v;
            if (shared_mb) {
                ps[0][gk] = v;
            } else {
                const int kOff[NPEERS] = { 1, 3, 2 };
#pragma unroll
                for (int i = 0; i < NPEERS; ++i) {
                    const int dst_rank = (rank + kOff[i]) & 3;
                    const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
                    int4* const dst = p == 0 ? ps[0] : (p == 1 ? ps[1] : ps[2]);
                    r2d_ar_store_nt_i4(&dst[gk], v);
                }
            }
        }
        r2d_ar_publish<WS>(peers, bk, rank, 2u * sq, drain, pub);
        if (active && RES)
            r_pre = *reinterpret_cast<const int4*>(res + (size_t)r0 * r_ld + (size_t)tid * 8u);
        r2d_ar_await_rank<WS>(peers, my_flags, bk, rank, 2u * sq, acq);
        r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

        float ss = 0.0f;
        int4 h_vec = make_int4(0, 0, 0, 0);
        if (active) {
            const int4 my_v = sh_x4[tid];
            const int4 folded = arw4_fold4_base(my_base, parity, slot_stride16, (size_t)gk, my_v, rank);
            a4[gk] = folded;
            if constexpr (RES) {
                const uint32_t fu[4] = { (uint32_t)folded.x, (uint32_t)folded.y,
                                         (uint32_t)folded.z, (uint32_t)folded.w };
                const uint32_t ru[4] = { (uint32_t)r_pre.x, (uint32_t)r_pre.y,
                                         (uint32_t)r_pre.z, (uint32_t)r_pre.w };
                uint32_t ho[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float s0 = bf2f((uint16_t)(ru[q] & 0xffffu)) + bf2f((uint16_t)(fu[q] & 0xffffu));
                    const float s1 = bf2f((uint16_t)(ru[q] >> 16)) + bf2f((uint16_t)(fu[q] >> 16));
                    const uint16_t h0 = f2bf(s0), h1 = f2bf(s1);
                    ho[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    const float v0 = bf2f(h0), v1 = bf2f(h1);
                    ss += v0 * v0 + v1 * v1;
                }
                h_vec = make_int4((int)ho[0], (int)ho[1], (int)ho[2], (int)ho[3]);
                *reinterpret_cast<int4*>(res + (size_t)r0 * r_ld + (size_t)tid * 8u) = h_vec;
            } else {
                h_vec = folded;
                ss += arw4_bf16x8_ss(folded);
            }
        }
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
        if (active) {
            const uint32_t hu[4] = { (uint32_t)h_vec.x, (uint32_t)h_vec.y,
                                     (uint32_t)h_vec.z, (uint32_t)h_vec.w };
            uint32_t yo[4];
            const size_t i0 = (size_t)tid * 8u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float g0 = (WF32 ? ((const float*)w)[i0 + 2 * q]
                                       : bf2f(((const uint16_t*)w)[i0 + 2 * q])) + wadd;
                const float g1 = (WF32 ? ((const float*)w)[i0 + 2 * q + 1]
                                       : bf2f(((const uint16_t*)w)[i0 + 2 * q + 1])) + wadd;
                const uint16_t y0 = f2bf(bf2f((uint16_t)(hu[q] & 0xffffu)) * rs * g0);
                const uint16_t y1 = f2bf(bf2f((uint16_t)(hu[q] >> 16)) * rs * g1);
                yo[q] = (uint32_t)y0 | ((uint32_t)y1 << 16);
            }
            *reinterpret_cast<uint4*>(y + (size_t)r0 * y_ld + i0) =
                make_uint4(yo[0], yo[1], yo[2], yo[3]);
        }
        if constexpr (CH::on) r2d_chain_done();
        return;
    }

    if (shared_mb) {
        int4* const dst = ps[0];
        for (int k = k0 + (int)tid; k < k1; k += (int)THR) dst[k] = a4[k];
    } else {
        const int kOff[NPEERS] = { 1, 3, 2 };
        int4* dsts[NPEERS];
#pragma unroll
        for (int i = 0; i < NPEERS; ++i) {
            const int dst_rank = (rank + kOff[i]) & 3;
            const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
            dsts[i] = p == 0 ? ps[0] : (p == 1 ? ps[1] : ps[2]);
        }
        for (int k = k0 + (int)tid; k < k1; k += (int)THR) {
            const int4 v = a4[k];
#pragma unroll
            for (int i = 0; i < NPEERS; ++i) r2d_ar_store_nt_i4(&dsts[i][k], v);
        }
    }
    r2d_ar_handshake<WS>(peers, my_flags, bk, rank, 2u * sq, drain, acq, pub);
    r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

    for (int row = r0; row < r1; ++row) {
        const int rk0 = row * wpr;
        float ss = 0.0f;
        for (int q_w = (int)tid; q_w < wpr; q_w += (int)THR) {
            const int4 my_v = a4[rk0 + q_w];
            const int4 folded = arw4_fold4_base(my_base, parity, slot_stride16,
                                                (size_t)(rk0 + q_w), my_v, rank);
            a4[rk0 + q_w] = folded;
            if constexpr (RES) {
                int4* rp = reinterpret_cast<int4*>(res + (size_t)row * r_ld + (size_t)q_w * 8u);
                const int4 rv = *rp;
                const uint32_t fu[4] = { (uint32_t)folded.x, (uint32_t)folded.y,
                                         (uint32_t)folded.z, (uint32_t)folded.w };
                const uint32_t ru[4] = { (uint32_t)rv.x, (uint32_t)rv.y,
                                         (uint32_t)rv.z, (uint32_t)rv.w };
                uint32_t ho[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint16_t h0 = f2bf(bf2f((uint16_t)(ru[q] & 0xffffu)) + bf2f((uint16_t)(fu[q] & 0xffffu)));
                    const uint16_t h1 = f2bf(bf2f((uint16_t)(ru[q] >> 16)) + bf2f((uint16_t)(fu[q] >> 16)));
                    ho[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    const float v0 = bf2f(h0), v1 = bf2f(h1);
                    ss += v0 * v0 + v1 * v1;
                }
                *rp = make_int4((int)ho[0], (int)ho[1], (int)ho[2], (int)ho[3]);
            } else {
                ss += arw4_bf16x8_ss(folded);
            }
        }
        __syncthreads();
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
        const uint16_t* nr = RES ? (res + (size_t)row * r_ld) : (x + (size_t)row * n);
        uint16_t* yr = y + (size_t)row * y_ld;
        for (uint32_t i = tid; i < n; i += THR) {
            const float g = (WF32 ? ((const float*)w)[i] : bf2f(((const uint16_t*)w)[i])) + wadd;
            yr[i] = f2bf(bf2f(nr[i]) * rs * g);
        }
        if (row + 1 < r1) __syncthreads();
    }
    if constexpr (CH::on) r2d_chain_done();
}

extern "C" int r2d_ar_rmsnorm_4rank(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long x, long res, long w, long y,
    int M, int n, float eps, float wadd, int w_f32,
    int r_ld, int y_ld,
    int rank, long stream, int nblocks, int drain, int acq, int pub,
    int chain, long gate, long gate_ctr) {
    constexpr int WS = 4, NPEERS = 3;
    if (!x || !w || !y || !my_scratch || !my_flags || !seq_ctrs) return -1;
    if (!peer_scratch0 || !peer_scratch1 || !peer_scratch2 ||
        !peer_flags0 || !peer_flags1 || !peer_flags2) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || n <= 0 || (n & 7) != 0) return -2;
    if ((long)M * n / 8 > slot_stride16) return -7;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;

    ArHq4Peers pa{};
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    for (int i = 0; i < NPEERS; ++i) {
        pa.scratch[i] = (int4*)ps[i];
        pa.flags[i] = (unsigned int*)pf[i];
        pa.rank[i] = i < rank ? i : i + 1;
    }
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;
    const int thr = r2d_act_threads(M, n);
    if (thr != 256 && thr != 512 && thr != 1024) return -6;
    const size_t sh_bytes = (n <= 4096) ? (size_t)n * sizeof(uint16_t) : 0u;
    RadStream rs_st = (RadStream)(uintptr_t)stream;
    int rc = RAD_OK;
    r2d_fused_ar_fence(rs_st, chain);

#define R2D_ARRN4_E(WF, RS, T)                                                                     \
    do {                                                                                           \
        rc = chain ? R2D_EMIT(rs_st, (ar_rmsnorm_4rank_kernel<WF, RS, T, r4dchain>),               \
                              dim3((uint32_t)nb), dim3(T), sh_bytes,                               \
                              (uint16_t*)x, (uint16_t*)res, (const void*)w, (uint16_t*)y,          \
                              pa, (const int4*)my_scratch, (unsigned int*)my_flags,                \
                              (unsigned int*)seq_ctrs, M, (uint32_t)n, eps, wadd,                  \
                              (uint32_t)r_ld, (uint32_t)y_ld, (int)slot_stride16, rank,            \
                              drain, acq, pub, (long long*)gate, (unsigned int*)gate_ctr)          \
                   : R2D_EMIT(rs_st, (ar_rmsnorm_4rank_kernel<WF, RS, T, R2dUnchained>),           \
                              dim3((uint32_t)nb), dim3(T), sh_bytes,                               \
                              (uint16_t*)x, (uint16_t*)res, (const void*)w, (uint16_t*)y,          \
                              pa, (const int4*)my_scratch, (unsigned int*)my_flags,                \
                              (unsigned int*)seq_ctrs, M, (uint32_t)n, eps, wadd,                  \
                              (uint32_t)r_ld, (uint32_t)y_ld, (int)slot_stride16, rank,            \
                              drain, acq, pub, (long long*)gate, (unsigned int*)gate_ctr);         \
    } while (0)
#define R2D_ARRN4_T(WF, RS)                                                                        \
    do { if (thr == 1024)     R2D_ARRN4_E(WF, RS, 1024);                                           \
         else if (thr == 512) R2D_ARRN4_E(WF, RS, 512);                                            \
         else                 R2D_ARRN4_E(WF, RS, 256); } while (0)
    if (w_f32) {
        if (res) R2D_ARRN4_T(true,  true);
        else     R2D_ARRN4_T(true,  false);
    } else {
        if (res) R2D_ARRN4_T(false, true);
        else     R2D_ARRN4_T(false, false);
    }
#undef R2D_ARRN4_T
#undef R2D_ARRN4_E
    return (rc == RAD_OK && hipGetLastError() == hipSuccess) ? 0 : -4;
}

// ----------------------------------------------------------------------------
// 4-rank exact all-reduce fused with moe_gather_inv prologue + RMSNorm + FWHT-128 + per-group int8.
// Stages this rank's gathered rows in dynamic LDS (`sh_loc`) so we neither write `w.lat.x` nor
// re-read our own rank from the scratch mailbox, then folds in ascending rank order (0, 1, 2, 3)
// into `sh_x` (LDS) and accumulates `ss` in registers before calling `norm_quant_row` on `sh_x`.
struct ArGatherRms4Args {
    const uint16_t* ye;
    const void* ew;
    const int32_t* inv;
    const void* w;
    uint8_t* q;
    float* s;
    uint16_t* y;
    uint16_t* x_out;
    int M;
    uint32_t n;
    uint32_t top_k;
    uint32_t nkb;
    float eps;
    float wadd;
    uint32_t ye_ld;
    uint32_t ew_ld;
    uint32_t y_ld;
    uint32_t x_ld;
    uint32_t q_ld;
    uint32_t s_ld;
    long long* gate;
    unsigned int* gate_ctr;
};

template <bool WF32, bool EWF32, uint32_t THR, uint32_t SUB, class CH>
__global__ __launch_bounds__(THR) void ar_gather_rmsnorm_had_quant_i8g_4rank_kernel(
    ArGatherRms4Args A, ArHq4Peers pa, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int slot_stride16, int rank, int drain, int acq, int pub) {
    constexpr int WS = 4, NPEERS = 3;
    if constexpr (CH::on) r2d_chain_wait_vec();
    extern __shared__ uint16_t dyn[];
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    __shared__ int32_t s_inv[8][32];
    __shared__ float s_ew[8][32];

    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)bk * A.M) / nb), r1 = (int)(((long)(bk + 1) * A.M) / nb);
    const int rb = r1 - r0;
    const int wpr = (int)(A.n >> 3);
    const int x_wpr = (int)(A.x_ld >> 3);
    int4* const sh_x4 = reinterpret_cast<int4*>(dyn);
    uint16_t* const sh_x = dyn;
    int4* const sh_loc4 = sh_x4 + wpr;
    int4* const x_out4 = reinterpret_cast<int4*>(A.x_out);

    const long long gate_word = r2d_ar_link_word(A.gate, tid);
    r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);

    // Preload inv[] and ew[] for all rb <= 8 rows owned by this block.
    const uint32_t ntab = (uint32_t)rb * A.top_k;
    for (uint32_t idx = tid; idx < ntab; idx += THR) {
        const uint32_t lr = idx / A.top_k;
        const uint32_t j = idx - lr * A.top_k;
        const int row = r0 + (int)lr;
        s_inv[lr][j] = A.inv[(size_t)row * A.top_k + j];
        s_ew[lr][j] = EWF32 ? ((const float*)A.ew)[(size_t)row * A.ew_ld + j]
                            : bf2f(((const uint16_t*)A.ew)[(size_t)row * A.ew_ld + j]);
    }
    lds_barrier();

    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    const size_t my_off = ((size_t)parity * WS + (size_t)rank) * (size_t)slot_stride16;
    const bool shared_mb = (pa.scratch[0] == my_base);

    const int nwords = rb * wpr;
    const int k0 = r0 * wpr;
    if (rb == 1 && wpr <= (int)THR) {
        const bool active = ((int)tid < wpr);
        if (active) {
            float a0[4] = {}, a1[4] = {};
            for (uint32_t j = 0; j < A.top_k; ++j) {
                const int32_t pos = s_inv[0][j];
                if (pos < 0) continue;
                const float wj = s_ew[0][j];
                const int4 yv =
                    *reinterpret_cast<const int4*>(A.ye + (size_t)pos * A.ye_ld + (size_t)tid * 8u);
                const uint32_t yu[4] = { (uint32_t)yv.x, (uint32_t)yv.y, (uint32_t)yv.z, (uint32_t)yv.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    a0[q] += wj * bf16w_lo(yu[q]);
                    a1[q] += wj * bf16w_hi(yu[q]);
                }
            }
            const int4 my_lv = make_int4((int)bf16x2_rne_nan(a0[0], a1[0]),
                                         (int)bf16x2_rne_nan(a0[1], a1[1]),
                                         (int)bf16x2_rne_nan(a0[2], a1[2]),
                                         (int)bf16x2_rne_nan(a0[3], a1[3]));
            sh_x4[tid] = my_lv;
            const int gk = k0 + (int)tid;
            if (shared_mb) {
                pa.scratch[0][my_off + (size_t)gk] = my_lv;
            } else {
                const int kOff[NPEERS] = { 1, 3, 2 };
#pragma unroll
                for (int i = 0; i < NPEERS; ++i) {
                    const int dst_rank = (rank + kOff[i]) & 3;
                    const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
                    int4* const dst_p = (p == 0) ? pa.scratch[0] : ((p == 1) ? pa.scratch[1] : pa.scratch[2]);
                    r2d_ar_store_nt_i4(dst_p + my_off + (size_t)gk, my_lv);
                }
            }
        }
        {
            R2dArWidePeers<int4, NPEERS> peers;
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) {
                peers.scratch[p] = pa.scratch[p];
                peers.flags[p] = pa.flags[p];
                peers.rank[p] = pa.rank[p];
            }
            r2d_ar_handshake<WS>(peers, my_flags, bk, rank, 2u * sq, drain, acq, pub);
        }
        r2d_ar_link_landed(A.gate, gate_word, A.gate_ctr, (unsigned int)nb, tid);

        float ss = 0.0f;
        if (active) {
            const int4 my_lv = sh_x4[tid];
            const int gk = k0 + (int)tid;
            const int4 folded = arw4_fold4_base(my_base, parity, slot_stride16, (size_t)gk, my_lv, rank);
            ss += arw4_bf16x8_ss(folded);
            sh_x4[tid] = folded;
            if (x_out4) x_out4[(size_t)r0 * x_wpr + tid] = folded;
        }
        __syncthreads();
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)A.n + A.eps);
        norm_quant_row<WF32, THR, true, SUB>(sh_x, A.w, A.y ? A.y + (size_t)r0 * A.y_ld : nullptr,
                                             A.q + (size_t)r0 * A.q_ld, A.s, (size_t)r0 * A.s_ld,
                                             A.n, A.nkb, rs, A.wadd);
        if constexpr (CH::on) r2d_chain_done();
        return;
    }

    for (int wi = (int)tid; wi < nwords; wi += (int)THR) {
        const int lr = wi / wpr;
        const int q_w = wi - lr * wpr;
        float a0[4] = {}, a1[4] = {};
        for (uint32_t j = 0; j < A.top_k; ++j) {
            const int32_t pos = s_inv[lr][j];
            if (pos < 0) continue;
            const float wj = s_ew[lr][j];
            const int4 yv =
                *reinterpret_cast<const int4*>(A.ye + (size_t)pos * A.ye_ld + (size_t)q_w * 8u);
            const uint32_t yu[4] = { (uint32_t)yv.x, (uint32_t)yv.y, (uint32_t)yv.z, (uint32_t)yv.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                a0[q] += wj * bf16w_lo(yu[q]);
                a1[q] += wj * bf16w_hi(yu[q]);
            }
        }
        const int4 lv = make_int4((int)bf16x2_rne_nan(a0[0], a1[0]),
                                  (int)bf16x2_rne_nan(a0[1], a1[1]),
                                  (int)bf16x2_rne_nan(a0[2], a1[2]),
                                  (int)bf16x2_rne_nan(a0[3], a1[3]));
        sh_loc4[wi] = lv;
        const int gk = k0 + wi;
        if (shared_mb) {
            pa.scratch[0][my_off + (size_t)gk] = lv;
        } else {
            const int kOff[NPEERS] = { 1, 3, 2 };
#pragma unroll
            for (int i = 0; i < NPEERS; ++i) {
                const int dst_rank = (rank + kOff[i]) & 3;
                const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
                int4* const dst_p = (p == 0) ? pa.scratch[0] : ((p == 1) ? pa.scratch[1] : pa.scratch[2]);
                r2d_ar_store_nt_i4(dst_p + my_off + (size_t)gk, lv);
            }
        }
    }

    {
        R2dArWidePeers<int4, NPEERS> peers;
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
            peers.scratch[p] = pa.scratch[p];
            peers.flags[p] = pa.flags[p];
            peers.rank[p] = pa.rank[p];
        }
        r2d_ar_handshake<WS>(peers, my_flags, bk, rank, 2u * sq, drain, acq, pub);
    }
    r2d_ar_link_landed(A.gate, gate_word, A.gate_ctr, (unsigned int)nb, tid);

    for (int row = r0; row < r1; ++row) {
        const int lr = row - r0;
        const int rk0 = row * wpr;
        float ss = 0.0f;
        for (int q_w = (int)tid; q_w < wpr; q_w += (int)THR) {
            const int gk = rk0 + q_w;
            const int4 my_v = sh_loc4[(size_t)lr * wpr + q_w];
            const int4 folded = arw4_fold4_base(my_base, parity, slot_stride16, (size_t)gk, my_v, rank);
            ss += arw4_bf16x8_ss(folded);
            sh_x4[q_w] = folded;
            if (x_out4) x_out4[(size_t)row * x_wpr + q_w] = folded;
        }
        __syncthreads();
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)A.n + A.eps);
        norm_quant_row<WF32, THR, true, SUB>(sh_x, A.w, A.y ? A.y + (size_t)row * A.y_ld : nullptr,
                                             A.q + (size_t)row * A.q_ld, A.s, (size_t)row * A.s_ld,
                                             A.n, A.nkb, rs, A.wadd);
        if (row + 1 < r1) __syncthreads();
    }
    if constexpr (CH::on) r2d_chain_done();
}

extern "C" int r2d_ar_gather_rmsnorm_had_quant_i8g_4rank(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    long ye, long ew, long inv, long w, long q, long s, long y, long x_out,
    int M, int n, int top_k, float eps, float wadd, int w_f32, int ew_f32,
    int ye_ld, int ew_ld, int y_ld, int x_ld, int q_ld, int s_ld,
    int rank, long stream, int nblocks, int drain, int acq, int pub,
    int group, int chain, long gate, long gate_ctr) {
    constexpr int WS = 4, NPEERS = 3;
    if (!ye || !ew || !inv || !w || !q || !s || !my_scratch || !my_flags || !seq_ctrs) return -1;
    if (!peer_scratch0 || !peer_scratch1 || !peer_scratch2 ||
        !peer_flags0 || !peer_flags1 || !peer_flags2) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || M > 64 || n <= 0 || n > 4096 || top_k < 1 || top_k > 32) return -2;
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -12;
    if (n % group) return -3;
    if ((long)M * n / 8 > slot_stride16) return -7;
    if (!ye_ld) ye_ld = n;
    if (!ew_ld) ew_ld = top_k;
    if (!y_ld) y_ld = n;
    if (!x_ld) x_ld = n;
    if (!q_ld) q_ld = n;
    const int nkb = n / group;
    if (!s_ld) s_ld = nkb;

    ArHq4Peers pa{};
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    for (int i = 0; i < NPEERS; ++i) {
        pa.scratch[i] = (int4*)ps[i];
        pa.flags[i] = (unsigned int*)pf[i];
        pa.rank[i] = i < rank ? i : i + 1;
    }
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int min_nb_rows = (M + 7) / 8;
    const int min_nb_lds = (int)(((long)M * n * 2L + 24575L) / 24576L);
    if (nb < min_nb_rows) nb = min_nb_rows;
    if (nb < min_nb_lds) nb = min_nb_lds;
    if (nb > M) nb = M;
    if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;
    const int rb_max = (M + nb - 1) / nb;
    if (rb_max > 8 || (long)(1 + rb_max) * n * 2L > 32768L) return -2;

    try {
        const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
        const bool shared_mb = (pf[0] == my_flags);
        const long flag_bytes = (long)nb * WS * (shared_mb ? 64L : (long)sizeof(unsigned int));
        r2d_ar_check_extent(my_scratch, slot_bytes, "ar_gather_rmsnorm_had_quant_i8g_4rank", "my_scratch");
        r2d_ar_check_extent(my_flags, flag_bytes, "ar_gather_rmsnorm_had_quant_i8g_4rank", "my_flags");
        r2d_ar_check_extent(seq_ctrs, 2L * R2D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_gather_rmsnorm_had_quant_i8g_4rank", "seq_ctrs");
        for (int i = 0; i < NPEERS; ++i) {
            r2d_ar_check_extent(ps[i], slot_bytes, "ar_gather_rmsnorm_had_quant_i8g_4rank", "peer scratch");
            r2d_ar_check_extent(pf[i], flag_bytes, "ar_gather_rmsnorm_had_quant_i8g_4rank", "peer flags");
        }
    } catch (...) {
        return -8;
    }

    ArGatherRms4Args ka{};
    ka.ye = (const uint16_t*)ye;
    ka.ew = (const void*)ew;
    ka.inv = (const int32_t*)inv;
    ka.w = (const void*)w;
    ka.q = (uint8_t*)q;
    ka.s = (float*)s;
    ka.y = (uint16_t*)y;
    ka.x_out = (uint16_t*)x_out;
    ka.M = M;
    ka.n = (uint32_t)n;
    ka.top_k = (uint32_t)top_k;
    ka.nkb = (uint32_t)nkb;
    ka.eps = eps;
    ka.wadd = wadd;
    ka.ye_ld = (uint32_t)ye_ld;
    ka.ew_ld = (uint32_t)ew_ld;
    ka.y_ld = (uint32_t)y_ld;
    ka.x_ld = (uint32_t)x_ld;
    ka.q_ld = (uint32_t)q_ld;
    ka.s_ld = (uint32_t)s_ld;
    ka.gate = (long long*)gate;
    ka.gate_ctr = (unsigned int*)gate_ctr;

    const int thr = (n >= 3072) ? 512 : 256;
    const bool wide = (group == 2 * (int)kGroup);
    const size_t sh_bytes = (size_t)(1 + rb_max) * (size_t)n * sizeof(uint16_t);
    RadStream rs_st = (RadStream)(uintptr_t)stream;
    int rc = RAD_OK;
    r2d_fused_ar_fence(rs_st, chain);

#define R2D_ARGHQ4_E(WF, EWF, T, SUB)                                                              \
    do {                                                                                           \
        rc = chain ? R2D_EMIT(rs_st, (ar_gather_rmsnorm_had_quant_i8g_4rank_kernel<WF, EWF, T, SUB, r4dchain>), \
                              dim3((uint32_t)nb), dim3(T), sh_bytes, ka, pa,                       \
                              (const int4*)my_scratch, (unsigned int*)my_flags,                    \
                              (unsigned int*)seq_ctrs, (int)slot_stride16, rank, drain, acq, pub)  \
                   : R2D_EMIT(rs_st, (ar_gather_rmsnorm_had_quant_i8g_4rank_kernel<WF, EWF, T, SUB, R2dUnchained>), \
                              dim3((uint32_t)nb), dim3(T), sh_bytes, ka, pa,                       \
                              (const int4*)my_scratch, (unsigned int*)my_flags,                    \
                              (unsigned int*)seq_ctrs, (int)slot_stride16, rank, drain, acq, pub); \
    } while (0)
#define R2D_ARGHQ4_S(WF, EWF, T) do { if (wide) R2D_ARGHQ4_E(WF, EWF, T, 2u); else R2D_ARGHQ4_E(WF, EWF, T, 1u); } while (0)
#define R2D_ARGHQ4_T(WF, EWF) do { if (thr == 512) R2D_ARGHQ4_S(WF, EWF, 512); else R2D_ARGHQ4_S(WF, EWF, 256); } while (0)
    if (w_f32) {
        if (ew_f32) R2D_ARGHQ4_T(true, true);
        else        R2D_ARGHQ4_T(true, false);
    } else {
        if (ew_f32) R2D_ARGHQ4_T(false, true);
        else        R2D_ARGHQ4_T(false, false);
    }
#undef R2D_ARGHQ4_T
#undef R2D_ARGHQ4_S
#undef R2D_ARGHQ4_E
    return (rc == RAD_OK && hipGetLastError() == hipSuccess) ? 0 : -4;
}

// ===================================== ar_wres_write_read_had_quant_i8g_4rank
// Exact 4-rank all-reduce + NemoChonk wide-residual write + 1- or 2-port read +
// RMSNorm + FWHT-128 + per-(row, group) int8 quantisation in ONE kernel (zero HBM
// re-read of the stream buffer `s_buf`).

__device__ __forceinline__ int4 arw4_fold4(const int4* const* src4, int4 my_uw, size_t k,
                                           int rank) {
    switch (rank) {
        case 0: return arw4_fold4_exact(my_uw, src4[1][k], src4[2][k], src4[3][k]);
        case 1: return arw4_fold4_exact(src4[0][k], my_uw, src4[2][k], src4[3][k]);
        case 2: return arw4_fold4_exact(src4[0][k], src4[1][k], my_uw, src4[3][k]);
        default: return arw4_fold4_exact(src4[0][k], src4[1][k], src4[2][k], my_uw);
    }
}

template <bool WF32, int PORTS, uint32_t THR, uint32_t SUB, class CH>
__global__ __launch_bounds__(THR) void ar_wres_write_read_had_quant_i8g_4rank_kernel(
    R2dArWresI8gArgs A, ArHq4Peers pa, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int slot_stride16, int rank, int drain, int acq, int pub) {
    constexpr int WS = 4, NPEERS = 3;
    if constexpr (CH::on) r2d_chain_wait_vec();
    R2dArWidePeers<int4, NPEERS> peers;
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        peers.scratch[p] = pa.scratch[p];
        peers.flags[p] = pa.flags[p];
        peers.rank[p] = pa.rank[p];
    }
    extern __shared__ uint16_t sh_dyn[];
    __shared__ float lds[PORTS][THR / kWave];
    __shared__ float s_beta[R2D_ARWRES_MAX];
    __shared__ float s_gamma[R2D_ARWRES_MAX];
    __shared__ float s_rf[PORTS][R2D_ARWRES_MAX];
    __shared__ unsigned int s_seq, s_slot;
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int n = A.n, ns = A.ns;
    const int r0 = (int)(((long)bk * A.M) / nb), r1 = (int)(((long)(bk + 1) * A.M) / nb);
    const int wpr = n >> 3;
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    const int4* const u4 = (const int4*)A.u;
    const int4* const u2_4 = (const int4*)A.u2;
    const int4* const pre_u2 = A.u2_rep ? nullptr : u2_4;
    const bool add_u2_post = (u2_4 != nullptr) && (A.u2_rep != 0);

    r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
    const bool shared_mb = (peers.scratch[0] == my_base);

    const bool fast_1row = ((r1 - r0) == 1 && wpr <= (int)THR);

    // Load coeffs into LDS on tid==0 ahead of r2d_ar_handshake (which starts and ends with
    // __syncthreads()) so zero threads carry local-memory coefficient arrays (SP=0).
    // On fast_1row, coeff setup is parallelised between r2d_ar_publish and r2d_ar_await_rank.
    if (!fast_1row && tid == 0) {
        for (int k = 0; k < ns; ++k) {
            s_beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(A.wl, A.wbf16, A.wst, k)));
            const float fg = A.mf * arw_sigm(-arw_coef_at(A.rl, A.rbf16, A.rst, k));
            s_gamma[k] = arw_rnd(1.0f - fg);
        }
#pragma unroll
        for (int p = 0; p < PORTS; ++p) {
            for (int k = 0; k < ns; ++k)
                s_rf[p][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[p], A.pbf16[p], A.rst_p[p], k)));
        }
    }

    uint16_t* const sh_h0 = sh_dyn;
    uint16_t* const sh_h1 = (PORTS == 2) ? (sh_dyn + n) : nullptr;

    // Single-row-per-block decode fast path: publish immediately, then overlap parallel coeff
    // setup + s_buf (and replicated u2) preloads with the 4-rank P2P wait.
    if (fast_1row) {
        const int gk = k0 + (int)tid;
        const bool active = ((int)tid < wpr);
        uint16_t* const srow = A.s_buf + (long)r0 * A.sld;
        const int i0 = (int)tid * 8;
        int4 u2_w  = make_int4(0, 0, 0, 0);
        int4 pre0  = make_int4(0, 0, 0, 0);
        int4 pre1  = make_int4(0, 0, 0, 0);
        int4 pre2  = make_int4(0, 0, 0, 0);
        if (active) {
            const int4 uw_loc = pre_u2 ? r2d_ar_wres_u_word(u4, pre_u2, gk) : u4[gk];
            reinterpret_cast<int4*>(sh_h0)[tid] = uw_loc;
            if (shared_mb) {
                ps[0][gk] = uw_loc;
            } else {
                const int kOff[NPEERS] = { 1, 3, 2 };
#pragma unroll
                for (int i = 0; i < NPEERS; ++i) {
                    const int dst_rank = (rank + kOff[i]) & 3;
                    const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
                    int4* const dst = p == 0 ? ps[0] : (p == 1 ? ps[1] : ps[2]);
                    r2d_ar_store_nt_i4(&dst[gk], uw_loc);
                }
            }
        }
        r2d_ar_publish<WS>(peers, bk, rank, 2u * sq, drain, pub);
        if ((int)tid < ns) {
            const int k = (int)tid;
            s_beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(A.wl, A.wbf16, A.wst, k)));
            const float fg = A.mf * arw_sigm(-arw_coef_at(A.rl, A.rbf16, A.rst, k));
            s_gamma[k] = arw_rnd(1.0f - fg);
        }
        if ((int)tid < PORTS * ns) {
            const int p = (int)tid / ns;
            const int k = (int)tid - p * ns;
            s_rf[p][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[p], A.pbf16[p], A.rst_p[p], k)));
        }
        if (active) {
            if (add_u2_post) u2_w = u2_4[gk];
            if (ns == 3) {
                pre0 = *reinterpret_cast<const int4*>(srow + i0);
                pre1 = *reinterpret_cast<const int4*>(srow + (long)n + i0);
                pre2 = *reinterpret_cast<const int4*>(srow + (long)2 * n + i0);
            }
        }
        r2d_ar_await_rank<WS>(peers, my_flags, bk, rank, 2u * sq, acq);

        const int4* src4[WS];
#pragma unroll
        for (int q_r = 0; q_r < WS; ++q_r)
            src4[q_r] = (q_r == rank && !shared_mb)
                            ? nullptr
                            : my_base + ((size_t)parity * WS + q_r) * (size_t)slot_stride16;

        float ss[PORTS];
#pragma unroll
        for (int p = 0; p < PORTS; ++p) ss[p] = 0.0f;

        if (active) {
            const int4 my_uw = reinterpret_cast<const int4*>(sh_h0)[tid];
            int4 u_word = arw4_fold4(src4, my_uw, (size_t)gk, rank);
            if (add_u2_post) u_word = r2d_ar_wres_add_word(u_word, u2_w);
            const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                                     (uint32_t)u_word.z, (uint32_t)u_word.w };
            float uv[8];
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                uv[2 * q_i]     = arw_bf((unsigned short)wu[q_i]);
                uv[2 * q_i + 1] = arw_bf((unsigned short)(wu[q_i] >> 16));
            }
            float acc[PORTS][8];
#pragma unroll
            for (int p = 0; p < PORTS; ++p)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[p][j] = 0.0f;

            auto step_stream = [&](int k, int4 in) {
                const float g = s_gamma[k], b = s_beta[k];
                const uint32_t wd[4] = { (uint32_t)in.x, (uint32_t)in.y,
                                         (uint32_t)in.z, (uint32_t)in.w };
                uint32_t od[4];
                float sn[8];
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const float k_lo = arw_rnd(arw_bf((unsigned short)wd[q_i]) * g);
                    const float k_hi = arw_rnd(arw_bf((unsigned short)(wd[q_i] >> 16)) * g);
                    const unsigned short h_lo = arw_rne(k_lo + uv[2 * q_i] * b);
                    const unsigned short h_hi = arw_rne(k_hi + uv[2 * q_i + 1] * b);
                    od[q_i] = (uint32_t)h_lo | ((uint32_t)h_hi << 16);
                    sn[2 * q_i]     = arw_bf(h_lo);
                    sn[2 * q_i + 1] = arw_bf(h_hi);
                }
                *reinterpret_cast<int4*>(srow + (long)k * n + i0) =
                    make_int4((int)od[0], (int)od[1], (int)od[2], (int)od[3]);
#pragma unroll
                for (int p = 0; p < PORTS; ++p) {
                    const float fk = s_rf[p][k];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[p][j] = acc[p][j] + fk * sn[j];
                }
            };

            if (ns == 3) {
                step_stream(0, pre0);
                step_stream(1, pre1);
                step_stream(2, pre2);
            } else {
                for (int k = 0; k < ns; ++k) {
                    const int4 in = *reinterpret_cast<const int4*>(srow + (long)k * n + i0);
                    step_stream(k, in);
                }
            }
#pragma unroll
            for (int p = 0; p < PORTS; ++p) {
                uint16_t* const dst_h = (p == 0 ? sh_h0 : sh_h1) + i0;
                uint32_t pk[4];
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const uint16_t h0 = arw_rne(acc[p][2 * q_i]);
                    const uint16_t h1 = arw_rne(acc[p][2 * q_i + 1]);
                    const float v0 = bf2f(h0), v1 = bf2f(h1);
                    ss[p] += v0 * v0 + v1 * v1;
                    pk[q_i] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                *reinterpret_cast<uint4*>(dst_h) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
        }

        if constexpr (PORTS == 2 && THR == 512) {
            const float s0_w = r2d_wave_sum(ss[0]);
            const float s1_w = r2d_wave_sum(ss[1]);
            const uint32_t lane_r = tid & (kWave - 1u), wave_r = tid / kWave;
            if (lane_r == 0u) { lds[0][wave_r] = s0_w; lds[1][wave_r] = s1_w; }
            __syncthreads();
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (uint32_t w_k = 0; w_k < THR / kWave; ++w_k) {
                b0 += lds[0][w_k];
                b1 += lds[1][w_k];
            }
            const float rs0 = rsqrtf(b0 / (float)n + A.eps);
            const float rs1 = rsqrtf(b1 / (float)n + A.eps);
            constexpr uint32_t kHalfNW = (THR / kWave) / 2u;
            if (wave_r < kHalfNW) {
                norm_quant_row<WF32, THR, true, SUB, 0u, kHalfNW>(
                    sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)r0 * A.yld[0] : nullptr,
                    A.q[0] + (size_t)r0 * A.qld[0], A.sc[0], (size_t)r0 * A.scld[0],
                    (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
            } else {
                norm_quant_row<WF32, THR, true, SUB, kHalfNW, kHalfNW>(
                    sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)r0 * A.yld[1] : nullptr,
                    A.q[1] + (size_t)r0 * A.qld[1], A.sc[1], (size_t)r0 * A.scld[1],
                    (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
            }
        } else {
            const float rs0 = rsqrtf(block_sum<THR / kWave>(ss[0], lds[0]) / (float)n + A.eps);
            norm_quant_row<WF32, THR, true, SUB>(
                sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)r0 * A.yld[0] : nullptr,
                A.q[0] + (size_t)r0 * A.qld[0], A.sc[0], (size_t)r0 * A.scld[0],
                (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
            if constexpr (PORTS == 2) {
                const float rs1 = rsqrtf(block_sum<THR / kWave>(ss[1], lds[1]) / (float)n + A.eps);
                norm_quant_row<WF32, THR, true, SUB>(
                    sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)r0 * A.yld[1] : nullptr,
                    A.q[1] + (size_t)r0 * A.qld[1], A.sc[1], (size_t)r0 * A.scld[1],
                    (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
            }
        }
        if constexpr (CH::on) r2d_chain_done();
        return;
    }

    if (shared_mb) {
        int4* const dst = ps[0];
        for (int k = k0 + (int)tid; k < k1; k += (int)THR)
            dst[k] = pre_u2 ? r2d_ar_wres_u_word(u4, pre_u2, k) : u4[k];
    } else {
        const int kOff[NPEERS] = { 1, 3, 2 };
        for (int k = k0 + (int)tid; k < k1; k += (int)THR) {
            const int4 uw = pre_u2 ? r2d_ar_wres_u_word(u4, pre_u2, k) : u4[k];
#pragma unroll
            for (int i = 0; i < NPEERS; ++i) {
                const int dst_rank = (rank + kOff[i]) & 3;
                const int p = dst_rank < rank ? dst_rank : dst_rank - 1;
                int4* const dst = p == 0 ? ps[0] : (p == 1 ? ps[1] : ps[2]);
                r2d_ar_store_nt_i4(&dst[k], uw);
            }
        }
    }
    r2d_ar_handshake<WS>(peers, my_flags, bk, rank, 2u * sq, drain, acq, pub);

    const int4* src4[WS];
#pragma unroll
    for (int q_r = 0; q_r < WS; ++q_r)
        src4[q_r] = (q_r == rank && !shared_mb)
                        ? nullptr
                        : my_base + ((size_t)parity * WS + q_r) * (size_t)slot_stride16;

    for (int row = r0; row < r1; ++row) {
        const int rk0 = row * wpr;
        uint16_t* const srow = A.s_buf + (long)row * A.sld;
        float ss[PORTS];
#pragma unroll
        for (int p = 0; p < PORTS; ++p) ss[p] = 0.0f;

        for (int w_i = (int)tid; w_i < wpr; w_i += (int)THR) {
            const int gk = rk0 + w_i;
            const int4 my_uw = pre_u2 ? r2d_ar_wres_u_word(u4, pre_u2, gk) : u4[gk];
            int4 u_word = arw4_fold4(src4, my_uw, (size_t)gk, rank);
            if (add_u2_post) u_word = r2d_ar_wres_add_word(u_word, u2_4[gk]);
            const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                                     (uint32_t)u_word.z, (uint32_t)u_word.w };
            float uv[8];
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                uv[2 * q_i]     = arw_bf((unsigned short)wu[q_i]);
                uv[2 * q_i + 1] = arw_bf((unsigned short)(wu[q_i] >> 16));
            }
            float acc[PORTS][8];
#pragma unroll
            for (int p = 0; p < PORTS; ++p)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[p][j] = 0.0f;

            const int i0 = w_i * 8;
            for (int k = 0; k < ns; ++k) {
                const float g = s_gamma[k], b = s_beta[k];
                int4* const sp = reinterpret_cast<int4*>(srow + (long)k * n + i0);
                const int4 in = *sp;
                const uint32_t wd[4] = { (uint32_t)in.x, (uint32_t)in.y,
                                         (uint32_t)in.z, (uint32_t)in.w };
                uint32_t od[4];
                float sn[8];
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const float k_lo = arw_rnd(arw_bf((unsigned short)wd[q_i]) * g);
                    const float k_hi = arw_rnd(arw_bf((unsigned short)(wd[q_i] >> 16)) * g);
                    const unsigned short h_lo = arw_rne(k_lo + uv[2 * q_i] * b);
                    const unsigned short h_hi = arw_rne(k_hi + uv[2 * q_i + 1] * b);
                    od[q_i] = (uint32_t)h_lo | ((uint32_t)h_hi << 16);
                    sn[2 * q_i]     = arw_bf(h_lo);
                    sn[2 * q_i + 1] = arw_bf(h_hi);
                }
                *sp = make_int4((int)od[0], (int)od[1], (int)od[2], (int)od[3]);
#pragma unroll
                for (int p = 0; p < PORTS; ++p) {
                    const float fk = s_rf[p][k];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[p][j] = acc[p][j] + fk * sn[j];
                }
            }
#pragma unroll
            for (int p = 0; p < PORTS; ++p) {
                uint16_t* const dst_h = (p == 0 ? sh_h0 : sh_h1) + i0;
                uint32_t pk[4];
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const uint16_t h0 = arw_rne(acc[p][2 * q_i]);
                    const uint16_t h1 = arw_rne(acc[p][2 * q_i + 1]);
                    const float v0 = bf2f(h0), v1 = bf2f(h1);
                    ss[p] += v0 * v0 + v1 * v1;
                    pk[q_i] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                *reinterpret_cast<uint4*>(dst_h) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
        }

        if constexpr (PORTS == 2 && THR == 512) {
            const float s0_w = r2d_wave_sum(ss[0]);
            const float s1_w = r2d_wave_sum(ss[1]);
            const uint32_t lane_r = tid & (kWave - 1u), wave_r = tid / kWave;
            if (lane_r == 0u) { lds[0][wave_r] = s0_w; lds[1][wave_r] = s1_w; }
            __syncthreads();
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (uint32_t w_k = 0; w_k < THR / kWave; ++w_k) {
                b0 += lds[0][w_k];
                b1 += lds[1][w_k];
            }
            const float rs0 = rsqrtf(b0 / (float)n + A.eps);
            const float rs1 = rsqrtf(b1 / (float)n + A.eps);
            constexpr uint32_t kHalfNW = (THR / kWave) / 2u;
            if (wave_r < kHalfNW) {
                norm_quant_row<WF32, THR, true, SUB, 0u, kHalfNW>(
                    sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)row * A.yld[0] : nullptr,
                    A.q[0] + (size_t)row * A.qld[0], A.sc[0], (size_t)row * A.scld[0],
                    (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
            } else {
                norm_quant_row<WF32, THR, true, SUB, kHalfNW, kHalfNW>(
                    sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)row * A.yld[1] : nullptr,
                    A.q[1] + (size_t)row * A.qld[1], A.sc[1], (size_t)row * A.scld[1],
                    (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
            }
        } else {
            const float rs0 = rsqrtf(block_sum<THR / kWave>(ss[0], lds[0]) / (float)n + A.eps);
            norm_quant_row<WF32, THR, true, SUB>(
                sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)row * A.yld[0] : nullptr,
                A.q[0] + (size_t)row * A.qld[0], A.sc[0], (size_t)row * A.scld[0],
                (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
            if constexpr (PORTS == 2) {
                const float rs1 = rsqrtf(block_sum<THR / kWave>(ss[1], lds[1]) / (float)n + A.eps);
                norm_quant_row<WF32, THR, true, SUB>(
                    sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)row * A.yld[1] : nullptr,
                    A.q[1] + (size_t)row * A.qld[1], A.sc[1], (size_t)row * A.scld[1],
                    (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
            }
        }
        if (row + 1 < r1) __syncthreads();
    }
    if constexpr (CH::on) r2d_chain_done();
}

extern "C" int r2d_ar_wres_write_read_had_quant_i8g_4rank(
    const R2dArWresI8gArgs* args,
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16,
    int rank, int nblocks, int drain, int acq, int pub,
    int ports, int group, int chain, long stream) {
    constexpr int WS = 4, NPEERS = 3;
    if (!args || !args->u || !args->s_buf || !my_scratch || !my_flags || !seq_ctrs) return -1;
    if (!peer_scratch0 || !peer_scratch1 || !peer_scratch2 ||
        !peer_flags0 || !peer_flags1 || !peer_flags2) return -1;
    if (rank < 0 || rank >= WS || (ports != 1 && ports != 2)) return -1;
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -2;
    if (args->M <= 0 || args->n <= 0 || (args->n % group) != 0) return -2;
    if (args->ns < 1 || args->ns > R2D_ARWRES_MAX) return -2;
    const size_t sh_bytes = (size_t)ports * (size_t)args->n * sizeof(uint16_t);
    if (sh_bytes > 32768u) return -2;
    if ((long)args->M * args->n / 8 > slot_stride16) return -2;

    ArHq4Peers pa{};
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    for (int i = 0; i < NPEERS; ++i) {
        pa.scratch[i] = (int4*)ps[i];
        pa.flags[i] = (unsigned int*)pf[i];
        pa.rank[i] = i < rank ? i : i + 1;
    }
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > args->M) nb = args->M;
    if (nb > R2D_AR_WIDE_MAX_BLOCKS) nb = R2D_AR_WIDE_MAX_BLOCKS;
    const int thr = (args->n >= 3072) ? 512 : 256;
    const bool wide = (group == 2 * (int)kGroup);
    const bool wf32 = args->wf32 != 0;
    RadStream rs_st = (RadStream)(uintptr_t)stream;
    int rc = RAD_OK;
    r2d_fused_ar_fence(rs_st, chain);

#define R2D_ARWR4_E(WF, P, T, SUB)                                                                 \
    do {                                                                                           \
        rc = chain ? R2D_EMIT(rs_st, (ar_wres_write_read_had_quant_i8g_4rank_kernel<WF, P, T, SUB, r4dchain>), \
                              dim3((uint32_t)nb), dim3(T), sh_bytes, *args, pa,                    \
                              (const int4*)my_scratch, (unsigned int*)my_flags,                    \
                              (unsigned int*)seq_ctrs, (int)slot_stride16, rank, drain, acq, pub)  \
                   : R2D_EMIT(rs_st, (ar_wres_write_read_had_quant_i8g_4rank_kernel<WF, P, T, SUB, R2dUnchained>), \
                              dim3((uint32_t)nb), dim3(T), sh_bytes, *args, pa,                    \
                              (const int4*)my_scratch, (unsigned int*)my_flags,                    \
                              (unsigned int*)seq_ctrs, (int)slot_stride16, rank, drain, acq, pub); \
    } while (0)
#define R2D_ARWR4_S(WF, P, T) do { if (wide) R2D_ARWR4_E(WF, P, T, 2u); else R2D_ARWR4_E(WF, P, T, 1u); } while (0)
#define R2D_ARWR4_T(WF, P) do { if (thr == 512) R2D_ARWR4_S(WF, P, 512); else R2D_ARWR4_S(WF, P, 256); } while (0)
#define R2D_ARWR4_P(WF) do { if (ports == 2) R2D_ARWR4_T(WF, 2); else R2D_ARWR4_T(WF, 1); } while (0)
    if (wf32) R2D_ARWR4_P(true);
    else      R2D_ARWR4_P(false);
#undef R2D_ARWR4_P
#undef R2D_ARWR4_T
#undef R2D_ARWR4_S
#undef R2D_ARWR4_E
    return (rc == RAD_OK && hipGetLastError() == hipSuccess) ? 0 : -4;
}

// Local (post-all-reduce) fused wide-residual write + 1/2-port read + RMSNorm + FWHT-128 +
// per-(row, group) int8 quantisation in ONE kernel (word-strided RMS reduction; within 1 ULP of
// ar_wres_write_read_had_quant_i8g_4rank after u2 has already been reduced across ranks).
template <bool WF32, int PORTS, uint32_t THR, uint32_t SUB, class CH>
__global__ __launch_bounds__(THR) void wres_write_read_had_quant_i8g_kernel(R2dArWresI8gArgs A) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    extern __shared__ uint16_t sh_dyn[];
    __shared__ float lds[PORTS][THR / kWave];
    __shared__ float s_beta[R2D_ARWRES_MAX];
    __shared__ float s_gamma[R2D_ARWRES_MAX];
    __shared__ float s_rf[PORTS][R2D_ARWRES_MAX];
    const int row = (int)blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int n = A.n, ns = A.ns;
    const int wpr = n >> 3;
    if (tid == 0) {
        for (int k = 0; k < ns; ++k) {
            s_beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(A.wl, A.wbf16, A.wst, k)));
            const float fg = A.mf * arw_sigm(-arw_coef_at(A.rl, A.rbf16, A.rst, k));
            s_gamma[k] = arw_rnd(1.0f - fg);
        }
#pragma unroll
        for (int p = 0; p < PORTS; ++p) {
            for (int k = 0; k < ns; ++k)
                s_rf[p][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[p], A.pbf16[p], A.rst_p[p], k)));
        }
    }
    __syncthreads();

    uint16_t* const sh_h0 = sh_dyn;
    uint16_t* const sh_h1 = (PORTS == 2) ? (sh_dyn + n) : nullptr;
    const int4* const u4 = (const int4*)A.u;
    const int4* const u2_4 = (const int4*)A.u2;
    uint16_t* const srow = A.s_buf + (long)row * A.sld;
    const bool active = ((int)tid < wpr);
    float ss[PORTS];
#pragma unroll
    for (int p = 0; p < PORTS; ++p) ss[p] = 0.0f;

    if (active) {
        const int gk = row * wpr + (int)tid;
        const int i0 = (int)tid * 8;
        int4 pre0 = make_int4(0, 0, 0, 0);
        int4 pre1 = make_int4(0, 0, 0, 0);
        int4 pre2 = make_int4(0, 0, 0, 0);
        if (ns == 3) {
            pre0 = *reinterpret_cast<const int4*>(srow + i0);
            pre1 = *reinterpret_cast<const int4*>(srow + (long)n + i0);
            pre2 = *reinterpret_cast<const int4*>(srow + (long)2 * n + i0);
        }
        const int4 u_word = u2_4 ? r2d_ar_wres_add_word(u4[gk], u2_4[gk]) : u4[gk];
        const uint32_t wu[4] = { (uint32_t)u_word.x, (uint32_t)u_word.y,
                                 (uint32_t)u_word.z, (uint32_t)u_word.w };
        float uv[8];
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            uv[2 * q_i]     = arw_bf((unsigned short)wu[q_i]);
            uv[2 * q_i + 1] = arw_bf((unsigned short)(wu[q_i] >> 16));
        }
        float acc[PORTS][8];
#pragma unroll
        for (int p = 0; p < PORTS; ++p)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[p][j] = 0.0f;

        auto step_stream = [&](int k, int4 in) {
            const float g = s_gamma[k], b = s_beta[k];
            const uint32_t wd[4] = { (uint32_t)in.x, (uint32_t)in.y,
                                     (uint32_t)in.z, (uint32_t)in.w };
            uint32_t od[4];
            float sn[8];
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const float k_lo = arw_rnd(arw_bf((unsigned short)wd[q_i]) * g);
                const float k_hi = arw_rnd(arw_bf((unsigned short)(wd[q_i] >> 16)) * g);
                const unsigned short h_lo = arw_rne(k_lo + uv[2 * q_i] * b);
                const unsigned short h_hi = arw_rne(k_hi + uv[2 * q_i + 1] * b);
                od[q_i] = (uint32_t)h_lo | ((uint32_t)h_hi << 16);
                sn[2 * q_i]     = arw_bf(h_lo);
                sn[2 * q_i + 1] = arw_bf(h_hi);
            }
            *reinterpret_cast<int4*>(srow + (long)k * n + i0) =
                make_int4((int)od[0], (int)od[1], (int)od[2], (int)od[3]);
#pragma unroll
            for (int p = 0; p < PORTS; ++p) {
                const float fk = s_rf[p][k];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[p][j] = acc[p][j] + fk * sn[j];
            }
        };

        if (ns == 3) {
            step_stream(0, pre0);
            step_stream(1, pre1);
            step_stream(2, pre2);
        } else {
            for (int k = 0; k < ns; ++k) {
                const int4 in = *reinterpret_cast<const int4*>(srow + (long)k * n + i0);
                step_stream(k, in);
            }
        }
#pragma unroll
        for (int p = 0; p < PORTS; ++p) {
            uint16_t* const dst_h = (p == 0 ? sh_h0 : sh_h1) + i0;
            uint32_t pk[4];
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const uint16_t h0 = arw_rne(acc[p][2 * q_i]);
                const uint16_t h1 = arw_rne(acc[p][2 * q_i + 1]);
                const float v0 = bf2f(h0), v1 = bf2f(h1);
                ss[p] += v0 * v0 + v1 * v1;
                pk[q_i] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }
            *reinterpret_cast<uint4*>(dst_h) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
    }

    if constexpr (PORTS == 2 && THR == 512) {
        const float s0_w = r2d_wave_sum(ss[0]);
        const float s1_w = r2d_wave_sum(ss[1]);
        const uint32_t lane_r = tid & (kWave - 1u), wave_r = tid / kWave;
        if (lane_r == 0u) { lds[0][wave_r] = s0_w; lds[1][wave_r] = s1_w; }
        __syncthreads();
        float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
        for (uint32_t w_k = 0; w_k < THR / kWave; ++w_k) {
            b0 += lds[0][w_k];
            b1 += lds[1][w_k];
        }
        const float rs0 = rsqrtf(b0 / (float)n + A.eps);
        const float rs1 = rsqrtf(b1 / (float)n + A.eps);
        constexpr uint32_t kHalfNW = (THR / kWave) / 2u;
        if (wave_r < kHalfNW) {
            norm_quant_row<WF32, THR, true, SUB, 0u, kHalfNW>(
                sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)row * A.yld[0] : nullptr,
                A.q[0] + (size_t)row * A.qld[0], A.sc[0], (size_t)row * A.scld[0],
                (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
        } else {
            norm_quant_row<WF32, THR, true, SUB, kHalfNW, kHalfNW>(
                sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)row * A.yld[1] : nullptr,
                A.q[1] + (size_t)row * A.qld[1], A.sc[1], (size_t)row * A.scld[1],
                (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
        }
    } else {
        const float rs0 = rsqrtf(block_sum<THR / kWave>(ss[0], lds[0]) / (float)n + A.eps);
        norm_quant_row<WF32, THR, true, SUB>(
            sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)row * A.yld[0] : nullptr,
            A.q[0] + (size_t)row * A.qld[0], A.sc[0], (size_t)row * A.scld[0],
            (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
        if constexpr (PORTS == 2) {
            const float rs1 = rsqrtf(block_sum<THR / kWave>(ss[1], lds[1]) / (float)n + A.eps);
            norm_quant_row<WF32, THR, true, SUB>(
                sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)row * A.yld[1] : nullptr,
                A.q[1] + (size_t)row * A.qld[1], A.sc[1], (size_t)row * A.scld[1],
                (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
        }
    }
    if constexpr (CH::on) r2d_chain_done();
}

extern "C" int r2d_wres_write_read_had_quant_i8g_reg(
    const uint16_t* u, const uint16_t* u2, const void* wl, const void* rl, uint16_t* st,
    const void* logit0, const void* w0, uint8_t* q0, float* s0, uint16_t* y0,
    const void* logit1, const void* w1, uint8_t* q1, float* s1, uint16_t* y1,
    long rows, long n, int ns, long sld, long uld, long u2ld,
    long q0ld, long s0ld, long y0ld, long q1ld, long s1ld, long y1ld,
    int wbf16, long wst, int rbf16, long rst, int l0bf16, long l0st, int l1bf16, long l1st,
    int wf32, int ports, float mf, float eps, float wadd, long stream);

extern "C" int r2d_wres_write_read_had_quant_i8g(
    const R2dArWresI8gArgs* args, int ports, int group, int chain, long stream) {
    if (!args || !args->u || !args->s_buf) return -1;
    if (ports != 1 && ports != 2) return -1;
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -2;
    if (args->M <= 0 || args->n <= 0 || (args->n % group) != 0) return -2;
    if (args->ns < 1 || args->ns > R2D_ARWRES_MAX) return -2;
    if (!chain && group == 128 && args->n == 3072 &&
        (((uintptr_t)args->u & 7u) == 0) && (((uintptr_t)args->s_buf & 7u) == 0) &&
        (!args->u2 || ((uintptr_t)args->u2 & 7u) == 0) && ((args->sld & 3) == 0)) {
        const int f_rc = r2d_wres_write_read_had_quant_i8g_reg(
            (const uint16_t*)args->u, (const uint16_t*)args->u2, args->wl, args->rl, args->s_buf,
            args->r[0], args->w[0], args->q[0], args->sc[0], args->y[0],
            ports == 2 ? args->r[1] : nullptr, ports == 2 ? args->w[1] : nullptr,
            ports == 2 ? args->q[1] : nullptr, ports == 2 ? args->sc[1] : nullptr,
            ports == 2 ? args->y[1] : nullptr,
            (long)args->M, (long)args->n, args->ns, (long)args->sld, (long)args->n, (long)args->n,
            (long)args->qld[0], (long)args->scld[0], (long)args->yld[0],
            ports == 2 ? (long)args->qld[1] : 0L, ports == 2 ? (long)args->scld[1] : 0L,
            ports == 2 ? (long)args->yld[1] : 0L,
            args->wbf16, args->wst, args->rbf16, args->rst,
            args->pbf16[0], args->rst_p[0], ports == 2 ? args->pbf16[1] : 0,
            ports == 2 ? args->rst_p[1] : 1L, args->wf32, ports, args->mf, args->eps, args->wadd,
            stream);
        if (f_rc == 0) return 0;
        if (f_rc < 0) return f_rc;
    }
    const size_t sh_bytes = (size_t)ports * (size_t)args->n * sizeof(uint16_t);
    if (sh_bytes > 32768u) return -2;
    const int thr = (args->n > 2048) ? 512 : 256;
    if ((args->n >> 3) > thr) return -2;
    const bool wide = (group == 2 * (int)kGroup);
    const bool wf32 = args->wf32 != 0;
    RadStream rs_st = (RadStream)(uintptr_t)stream;
    int rc = RAD_OK;

#define R2D_WR_E(WF, P, T, SUB)                                                                    \
    do {                                                                                           \
        rc = chain ? R2D_EMIT(rs_st, (wres_write_read_had_quant_i8g_kernel<WF, P, T, SUB, r4dchain>), \
                              dim3((uint32_t)args->M), dim3(T), sh_bytes, *args)                   \
                   : R2D_EMIT(rs_st, (wres_write_read_had_quant_i8g_kernel<WF, P, T, SUB, R2dUnchained>), \
                              dim3((uint32_t)args->M), dim3(T), sh_bytes, *args);                  \
    } while (0)
#define R2D_WR_S(WF, P, T) do { if (wide) R2D_WR_E(WF, P, T, 2u); else R2D_WR_E(WF, P, T, 1u); } while (0)
#define R2D_WR_T(WF, P) do { if (thr == 512) R2D_WR_S(WF, P, 512); else R2D_WR_S(WF, P, 256); } while (0)
#define R2D_WR_P(WF) do { if (ports == 2) R2D_WR_T(WF, 2); else R2D_WR_T(WF, 1); } while (0)
    if (wf32) R2D_WR_P(true);
    else      R2D_WR_P(false);
#undef R2D_WR_P
#undef R2D_WR_T
#undef R2D_WR_S
#undef R2D_WR_E
    return (rc == RAD_OK && hipGetLastError() == hipSuccess) ? 0 : -4;
}
__device__ __forceinline__ int4 w26_coded4_dec_fast(unsigned w0, unsigned w1, unsigned w2,
                                                    unsigned base) {
    unsigned c[8];
    c[0] = w0 & 0xfffu; c[1] = (w0 >> 12) & 0xfffu; c[2] = (w0 >> 24) | ((w1 & 0xfu) << 8);
    c[3] = (w1 >> 4) & 0xfffu; c[4] = (w1 >> 16) & 0xfffu; c[5] = (w1 >> 28) | ((w2 & 0xffu) << 4);
    c[6] = (w2 >> 8) & 0xfffu; c[7] = w2 >> 20;
    const unsigned bm1 = base - 1u;
    unsigned u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned ci = c[i], off = ci & 15u;
        u[i] = ((ci & 0x800u) << 4) | ((off ? bm1 + off : 0u) << 7) | ((ci >> 4) & 0x7fu);
    }
    return make_int4((int)(u[0] | (u[1] << 16)), (int)(u[2] | (u[3] << 16)),
                     (int)(u[4] | (u[5] << 16)), (int)(u[6] | (u[7] << 16)));
}

template <bool WF32, int PORTS, uint32_t SUB, bool NS3>
__global__ __launch_bounds__(512) void coded4_coarse_assemble_wres_read_kernel(
    R2dArWresI8gArgs A, const char* __restrict__ my_base,
    const unsigned int* __restrict__ seq_ctrs,
    int off0, int off1, int off2, int off3,
    long slot_stride_bytes, long base_off_bytes, long shad_off_bytes, long b_off_bytes,
    int rank) {
    constexpr uint32_t THR = 512u;
    constexpr int kWaveC = 32;
    constexpr int kNu4C  = 3;
    extern __shared__ uint16_t sh_dyn[];
    __shared__ float lds[PORTS][THR / kWave];
    __shared__ float s_rf[PORTS][R2D_ARWRES_MAX];
    __shared__ float s_beta[R2D_ARWRES_MAX];
    __shared__ float s_gamma[R2D_ARWRES_MAX];
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int n = A.n, ns = A.ns;
    const int wpr = n >> 3;
    const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT) & 1u);

    R2dArWresCoeff3 c3{};
    if constexpr (NS3) {
        r2d_ar_wres_load_coeffs3(A.wl, A.rl, A.wbf16, A.wst, A.rbf16, A.rst, A.mf, c3);
    }
    if (tid == 0u) {
        if constexpr (!NS3) {
            for (int k = 0; k < ns; ++k) {
                s_beta[k] = arw_rnd(2.0f * arw_sigm(arw_coef_at(A.wl, A.wbf16, A.wst, k)));
                s_gamma[k] = arw_rnd(1.0f - A.mf * arw_sigm(-arw_coef_at(A.rl, A.rbf16, A.rst, k)));
            }
        }
#pragma unroll
        for (int p = 0; p < PORTS; ++p) {
            for (int k = 0; k < ns; ++k)
                s_rf[p][k] = arw_rnd(arw_sigm(arw_coef_at(A.r[p], A.pbf16[p], A.rst_p[p], k)));
        }
    }
    __syncthreads();

    uint16_t* const sh_h0 = sh_dyn;
    uint16_t* const sh_h1 = (PORTS == 2) ? (sh_dyn + n) : nullptr;
    const int4* const u2_4 = (A.u2_rep && A.u2) ? (const int4*)A.u2 : nullptr;
    const int lig = (int)(tid & 7u);
    const int i0 = (int)tid * 8;
    const bool active = ((int)tid < wpr);

    for (int row = bk; row < A.M; row += nb) {
        uint16_t* const srow = A.s_buf + (long)row * A.sld;
        float ss[PORTS];
#pragma unroll
        for (int p = 0; p < PORTS; ++p) ss[p] = 0.0f;

        if (active) {
            const uint32_t u_idx = (uint32_t)((size_t)row * (size_t)wpr + (size_t)tid);
            const int g_abs = (int)(u_idx >> 3);
            const int owner = (g_abs < off1) ? 0 : (g_abs < off2) ? 1 : (g_abs < off3) ? 2 : 3;

            float acc[PORTS][8];
#pragma unroll
            for (int p = 0; p < PORTS; ++p)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[p][j] = 0.0f;

            auto accum_word = [&](int k, int4 wd_in) {
                const uint32_t wd[4] = { (uint32_t)wd_in.x, (uint32_t)wd_in.y,
                                         (uint32_t)wd_in.z, (uint32_t)wd_in.w };
                float sn[8];
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    sn[2 * qi]     = arw_bf((unsigned short)wd[qi]);
                    sn[2 * qi + 1] = arw_bf((unsigned short)(wd[qi] >> 16));
                }
#pragma unroll
                for (int p = 0; p < PORTS; ++p) {
                    const float fk = s_rf[p][k];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[p][j] = acc[p][j] + fk * sn[j];
                }
            };

            if (owner != rank) {
                const int g_off = (owner == 0) ? off0 : (owner == 1) ? off1 : (owner == 2) ? off2 : off3;
                const int g = g_abs - g_off;
                const int c = g >> 4;
                const int t = (g >> 2) & 3;
                const int gw = g & 3;
                const int lane_coded = (gw << 3) | lig;
                const char* baseB = my_base + ((size_t)parity * 4 + (size_t)owner) * (size_t)slot_stride_bytes + b_off_bytes;
                const uint4* src_pay = (const uint4*)baseB;
                const uint4* src_base = (const uint4*)(baseB + base_off_bytes);
                const unsigned int* src_spill = (const unsigned int*)(baseB + shad_off_bytes);
                const long cbase = (long)c * (kNu4C * kWaveC) + lane_coded;
                const uint4 bu = r2d_ar_load_nt_u4(&src_base[c]);
                const unsigned bw = (t == 0) ? bu.x : (t == 1) ? bu.y : (t == 2) ? bu.z : bu.w;
                const unsigned base = (bw >> (gw * 8)) & 0xFFu;
                unsigned w0, w1, w2;
                if (t == 0) {
                    const uint4 q0 = r2d_ar_load_nt_u4(&src_pay[cbase]);
                    w0 = q0.x; w1 = q0.y; w2 = q0.z;
                } else if (t == 1) {
                    const uint4 q0 = r2d_ar_load_nt_u4(&src_pay[cbase]);
                    const uint4 q1 = r2d_ar_load_nt_u4(&src_pay[cbase + kWaveC]);
                    w0 = q0.w; w1 = q1.x; w2 = q1.y;
                } else if (t == 2) {
                    const uint4 q1 = r2d_ar_load_nt_u4(&src_pay[cbase + kWaveC]);
                    const uint4 q2 = r2d_ar_load_nt_u4(&src_pay[cbase + 2 * kWaveC]);
                    w0 = q1.z; w1 = q1.w; w2 = q2.x;
                } else {
                    const uint4 q2 = r2d_ar_load_nt_u4(&src_pay[cbase + 2 * kWaveC]);
                    w0 = q2.y; w1 = q2.z; w2 = q2.w;
                }
                const int4 v = (base == 0xFFu)
                    ? make_int4((int)w0, (int)w1, (int)w2,
                                (int)r2d_ar_load_nt_u1(&src_spill[((size_t)c * 4 + t) * kWaveC + lane_coded]))
                    : w26_coded4_dec_fast(w0, w1, w2, base);
                const int4 wv = u2_4 ? r2d_ar_wres_add_word(v, u2_4[u_idx]) : v;
                const uint32_t wu[4] = { (uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w };
                float uv[8];
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    uv[2 * qi]     = arw_bf((unsigned short)wu[qi]);
                    uv[2 * qi + 1] = arw_bf((unsigned short)(wu[qi] >> 16));
                }

                auto update_stream = [&](int k, float gk, float bk_c) {
                    int4* sp = reinterpret_cast<int4*>(srow + (long)k * n + i0);
                    const int4 in = *sp;
                    const uint32_t wd[4] = { (uint32_t)in.x, (uint32_t)in.y, (uint32_t)in.z, (uint32_t)in.w };
                    uint32_t od[4];
                    float sn[8];
#pragma unroll
                    for (int qi = 0; qi < 4; ++qi) {
                        const float k_lo = arw_rnd(arw_bf((unsigned short)wd[qi]) * gk);
                        const float k_hi = arw_rnd(arw_bf((unsigned short)(wd[qi] >> 16)) * gk);
                        const unsigned short h_lo = arw_rne(k_lo + uv[2 * qi] * bk_c);
                        const unsigned short h_hi = arw_rne(k_hi + uv[2 * qi + 1] * bk_c);
                        od[qi] = (uint32_t)h_lo | ((uint32_t)h_hi << 16);
                        sn[2 * qi]     = arw_bf(h_lo);
                        sn[2 * qi + 1] = arw_bf(h_hi);
                    }
                    *sp = make_int4((int)od[0], (int)od[1], (int)od[2], (int)od[3]);
#pragma unroll
                    for (int p = 0; p < PORTS; ++p) {
                        const float fk = s_rf[p][k];
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[p][j] = acc[p][j] + fk * sn[j];
                    }
                };
                if constexpr (NS3) {
                    update_stream(0, c3.g0, c3.b0);
                    update_stream(1, c3.g1, c3.b1);
                    update_stream(2, c3.g2, c3.b2);
                } else {
                    for (int k = 0; k < ns; ++k) update_stream(k, s_gamma[k], s_beta[k]);
                }
            } else {
                if constexpr (NS3) {
                    accum_word(0, *reinterpret_cast<const int4*>(srow + i0));
                    accum_word(1, *reinterpret_cast<const int4*>(srow + (long)n + i0));
                    accum_word(2, *reinterpret_cast<const int4*>(srow + (long)2 * n + i0));
                } else {
                    for (int k = 0; k < ns; ++k)
                        accum_word(k, *reinterpret_cast<const int4*>(srow + (long)k * n + i0));
                }
            }

#pragma unroll
            for (int p = 0; p < PORTS; ++p) {
                uint16_t* const dst_h = (p == 0 ? sh_h0 : sh_h1) + i0;
                uint32_t pk[4];
#pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const uint16_t h0 = arw_rne(acc[p][2 * qi]);
                    const uint16_t h1 = arw_rne(acc[p][2 * qi + 1]);
                    const float v0 = bf2f(h0), v1 = bf2f(h1);
                    ss[p] += v0 * v0 + v1 * v1;
                    pk[qi] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                *reinterpret_cast<uint4*>(dst_h) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            }
        }

        if constexpr (PORTS == 2 && THR == 512) {
            const float s0_w = r2d_wave_sum(ss[0]);
            const float s1_w = r2d_wave_sum(ss[1]);
            const uint32_t lane_r = tid & (kWave - 1u), wave_r = tid / kWave;
            if (lane_r == 0u) { lds[0][wave_r] = s0_w; lds[1][wave_r] = s1_w; }
            __syncthreads();
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (uint32_t w_k = 0; w_k < THR / kWave; ++w_k) {
                b0 += lds[0][w_k];
                b1 += lds[1][w_k];
            }
            const float rs0 = rsqrtf(b0 / (float)n + A.eps);
            const float rs1 = rsqrtf(b1 / (float)n + A.eps);
            constexpr uint32_t kHalfNW = (THR / kWave) / 2u;
            if (wave_r < kHalfNW) {
                norm_quant_row<WF32, THR, true, SUB, 0u, kHalfNW>(
                    sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)row * A.yld[0] : nullptr,
                    A.q[0] + (size_t)row * A.qld[0], A.sc[0], (size_t)row * A.scld[0],
                    (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
            } else {
                norm_quant_row<WF32, THR, true, SUB, kHalfNW, kHalfNW>(
                    sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)row * A.yld[1] : nullptr,
                    A.q[1] + (size_t)row * A.qld[1], A.sc[1], (size_t)row * A.scld[1],
                    (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
            }
        } else {
            const float rs0 = rsqrtf(block_sum<THR / kWave>(ss[0], lds[0]) / (float)n + A.eps);
            norm_quant_row<WF32, THR, true, SUB>(
                sh_h0, A.w[0], A.y[0] ? A.y[0] + (size_t)row * A.yld[0] : nullptr,
                A.q[0] + (size_t)row * A.qld[0], A.sc[0], (size_t)row * A.scld[0],
                (uint32_t)n, (uint32_t)A.nkb, rs0, A.wadd);
            if constexpr (PORTS == 2) {
                const float rs1 = rsqrtf(block_sum<THR / kWave>(ss[1], lds[1]) / (float)n + A.eps);
                norm_quant_row<WF32, THR, true, SUB>(
                    sh_h1, A.w[1], A.y[1] ? A.y[1] + (size_t)row * A.yld[1] : nullptr,
                    A.q[1] + (size_t)row * A.qld[1], A.sc[1], (size_t)row * A.scld[1],
                    (uint32_t)n, (uint32_t)A.nkb, rs1, A.wadd);
            }
        }
        if (row + nb < A.M) __syncthreads();
    }
}

extern "C" int r2d_ar_wres_assemble_read_i8g_4rank(
    const R2dArWresI8gArgs* args,
    const char* my_scratch, const unsigned int* seq_ctrs,
    const int* off5, const long* meta4,
    int rank, int nb_local, int ports, int group, long stream) {
    if (!args || !my_scratch || !seq_ctrs || !off5 || !meta4) return -1;
    if ((ports != 1 && ports != 2) || (group != (int)kGroup && group != 2 * (int)kGroup)) return -2;
    if ((args->n & 63) != 0 || (args->n >> 3) > 512) return -2;
    const size_t sh_bytes = (size_t)ports * (size_t)args->n * sizeof(uint16_t);
    if (sh_bytes > 32768u) return -2;
    int nb = nb_local < 1 ? 1 : (nb_local > args->M ? args->M : nb_local);
    const bool wide = (group == 2 * (int)kGroup);
    const bool wf32 = args->wf32 != 0;
    const bool ns3 = (args->ns == 3);
    hipStream_t st = (hipStream_t)(uintptr_t)stream;

#define R2D_C4WR_L(WF, P, S, N3)                                                                   \
    hipLaunchKernelGGL((coded4_coarse_assemble_wres_read_kernel<WF, P, S, N3>),                    \
                       dim3((uint32_t)nb), dim3(512u), sh_bytes, st,                               \
                       *args, my_scratch, seq_ctrs,                                                \
                       off5[0], off5[1], off5[2], off5[3],                                         \
                       meta4[0], meta4[1], meta4[2], meta4[3], rank)
#define R2D_C4WR_N(WF, P, S) do { if (ns3) R2D_C4WR_L(WF, P, S, true); else R2D_C4WR_L(WF, P, S, false); } while (0)
#define R2D_C4WR_S(WF, P)    do { if (wide) R2D_C4WR_N(WF, P, 2u); else R2D_C4WR_N(WF, P, 1u); } while (0)
#define R2D_C4WR_P(WF)       do { if (ports == 2) R2D_C4WR_S(WF, 2); else R2D_C4WR_S(WF, 1); } while (0)
    if (wf32) R2D_C4WR_P(true);
    else      R2D_C4WR_P(false);
#undef R2D_C4WR_P
#undef R2D_C4WR_S
#undef R2D_C4WR_N
#undef R2D_C4WR_L
    return hipGetLastError() == hipSuccess ? 0 : -3;
}

// ===================================== coded4_coarse_assemble_rmsnorm_i8g (Wave 27B)
template <bool WF32, uint32_t THR, uint32_t SUB>
__global__ __launch_bounds__(THR) void coded4_coarse_assemble_rmsnorm_i8g_kernel(
    const char* __restrict__ my_base, const unsigned int* __restrict__ seq_ctrs,
    int off0, int off1, int off2, int off3,
    long slot_stride_bytes, long base_off_bytes, long shad_off_bytes, long b_off_bytes,
    int4* __restrict__ x4, const void* __restrict__ w,
    uint8_t* __restrict__ q, float* __restrict__ sc, uint16_t* __restrict__ y,
    int M, int n, int nkb, float eps, float wadd,
    size_t y_ld, size_t q_ld, size_t s_ld, int rank) {
    constexpr int kWaveC = 32;
    constexpr int kNu4C  = 3;
    extern __shared__ uint16_t sh_x[];
    __shared__ float lds[THR / kWave];
    int4* const sh_x4 = reinterpret_cast<int4*>(sh_x);
    const int bk = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int wpr = n >> 3;
    const int parity = (int)(__hip_atomic_load(&seq_ctrs[R2D_AR_WIDE_MAX_BLOCKS], __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT) & 1u);
    const int lig = (int)(tid & 7u);
    const bool active = ((int)tid < wpr);

    for (int row = bk; row < M; row += nb) {
        float ss = 0.0f;
        if (active) {
            const uint32_t u_idx = (uint32_t)((size_t)row * (size_t)wpr + (size_t)tid);
            const int g_abs = (int)(u_idx >> 3);
            const int owner = (g_abs < off1) ? 0 : (g_abs < off2) ? 1 : (g_abs < off3) ? 2 : 3;
            const int g_off = (owner == 0) ? off0 : (owner == 1) ? off1 : (owner == 2) ? off2 : off3;
            const int g = g_abs - g_off;
            const int c = g >> 4;
            const int t = (g >> 2) & 3;
            const int gw = g & 3;
            const int lane_coded = (gw << 3) | lig;
            const char* baseB = my_base + ((size_t)parity * 4 + (size_t)owner) * (size_t)slot_stride_bytes + b_off_bytes;
            const uint4* src_pay = (const uint4*)baseB;
            const uint4* src_base = (const uint4*)(baseB + base_off_bytes);
            const unsigned int* src_spill = (const unsigned int*)(baseB + shad_off_bytes);
            const long cbase = (long)c * (kNu4C * kWaveC) + lane_coded;
            const uint4 bu = r2d_ar_load_nt_u4(&src_base[c]);
            const unsigned bw = (t == 0) ? bu.x : (t == 1) ? bu.y : (t == 2) ? bu.z : bu.w;
            const unsigned base = (bw >> (gw * 8)) & 0xFFu;
            unsigned w0, w1, w2;
            if (t == 0) {
                const uint4 q0 = r2d_ar_load_nt_u4(&src_pay[cbase]);
                w0 = q0.x; w1 = q0.y; w2 = q0.z;
            } else if (t == 1) {
                const uint4 q0 = r2d_ar_load_nt_u4(&src_pay[cbase]);
                const uint4 q1 = r2d_ar_load_nt_u4(&src_pay[cbase + kWaveC]);
                w0 = q0.w; w1 = q1.x; w2 = q1.y;
            } else if (t == 2) {
                const uint4 q1 = r2d_ar_load_nt_u4(&src_pay[cbase + kWaveC]);
                const uint4 q2 = r2d_ar_load_nt_u4(&src_pay[cbase + 2 * kWaveC]);
                w0 = q1.z; w1 = q1.w; w2 = q2.x;
            } else {
                const uint4 q2 = r2d_ar_load_nt_u4(&src_pay[cbase + 2 * kWaveC]);
                w0 = q2.y; w1 = q2.z; w2 = q2.w;
            }
            const int4 v = (base == 0xFFu)
                ? make_int4((int)w0, (int)w1, (int)w2,
                            (int)r2d_ar_load_nt_u1(&src_spill[((size_t)c * 4 + t) * kWaveC + lane_coded]))
                : w26_coded4_dec_fast(w0, w1, w2, base);
            if (x4) x4[u_idx] = v;
            sh_x4[tid] = v;
            ss = arw4_bf16x8_ss(v);
        }
        __syncthreads();
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
        norm_quant_row<WF32, THR, true, SUB>(
            sh_x, w, y ? y + (size_t)row * y_ld : nullptr,
            q + (size_t)row * q_ld, sc, (size_t)row * s_ld,
            (uint32_t)n, (uint32_t)nkb, rs, wadd);
        if (row + nb < M) __syncthreads();
    }
}

extern "C" int r2d_ar_rmsnorm_assemble_i8g_4rank(
    const char* my_scratch, const unsigned int* seq_ctrs,
    const int* off5, const long* meta4,
    long x_out, long w, long q, long sc, long y,
    int M, int n, int nkb, float eps, float wadd, int w_f32,
    long yp, long qp, long sp,
    int rank, int nb_local, int group, long stream) {
    if (!my_scratch || !seq_ctrs || !off5 || !meta4 || !w || !q || !sc) return -1;
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -2;
    if ((n & 63) != 0 || (n >> 3) > 512) return -2;
    const size_t sh_bytes = (size_t)n * sizeof(uint16_t);
    if (sh_bytes > 32768u) return -2;
    const int thr = (n > 2048) ? 512 : 256;
    const bool wide = (group == 2 * (int)kGroup);
    const bool wf32 = (w_f32 != 0);
    int nb = nb_local < 1 ? 1 : (nb_local > M ? M : nb_local);
    hipStream_t st = (hipStream_t)(uintptr_t)stream;

#define R2D_C4RN_L(WF, T, S)                                                                       \
    hipLaunchKernelGGL((coded4_coarse_assemble_rmsnorm_i8g_kernel<WF, T, S>),                      \
                       dim3((uint32_t)nb), dim3(T), sh_bytes, st,                                  \
                       my_scratch, seq_ctrs, off5[0], off5[1], off5[2], off5[3],                   \
                       meta4[0], meta4[1], meta4[2], meta4[3],                                     \
                       (int4*)x_out, (const void*)w, (uint8_t*)q, (float*)sc, (uint16_t*)y,        \
                       M, n, nkb, eps, wadd, (size_t)yp, (size_t)qp, (size_t)sp, rank)
#define R2D_C4RN_S(WF, T) do { if (wide) R2D_C4RN_L(WF, T, 2u); else R2D_C4RN_L(WF, T, 1u); } while (0)
#define R2D_C4RN_T(WF)    do { if (thr == 512) R2D_C4RN_S(WF, 512); else R2D_C4RN_S(WF, 256); } while (0)
    if (wf32) R2D_C4RN_T(true);
    else      R2D_C4RN_T(false);
#undef R2D_C4RN_T
#undef R2D_C4RN_S
#undef R2D_C4RN_L
    return hipGetLastError() == hipSuccess ? 0 : -3;
}

// ============================================================== the plugin ABI entry points
//
// The shared operand reader is r2d_fp8_args.h; see libr2d/r2d_args.h.
/* ================================================================== the two fused quantisers
 *
 * The standalone quantiser's shape rules, applied to the operand that produces the row. The bf16
 * output is optional so a layer without a bf16 consumer skips the store. */

/* `hi8`: rmsnorm_had_quant_i8g, whose codes are int8 and whose row is whole 128s (the rotation's
 * width). Separate ops for the reason given at r2d_rad_gated_had_quant_fp8. */
static int rad_rmsnorm_quant(const RadArgs* a, RadStream s, bool hi8) {
    const RadTensor* x  = r2d_opt(a, RQ_X);
    const RadTensor* rs = r2d_opt(a, RQ_RES);
    const RadTensor* w  = r2d_opt(a, RQ_W);
    const RadTensor* q  = r2d_opt(a, RQ_Q);
    const RadTensor* sc = r2d_opt(a, RQ_S);
    const RadTensor* y  = r2d_opt(a, RQ_Y);
    if (!x || !w || !q || !sc) return R2D_NO(RAD_E_INVAL);
    if (q->dtype != (hi8 ? RAD_I8 : RAD_F8E4M3)) return R2D_NO(RAD_E_DTYPE);
    /* Rank 2 on the input too, unlike the standalone quantiser: a norm has one gain per channel,
     * and folding trailing dims would spread a gain across heads. */
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return R2D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R2D_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = x->shape[1];
    /* 128, or IQ8R's 256 for the rotated int8 form. */
    const long long g0 = r2d_quant_act_fp8_group();
    const long long grp = r2d_geti_or(a, "group", g0);
    const bool wide = hi8 && grp == R2D_I8_GROUP_WIDE;
    if (grp != g0 && !wide) return R2D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (r2d_numel(w) != K) return R2D_NO(RAD_E_SHAPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (q->shape[0] != M || q->shape[1] != K) return R2D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R2D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != K)) return R2D_NO(RAD_E_SHAPE);
    if (hi8 && K % grp) return R2D_NO(RAD_E_SHAPE);
    /* The residual has the input's extent and is read and written. It may alias `out_bf16` (see
     * the note at the top of the file). */
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return R2D_NO(RAD_E_SHAPE);
    const long long xp = r2d_row_pitch(x), qp = r2d_row_pitch(q), sp = r2d_row_pitch(sc);
    const long long yp = y ? r2d_row_pitch(y) : 0, rp = rs ? r2d_row_pitch(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return R2D_NO(RAD_E_STRIDE);
    const int e = rmsnorm_quant_launch(r2d_addr(x), rs ? r2d_addr(rs) : 0, r2d_addr(w),
                                       y ? r2d_addr(y) : 0, r2d_addr(q), r2d_addr(sc),
                                       (int)M, (int)K,
                                       (float)r2d_getf(a, "eps", 1e-6), (float)r2d_getf(a, "wadd", 0.0),
                                       w->dtype == RAD_F32, (int)xp, (int)rp, (int)yp, (int)qp,
                                       (int)sp, (long)(uintptr_t)s, hi8, wide,
                                       r2d_geti_or(a, "chain", 0) != 0 && M <= 64);   /* decode heights */
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r2d_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    return rad_rmsnorm_quant(a, s, false);
}

extern "C" int r2d_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    return rad_rmsnorm_quant(a, s, true);
}
/* `a` [M][n], `w_a` [n] f32, `x` [M][n] in/out, `w` [n] f32, `q` [M][n] i8, `s` [M][n/128].
 * Post-norm + add + centered rmsnorm + rotated int8 quant, the fused sandwich junction for a
 * rotated int8 trunk. */
extern "C" int r2d_rad_rmsnorm_post_had_quant_i8g(const RadArgs* A, RadStream s) {
    enum { PS_A = 0, PS_WA = 1, PS_X = 2, PS_W = 3, PS_Q = 4, PS_S = 5 };
    const RadTensor* a  = r2d_opt(A, PS_A);
    const RadTensor* wa = r2d_opt(A, PS_WA);
    const RadTensor* x  = r2d_opt(A, PS_X);
    const RadTensor* w  = r2d_opt(A, PS_W);
    const RadTensor* q  = r2d_opt(A, PS_Q);
    const RadTensor* sc = r2d_opt(A, PS_S);
    if (!a || !wa || !x || !w || !q || !sc) return R2D_NO(RAD_E_INVAL);
    if (a->rank != 2 || x->rank != 2 || q->rank != 2 || sc->rank != 2) return R2D_NO(RAD_E_SHAPE);
    if (a->dtype != RAD_BF16 || x->dtype != RAD_BF16 || q->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    if ((wa->dtype != RAD_F32 && wa->dtype != RAD_BF16) || wa->dtype != w->dtype)
        return R2D_NO(RAD_E_DTYPE);
    const long long M = x->shape[0], n = x->shape[1];
    const long long grp = r2d_geti_or(A, "group", R2D_I8_GROUP_WIDE);
    if (M <= 0 || n <= 0 || grp != 128 || (n % 128)) return R2D_NO(RAD_E_SHAPE);
    const long long nkb = n / 128;
    if (a->shape[0] != M || a->shape[1] != n) return R2D_NO(RAD_E_SHAPE);
    if (q->shape[0] != M || q->shape[1] != n || sc->shape[0] != M || sc->shape[1] != nkb)
        return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(wa) != n || r2d_numel(w) != n) return R2D_NO(RAD_E_SHAPE);
    const long long ald = r2d_row_pitch(a), xld = r2d_row_pitch(x), qld = r2d_row_pitch(q),
                    sld = r2d_row_pitch(sc);
    if (ald < 0 || xld < 0 || qld < 0 || sld < 0) return R2D_NO(RAD_E_STRIDE);
    const int thr = r2d_act_threads((int)M, (int)n);
    if (n > (long long)thr * 32) return R2D_NO(RAD_E_SHAPE);
    const float eps = (float)r2d_getf(A, "eps", 1e-6);
    const float eps_post = (float)r2d_getf(A, "eps_post", eps);
    const float wadd = (float)r2d_getf(A, "wadd", 0.0);
    const float wadd_post = (float)r2d_getf(A, "wadd_post", 0.0);
    const uint32_t ua=(uint32_t)ald, ux=(uint32_t)xld, uq=(uint32_t)qld, us=(uint32_t)sld;
#define R2D_RPS_LAUNCH(T, P, WF)                                                                \
    hipLaunchKernelGGL((rmsnorm_post_had_quant_i8g_kernel<T, P, WF>), dim3((uint32_t)M), dim3(T), 0, \
                       (hipStream_t)s, (const uint16_t*)r2d_addr(a), (const void*)r2d_addr(wa), \
                       (uint16_t*)r2d_addr(x), (const void*)r2d_addr(w),                        \
                       (uint8_t*)r2d_addr(q), (float*)r2d_addr(sc),                             \
                       (uint32_t)n, (uint32_t)nkb, eps_post, eps, wadd_post, wadd,              \
                       ua, ux, uq, us)
    const bool wf32 = wa->dtype == RAD_F32;
#define R2D_RPS(T, P) do { if (wf32) R2D_RPS_LAUNCH(T, P, true); else R2D_RPS_LAUNCH(T, P, false); } while (0)
    if (thr == 1024) R2D_RPS(1024, 0);
    else if (thr == 512) R2D_RPS(512, 0);
    else if (n == 256 * 26) R2D_RPS(256, 26);
    else R2D_RPS(256, 0);
#undef R2D_RPS
#undef R2D_RPS_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* The gate's activation: `act` by name overrides `mode` when both are given, as for
 * r2d_gated_had_quant_i8. The `mode` parameter is libr4d's spelling, where 2 is `none` and 4 is
 * gelu_tanh, so only its 0 silu and 1 sigmoid are taken. The name also takes gelu_tanh, which maps
 * to the launchers' internal mode 2 (the [gate|up] forms only). Returns -1 for anything else. */
static int act_mode(const RadArgs* a, int dflt) {
    const char* act = r2d_gets(a, "act");
    if (!act) {
        const long long m = r2d_geti_or(a, "mode", dflt);
        return m == 0 || m == 1 ? (int)m : -1;
    }
    if (!std::strcmp(act, "silu")) return 0;
    if (!std::strcmp(act, "sigmoid")) return 1;
    if (!std::strcmp(act, "gelu_tanh")) return 2;
    return -1;
}

/* `hi8` (with `rot`): gated_had_quant_i8g, int8 codes only. */
static int rad_gated_quant_fp8(const RadArgs* a, RadStream stream, bool rot, bool hi8 = false) {
    const RadTensor* gu = r2d_opt(a, GQ_GU);
    const RadTensor* q  = r2d_opt(a, GQ_Q);
    const RadTensor* sc = r2d_opt(a, GQ_S);
    const RadTensor* y  = r2d_opt(a, GQ_Y);
    if (!gu || !q || !sc) return R2D_NO(RAD_E_INVAL);
    /* The codes' dtype picks the quantiser: E4M3, or int8 for an int8 down projection. The two
     * rotated ops each take one: E4M3 for a four-bit expert, int8 for a rotated int8 weight. */
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    if (rot && q->dtype != (hi8 ? RAD_I8 : RAD_F8E4M3)) return R2D_NO(RAD_E_DTYPE);
    if (gu->rank != 2 || q->rank != 2 || sc->rank != 2) return R2D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R2D_NO(RAD_E_SHAPE);
    const long long M = gu->shape[0], K = q->shape[1];
    /* 128, or IQ8R's 256 for the rotated int8 form. */
    const long long g0 = r2d_quant_act_fp8_group();
    const long long grp = r2d_geti_or(a, "group", g0);
    const bool wide = rot && hi8 && grp == R2D_I8_GROUP_WIDE;
    if (grp != g0 && !wide) return R2D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    /* The gated operand is [M][2K], gate then up, as the fused gate_up projection writes it. */
    if (gu->shape[1] != 2 * K) return R2D_NO(RAD_E_SHAPE);
    if (q->shape[0] != M) return R2D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R2D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != K)) return R2D_NO(RAD_E_SHAPE);
    const long long gp = r2d_row_pitch(gu), qp = r2d_row_pitch(q), sp = r2d_row_pitch(sc);
    const long long yp = y ? r2d_row_pitch(y) : 0;
    if (gp < 0 || qp < 0 || sp < 0 || yp < 0) return R2D_NO(RAD_E_STRIDE);
    const int mode = act_mode(a, 0);                 /* silu: the gated MLP */
    if (mode < 0) return R2D_NO(RAD_E_UNSUPPORTED);
    if (r2d_getf(a, "gate_cap", 0.0) > 0.0 || r2d_getf(a, "up_cap", 0.0) > 0.0 ||
        r2d_geti_or(a, "ue8m0", 0) != 0)
        return R2D_NO(RAD_E_UNSUPPORTED);
    const int e = gated_quant_fp8_launch(r2d_addr(gu), y ? r2d_addr(y) : 0, r2d_addr(q),
                                         r2d_addr(sc), (int)M, (int)K, mode, (int)gp, (int)yp,
                                         (int)qp, (int)sp, stream, rot, q->dtype == RAD_I8, wide,
                                         r2d_geti_or(a, "chain", 0) != 0 && M <= (wide ? 64 : 64 * 16));   /* decode heights */
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r2d_rad_gated_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, false);
}

/* The rotated form is a separate op for the same reason as had_quant_act_fp8 (different codes in
 * the same shape). It pairs only with a down-projection weight stored at dtype w4a8h. */
extern "C" int r2d_rad_gated_had_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true);
}

/* Its int8 twin, had_quant_act_i8g's codes: pairs only with a weight stored at dtype i8a8h. */
extern "C" int r2d_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true, true);
}

/* Elements between consecutive `width`-wide rows, as r2d_gdn.cpp's gn_row_pitch: a
 * [.., heads, width] operand steps by the stride of the second-to-last axis; a flattened one is
 * contiguous and steps by `width`. This reads a column view of an interleaved projection (a gated
 * attention's gate). */
static long long tq_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r2d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    /* Rows must also be uniformly spaced: a [T, n_head, head_dim] column view flattens to
     * T * n_head rows only if T's stride is n_head of them, which fails if an outer axis was also
     * sliced. Refuse otherwise; a wrong pitch would read the next head's gate. */
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

/* Two-operand form of gated_quant_fp8 for gated attention: `x` is the attention output and the
 * gate a column view of the [q|gate] projection. The gate offset comes from the view, so there is
 * no `gate_offset` parameter. */
static int rad_gate_quant(const RadArgs* a, RadStream stream, bool rot) {
    const RadTensor* g  = r2d_opt(a, TQ_G);
    const RadTensor* x  = r2d_opt(a, TQ_X);
    const RadTensor* q  = r2d_opt(a, TQ_Q);
    const RadTensor* sc = r2d_opt(a, TQ_S);
    const RadTensor* y  = r2d_opt(a, TQ_Y);
    if (!g || !x || !q || !sc) return R2D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    if (rot && q->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    /* M is numel(x) / n. The `M` parameter is the band's declared maximum, not this issue's, and
     * shape[0] counts tokens while a row here is a (token, head) pair. */
    const long long K = r2d_geti_or(a, "n", 0);
    /* 128, or IQ8R's 256 for the rotated form. */
    const long long g0 = r2d_quant_act_fp8_group();
    const long long grp = r2d_geti_or(a, "group", g0);
    const bool wide = rot && grp == R2D_I8_GROUP_WIDE;
    if (grp != g0 && !wide) return R2D_NO(RAD_E_SHAPE);
    if (K <= 0 || r2d_numel(x) % K) return R2D_NO(RAD_E_SHAPE);
    const long long M = r2d_numel(x) / K;
    if (M <= 0) return R2D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (r2d_numel(g) < M * K) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(q) < M * K || r2d_numel(sc) < M * nkb) return R2D_NO(RAD_E_SHAPE);
    if (y && r2d_numel(y) < M * K) return R2D_NO(RAD_E_SHAPE);
    const long long gp = tq_pitch(g, K), xp = tq_pitch(x, K);
    const long long qp = tq_pitch(q, K), sp = tq_pitch(sc, nkb);
    const long long yp = y ? tq_pitch(y, K) : 0;
    if (gp < 0 || xp < 0 || qp < 0 || sp < 0 || yp < 0) return R2D_NO(RAD_E_STRIDE);
    const int mode = act_mode(a, 1);                 /* sigmoid: gated attention */
    if (mode != 0 && mode != 1) return R2D_NO(RAD_E_UNSUPPORTED);   /* no gelu_tanh arm here */
    const int e = gate_quant_fp8_emit(r2d_addr(g), r2d_addr(x), y ? r2d_addr(y) : 0,
                                      r2d_addr(q), r2d_addr(sc), (int)M, (int)K, mode,
                                      (int)gp, (int)xp, (int)yp, (int)qp, (int)sp, stream,
                                      q->dtype == RAD_I8, rot, wide,
                                      r2d_geti_or(a, "chain", 0) != 0 && M <= 64 * 32);   /* decode heights */
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r2d_rad_gate_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gate_quant(a, stream, false);
}

/* gate_quant_fp8 at had_quant_act_i8g's codes, for an out projection stored rotated (i8a8h). */
extern "C" int r2d_rad_gate_had_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_gate_quant(a, stream, true);
}



// Clamped SwiGLU (silu(min(gate, limit)) * clamp(up, -limit, limit)) -> bf16 round -> FWHT128 -> i8
template <class CH = R2dUnchained>
__global__ __launch_bounds__(1024) void swiglu_clamped_had_quant_i8g_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, uint32_t n, uint32_t nkb, float limit,
    uint32_t gu_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;

    for (uint32_t kb = wave; kb < nkb; kb += blockDim.x / kWave) {
        float v[1][4];
        uint32_t c0[1];
        c0[0] = kb * kGroup + lane * 4u;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[0][j] = 0.0f;
        if (c0[0] < n) {
            const uint2 gv2 = *(const uint2*)(gr + c0[0]);
            const uint2 uv2 = *(const uint2*)(gr + n + c0[0]);
            const uint16_t gb[4] = { (uint16_t)(gv2.x & 0xffffu), (uint16_t)(gv2.x >> 16),
                                     (uint16_t)(gv2.y & 0xffffu), (uint16_t)(gv2.y >> 16) };
            const uint16_t ub[4] = { (uint16_t)(uv2.x & 0xffffu), (uint16_t)(uv2.x >> 16),
                                     (uint16_t)(uv2.y & 0xffffu), (uint16_t)(uv2.y >> 16) };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = fminf(bf2f(gb[j]), limit);
                const float u = fmaxf(-limit, fminf(bf2f(ub[j]), limit));
                const float a = g / (1.0f + expf(-g));
                const uint16_t h = f2bf(a * u);
                if (yr) yr[c0[0] + j] = h;
                v[0][j] = bf2f(h);
            }
        }
        r2d_fwht_wave<(int)kGroup>(v[0], (int)lane);
        quant_groups<true, 1>(v, s, qr, (size_t)row * s_ld + kb, c0, n, lane);
    }
    if constexpr (CH::on) r2d_chain_done();
}

extern "C" int r2d_rad_swiglu_clamped_had_quant_i8g(const RadArgs* a, RadStream stream) {
    const RadTensor* gu = r2d_opt(a, GQ_GU);
    const RadTensor* q  = r2d_opt(a, GQ_Q);
    const RadTensor* sc = r2d_opt(a, GQ_S);
    const RadTensor* y  = r2d_opt(a, GQ_Y);
    if (!gu || !q || !sc) return R2D_NO(RAD_E_INVAL);
    if (gu->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (y && y->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (gu->rank != 2 || q->rank != 2 || sc->rank != 2) return R2D_NO(RAD_E_SHAPE);
    const long long M = gu->shape[0], K = q->shape[1];
    const long long grp = r2d_geti_or(a, "group", 128);
    if (M <= 0 || K <= 0 || grp != 128 || (K % 128) != 0) return R2D_NO(RAD_E_SHAPE);
    const long long nkb = K / 128;
    if (gu->shape[1] != 2 * K || q->shape[0] != M || sc->shape[0] != M || sc->shape[1] != nkb)
        return R2D_NO(RAD_E_SHAPE);
    if (y && (y->rank != 2 || y->shape[0] != M || y->shape[1] != K)) return R2D_NO(RAD_E_SHAPE);
    const long long gp = r2d_row_pitch(gu), qp = r2d_row_pitch(q), sp = r2d_row_pitch(sc);
    const long long yp = y ? r2d_row_pitch(y) : 0;
    if (gp < 2 * K || qp < K || sp < nkb || (y && yp < K)) return R2D_NO(RAD_E_STRIDE);
    if (gp > UINT32_MAX || qp > UINT32_MAX || sp > UINT32_MAX || yp > UINT32_MAX ||
        K > UINT32_MAX || nkb > UINT32_MAX)
        return R2D_NO(RAD_E_SHAPE);
    if (((uintptr_t)r2d_addr(gu) & 7u) != 0 || (gp % 4) != 0 ||
        ((uintptr_t)r2d_addr(q) & 3u) != 0 || (qp % 4) != 0)
        return R2D_NO(RAD_E_ALIGN);
    const double limit_d = r2d_getf(a, "limit", 10.0);
    if (!std::isfinite(limit_d) || limit_d <= 0.0) return R2D_NO(RAD_E_INVAL);
    const float limit = (float)limit_d;
    const int thr = min((int)r2d_act_threads((int)M, (int)K), (int)(nkb * kWave));
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (chain) {
        return R2D_EMIT(stream, swiglu_clamped_had_quant_i8g_kernel<r4dchain>,
                        dim3((uint32_t)M), dim3((uint32_t)thr), 0,
                        (const uint16_t*)r2d_addr(gu), (uint16_t*)(y ? r2d_addr(y) : 0),
                        (uint8_t*)r2d_addr(q), (float*)r2d_addr(sc),
                        (uint32_t)K, (uint32_t)nkb, limit,
                        (uint32_t)gp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp);
    }
    return R2D_EMIT(stream, swiglu_clamped_had_quant_i8g_kernel<R2dUnchained>,
                    dim3((uint32_t)M), dim3((uint32_t)thr), 0,
                    (const uint16_t*)r2d_addr(gu), (uint16_t*)(y ? r2d_addr(y) : 0),
                    (uint8_t*)r2d_addr(q), (float*)r2d_addr(sc),
                    (uint32_t)K, (uint32_t)nkb, limit,
                    (uint32_t)gp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp);
}
