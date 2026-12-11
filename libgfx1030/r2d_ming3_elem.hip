// r2d_ming3_elem.hip -- Ming-3.0-tts elementwise ops ported from libr4d/r4d_ds41_elem.hip:
//   token_map        mapped[m] = table[ids[m]]
//   ds41_rope_rows   rotary from a rope_table plane over a head window
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_plugin.h"

#include <climits>
#include <cstdint>
#include <cstring>

namespace {

#define R2D_CH_EMIT(chain, ...)                                                                    \
    ((chain) ? [&] { using CH = r4dchain; return R2D_EMIT(__VA_ARGS__); }()                        \
             : [&] { using CH = R2dUnchained; return R2D_EMIT(__VA_ARGS__); }())

bool ming3_chain(const RadArgs* a, long rows) {
    return r2d_geti_or(a, "chain", 0) != 0 && rows <= 64;
}

// rad_f32_to_bf16 (abi/rad_plugin.h): round to nearest even, a NaN quieted rather than rounded.
__device__ __forceinline__ uint16_t ds_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ds_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

bool lin_step(const RadTensor& t, long* step) {
    if (!t.data || t.rank == 0) return false;
    if (rad_tensor_is_contiguous(&t)) { *step = 1; return true; }
    int nd = 0, d = 0;
    for (uint32_t i = 0; i < t.rank; ++i)
        if (t.shape[i] != 1) { ++nd; d = (int)i; }
    if (nd != 1) return false;
    *step = (long)t.stride[d];
    return true;
}

bool mat(const RadTensor& t, uint32_t dt, long rows, long cols) {
    return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols &&
           t.stride[1] == 1 && t.stride[0] >= cols;
}

unsigned grid_rows(long rows) { return (unsigned)(rows < 65535 ? rows : 65535); }

/* ==================================================================== token_map */

template <class CH>
__global__ __launch_bounds__(256) void token_map_kernel(const int32_t* ids, long is,
                                                        const int32_t* tab, long ts, int32_t* y,
                                                        long ys, long M, long nv) {
    if (CH::on) r2d_chain_wait_vec();
    for (long m = (long)blockIdx.x * 256 + threadIdx.x; m < M; m += (long)gridDim.x * 256) {
        const long id = ids[m * is];
        y[m * ys] = id < 0 || id >= nv ? -1 : tab[id * ts];
    }
    if (CH::on) r2d_chain_done();
}

/* ==================================================================== rope_rows */

#define DS_ROPE_ROWS_PARAMS                                                                        \
    uint16_t* x, long xp, const float* cs, long cp, long cst, const int32_t* pos, long ps, long M, \
    long tab_rows, int hd, int half, int off, int pairs, int gptj, float sign
__device__ __forceinline__ void rope_rows_run(DS_ROPE_ROWS_PARAMS) {
    const int q = blockIdx.x * 256 + threadIdx.x;
    if (q >= pairs) return;
    const int hh = q / half, i = q - hh * half;
    const long ia = (long)hh * hd + off + (gptj ? 2 * i : i), ib = gptj ? ia + 1 : ia + half;
    for (long m = blockIdx.y; m < M; m += gridDim.y) {
        const long p = pos[m * ps];
        if (p < 0 || p >= tab_rows) continue;
        const float c = cs[p * cp + (long)i * cst], s = sign * cs[p * cp + (long)(half + i) * cst];
        uint16_t* row = x + m * xp;
        const float va = ds_bf(row[ia]), vb = ds_bf(row[ib]);
        row[ia] = ds_bf16(va * c - vb * s);
        row[ib] = ds_bf16(va * s + vb * c);
    }
}
template <class CH>
__global__ __launch_bounds__(256) void rope_rows_kernel(DS_ROPE_ROWS_PARAMS) {
    if (CH::on) r2d_chain_wait_vec();
    rope_rows_run(x, xp, cs, cp, cst, pos, ps, M, tab_rows, hd, half, off, pairs, gptj, sign);
    if (CH::on) r2d_chain_done();
}
#undef DS_ROPE_ROWS_PARAMS

}  // namespace

extern "C" int r2d_rad_token_map(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &tab = a->t[1], &y = a->t[2];
    const long nv = (long)r2d_geti_or(a, "n_vocab", 0);
    const long M = (long)rad_tensor_numel(&x);
    if (nv < 1 || rad_tensor_numel(&tab) != nv || M < 1 || rad_tensor_numel(&y) != M)
        return R2D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_I32 || tab.dtype != RAD_I32 || y.dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    long is, ts, ys;
    if (!lin_step(x, &is) || !lin_step(tab, &ts) || !lin_step(y, &ys)) return R2D_NO(RAD_E_SHAPE);
    const long blocks = (M + 255) / 256;
    return R2D_CH_EMIT(ming3_chain(a, M), stream, token_map_kernel<CH>,
                       dim3((unsigned)(blocks < 65535 ? blocks : 65535)), dim3(256), 0,
                       (const int32_t*)x.data, is, (const int32_t*)tab.data, ts, (int32_t*)y.data,
                       ys, M, nv);
}

extern "C" int r2d_rad_ds41_rope_rows(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &cs = a->t[1], &pos = a->t[2];
    const long nh = (long)r2d_geti_or(a, "n_head", 0), hd = (long)r2d_geti_or(a, "head_dim", 0);
    const long rot = (long)r2d_geti_or(a, "rot", 0), off = (long)r2d_geti_or(a, "off", -1);
    const long inv = (long)r2d_geti_or(a, "inverse", -1);
    const char* mode = r2d_gets(a, "mode");
    if (!mode) return R2D_NO(RAD_E_UNSUPPORTED);
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return R2D_NO(RAD_E_UNSUPPORTED);
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd ||
        (inv != 0 && inv != 1) || nh * hd > INT_MAX)
        return R2D_NO(RAD_E_SHAPE);
    if (x.dtype != RAD_BF16 || cs.dtype != RAD_F32 || pos.dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    if (x.rank != 2 || x.shape[0] < 1) return R2D_NO(RAD_E_SHAPE);
    const long M = x.shape[0];
    long ps;
    if (!mat(x, RAD_BF16, M, nh * hd) || cs.rank != 2 || cs.shape[1] != rot ||
        rad_tensor_numel(&pos) != M || !lin_step(pos, &ps))
        return R2D_NO(RAD_E_SHAPE);
    const long half = rot / 2, pairs = nh * half;
    return R2D_CH_EMIT(ming3_chain(a, M), stream, rope_rows_kernel<CH>,
                       dim3((unsigned)((pairs + 255) / 256), grid_rows(M)), dim3(256), 0,
                       (uint16_t*)x.data, (long)x.stride[0], (const float*)cs.data,
                       (long)cs.stride[0], (long)cs.stride[1], (const int32_t*)pos.data, ps, M,
                       (long)cs.shape[0], (int)hd, (int)half, (int)off, (int)pairs, gptj ? 1 : 0,
                       inv ? -1.0f : 1.0f);
}
