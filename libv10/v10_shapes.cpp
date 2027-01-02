/* v10_shapes.cpp -- operand shape/fill descriptors for libv10 (pure host C++). */

#include "v10_args.h"
#include "v10_plugin.h"

#include <cstdint>
#include <cstring>

namespace {

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_none() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define V10_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return rad_param_getdim(p, n_p, k, dflt);
}

const char* gs(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

uint32_t act_dt(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "dtype");
    const uint32_t dt = rad_dtype_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

} /* namespace */

extern "C" {

int v10_shape_gemm_w4a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_UNSUPPORTED;
    const char* d = gs(p, n_p, "dtype");
    if (!d || std::strcmp(d, "w4a8") != 0) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / 128;
    RadOpdDesc list[V10_GEMM_Q_NOPERAND];
    list[0] = opd((uint32_t)RAD_I8, M, K);
    RadOpdDesc as = opd((uint32_t)RAD_F32, M, 1);
    as.fill = RAD_FILL_SIGMOID;
    list[1] = as;
    list[2] = opd((uint32_t)RAD_I4, N, K);
    list[3] = opd((uint32_t)RAD_F16, N, kb);
    list[4] = opd((uint32_t)RAD_BF16, M, N);
    list[5] = opd_none();
    list[6] = opd_none();
    return pick(out, operand, list, V10_GEMM_Q_NOPERAND);
}

int v10_shape_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };
    V10_PICK(list);
}

int v10_shape_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0), ne = gi(p, n_p, "n_embd", 0);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, ne), opd(D, nv, ne), opd((uint32_t)RAD_F32, M, nv) };
    V10_PICK(list);
}

int v10_shape_attn_dense(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    if (M <= 0 || hd < 2 || hd > 512 || gqa <= 0) return RAD_E_UNSUPPORTED;
    if (gi(p, n_p, "cu_div", 1) != 1) return RAD_E_UNSUPPORTED;
    const int64_t msl = gi(p, n_p, "max_seqlen", 0);
    const int64_t S   = (msl > 0 && M > msl) ? ((M + msl - 1) / msl) : 1;
    if (S > 65535) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    RadOpdDesc cu = opd((uint32_t)RAD_I32, S + 1);
    cu.fill  = RAD_FILL_INDEX;
    cu.flags = (uint32_t)RAD_OPD_F_IDX_CU;
    const RadOpdDesc list[] = {
        opd(D, M, gqa, hd),
        opd(D, M, 1, hd),
        opd(D, M, 1, hd),
        cu,
        opd(D, M, gqa, hd),
    };
    V10_PICK(list);
}

} /* extern "C" */
