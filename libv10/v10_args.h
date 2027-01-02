/* v10_args.h -- pure host+device argument, stride, and dtype helpers for libv10.
 *
 * Includes no HIP headers, so host declaration units (v10_rows.cpp, v10_shapes.cpp) compile
 * cleanly without ROCm.
 */
#ifndef V10_ARGS_H
#define V10_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline int v10_geti(const RadArgs* a, const char* k, long long* out) {
    return rad_args_geti(a, k, out);
}

static inline long long v10_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* v10_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

static inline double v10_getf(const RadArgs* a, const char* k, double dflt) {
    if (!a || !k) return dflt;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, k) != 0) continue;
        if (a->p[i].kind == RAD_P_F64) return a->p[i].dval;
        if (a->p[i].kind == RAD_P_INT) return (double)a->p[i].ival;
        if (a->p[i].kind == RAD_P_STR && a->p[i].sval && a->p[i].sval[0]) {
            char* end = nullptr;
            const double v = std::strtod(a->p[i].sval, &end);
            return (end && end != a->p[i].sval) ? v : dflt;
        }
        return dflt;
    }
    return dflt;
}

static inline long long v10_pgeti_or(const RadParam* p, int n_p, const char* k, long long dflt) {
    return rad_param_geti(p, n_p, k, dflt);
}

static inline const char* v10_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

static inline const RadTensor* v10_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }
static inline bool v10_has(const RadTensor* t) { return t && t->data; }
static inline const void* v10_p(const RadTensor* t) { return t ? t->data : nullptr; }
static inline void* v10_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long long v10_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}
static inline long long v10_stride(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->stride[i];
}
static inline long long v10_numel(const RadTensor* t) { return rad_tensor_numel(t); }
static inline int v10_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

static inline int v10_rows_of(const RadTensor* t, long long* M, long long* K) {
    if (!t || t->rank < 1) return RAD_E_SHAPE;
    *K = t->shape[t->rank - 1];
    *M = 1;
    for (uint32_t i = 0; i + 1 < t->rank; ++i) *M *= t->shape[i];
    return (*M >= 1 && *K >= 1) ? RAD_OK : RAD_E_SHAPE;
}

static inline long long v10_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

static inline long long v10_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? v10_row_pitch(t) : -1;
}

static inline bool v10_head_rows(const RadTensor* t, long long head_dim, long long* n_tok,
                                 long long* n_head, long long* ld) {
    long long width = 1;
    for (uint32_t i = 1; i < t->rank; ++i) width *= t->shape[i];
    if (t->rank < 2 || width % head_dim) return false;
    *n_head = width / head_dim;
    *ld = v10_rows_pitch(t, width, n_tok);
    return *ld >= 0;
}

static inline int v10_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

static inline int v10_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_V10_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}
/* Opt-in 2x-rate packed FP16 prefill (v_pk_fma_f16, ~22.4 TFLOPS peak on MI25) for plain/IQ8R
 * int8 tiled GEMMs (v10_gemm_i8a8 / v10_gemm_i8a8_g256, ~1.9x faster than Phase 1). Default 0
 * uses bit-exact int32 accumulation (v_mad_i32_i16 / v_pk_mad_i16). */
static inline int v10_fast_fp16_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_V10_FAST_FP16"); on = (e && *e && *e != '0'); }
    return on;
}
static inline int v10_refused(int code, const char* file, int line) {
    if (v10_trace_on()) std::fprintf(stderr, "[v10] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define V10_NO(code) v10_refused((code), __FILE__, __LINE__)

static inline int v10_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
static inline int v10_is_f16(const RadTensor* t)  { return t && t->dtype == RAD_F16; }
static inline int v10_is_f32(const RadTensor* t)  { return t && t->dtype == RAD_F32; }
static inline int v10_is_i32(const RadTensor* t)  { return t && t->dtype == RAD_I32; }
static inline int v10_is_i8(const RadTensor* t)   { return t && t->dtype == RAD_I8; }
static inline int v10_is_u8(const RadTensor* t)   { return t && t->dtype == RAD_U8; }

enum {
    V10_WAVE = 64,
    V10_ACT_GROUP = 128,
    V10_KV_BLOCK = 16,
    V10_GEMM_Q_NOPERAND = 7
};

#endif /* V10_ARGS_H */
