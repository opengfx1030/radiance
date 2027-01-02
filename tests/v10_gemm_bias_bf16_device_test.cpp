/* v10_gemm_bias_bf16_device_test.cpp -- live gfx900 parity & guard test for v10_gemm_bias_bf16. */
#include "rad_types.h"
#include "rad_plugin.h"

#include <hip/hip_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using OpFn = int (*)(const RadArgs*, RadStream);

int g_pass = 0;
int g_fail = 0;

void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

uint16_t h_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float h_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float rand_f(uint32_t& s, float amp) {
    s = s * 1664525u + 1013904223u;
    const float u = (float)((s >> 8) & 0x00ffffffu) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * amp;
}

uint16_t ref_epilogue(float acc, bool has_bias, float bv, int act, bool has_res, float rv) {
    float v = has_bias ? (acc + bv) : acc;
    uint16_t h = h_f32_to_bf16(v);
    if (act != 0) {
        v = h_bf16_to_f32(h);
        if (act == 1)      v = 0.5f * v * (1.0f + std::erff(v * 0.70710678118654752f));
        else if (act == 2) v = 0.5f * v * (1.0f + std::tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        else if (act == 3) v = (v < 0.0f) ? (0.2f * v) : v;
        else if (act == 4) { const float sp = (v > 20.0f) ? v : std::log1pf(std::expf(v)); v = v * std::tanhf(sp); }
        else if (act == 5) v = 1.0f / (1.0f + std::expf(-v));
        else if (act == 6) v = (v < 0.0f) ? (0.01f * v) : v;
        h = h_f32_to_bf16(v);
    }
    if (has_res) h = h_f32_to_bf16(rv + h_bf16_to_f32(h));
    return h;
}

void test_case(OpFn fn, const char* name, int64_t M, int64_t N, int64_t K,
               int act_id, const char* act_str, bool has_bias, bool bias_f32,
               bool has_res, bool alias_res_y, int64_t pad_ld, uint32_t seed,
               float bias_offset = 0.0f, bool unalign_ptr = false) {
    const int64_t a_ld = K + pad_ld;
    const int64_t b_ld = K + pad_ld;
    const int64_t y_ld = N + pad_ld;
    const int64_t r_ld = alias_res_y ? y_ld : (N + pad_ld);
    const uint16_t kCanary = 0xbeefu;

    std::vector<uint16_t> hA((size_t)(M * a_ld), 0), hB((size_t)(N * b_ld), 0);
    std::vector<uint16_t> hBiasBf((size_t)N, 0), hRes((size_t)(M * r_ld), kCanary);
    std::vector<float>    hBiasF32((size_t)N, 0.0f);
    std::vector<uint16_t> hYInit((size_t)(M * y_ld), kCanary);

    for (int64_t m = 0; m < M; ++m)
        for (int64_t k = 0; k < K; ++k)
            hA[(size_t)(m * a_ld + k)] = h_f32_to_bf16(rand_f(seed, 0.5f));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            hB[(size_t)(n * b_ld + k)] = h_f32_to_bf16(rand_f(seed, 0.5f));
    for (int64_t n = 0; n < N; ++n) {
        const float bv = rand_f(seed, 1.0f) + bias_offset;
        hBiasF32[(size_t)n] = bv;
        hBiasBf[(size_t)n] = h_f32_to_bf16(bv);
    }
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
            hRes[(size_t)(m * r_ld + n)] = h_f32_to_bf16(rand_f(seed, 1.0f));

    void *dA = nullptr, *dB = nullptr, *dBias = nullptr, *dRes = nullptr, *dY = nullptr;
    const size_t ptr_off = unalign_ptr ? 2u : 0u; /* 2B-aligned, NOT 16B-aligned */
    check_hip(hipMalloc(&dA, hA.size() * 2 + 16), "mA");
    check_hip(hipMalloc(&dB, hB.size() * 2 + 16), "mB");
    check_hip(hipMalloc(&dY, (size_t)(M * y_ld) * 2), "mY");
    uint8_t* dA_use = static_cast<uint8_t*>(dA) + ptr_off;
    uint8_t* dB_use = static_cast<uint8_t*>(dB) + ptr_off;
    check_hip(hipMemcpy(dA_use, hA.data(), hA.size() * 2, hipMemcpyHostToDevice), "cA");
    check_hip(hipMemcpy(dB_use, hB.data(), hB.size() * 2, hipMemcpyHostToDevice), "cB");
    check_hip(hipMemcpy(dY, hYInit.data(), hYInit.size() * 2, hipMemcpyHostToDevice), "cY0");
    if (has_bias) {
        const size_t bsz = (size_t)N * (bias_f32 ? 4u : 2u);
        check_hip(hipMalloc(&dBias, bsz), "mBias");
        check_hip(hipMemcpy(dBias, bias_f32 ? (const void*)hBiasF32.data() : (const void*)hBiasBf.data(),
                            bsz, hipMemcpyHostToDevice), "cBias");
    }
    if (has_res) {
        if (alias_res_y) {
            dRes = dY;
            check_hip(hipMemcpy(dY, hRes.data(), hRes.size() * 2, hipMemcpyHostToDevice), "cResY");
        } else {
            check_hip(hipMalloc(&dRes, hRes.size() * 2), "mRes");
            check_hip(hipMemcpy(dRes, hRes.data(), hRes.size() * 2, hipMemcpyHostToDevice), "cRes");
        }
    }

    RadTensor t[5] = {};
    t[0] = { dA_use, RAD_BF16, 2, {M, K}, {a_ld, 1} };
    t[1] = { dB_use, RAD_BF16, 2, {N, K}, {b_ld, 1} };
    if (has_bias) t[2] = { dBias, bias_f32 ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16, 1, {N}, {1} };
    if (has_res)  t[3] = { dRes,  RAD_BF16, 2, {M, N}, {r_ld, 1} };
    t[4] = { dY, RAD_BF16, 2, {M, N}, {y_ld, 1} };

    RadParam ps[5] = {
        RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
        RAD_STR("dtype", "bf16"), RAD_STR("act", act_str)
    };
    RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
    const int rc = fn(&args, nullptr);
    check_hip(hipDeviceSynchronize(), "sync");

    std::vector<uint16_t> hY((size_t)(M * y_ld));
    check_hip(hipMemcpy(hY.data(), dY, hY.size() * 2, hipMemcpyDeviceToHost), "cY");
    check_hip(hipFree(dA), "fA"); check_hip(hipFree(dB), "fB"); check_hip(hipFree(dY), "fY");
    if (dBias) check_hip(hipFree(dBias), "fBias");
    if (has_res && !alias_res_y && dRes) check_hip(hipFree(dRes), "fRes");

    double err2 = 0.0, ref2 = 0.0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                acc = acc + h_bf16_to_f32(hA[(size_t)(m * a_ld + k)]) * h_bf16_to_f32(hB[(size_t)(n * b_ld + k)]);
            const float bv = bias_f32 ? hBiasF32[(size_t)n] : h_bf16_to_f32(hBiasBf[(size_t)n]);
            const float rv = h_bf16_to_f32(hRes[(size_t)(m * r_ld + n)]);
            const float ref = h_bf16_to_f32(ref_epilogue(acc, has_bias, bv, act_id, has_res, rv));
            const float got = h_bf16_to_f32(hY[(size_t)(m * y_ld + n)]);
            const double d = (double)got - (double)ref;
            err2 += d * d; ref2 += (double)ref * (double)ref;
        }
    }
    int oob_bad = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = N; n < y_ld; ++n)
            if (hY[(size_t)(m * y_ld + n)] != kCanary) ++oob_bad;
    const double rel_l2 = std::sqrt(err2 / (ref2 + 1e-12));
    if (rc == RAD_OK && rel_l2 < 1e-3 && oob_bad == 0) {
        std::printf("PASS [%s] rel_l2=%.3e\n", name, rel_l2); ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL [%s]: rc=%d rel_l2=%.3e oob=%d\n", name, rc, rel_l2, oob_bad); ++g_fail;
    }
}

void test_guards(OpFn fn) {
    void* dDum = nullptr;
    check_hip(hipMalloc(&dDum, 4096), "dum");

    auto check = [&](const char* nm, int expect, RadTensor t[5], const char* act_str, int64_t M, int64_t N, int64_t K) {
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_STR("dtype", "bf16"), RAD_STR("act", act_str)
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        const int rc = fn(&args, nullptr);
        if (rc == expect) { std::printf("PASS [%s]\n", nm); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [%s]: got=%d expect=%d\n", nm, rc, expect); ++g_fail; }
    };

    RadTensor base[5] = {};
    base[0] = { dDum, RAD_BF16, 2, {4, 32}, {32, 1} };
    base[1] = { dDum, RAD_BF16, 2, {16, 32}, {32, 1} };
    base[2] = { dDum, RAD_BF16, 1, {16}, {1} };
    base[3] = { dDum, RAD_BF16, 2, {4, 16}, {16, 1} };
    base[4] = { dDum, RAD_BF16, 2, {4, 16}, {16, 1} };

    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[0].shape[0] = 65535LL * 64LL + 1LL; t[4].shape[0] = t[0].shape[0]; t[3].shape[0] = t[0].shape[0];
      check("guard_m_gt_max", RAD_E_SHAPE, t, "none", t[0].shape[0], 16, 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[0].stride[0] = 16;
      check("guard_overlap_pitch", RAD_E_STRIDE, t, "none", 4, 16, 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[0] = { dDum, RAD_BF16, 1, {128}, {2} };
      check("guard_rank1_stride2", RAD_E_STRIDE, t, "none", 4, 16, 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t);
      check("guard_bad_act", RAD_E_INVAL, t, "swish_bogus", 4, 16, 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[2].dtype = RAD_I8;
      check("guard_bad_bias_dt", RAD_E_DTYPE, t, "none", 4, 16, 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[2].stride[0] = 2;
      check("guard_noncontig_bias", RAD_E_STRIDE, t, "none", 4, 16, 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[2].shape[0] = 8;
      check("guard_bias_wrong_n", RAD_E_SHAPE, t, "none", 4, 16, 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[1].shape[0] = 65535LL * 64LL + 1LL;
      check("guard_n_gt_max", RAD_E_SHAPE, t, "none", 4, t[1].shape[0], 32); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t);
      check("guard_k_overflow", RAD_E_SHAPE, t, "none", 4, 16, 0x7fffffffLL); }
    { RadTensor t[5]; std::memcpy(t, base, sizeof t); t[0].data = static_cast<uint8_t*>(dDum) + 1;
      check("guard_a_odd_align", RAD_E_ALIGN, t, "none", 4, 16, 32); }

    check_hip(hipFree(dDum), "fdum");
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <libv10.so>\n", argv[0]); return 2; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) { std::printf("SKIP: no HIP device\n"); return 77; }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess ||
        std::string(prop.gcnArchName).find("gfx900") == std::string::npos) {
        std::printf("SKIP: device 0 is '%s', need gfx900\n", prop.gcnArchName);
        return 77;
    }
    check_hip(hipSetDevice(0), "setDevice");

    void* h = dlopen(argv[1], RTLD_NOW);
    if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    OpFn fn = (OpFn)dlsym(h, "v10_rad_gemm_bias_bf16");
    if (!fn) { std::fprintf(stderr, "dlsym failed\n"); return 1; }

    /* All 7 activations + bias dtypes + residual & in-place aliasing + edge shapes */
    test_case(fn, "none_bf16bias_m1_n1_k13",        1,    1,   13, 0, "none",      true,  false, false, false, 0, 101);
    test_case(fn, "none_nobias_res_m7_n37_k29",     7,   37,   29, 0, "none",      false, false, true,  false, 3, 102);
    test_case(fn, "gelu_f32bias_m16_n96_k64",      16,   96,   64, 1, "gelu",      true,  true,  false, false, 0, 103);
    test_case(fn, "gelu_tanh_bf16bias_m65_n131",   65,  131,   72, 2, "gelu_tanh", true,  false, false, false, 0, 104);
    test_case(fn, "lrelu_res_alias_m32_n80_k64",   32,   80,   64, 3, "lrelu",     true,  false, true,  true,  0, 105);
    test_case(fn, "mish_bf16bias_m12_n64_k48",     12,   64,   48, 4, "mish",      true,  false, false, false, 0, 106);
    test_case(fn, "sigmoid_f32bias_res_m19_n73",   19,   73,   55, 5, "sigmoid",   true,  true,  true,  false, 5, 107);
    test_case(fn, "lrelu001_bf16bias_m9_n45_k33",   9,   45,   33, 6, "lrelu001",  true,  false, false, false, 0, 108);
    /* Tiled128 path (M > 64 && N > 1024) matching exact Qwen3.5 ViT shapes */
    test_case(fn, "mish_large_cutoff_gt20",        16,   64,   32, 4, "mish",      true,  true,  false, false, 0, 111, 25.0f, false);
    test_case(fn, "vit_qkv_tiled128_m129_n1152",  129, 1152,   64, 0, "none",      true,  false, false, false, 0, 109);
    test_case(fn, "vit_mlp_gelu_tanh_m128_n1088", 128, 1088,   64, 2, "gelu_tanh", true,  false, true,  true,  0, 110);
    /* Exercise tiled128<false> (unaligned base ptr + padded a_ld/b_ld/y_ld + odd K + f32 bias) */
    test_case(fn, "tiled128_unalign_k37_f32bias", 129, 1089,   37, 1, "gelu",      true,  true,  true,  false, 3, 112, 0.0f,  true);

    test_guards(fn);

    std::printf("v10_gemm_bias_bf16_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
