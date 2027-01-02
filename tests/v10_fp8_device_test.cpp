/* v10_fp8_device_test.cpp -- live gfx900 (MI25) parity & guard test for libv10 FP8 ops:
 *   - quant_act_fp8     (group in {32, 128}, dtype in {bf16, f16, f32}, ue8m0 in {0, 1})
 *   - rmsnorm_quant_fp8 (bf16/f32 w, opt residual, opt out_bf16, wadd, aliasing)
 *   - gated_quant_fp8   (silu/sigmoid, opt out_bf16)
 *   - gate_quant_fp8    (sigmoid/silu, opt out_bf16, strided rank-3 gate view, x_groups guard)
 *   - gemm_nt_q         (fp8a8 & fp8a8f32, 2D 128x128 & per-row scales, M=1..600, guards)
 *
 * Skips with exit code 77 when no gfx900 device is visible.
 */
#include "rad_abi.h"
#include "rad_plugin.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

using OpFn = int (*)(const RadArgs*, RadStream);

int g_pass = 0;
int g_fail = 0;

void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_f(uint32_t& s, float scale = 2.0f) {
    const int32_t v = (int32_t)(lcg(s) >> 16) - 32768;
    return ((float)v / 32768.0f) * scale;
}

uint16_t h_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float h_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float h_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    const uint32_t ex   = ((uint32_t)b >> 3) & 0x0fu;
    const uint32_t mn   = (uint32_t)b & 0x07u;
    if (ex == 15u && mn == 7u) {
        uint32_t u = sign | 0x7fc00000u; float f; std::memcpy(&f, &u, 4); return f;
    }
    if (ex == 0u) {
        float v = (float)mn * (1.0f / 512.0f);
        uint32_t u; std::memcpy(&u, &v, 4); u |= sign; std::memcpy(&v, &u, 4); return v;
    }
    uint32_t u = sign | ((ex + 120u) << 23) | (mn << 20);
    float f; std::memcpy(&f, &u, 4); return f;
}

float h_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    uint32_t bits = 0; std::memcpy(&bits, &raw, 4);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    float sc = 1.0f; std::memcpy(&sc, &e, 4);
    return sc;
}

void ref_quant_row(const float* src, int n, int grp, bool ue8m0, uint8_t* q_out, float* s_out) {
    const int ngrp = (n + grp - 1) / grp;
    for (int g = 0; g < ngrp; ++g) {
        const int c0 = g * grp;
        const int c1 = (c0 + grp < n) ? (c0 + grp) : n;
        float amax = 0.0f;
        for (int c = c0; c < c1; ++c) {
            const float a = std::fabs(src[c]);
            if (a > amax) amax = a;
        }
        const float sc = (amax > 0.0f)
            ? (ue8m0 ? h_ue8m0_ceil(amax * (1.0f / 448.0f)) : amax * (1.0f / 448.0f))
            : 1.0f;
        s_out[g] = sc;
        const float inv = 1.0f / sc;
        for (int c = c0; c < c1; ++c) {
            float v = src[c] * inv;
            if (v >  448.0f) v =  448.0f;
            if (v < -448.0f) v = -448.0f;
            q_out[c] = rad_f32_to_fp8e4m3(v);
        }
    }
}

void test_quant_act(OpFn fn, const char* name, uint32_t in_dt, int M, int n, int grp,
                    bool ue8m0, int pad_x, bool zero_row0, uint32_t seed) {
    const int ngrp = (n + grp - 1) / grp;
    const int x_ld = n + pad_x;
    const int q_ld = n + (pad_x ? 3 : 0);
    const int s_ld = ngrp + (pad_x ? 1 : 0);
    const size_t elem_sz = (in_dt == RAD_F32) ? 4 : 2;

    std::vector<uint8_t> hx((size_t)M * x_ld * elem_sz, 0);
    std::vector<float>   hf((size_t)M * n, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < n; ++c) {
            float v = (zero_row0 && m == 0) ? 0.0f : rand_f(seed, (c % 17 == 0) ? 0.002f : 3.5f);
            if (in_dt == RAD_BF16) {
                uint16_t h = h_f32_to_bf16(v);
                std::memcpy(&hx[((size_t)m * x_ld + c) * 2], &h, 2);
                hf[(size_t)m * n + c] = h_bf16_to_f32(h);
            } else if (in_dt == RAD_F16) {
                uint16_t h = rad_f32_to_f16(v);
                std::memcpy(&hx[((size_t)m * x_ld + c) * 2], &h, 2);
                hf[(size_t)m * n + c] = rad_f16_to_f32(h);
            } else {
                std::memcpy(&hx[((size_t)m * x_ld + c) * 4], &v, 4);
                hf[(size_t)m * n + c] = v;
            }
        }
    }

    std::vector<uint8_t> q_ref((size_t)M * n, 0);
    std::vector<float>   s_ref((size_t)M * ngrp, 0.0f);
    for (int m = 0; m < M; ++m)
        ref_quant_row(&hf[(size_t)m * n], n, grp, ue8m0, &q_ref[(size_t)m * n], &s_ref[(size_t)m * ngrp]);

    void *dX = nullptr, *dQ = nullptr, *dS = nullptr;
    check_hip(hipMalloc(&dX, hx.size()), "dX");
    check_hip(hipMalloc(&dQ, (size_t)M * q_ld), "dQ");
    check_hip(hipMalloc(&dS, (size_t)M * s_ld * sizeof(float)), "dS");
    check_hip(hipMemcpy(dX, hx.data(), hx.size(), hipMemcpyHostToDevice), "H2D X");
    check_hip(hipMemset(dQ, 0, (size_t)M * q_ld), "zero Q");
    check_hip(hipMemset(dS, 0, (size_t)M * s_ld * sizeof(float)), "zero S");

    RadTensor t[3] = {};
    t[0] = { dX, in_dt,      2, {M, n},    {x_ld, 1} };
    t[1] = { dQ, RAD_F8E4M3, 2, {M, n},    {q_ld, 1} };
    t[2] = { dS, RAD_F32,    2, {M, ngrp}, {s_ld, 1} };
    const char* dts = (in_dt == RAD_BF16) ? "bf16" : (in_dt == RAD_F16 ? "f16" : "f32");
    RadParam ps[5] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
        RAD_STR("dtype", dts), RAD_INT("ue8m0", ue8m0 ? 1 : 0)
    };
    RadArgs args{}; args.t = t; args.n_t = 3; args.p = ps; args.n_p = 5;
    const int rc = fn(&args, nullptr);
    check_hip(hipDeviceSynchronize(), "sync quant");

    std::vector<uint8_t> hQ((size_t)M * q_ld, 0);
    std::vector<float>   hS((size_t)M * s_ld, 0.0f);
    check_hip(hipMemcpy(hQ.data(), dQ, hQ.size(), hipMemcpyDeviceToHost), "D2H Q");
    check_hip(hipMemcpy(hS.data(), dS, hS.size() * sizeof(float), hipMemcpyDeviceToHost), "D2H S");
    check_hip(hipFree(dX), "free dX");
    check_hip(hipFree(dQ), "free dQ");
    check_hip(hipFree(dS), "free dS");

    int q_bad = 0, s_bad = 0;
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < ngrp; ++g) {
            const float got = hS[(size_t)m * s_ld + g];
            const float ref = s_ref[(size_t)m * ngrp + g];
            if (std::fabs(got - ref) > 1e-6f * (std::fabs(ref) + 1e-6f)) ++s_bad;
        }
        for (int c = 0; c < n; ++c) {
            if (hQ[(size_t)m * q_ld + c] != q_ref[(size_t)m * n + c]) ++q_bad;
        }
    }
    if (rc == RAD_OK && q_bad == 0 && s_bad == 0) {
        std::printf("PASS [%s]\n", name); ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL [%s]: rc=%d q_bad=%d s_bad=%d\n", name, rc, q_bad, s_bad);
        ++g_fail;
    }
}

void test_rmsnorm_quant(OpFn fn, const char* name, int M, int n, bool has_res, bool wf32,
                        bool has_ob, bool alias_ob, float wadd, uint32_t seed) {
    const int ngrp = (n + 127) / 128;
    const float eps = 1e-6f;
    std::vector<uint16_t> hx((size_t)M * n), hr((size_t)M * n), hwb(n);
    std::vector<float> hwf(n);
    for (int i = 0; i < M * n; ++i) {
        hx[i] = h_f32_to_bf16(rand_f(seed, 2.0f));
        hr[i] = h_f32_to_bf16(rand_f(seed, 2.0f));
    }
    for (int i = 0; i < n; ++i) {
        const float wv = rand_f(seed, 1.5f);
        hwf[i] = wv;
        hwb[i] = h_f32_to_bf16(wv);
    }

    std::vector<uint16_t> r_ref = hr;
    std::vector<uint16_t> ob_ref((size_t)M * n, 0);
    std::vector<uint8_t>  q_ref((size_t)M * n, 0);
    std::vector<float>    s_ref((size_t)M * ngrp, 0.0f);
    for (int m = 0; m < M; ++m) {
        float ss = 0.0f;
        for (int c = 0; c < n; ++c) {
            float t = h_bf16_to_f32(hx[(size_t)m * n + c]);
            if (has_res) {
                uint16_t rh = h_f32_to_bf16(t + h_bf16_to_f32(r_ref[(size_t)m * n + c]));
                r_ref[(size_t)m * n + c] = rh;
                t = h_bf16_to_f32(rh);
            }
            ss += t * t;
        }
        const float rs = 1.0f / std::sqrt(ss / (float)n + eps);
        std::vector<float> v(n);
        for (int c = 0; c < n; ++c) {
            const float s0 = h_bf16_to_f32(has_res ? r_ref[(size_t)m * n + c] : hx[(size_t)m * n + c]);
            const float w0 = wf32 ? hwf[c] : h_bf16_to_f32(hwb[c]);
            const uint16_t oh = h_f32_to_bf16(s0 * rs * (w0 + wadd));
            ob_ref[(size_t)m * n + c] = oh;
            v[c] = h_bf16_to_f32(oh);
        }
        ref_quant_row(v.data(), n, 128, false, &q_ref[(size_t)m * n], &s_ref[(size_t)m * ngrp]);
    }

    void *dX = nullptr, *dR = nullptr, *dW = nullptr, *dQ = nullptr, *dS = nullptr, *dO = nullptr;
    check_hip(hipMalloc(&dX, hx.size() * 2), "dX");
    check_hip(hipMemcpy(dX, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "H2D X");
    if (has_res) {
        check_hip(hipMalloc(&dR, hr.size() * 2), "dR");
        check_hip(hipMemcpy(dR, hr.data(), hr.size() * 2, hipMemcpyHostToDevice), "H2D R");
    }
    check_hip(hipMalloc(&dW, wf32 ? hwf.size() * 4 : hwb.size() * 2), "dW");
    check_hip(hipMemcpy(dW, wf32 ? (void*)hwf.data() : (void*)hwb.data(),
                        wf32 ? hwf.size() * 4 : hwb.size() * 2, hipMemcpyHostToDevice), "H2D W");
    check_hip(hipMalloc(&dQ, (size_t)M * n), "dQ");
    check_hip(hipMalloc(&dS, (size_t)M * ngrp * 4), "dS");
    if (has_ob && !alias_ob) check_hip(hipMalloc(&dO, (size_t)M * n * 2), "dO");

    RadTensor t[6] = {};
    t[0] = { dX, RAD_BF16, 2, {M, n}, {n, 1} };
    if (has_res) t[1] = { dR, RAD_BF16, 2, {M, n}, {n, 1} };
    t[2] = { dW, wf32 ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16, 1, {n}, {1} };
    t[3] = { dQ, RAD_F8E4M3, 2, {M, n}, {n, 1} };
    t[4] = { dS, RAD_F32, 2, {M, ngrp}, {ngrp, 1} };
    if (has_ob) t[5] = { alias_ob ? dX : dO, RAD_BF16, 2, {M, n}, {n, 1} };
    RadParam ps[6] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", eps),
        RAD_INT("group", 128), RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd)
    };
    RadArgs args{}; args.t = t; args.n_t = 6; args.p = ps; args.n_p = 6;
    const int rc = fn(&args, nullptr);
    check_hip(hipDeviceSynchronize(), "sync rms");

    std::vector<uint8_t>  hQ((size_t)M * n);
    std::vector<float>    hS((size_t)M * ngrp);
    std::vector<uint16_t> hO((size_t)M * n, 0), hR_out((size_t)M * n, 0);
    check_hip(hipMemcpy(hQ.data(), dQ, hQ.size(), hipMemcpyDeviceToHost), "D2H Q");
    check_hip(hipMemcpy(hS.data(), dS, hS.size() * 4, hipMemcpyDeviceToHost), "D2H S");
    if (has_ob) check_hip(hipMemcpy(hO.data(), alias_ob ? dX : dO, hO.size() * 2, hipMemcpyDeviceToHost), "D2H O");
    if (has_res) check_hip(hipMemcpy(hR_out.data(), dR, hR_out.size() * 2, hipMemcpyDeviceToHost), "D2H R");

    check_hip(hipFree(dX), "fX");
    if (dR) check_hip(hipFree(dR), "fR");
    check_hip(hipFree(dW), "fW");
    check_hip(hipFree(dQ), "fQ");
    check_hip(hipFree(dS), "fS");
    if (dO) check_hip(hipFree(dO), "fO");

    int bad_res = 0, bad_ob = 0;
    double q_err2 = 0.0, q_ref2 = 0.0;
    for (int i = 0; i < M * n; ++i) {
        if (has_res && hR_out[i] != r_ref[i]) ++bad_res;
        if (has_ob) {
            const float d = std::fabs(h_bf16_to_f32(hO[i]) - h_bf16_to_f32(ob_ref[i]));
            if (d > 1.6e-2f * (std::fabs(h_bf16_to_f32(ob_ref[i])) + 1e-4f)) ++bad_ob;
        }
        const double gq = (double)h_e4m3_to_f32(hQ[i]) * (double)hS[(i / n) * ngrp + ((i % n) / 128)];
        const double rq = (double)h_e4m3_to_f32(q_ref[i]) * (double)s_ref[(i / n) * ngrp + ((i % n) / 128)];
        q_err2 += (gq - rq) * (gq - rq);
        q_ref2 += rq * rq;
    }
    const double q_rel_l2 = std::sqrt(q_err2 / (q_ref2 + 1e-12));
    if (rc == RAD_OK && bad_res == 0 && bad_ob == 0 && q_rel_l2 < 1e-3) {
        std::printf("PASS [%s] q_rel_l2=%.3e\n", name, q_rel_l2); ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL [%s]: rc=%d bad_res=%d bad_ob=%d q_rel_l2=%.3e\n",
                     name, rc, bad_res, bad_ob, q_rel_l2);
        ++g_fail;
    }
}

void test_gated_and_gate(OpFn fn_gated, OpFn fn_gate) {
    uint32_t seed = 401;
    /* 1. gated_quant_fp8 (silu + sigmoid, non-multiple n=300 and n=512) */
    for (int act = 0; act < 2; ++act) {
        const int M = 5, n = (act == 0) ? 512 : 300;
        const int ngrp = (n + 127) / 128;
        std::vector<uint16_t> hgu((size_t)M * 2 * n);
        for (auto& x : hgu) x = h_f32_to_bf16(rand_f(seed, 2.0f));
        std::vector<uint16_t> ob_ref((size_t)M * n);
        std::vector<uint8_t>  q_ref((size_t)M * n);
        std::vector<float>    s_ref((size_t)M * ngrp);
        for (int m = 0; m < M; ++m) {
            std::vector<float> v(n);
            for (int c = 0; c < n; ++c) {
                const float gt = h_bf16_to_f32(hgu[(size_t)m * 2 * n + c]);
                const float up = h_bf16_to_f32(hgu[(size_t)m * 2 * n + n + c]);
                const float sg = 1.0f / (1.0f + std::exp(-gt));
                const uint16_t oh = h_f32_to_bf16((act == 0 ? gt * sg : sg) * up);
                ob_ref[(size_t)m * n + c] = oh;
                v[c] = h_bf16_to_f32(oh);
            }
            ref_quant_row(v.data(), n, 128, false, &q_ref[(size_t)m * n], &s_ref[(size_t)m * ngrp]);
        }
        void *dGU = nullptr, *dQ = nullptr, *dS = nullptr, *dO = nullptr;
        check_hip(hipMalloc(&dGU, hgu.size() * 2), "dGU");
        check_hip(hipMemcpy(dGU, hgu.data(), hgu.size() * 2, hipMemcpyHostToDevice), "H2D GU");
        check_hip(hipMalloc(&dQ, q_ref.size()), "dQ");
        check_hip(hipMalloc(&dS, s_ref.size() * 4), "dS");
        check_hip(hipMalloc(&dO, ob_ref.size() * 2), "dO");
        RadTensor t[4] = {};
        t[0] = { dGU, RAD_BF16, 2, {M, 2 * n}, {2 * n, 1} };
        t[1] = { dQ,  RAD_F8E4M3, 2, {M, n}, {n, 1} };
        t[2] = { dS,  RAD_F32, 2, {M, ngrp}, {ngrp, 1} };
        t[3] = { dO,  RAD_BF16, 2, {M, n}, {n, 1} };
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", 128),
            RAD_STR("dtype", "bf16"), RAD_STR("act", act == 0 ? "silu" : "sigmoid")
        };
        RadArgs args{}; args.t = t; args.n_t = 4; args.p = ps; args.n_p = 5;
        const int rc = fn_gated(&args, nullptr);
        check_hip(hipDeviceSynchronize(), "sync gated");
        std::vector<uint8_t> hQ(q_ref.size()); std::vector<float> hS(s_ref.size());
        std::vector<uint16_t> hO(ob_ref.size());
        check_hip(hipMemcpy(hQ.data(), dQ, hQ.size(), hipMemcpyDeviceToHost), "D2H Q");
        check_hip(hipMemcpy(hS.data(), dS, hS.size() * 4, hipMemcpyDeviceToHost), "D2H S");
        check_hip(hipMemcpy(hO.data(), dO, hO.size() * 2, hipMemcpyDeviceToHost), "D2H O");
        check_hip(hipFree(dGU), "f"); check_hip(hipFree(dQ), "f");
        check_hip(hipFree(dS), "f");  check_hip(hipFree(dO), "f");
        int bad = 0;
        for (size_t i = 0; i < ob_ref.size(); ++i)
            if (hO[i] != ob_ref[i] || hQ[i] != q_ref[i]) ++bad;
        const char* nm = (act == 0) ? "gated_quant_fp8_silu_n512" : "gated_quant_fp8_sigmoid_n300";
        if (rc == RAD_OK && bad == 0) { std::printf("PASS [%s]\n", nm); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [%s]: rc=%d bad=%d\n", nm, rc, bad); ++g_fail; }
    }

    /* 2. gate_quant_fp8 with strided rank-3 [tok, head, hd] gate view (stride[1] = 2*hd) */
    {
        const int tok = 3, nh = 4, hd = 256, M = tok * nh, ngrp = hd / 128;
        std::vector<uint16_t> hqg((size_t)tok * nh * 2 * hd), hx((size_t)M * hd);
        for (auto& v : hqg) v = h_f32_to_bf16(rand_f(seed, 2.0f));
        for (auto& v : hx)  v = h_f32_to_bf16(rand_f(seed, 2.0f));
        std::vector<uint16_t> ob_ref((size_t)M * hd);
        std::vector<uint8_t>  q_ref((size_t)M * hd);
        std::vector<float>    s_ref((size_t)M * ngrp);
        for (int r = 0; r < M; ++r) {
            std::vector<float> v(hd);
            for (int c = 0; c < hd; ++c) {
                const float gt = h_bf16_to_f32(hqg[(size_t)r * (2 * hd) + hd + c]);
                const float xv = h_bf16_to_f32(hx[(size_t)r * hd + c]);
                const uint16_t ab = h_f32_to_bf16(1.0f / (1.0f + std::exp(-gt)));
                const uint16_t oh = h_f32_to_bf16(h_bf16_to_f32(ab) * xv);
                ob_ref[(size_t)r * hd + c] = oh;
                v[c] = h_bf16_to_f32(oh);
            }
            ref_quant_row(v.data(), hd, 128, false, &q_ref[(size_t)r * hd], &s_ref[(size_t)r * ngrp]);
        }
        void *dQG = nullptr, *dX = nullptr, *dQ = nullptr, *dS = nullptr, *dO = nullptr;
        check_hip(hipMalloc(&dQG, hqg.size() * 2), "dQG");
        check_hip(hipMemcpy(dQG, hqg.data(), hqg.size() * 2, hipMemcpyHostToDevice), "H2D QG");
        check_hip(hipMalloc(&dX, hx.size() * 2), "dX");
        check_hip(hipMemcpy(dX, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "H2D X");
        check_hip(hipMalloc(&dQ, q_ref.size()), "dQ");
        check_hip(hipMalloc(&dS, s_ref.size() * 4), "dS");
        check_hip(hipMalloc(&dO, ob_ref.size() * 2), "dO");

        RadTensor t[5] = {};
        /* Gate is the second half of each [2*hd] head slice. */
        t[0] = { (uint16_t*)dQG + hd, RAD_BF16, 3, {tok, nh, hd}, {nh * 2 * hd, 2 * hd, 1} };
        t[1] = { dX, RAD_BF16, 3, {tok, nh, hd}, {nh * hd, hd, 1} };
        t[2] = { dQ, RAD_F8E4M3, 2, {M, hd}, {hd, 1} };
        t[3] = { dS, RAD_F32, 2, {M, ngrp}, {ngrp, 1} };
        t[4] = { dO, RAD_BF16, 2, {M, hd}, {hd, 1} };
        RadParam ps[6] = {
            RAD_INT("M", M), RAD_INT("n", hd), RAD_INT("group", 128),
            RAD_STR("dtype", "bf16"), RAD_STR("act", "sigmoid"), RAD_INT("x_groups", 1)
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 6;
        const int rc = fn_gate(&args, nullptr);
        check_hip(hipDeviceSynchronize(), "sync gate");
        std::vector<uint8_t> hQ(q_ref.size()); std::vector<uint16_t> hO(ob_ref.size());
        check_hip(hipMemcpy(hQ.data(), dQ, hQ.size(), hipMemcpyDeviceToHost), "D2H Q");
        check_hip(hipMemcpy(hO.data(), dO, hO.size() * 2, hipMemcpyDeviceToHost), "D2H O");
        int bad = 0;
        for (size_t i = 0; i < ob_ref.size(); ++i)
            if (hO[i] != ob_ref[i] || hQ[i] != q_ref[i]) ++bad;
        if (rc == RAD_OK && bad == 0) { std::printf("PASS [gate_quant_fp8_strided_rank3]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [gate_quant_fp8_strided_rank3]: rc=%d bad=%d\n", rc, bad); ++g_fail; }

        /* Negative guard: x_groups=2 must return RAD_E_UNSUPPORTED */
        ps[5] = RAD_INT("x_groups", 2);
        const int rc2 = fn_gate(&args, nullptr);
        if (rc2 == RAD_E_UNSUPPORTED) { std::printf("PASS [gate_quant_fp8_guard_xgroups]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [gate_quant_fp8_guard_xgroups]: rc=%d\n", rc2); ++g_fail; }

        check_hip(hipFree(dQG), "f"); check_hip(hipFree(dX), "f");
        check_hip(hipFree(dQ), "f");  check_hip(hipFree(dS), "f"); check_hip(hipFree(dO), "f");
    }
}

void test_fp8_gemm(OpFn fn, const char* name, bool bs_f32, bool bs_per_row,
                   int M, int N, int K, int a_pad, uint32_t seed) {
    const int nkb = K / 128;
    const int nb  = bs_per_row ? N : ((N + 127) / 128);
    const int a_ld = K + a_pad;

    std::vector<uint8_t>  hA((size_t)M * a_ld, 0), hB((size_t)N * K, 0);
    std::vector<float>    hAS((size_t)M * nkb), hBS_f32((size_t)nb * nkb);
    std::vector<uint16_t> hBS_bf16((size_t)nb * nkb);

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) hA[(size_t)m * a_ld + k] = rad_f32_to_fp8e4m3(rand_f(seed, 6.0f));
        for (int g = 0; g < nkb; ++g) hAS[(size_t)m * nkb + g] = 0.01f + std::fabs(rand_f(seed, 0.05f));
    }
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) hB[(size_t)n * K + k] = rad_f32_to_fp8e4m3(rand_f(seed, 6.0f));
    for (int r = 0; r < nb; ++r) {
        for (int g = 0; g < nkb; ++g) {
            const float s = 0.01f + std::fabs(rand_f(seed, 0.05f));
            hBS_f32[(size_t)r * nkb + g] = s;
            hBS_bf16[(size_t)r * nkb + g] = h_f32_to_bf16(s);
        }
    }

    /* Reference in FP32 matching per-group scale folding. */
    std::vector<float> y_ref((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const int sr = bs_per_row ? n : (n / 128);
            float acc = 0.0f;
            for (int g = 0; g < nkb; ++g) {
                float sub = 0.0f;
                for (int k = 0; k < 128; ++k)
                    sub += h_e4m3_to_f32(hA[(size_t)m * a_ld + g * 128 + k]) *
                           h_e4m3_to_f32(hB[(size_t)n * K + g * 128 + k]);
                const float sa = hAS[(size_t)m * nkb + g];
                const float sb = bs_f32 ? hBS_f32[(size_t)sr * nkb + g]
                                        : h_bf16_to_f32(hBS_bf16[(size_t)sr * nkb + g]);
                acc += (sub * sa) * sb;
            }
            y_ref[(size_t)m * N + n] = h_bf16_to_f32(h_f32_to_bf16(acc));
        }
    }

    void *dA = nullptr, *dAS = nullptr, *dB = nullptr, *dBS = nullptr, *dY = nullptr;
    check_hip(hipMalloc(&dA, hA.size()), "dA");
    check_hip(hipMalloc(&dAS, hAS.size() * 4), "dAS");
    check_hip(hipMalloc(&dB, hB.size()), "dB");
    check_hip(hipMalloc(&dBS, bs_f32 ? hBS_f32.size() * 4 : hBS_bf16.size() * 2), "dBS");
    check_hip(hipMalloc(&dY, (size_t)M * N * 2), "dY");
    check_hip(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice), "H2D A");
    check_hip(hipMemcpy(dAS, hAS.data(), hAS.size() * 4, hipMemcpyHostToDevice), "H2D AS");
    check_hip(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice), "H2D B");
    check_hip(hipMemcpy(dBS, bs_f32 ? (void*)hBS_f32.data() : (void*)hBS_bf16.data(),
                        bs_f32 ? hBS_f32.size() * 4 : hBS_bf16.size() * 2, hipMemcpyHostToDevice), "H2D BS");

    RadTensor t[5] = {};
    t[0] = { dA,  RAD_F8E4M3, 2, {M, K},   {a_ld, 1} };
    t[1] = { dAS, RAD_F32,    2, {M, nkb}, {nkb, 1} };
    t[2] = { dB,  RAD_F8E4M3, 2, {N, K},   {K, 1} };
    t[3] = { dBS, bs_f32 ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16, 2, {nb, nkb}, {nkb, 1} };
    t[4] = { dY,  RAD_BF16,   2, {M, N},   {N, 1} };
    RadParam ps[5] = {
        RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
        RAD_INT("group", 128), RAD_STR("dtype", bs_f32 ? "fp8a8f32" : "fp8a8")
    };
    RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
    const int rc = fn(&args, nullptr);
    check_hip(hipDeviceSynchronize(), "sync fp8 gemm");

    std::vector<uint16_t> hY((size_t)M * N);
    check_hip(hipMemcpy(hY.data(), dY, hY.size() * 2, hipMemcpyDeviceToHost), "D2H Y");
    check_hip(hipFree(dA), "f"); check_hip(hipFree(dAS), "f");
    check_hip(hipFree(dB), "f"); check_hip(hipFree(dBS), "f"); check_hip(hipFree(dY), "f");

    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double g = h_bf16_to_f32(hY[i]);
        const double r = y_ref[i];
        err2 += (g - r) * (g - r);
        ref2 += r * r;
    }
    const double rel_l2 = std::sqrt(err2 / (ref2 + 1e-12));
    if (rc == RAD_OK && rel_l2 < 1e-3) {
        std::printf("PASS [%s] rel_l2=%.3e\n", name, rel_l2); ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL [%s]: rc=%d rel_l2=%.3e\n", name, rc, rel_l2); ++g_fail;
    }
}

void test_quant_edge_cases(OpFn fn_qa) {
    /* Subnormal amax + zeros (both ue8m0=0 and ue8m0=1) and +/-Inf + zeros: zero E4M3 NaNs */
    for (int mode = 0; mode < 3; ++mode) {
        const bool ue8m0 = (mode == 1);
        const bool inf_case = (mode == 2);
        const char* nm = (mode == 0) ? "qa_subnormal_amax_zeros"
                       : (mode == 1) ? "qa_subnormal_amax_ue8m0"
                                     : "qa_inf_zeros_clamped";
        const int64_t M = 2, n = 128;
        std::vector<float> hx((size_t)(M * n), 0.0f);
        hx[0] = inf_case ? INFINITY  :  1.0e-37f;
        hx[7] = inf_case ? -INFINITY : -5.0e-38f;
        hx[128] = inf_case ? 10.0f : 1.0e-38f;
        hx[129] = inf_case ? INFINITY : 0.0f;

        float *dX = nullptr, *dS = nullptr;
        uint8_t* dQ = nullptr;
        check_hip(hipMalloc(&dX, hx.size() * sizeof(float)), "esx");
        check_hip(hipMalloc(&dQ, (size_t)(M * n)), "esq");
        check_hip(hipMalloc(&dS, (size_t)M * sizeof(float)), "ess");
        check_hip(hipMemcpy(dX, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice), "esxc");

        RadTensor t[3] = {
            { dX, RAD_F32,    2, {M, n}, {n, 1} },
            { dQ, RAD_F8E4M3, 2, {M, n}, {n, 1} },
            { dS, RAD_F32,    2, {M, 1}, {1, 1} },
        };
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", 128),
            RAD_STR("dtype", "f32"), RAD_INT("ue8m0", ue8m0 ? 1 : 0)
        };
        RadArgs args{}; args.t = t; args.n_t = 3; args.p = ps; args.n_p = 5;
        const int rc = fn_qa(&args, nullptr);
        check_hip(hipDeviceSynchronize(), "essync");

        std::vector<uint8_t> hq((size_t)(M * n));
        std::vector<float> hs((size_t)M);
        check_hip(hipMemcpy(hq.data(), dQ, hq.size(), hipMemcpyDeviceToHost), "esqd");
        check_hip(hipMemcpy(hs.data(), dS, hs.size() * sizeof(float), hipMemcpyDeviceToHost), "essd");
        check_hip(hipFree(dX), "esfx"); check_hip(hipFree(dQ), "esfq"); check_hip(hipFree(dS), "esfs");

        bool ok = (rc == RAD_OK);
        for (int64_t r = 0; r < M; ++r) {
            if (!std::isfinite(hs[(size_t)r]) || hs[(size_t)r] <= 0.0f) ok = false;
        }
        for (size_t i = 0; i < hq.size(); ++i) {
            if ((hq[i] & 0x7fu) == 0x7fu) ok = false; /* no E4M3 NaN */
            if (hx[i] == 0.0f && (hq[i] & 0x7fu) != 0u) ok = false; /* zero stays zero */
        }
        if (inf_case && (hq[0] != 0x7eu || hq[7] != 0xfeu || hq[129] != 0x7eu)) ok = false;
        if (ok) { std::printf("PASS [%s]\n", nm); ++g_pass; }
        else    { std::fprintf(stderr, "FAIL [%s]: rc=%d s0=%.3e q0=0x%02x q1=0x%02x\n", nm, rc, hs[0], hq[0], hq[1]); ++g_fail; }
    }
}

void test_gemm_all256_e4m3(OpFn fn) {
    /* Exercise all 254 finite E4M3 codes (0x00..0x7e, 0x80..0xfe) in both A and B */
    const int64_t M = 2, N = 2, K = 256, nkb = 2, nb = 1;
    std::vector<uint8_t> hA((size_t)(M * K)), hB((size_t)(N * K));
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            uint8_t c = (uint8_t)((k + r * 37) & 0xff);
            if ((c & 0x7fu) == 0x7fu) c = 0x7eu;
            hA[(size_t)(r * K + k)] = c;
        }
    }
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            uint8_t c = (uint8_t)(((255 - k) + n * 53) & 0xff);
            if ((c & 0x7fu) == 0x7fu) c = 0xfeu;
            hB[(size_t)(n * K + k)] = c;
        }
    }
    std::vector<float> hAS((size_t)(M * nkb), 1.0f / 448.0f);
    std::vector<float> hBS((size_t)(nb * nkb), 1.0f / 448.0f);

    uint8_t *dA = nullptr, *dB = nullptr;
    float *dAS = nullptr, *dBS = nullptr;
    uint16_t* dY = nullptr;
    check_hip(hipMalloc(&dA, hA.size()), "a256");
    check_hip(hipMalloc(&dB, hB.size()), "b256");
    check_hip(hipMalloc(&dAS, hAS.size() * sizeof(float)), "as256");
    check_hip(hipMalloc(&dBS, hBS.size() * sizeof(float)), "bs256");
    check_hip(hipMalloc(&dY, (size_t)(M * N) * sizeof(uint16_t)), "y256");
    check_hip(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice), "ac256");
    check_hip(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice), "bc256");
    check_hip(hipMemcpy(dAS, hAS.data(), hAS.size() * sizeof(float), hipMemcpyHostToDevice), "asc256");
    check_hip(hipMemcpy(dBS, hBS.data(), hBS.size() * sizeof(float), hipMemcpyHostToDevice), "bsc256");

    RadTensor t[5] = {
        { dA,  RAD_F8E4M3, 2, {M, K},   {K, 1} },
        { dAS, RAD_F32,    2, {M, nkb}, {nkb, 1} },
        { dB,  RAD_F8E4M3, 2, {N, K},   {K, 1} },
        { dBS, RAD_F32,    2, {nb, nkb},{nkb, 1} },
        { dY,  RAD_BF16,   2, {M, N},   {N, 1} },
    };
    RadParam ps[5] = {
        RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
        RAD_INT("group", 128), RAD_STR("dtype", "fp8a8f32")
    };
    RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
    const int rc = fn(&args, nullptr);
    check_hip(hipDeviceSynchronize(), "s256");
    std::vector<uint16_t> hY((size_t)(M * N));
    check_hip(hipMemcpy(hY.data(), dY, hY.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "yc256");
    check_hip(hipFree(dA), "fa256"); check_hip(hipFree(dB), "fb256");
    check_hip(hipFree(dAS), "fas256"); check_hip(hipFree(dBS), "fbs256"); check_hip(hipFree(dY), "fy256");

    double err2 = 0.0, ref2 = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (int64_t kb = 0; kb < nkb; ++kb) {
                float psum = 0.0f;
                for (int64_t i = 0; i < 128; ++i)
                    psum += h_e4m3_to_f32(hA[(size_t)(r * K + kb * 128 + i)]) *
                            h_e4m3_to_f32(hB[(size_t)(c * K + kb * 128 + i)]);
                acc += psum * (hAS[(size_t)(r * nkb + kb)] * hBS[(size_t)kb]);
            }
            const float ref = h_bf16_to_f32(h_f32_to_bf16(acc));
            const float got = h_bf16_to_f32(hY[(size_t)(r * N + c)]);
            const double d = (double)got - (double)ref;
            err2 += d * d; ref2 += (double)ref * (double)ref;
        }
    }
    const double rel_l2 = std::sqrt(err2 / (ref2 + 1e-12));
    if (rc == RAD_OK && rel_l2 < 1e-3) { std::printf("PASS [fp8_all256_codes] rel_l2=%.3e\n", rel_l2); ++g_pass; }
    else { std::fprintf(stderr, "FAIL [fp8_all256_codes]: rc=%d rel_l2=%.3e\n", rc, rel_l2); ++g_fail; }
}

void test_rms_alias_res_n131(OpFn fn) {
    /* rmsnorm_quant_fp8 with out_bf16 == res aliasing and n % 4 != 0 */
    const int64_t M = 3, n = 131, ngrp = (n + 127) / 128;
    uint32_t seed = 777;
    std::vector<uint16_t> hx((size_t)(M * n)), hres((size_t)(M * n)), hw((size_t)n);
    for (auto& v : hx)   v = h_f32_to_bf16(rand_f(seed, 2.0f));
    for (auto& v : hres) v = h_f32_to_bf16(rand_f(seed, 2.0f));
    for (auto& v : hw)   v = h_f32_to_bf16(rand_f(seed, 2.0f));

    uint16_t *dX = nullptr, *dRes = nullptr, *dW = nullptr;
    uint8_t* dQ = nullptr;
    float* dS = nullptr;
    check_hip(hipMalloc(&dX, hx.size() * 2), "rx");
    check_hip(hipMalloc(&dRes, hres.size() * 2), "rr");
    check_hip(hipMalloc(&dW, hw.size() * 2), "rw");
    check_hip(hipMalloc(&dQ, (size_t)(M * n)), "rq");
    check_hip(hipMalloc(&dS, (size_t)(M * ngrp) * 4), "rs");
    check_hip(hipMemcpy(dX, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "rxc");
    check_hip(hipMemcpy(dRes, hres.data(), hres.size() * 2, hipMemcpyHostToDevice), "rrc");
    check_hip(hipMemcpy(dW, hw.data(), hw.size() * 2, hipMemcpyHostToDevice), "rwc");

    RadTensor t[6] = {
        { dX,   RAD_BF16,   2, {M, n},    {n, 1} },
        { dRes, RAD_BF16,   2, {M, n},    {n, 1} },
        { dW,   RAD_BF16,   1, {n},       {1} },
        { dQ,   RAD_F8E4M3, 2, {M, n},    {n, 1} },
        { dS,   RAD_F32,    2, {M, ngrp}, {ngrp, 1} },
        { dRes, RAD_BF16,   2, {M, n},    {n, 1} }, /* out_bf16 == res */
    };
    RadParam ps[5] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", 128),
        RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")
    };
    RadArgs args{}; args.t = t; args.n_t = 6; args.p = ps; args.n_p = 5;
    const int rc = fn(&args, nullptr);
    check_hip(hipDeviceSynchronize(), "rsync");

    std::vector<uint8_t> hq((size_t)(M * n));
    std::vector<float> hs((size_t)(M * ngrp));
    std::vector<uint16_t> hob((size_t)(M * n));
    check_hip(hipMemcpy(hq.data(), dQ, hq.size(), hipMemcpyDeviceToHost), "rqd");
    check_hip(hipMemcpy(hs.data(), dS, hs.size() * 4, hipMemcpyDeviceToHost), "rsd");
    check_hip(hipMemcpy(hob.data(), dRes, hob.size() * 2, hipMemcpyDeviceToHost), "rod");
    check_hip(hipFree(dX), "rfx"); check_hip(hipFree(dRes), "rfr"); check_hip(hipFree(dW), "rfw");
    check_hip(hipFree(dQ), "rfq"); check_hip(hipFree(dS), "rfs");

    bool ok = (rc == RAD_OK);
    for (int64_t r = 0; r < M && ok; ++r) {
        double ss = 0.0;
        std::vector<float> normed((size_t)n);
        for (int64_t c = 0; c < n; ++c) {
            const float sum = h_bf16_to_f32(h_f32_to_bf16(h_bf16_to_f32(hx[(size_t)(r * n + c)]) +
                                                          h_bf16_to_f32(hres[(size_t)(r * n + c)])));
            ss += (double)sum * (double)sum;
            normed[(size_t)c] = sum;
        }
        const float rstd = 1.0f / std::sqrt((float)(ss / (double)n) + 1e-6f);
        for (int64_t c = 0; c < n; ++c) {
            const uint16_t y16 = h_f32_to_bf16(normed[(size_t)c] * rstd * h_bf16_to_f32(hw[(size_t)c]));
            normed[(size_t)c] = h_bf16_to_f32(y16);
            if (std::fabs(h_bf16_to_f32(hob[(size_t)(r * n + c)]) - normed[(size_t)c]) > 1e-2f) ok = false;
        }
        for (int64_t g = 0; g < ngrp; ++g) {
            const int64_t c0 = g * 128, c1 = std::min(c0 + 128, n);
            float amax = 0.0f;
            for (int64_t c = c0; c < c1; ++c) amax = std::max(amax, std::fabs(normed[(size_t)c]));
            const float sc = amax > 0.0f ? amax / 448.0f : 1.0f;
            if (std::fabs(hs[(size_t)(r * ngrp + g)] - sc) > sc * 1e-2f + 1e-6f) ok = false;
        }
    }
    if (ok) { std::printf("PASS [rms_alias_ob_res_n131]\n"); ++g_pass; }
    else    { std::fprintf(stderr, "FAIL [rms_alias_ob_res_n131]: rc=%d\n", rc); ++g_fail; }
}

void test_gemm_guards(OpFn fn) {
    void* dDum = nullptr;
    check_hip(hipMalloc(&dDum, 4096), "dum");

    auto run_guard = [&](const char* nm, int expect, int64_t M, int64_t a_ld, int64_t pb1, bool has_asum) {
        RadTensor t[7] = {};
        t[0] = { dDum, RAD_F8E4M3, 2, {M, 128}, {a_ld, 1} };
        t[1] = { dDum, RAD_F32,    2, {M, 1},   {1, 1} };
        t[2] = { dDum, RAD_F8E4M3, 2, {16, 128},{128, 1} };
        t[3] = { dDum, RAD_BF16,   2, {1, 1},   {1, 1} };
        t[4] = { dDum, RAD_BF16,   2, {M, 16},  {16, 1} };
        if (has_asum) t[5] = { dDum, RAD_F32, 2, {M, 1}, {1, 1} };
        RadParam ps[6] = {
            RAD_INT("M", M), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "fp8a8"), RAD_INT("pb1", pb1)
        };
        RadArgs args{}; args.t = t; args.n_t = has_asum ? 6 : 5; args.p = ps; args.n_p = 6;
        const int rc = fn(&args, nullptr);
        if (rc == expect) { std::printf("PASS [%s]\n", nm); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [%s]: got=%d expect=%d\n", nm, rc, expect); ++g_fail; }
    };

    run_guard("fp8_guard_m_gt_65535x64", RAD_E_SHAPE,       65535LL * 64LL + 1LL, 128, 0, false);
    run_guard("fp8_guard_ald_gt_i32max", RAD_E_STRIDE,      2, (1LL << 31),       0,   false);
    run_guard("fp8_guard_overlap_pitch", RAD_E_STRIDE,      2, 64,                0,   false);
    run_guard("fp8_guard_pb1_nonzero",   RAD_E_UNSUPPORTED, 2, 128,               8,   false);
    run_guard("fp8_guard_asum_present",  RAD_E_UNSUPPORTED, 2, 128,               0,   true);

    /* Extra guards: rank==1 stride!=1, unaligned B -> RAD_E_ALIGN, pb2!=0, t[6] present */
    {
        RadTensor t[7] = {};
        t[0] = { dDum, RAD_F8E4M3, 1, {256},    {2} };
        t[1] = { dDum, RAD_F32,    2, {2, 1},   {1, 1} };
        t[2] = { dDum, RAD_F8E4M3, 2, {16, 128},{128, 1} };
        t[3] = { dDum, RAD_BF16,   2, {1, 1},   {1, 1} };
        t[4] = { dDum, RAD_BF16,   2, {2, 16},  {16, 1} };
        RadParam ps[5] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "fp8a8")
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        int rc = fn(&args, nullptr);
        if (rc == RAD_E_STRIDE) { std::printf("PASS [fp8_guard_rank1_stride2]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [fp8_guard_rank1_stride2]: got=%d\n", rc); ++g_fail; }

        t[0] = { dDum, RAD_F8E4M3, 2, {2, 128}, {128, 1} };
        t[2].data = static_cast<uint8_t*>(dDum) + 1; /* unaligned B */
        rc = fn(&args, nullptr);
        if (rc == RAD_E_ALIGN) { std::printf("PASS [fp8_guard_b_unaligned]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [fp8_guard_b_unaligned]: got=%d\n", rc); ++g_fail; }

        t[2].data = dDum;
        RadParam ps2[6] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "fp8a8"), RAD_INT("pb2", 8)
        };
        args.p = ps2; args.n_p = 6;
        rc = fn(&args, nullptr);
        if (rc == RAD_E_UNSUPPORTED) { std::printf("PASS [fp8_guard_pb2_nonzero]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [fp8_guard_pb2_nonzero]: got=%d\n", rc); ++g_fail; }

        args.p = ps; args.n_p = 5;
        t[6] = { dDum, RAD_F32, 1, {16}, {1} };
        args.n_t = 7;
        rc = fn(&args, nullptr);
        if (rc == RAD_E_UNSUPPORTED) { std::printf("PASS [fp8_guard_t6_present]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [fp8_guard_t6_present]: got=%d\n", rc); ++g_fail; }
    }

    check_hip(hipFree(dDum), "fdum");
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <libv10.so>\n", argv[0]);
        return 2;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) {
        std::printf("SKIP: no HIP device visible\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess ||
        std::string(prop.gcnArchName).find("gfx900") == std::string::npos) {
        std::printf("SKIP: device 0 is '%s', need gfx900\n", prop.gcnArchName);
        return 77;
    }
    check_hip(hipSetDevice(0), "setDevice");

    void* h = dlopen(argv[1], RTLD_NOW);
    if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    auto sym = [&](const char* s) -> OpFn {
        OpFn p = (OpFn)dlsym(h, s);
        if (!p) { std::fprintf(stderr, "dlsym(%s) failed\n", s); std::exit(1); }
        return p;
    };
    OpFn fn_qa    = sym("v10_rad_quant_act_fp8");
    OpFn fn_rms   = sym("v10_rad_rmsnorm_quant_fp8");
    OpFn fn_gated = sym("v10_rad_gated_quant_fp8");
    OpFn fn_gate  = sym("v10_rad_gate_quant_fp8");
    OpFn fn_gemm  = sym("v10_rad_gemm_fp8");

    /* 1. quant_act_fp8 */
    test_quant_act(fn_qa, "qa_bf16_g128_m4_n512",         RAD_BF16, 4,  512, 128, false, 0, true,  101);
    test_quant_act(fn_qa, "qa_bf16_g128_nonmult_unalign", RAD_BF16, 7,  300, 128, false, 3, false, 102);
    test_quant_act(fn_qa, "qa_f16_g128_m3_n256",          RAD_F16,  3,  256, 128, false, 0, false, 103);
    test_quant_act(fn_qa, "qa_f32_g128_m3_n384",          RAD_F32,  3,  384, 128, false, 0, false, 104);
    test_quant_act(fn_qa, "qa_bf16_g32_ue8m0_m8_n256",    RAD_BF16, 8,  256,  32, true,  0, true,  105);
    test_quant_act(fn_qa, "qa_f32_g32_ue8m0_nonmult",     RAD_F32,  5,   77,  32, true,  2, false, 106);

    /* 2. rmsnorm_quant_fp8 */
    test_rmsnorm_quant(fn_rms, "rms_bf16w_nores_n512",    4,  512, false, false, true,  false, 0.0f, 201);
    test_rmsnorm_quant(fn_rms, "rms_f32w_res_wadd_n5120", 3, 5120, true,  true,  true,  false, 1.0f, 202);
    test_rmsnorm_quant(fn_rms, "rms_alias_ob_x_n300",     4,  300, false, false, true,  true,  0.0f, 203);

    /* 3. gated_quant_fp8 & gate_quant_fp8 */
    test_gated_and_gate(fn_gated, fn_gate);

    /* 4. gemm_nt_q (fp8a8 + fp8a8f32) across all M regimes */
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m1_n144_k256",      false, false,   1, 144, 256, 0, 501);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m2_n300_k256",      false, false,   2, 300, 256, 0, 502);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m3_unalign_n80",    false, false,   3,  80, 256, 3, 503);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m4_n128_k384",      false, false,   4, 128, 384, 0, 504);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m7_tm16_unalign",   false, false,   7,  80, 256, 3, 505);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m16_tm16_n144",     false, false,  16, 144, 256, 0, 506);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m25_tm32_n144",     false, false,  25, 144, 256, 0, 507);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m65_tm64_n144",     false, false,  65, 144, 384, 0, 508);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_m600_tm64_gm2",     false, false, 600, 144, 256, 0, 509);
    test_fp8_gemm(fn_gemm, "fp8a8_row_m16_n80_k256",     false, true,   16,  80, 256, 0, 510);
    test_fp8_gemm(fn_gemm, "fp8a8f32_2d_m1_n144_k256",   true,  false,   1, 144, 256, 0, 511);
    test_fp8_gemm(fn_gemm, "fp8a8f32_2d_m65_n144_k256",  true,  false,  65, 144, 256, 4, 512);
    test_fp8_gemm(fn_gemm, "fp8a8f32_row_m32_n80_k256",  true,  true,   32,  80, 256, 0, 513);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_n1_k256",           false, false,   4,   1, 256, 0, 514);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_n127_k256",         false, false,   5, 127, 256, 0, 515);
    test_fp8_gemm(fn_gemm, "fp8a8_2d_n129_k256",         false, false,  17, 129, 256, 0, 516);
    test_fp8_gemm(fn_gemm, "fp8a8_row_n128_k256",        false, true,    8, 128, 256, 0, 517);
    test_fp8_gemm(fn_gemm, "fp8a8_row_n256_k256",        false, true,    8, 256, 256, 0, 518);
    test_gemm_all256_e4m3(fn_gemm);
    test_quant_edge_cases(fn_qa);
    test_rms_alias_res_n131(fn_rms);

    /* 5. Negative guards */
    test_gemm_guards(fn_gemm);

    std::printf("v10_fp8_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

