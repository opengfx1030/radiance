/* v10_mxfp4_device_test.cpp -- live gfx900 (MI25) parity & guard test for libv10 OCP-MXFP4:
 *   - gemm_nt_q (dtype="mxfp4a8", group in {32, 128}, K%32==0, M=1..600)
 *   - All 16 FP4 E2M1 codes, E8M0=0 subnormal (2^-127), wide E8M0 dynamic range (d>15),
 *     E8M0=255 NaN propagation, optional b_ref, ParoQuant pb1/pb2 multi-part, unaligned A, guards.
 *
 * Skips with exit code 77 when no gfx900 device is visible.
 */
#include "rad_abi.h"
#include "rad_plugin.h"

#include <hip/hip_runtime.h>

#include <algorithm>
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
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float h_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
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

float h_e8m0_to_f32(uint8_t e) {
    if (e == 255u) return std::nanf("");
    return std::ldexp(1.0f, (int)e - 127);
}

void test_mxfp4_case(OpFn fn, const char* name, int M, int N, int K, int a_group,
                     int a_pad, bool pass_bref, bool wide_exp, int pb1, int pb2, uint32_t seed) {
    const int nblk = K / 32;
    const int akb  = (a_group == 128) ? ((K + 127) / 128) : nblk;
    const int e1   = (pb1 > 0) ? std::min(pb1, N) : N;
    const int e2   = (pb2 > 0) ? std::max(e1, std::min(pb2, N)) : N;
    const int parts = (e2 < N) ? 3 : ((e1 < N) ? 2 : 1);
    const int bound[4] = { 0, e1, e2, N };
    const int a_cols = parts * K;
    const int as_cols = parts * akb;
    const int a_ld = a_cols + a_pad;

    std::vector<uint8_t> hA((size_t)M * a_ld, 0);
    std::vector<float>   hAS((size_t)M * as_cols, 0.0f);
    std::vector<uint8_t> hB((size_t)N * (K / 2), 0);
    std::vector<uint8_t> hBS((size_t)N * nblk, 127);

    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < a_cols; ++c) hA[(size_t)m * a_ld + c] = rad_f32_to_fp8e4m3(rand_f(seed, 4.0f));
        for (int g = 0; g < as_cols; ++g) hAS[(size_t)m * as_cols + g] = 0.01f + std::fabs(rand_f(seed, 0.04f));
    }
    for (int n = 0; n < N; ++n) {
        for (int j = 0; j < K / 2; ++j) {
            /* Cover all 16 E2M1 codes systematically on row 0, random elsewhere. */
            const uint8_t lo = (n == 0) ? (uint8_t)((2 * j) & 15) : (uint8_t)(lcg(seed) & 15u);
            const uint8_t hi = (n == 0) ? (uint8_t)((2 * j + 1) & 15) : (uint8_t)(lcg(seed) & 15u);
            hB[(size_t)n * (K / 2) + j] = (uint8_t)(lo | (hi << 4));
        }
        for (int blk = 0; blk < nblk; ++blk) {
            if (wide_exp && blk == 0)       hBS[(size_t)n * nblk + blk] = 135; /* 2^+8 */
            else if (wide_exp && blk == 1)  hBS[(size_t)n * nblk + blk] = 115; /* 2^-12 -> d=20! */
            else if (wide_exp && blk == 2)  hBS[(size_t)n * nblk + blk] = 0;   /* 2^-127 subnormal */
            else                            hBS[(size_t)n * nblk + blk] = (uint8_t)(122 + (lcg(seed) % 10u));
        }
    }

    std::vector<float> y_ref((size_t)M * N, 0.0f);
    for (int p = 0; p < parts; ++p) {
        for (int n = bound[p]; n < bound[p + 1]; ++n) {
            for (int m = 0; m < M; ++m) {
                float acc = 0.0f;
                for (int blk = 0; blk < nblk; ++blk) {
                    float sub = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const int k = blk * 32 + i;
                        const uint8_t byte = hB[(size_t)n * (K / 2) + (k >> 1)];
                        const uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0fu);
                        const float av = h_e4m3_to_f32(hA[(size_t)m * a_ld + p * K + k]);
                        const float bv = rad_fp4e2m1_to_f32(nib);
                        sub += av * bv;
                    }
                    const int ag = (a_group == 128) ? (blk / 4) : blk;
                    const float sa = hAS[(size_t)m * as_cols + p * akb + ag];
                    const float sb = h_e8m0_to_f32(hBS[(size_t)n * nblk + blk]);
                    acc += (sub * sa) * sb;
                }
                y_ref[(size_t)m * N + n] = h_bf16_to_f32(h_f32_to_bf16(acc));
            }
        }
    }

    void *dA = nullptr, *dAS = nullptr, *dB = nullptr, *dBS = nullptr, *dY = nullptr;
    check_hip(hipMalloc(&dA, hA.size()), "dA");
    check_hip(hipMalloc(&dAS, hAS.size() * 4), "dAS");
    check_hip(hipMalloc(&dB, hB.size()), "dB");
    check_hip(hipMalloc(&dBS, hBS.size()), "dBS");
    check_hip(hipMalloc(&dY, (size_t)M * N * 2), "dY");
    check_hip(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice), "H2D A");
    check_hip(hipMemcpy(dAS, hAS.data(), hAS.size() * 4, hipMemcpyHostToDevice), "H2D AS");
    check_hip(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice), "H2D B");
    check_hip(hipMemcpy(dBS, hBS.data(), hBS.size(), hipMemcpyHostToDevice), "H2D BS");

    RadTensor t[7] = {};
    t[0] = { dA,  RAD_F8E4M3,  2, {M, a_cols},  {a_ld, 1} };
    t[1] = { dAS, RAD_F32,     2, {M, as_cols}, {as_cols, 1} };
    t[2] = { dB,  RAD_FP4E2M1, 2, {N, K},       {K, 1} };
    t[3] = { dBS, RAD_E8M0,    2, {N, nblk},    {nblk, 1} };
    t[4] = { dY,  RAD_BF16,    2, {M, N},       {N, 1} };
    if (pass_bref) t[6] = { dBS, RAD_E8M0, 2, {N, nblk}, {nblk, 1} };

    RadParam ps[7] = {
        RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
        RAD_INT("group", a_group), RAD_STR("dtype", "mxfp4a8"),
        RAD_INT("pb1", pb1), RAD_INT("pb2", pb2)
    };
    RadArgs args{}; args.t = t; args.n_t = pass_bref ? 7 : 5; args.p = ps; args.n_p = 7;
    const int rc = fn(&args, nullptr);
    check_hip(hipDeviceSynchronize(), "sync mxfp4");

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

void test_e8m0_nan_and_guards(OpFn fn) {
    /* 1. E8M0=255 NaN propagation across M=1, M=2 (decode + unaligned dA+1), and M=16 (tiled) */
    for (int64_t M : {1LL, 2LL, 16LL}) {
        const int64_t N = 16, K = 64, nblk = 2;
        std::vector<uint8_t> hA((size_t)(M * K), 0x38), hB((size_t)(N * (K / 2)), 0x22), hBS((size_t)(N * nblk), 127);
        std::vector<float> hAS((size_t)(M * nblk), 1.0f);
        hBS[3 * nblk + 1] = 255; /* NaN in row 3 only */

        uint8_t *dA = nullptr, *dB = nullptr, *dBS = nullptr;
        float* dAS = nullptr;
        uint16_t* dY = nullptr;
        check_hip(hipMalloc(&dA, (size_t)(M * K) + 16), "na");
        check_hip(hipMalloc(&dB, (size_t)(N * K / 2)), "nb");
        check_hip(hipMalloc(&dBS, (size_t)(N * nblk)), "nbs");
        check_hip(hipMalloc(&dAS, (size_t)(M * nblk) * 4), "nas");
        check_hip(hipMalloc(&dY, (size_t)(M * N) * 2), "ny");
        uint8_t* dA_use = (M == 2) ? (dA + 1) : dA; /* exercise unaligned base pointer */
        check_hip(hipMemcpy(dA_use, hA.data(), (size_t)(M * K), hipMemcpyHostToDevice), "c1");
        check_hip(hipMemcpy(dB, hB.data(), (size_t)(N * K / 2), hipMemcpyHostToDevice), "c2");
        check_hip(hipMemcpy(dBS, hBS.data(), (size_t)(N * nblk), hipMemcpyHostToDevice), "c3");
        check_hip(hipMemcpy(dAS, hAS.data(), (size_t)(M * nblk) * 4, hipMemcpyHostToDevice), "c4");

        RadTensor t[5] = {};
        t[0] = { dA_use, RAD_F8E4M3,  2, {M, K},    {K, 1} };
        t[1] = { dAS,    RAD_F32,     2, {M, nblk}, {nblk, 1} };
        t[2] = { dB,     RAD_FP4E2M1, 2, {N, K},    {K, 1} };
        t[3] = { dBS,    RAD_E8M0,    2, {N, nblk}, {nblk, 1} };
        t[4] = { dY,     RAD_BF16,    2, {M, N},    {N, 1} };
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("group", 32), RAD_STR("dtype", "mxfp4a8")
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        const int rc = fn(&args, nullptr);
        check_hip(hipDeviceSynchronize(), "sync nan");
        std::vector<uint16_t> hY((size_t)(M * N));
        check_hip(hipMemcpy(hY.data(), dY, (size_t)(M * N) * 2, hipMemcpyDeviceToHost), "d2h");
        check_hip(hipFree(dA), "f1"); check_hip(hipFree(dB), "f2");
        check_hip(hipFree(dBS), "f3"); check_hip(hipFree(dAS), "f4"); check_hip(hipFree(dY), "f5");

        bool ok = (rc == RAD_OK);
        for (int64_t r = 0; r < M; ++r) {
            if (!std::isnan(h_bf16_to_f32(hY[(size_t)(r * N + 3)]))) ok = false;
            if (std::fabs(h_bf16_to_f32(hY[(size_t)(r * N + 0)]) - 64.0f) >= 1e-2f) ok = false;
        }
        if (ok) { std::printf("PASS [mxfp4_e8m0_255_nan_m%lld]\n", (long long)M); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [mxfp4_e8m0_255_nan_m%lld]: rc=%d\n", (long long)M, rc); ++g_fail; }
    }

    /* 2. Negative guards */
    void* dDum = nullptr;
    check_hip(hipMalloc(&dDum, 4096), "dum");
    auto run_guard = [&](const char* nm, int expect, int64_t M, int64_t a_ld, bool has_asum) {
        RadTensor t[6] = {};
        t[0] = { dDum, RAD_F8E4M3,  2, {M, 128}, {a_ld, 1} };
        t[1] = { dDum, RAD_F32,     2, {M, 1},   {1, 1} };
        t[2] = { dDum, RAD_FP4E2M1, 2, {16, 128},{128, 1} };
        t[3] = { dDum, RAD_E8M0,    2, {16, 4},  {4, 1} };
        t[4] = { dDum, RAD_BF16,    2, {M, 16},  {16, 1} };
        if (has_asum) t[5] = { dDum, RAD_F32, 2, {M, 1}, {1, 1} };
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "mxfp4a8")
        };
        RadArgs args{}; args.t = t; args.n_t = has_asum ? 6 : 5; args.p = ps; args.n_p = 5;
        const int rc = fn(&args, nullptr);
        if (rc == expect) { std::printf("PASS [%s]\n", nm); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [%s]: got=%d expect=%d\n", nm, rc, expect); ++g_fail; }
    };
    run_guard("mxfp4_guard_m_gt_65535x64", RAD_E_SHAPE,       65535LL * 64LL + 1LL, 128, false);
    run_guard("mxfp4_guard_ald_gt_i32max", RAD_E_STRIDE,      2, (1LL << 31),       false);
    run_guard("mxfp4_guard_overlap_pitch", RAD_E_STRIDE,      2, 64,                false);
    run_guard("mxfp4_guard_asum_present",  RAD_E_UNSUPPORTED, 2, 128,               true);

    /* Additional negative guards: rank==1 stride!=1, unaligned B -> RAD_E_ALIGN, K%32!=0, pb1/pb2 order */
    {
        RadTensor t[5] = {};
        t[0] = { dDum, RAD_F8E4M3,  1, {256},    {2} };
        t[1] = { dDum, RAD_F32,     2, {2, 1},   {1, 1} };
        t[2] = { dDum, RAD_FP4E2M1, 2, {16, 128},{128, 1} };
        t[3] = { dDum, RAD_E8M0,    2, {16, 4},  {4, 1} };
        t[4] = { dDum, RAD_BF16,    2, {2, 16},  {16, 1} };
        RadParam ps[5] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "mxfp4a8")
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        int rc = fn(&args, nullptr);
        if (rc == RAD_E_STRIDE) { std::printf("PASS [mxfp4_guard_rank1_stride2]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [mxfp4_guard_rank1_stride2]: got=%d\n", rc); ++g_fail; }

        t[0] = { dDum, RAD_F8E4M3, 2, {2, 128}, {128, 1} };
        t[2].data = static_cast<uint8_t*>(dDum) + 1;
        rc = fn(&args, nullptr);
        if (rc == RAD_E_ALIGN) { std::printf("PASS [mxfp4_guard_b_unaligned]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [mxfp4_guard_b_unaligned]: got=%d\n", rc); ++g_fail; }

        t[2].data = dDum;
        t[2].shape[1] = 48; t[2].stride[0] = 48;
        RadParam ps_k[5] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 48),
            RAD_INT("group", 32), RAD_STR("dtype", "mxfp4a8")
        };
        args.p = ps_k;
        rc = fn(&args, nullptr);
        if (rc == RAD_E_SHAPE) { std::printf("PASS [mxfp4_guard_k_not_mult32]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [mxfp4_guard_k_not_mult32]: got=%d\n", rc); ++g_fail; }

        t[2].shape[1] = 128; t[2].stride[0] = 128;
        RadParam ps_pb0[7] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "mxfp4a8"),
            RAD_INT("pb1", 0), RAD_INT("pb2", 8)
        };
        args.p = ps_pb0; args.n_p = 7;
        rc = fn(&args, nullptr);
        if (rc == RAD_E_SHAPE) { std::printf("PASS [mxfp4_guard_pb1_0_pb2_pos]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [mxfp4_guard_pb1_0_pb2_pos]: got=%d\n", rc); ++g_fail; }

        RadParam ps_pbo[7] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "mxfp4a8"),
            RAD_INT("pb1", 12), RAD_INT("pb2", 8)
        };
        args.p = ps_pbo; args.n_p = 7;
        rc = fn(&args, nullptr);
        if (rc == RAD_E_SHAPE) { std::printf("PASS [mxfp4_guard_pb2_lt_pb1]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [mxfp4_guard_pb2_lt_pb1]: got=%d\n", rc); ++g_fail; }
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
    OpFn fn = (OpFn)dlsym(h, "v10_rad_gemm_mxfp4");
    if (!fn) { std::fprintf(stderr, "dlsym(v10_rad_gemm_mxfp4) failed\n"); return 1; }

    /* Group=128 (DFlash2 / standard) across all M regimes */
    test_mxfp4_case(fn, "mx_g128_m1_n144_k256_bref",    1, 144, 256, 128, 0, true,  false, 0, 0, 601);
    test_mxfp4_case(fn, "mx_g128_m2_n80_k128",          2,  80, 128, 128, 0, false, false, 0, 0, 602);
    test_mxfp4_case(fn, "mx_g128_m3_unalign_k256",      3,  80, 256, 128, 5, false, false, 0, 0, 603);
    test_mxfp4_case(fn, "mx_g128_m4_n144_k384",         4, 144, 384, 128, 0, true,  false, 0, 0, 604);
    test_mxfp4_case(fn, "mx_g128_m8_dflash_n144_k256",  8, 144, 256, 128, 0, true,  true,  0, 0, 605);
    test_mxfp4_case(fn, "mx_g128_m16_tm16_unalign",    16,  80, 256, 128, 3, true,  false, 0, 0, 606);
    test_mxfp4_case(fn, "mx_g128_m25_tm32_n144",       25, 144, 256, 128, 0, false, false, 0, 0, 607);
    test_mxfp4_case(fn, "mx_g128_m65_tm64_wide_exp",   65, 144, 256, 128, 0, true,  true,  0, 0, 608);
    test_mxfp4_case(fn, "mx_g128_m600_tm64_gm2",      600, 144, 256, 128, 0, false, false, 0, 0, 609);

    /* Group=32 (ERNIE-5.5 / non-128 K multiples) */
    test_mxfp4_case(fn, "mx_g32_m1_n48_k96",            1,  48,  96,  32, 0, false, false, 0, 0, 610);
    test_mxfp4_case(fn, "mx_g32_m8_n80_k32",            8,  80,  32,  32, 0, false, false, 0, 0, 611);
    test_mxfp4_case(fn, "mx_g32_m65_n144_k160",        65, 144, 160,  32, 4, false, true,  0, 0, 612);

    /* Non-multiple-of-16 N edge shapes */
    test_mxfp4_case(fn, "mx_g128_m4_n1_k256",           4,   1, 256, 128, 0, false, false, 0, 0, 615);
    test_mxfp4_case(fn, "mx_g128_m5_n17_k256",          5,  17, 256, 128, 0, false, false, 0, 0, 616);
    test_mxfp4_case(fn, "mx_g32_m17_n63_k96",          17,  63,  96,  32, 0, false, false, 0, 0, 617);
    test_mxfp4_case(fn, "mx_g128_m65_n65_k256",        65,  65, 256, 128, 0, true,  false, 0, 0, 618);

    /* ParoQuant multi-part pb1 / pb2 */
    test_mxfp4_case(fn, "mx_g128_pb_2part_m8",          8, 128, 256, 128, 0, true,  false, 48,  0, 613);
    test_mxfp4_case(fn, "mx_g128_pb_3part_m65",        65, 160, 256, 128, 0, true,  false, 48, 96, 614);

    /* E8M0=255 NaN + negative guards */
    test_e8m0_nan_and_guards(fn);

    std::printf("v10_mxfp4_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

