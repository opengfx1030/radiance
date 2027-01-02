/* v10_iqr_prefill_device_test.cpp -- live gfx900 (MI25) parity & guard test for libv10's
 * optimized MAD-trellis (iqr_tiled_kernel) and kSigned i4 / kTable t4 (iqr_s4_tiled_m64_kernel)
 * prefill GEMM paths.
 *
 * Verifies exact bit-level bf16 parity against CPU reference across:
 *   - MAD Trellis B in {2, 3, 4, 5}, L=16, scale in {kRowF32, kBf16, kE4m3Tensor}
 *   - TM in {16, 32, 64}, M in {16, 17, 32, 33, 64, 65, 540} (including 8-wide L2 swizzle partial tail)
 *   - Non-multiple-of-64 N (16, 48, 80, 144), multiple K (128, 256, 384), unaligned A pitch (a_ld % 16 != 0)
 *   - kSigned i4 and kTable t4 across M in {33, 64, 65, 540}, unaligned A pitch, N in {16, 80, 144}
 *   - Negative guards: M > 65535*64 (RAD_E_SHAPE) and stride > INT32_MAX (RAD_E_STRIDE)
 *   - Clean exit 77 skip when no gfx900 GPU is visible.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>

#include "rad_abi.h"
#include "v10_iqr.h"

namespace {

using namespace v10_iqr;

using GemmFn = int (*)(const RadArgs*, RadStream);

static int g_pass = 0;
static int g_fail = 0;

static void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

static uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + round_bias) >> 16);
}

static float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float host_e4m3_to_f32(uint8_t u) {
    const uint32_t s = (u >> 7) & 1u;
    const uint32_t e = (u >> 3) & 15u;
    const uint32_t m = u & 7u;
    if (e == 15u && m == 7u) return NAN;
    float v = (e == 0u) ? std::ldexp((float)m, -9) : std::ldexp((float)(8u + m), (int)e - 10);
    return s ? -v : v;
}

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

/* Decode one 16x128 MAD trellis tile from v10 SOA layout on CPU (exact match to MadDec). */
static void host_decode_mad_tile(const uint8_t* W, uint32_t B, uint32_t L, uint32_t nkb,
                                 uint32_t rt, uint32_t kb, uint32_t mA, uint32_t mB,
                                 int8_t out16x128[16][128]) {
    const uint32_t ND = 2u * B;
    const uint32_t CB = 16u * B;
    const uint32_t NC_D = B / 2u;
    const size_t UNIT_B = 256u * (size_t)(B + 1u);
    const uint8_t* unit = W + ((size_t)rt * nkb + kb) * UNIT_B;

    auto field_bits = [&](const uint32_t* d, uint32_t o, uint32_t n) -> uint32_t {
        const uint32_t q = o >> 5;
        const uint32_t s = o & 31u;
        const uint32_t m = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
        if (s + n <= 32u) return (d[q] >> s) & m;
        const uint32_t hi = (q + 1u < ND) ? d[q + 1u] : 0u;
        return ((d[q] >> s) | (hi << (32u - s))) & m;
    };

    for (uint32_t sub = 0; sub < 32u; ++sub) {
        uint32_t d[16] = {};
        uint32_t p[2] = {};
        for (uint32_t c = 0; c < NC_D; ++c) {
            const uint32_t* src = (const uint32_t*)(unit + ((size_t)c * 32u + sub) * 16u);
            for (uint32_t k = 0; k < 4u; ++k) d[c * 4u + k] = src[k];
        }
        if (B & 1u) {
            const uint32_t* src = (const uint32_t*)(unit + ((size_t)NC_D * 32u + sub) * 16u);
            d[NC_D * 4u + 0u] = src[0];
            d[NC_D * 4u + 1u] = src[1];
            p[0] = src[2];
            p[1] = src[3];
        } else {
            const uint32_t* src = (const uint32_t*)(unit + (size_t)NC_D * 512u + (size_t)sub * 8u);
            p[0] = src[0];
            p[1] = src[1];
        }
        for (uint32_t q = 0; q < 16u; ++q) {
            const uint32_t r = 15u - q;
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t pos = e * CB + q * B;
                const uint32_t own = CB - q * B;
                uint32_t st = 0;
                if (L <= own) {
                    st = field_bits(d, pos, L);
                } else {
                    const uint32_t tail = (p[e >> 1] >> ((e & 1u) * 16u)) & ((1u << (L - own)) - 1u);
                    st = field_bits(d, pos, own) | (tail << own);
                }
                const uint32_t h = (((st & 0xFFFFFFu) * (mA & 0xFFFFFFu)) + mB) & 0x3F3F3F3Fu;
                int32_t s = -126;
                s += (int32_t)((h >>  0) & 0xFFu);
                s += (int32_t)((h >>  8) & 0xFFu);
                s += (int32_t)((h >> 16) & 0xFFu);
                s += (int32_t)((h >> 24) & 0xFFu);
                out16x128[r][sub * 4u + e] = (int8_t)s;
            }
        }
    }
}

static bool test_trellis_case(GemmFn fn, const char* name, uint32_t B, uint32_t sc_kind,
                              int M, int N, int K, int a_pad, uint32_t seed) {
    const int nkb = K / 128;
    const int a_ld = K + a_pad;
    const int sa_ld = nkb + (a_pad ? 2 : 0);
    const int y_ld = N + (a_pad ? 4 : 0);
    const Form f{ kTrellisMad, B, 0u, 16u, 0u, sc_kind, 4u, 0u };
    const uint32_t ww = word(f);
    const size_t wb = weight_bytes(f, N, K);
    const size_t sb = scale_bytes(f, N, K);

    std::vector<int8_t> hA((size_t)M * a_ld, 0);
    std::vector<float> hAS((size_t)M * sa_ld, 0.0f);
    std::vector<uint8_t> hW(wb, 0);
    std::vector<uint8_t> hS(sb, 0);

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) hA[(size_t)m * a_ld + k] = (int8_t)((int)(xorshift32(seed) % 255) - 127);
        for (int g = 0; g < nkb; ++g) hAS[(size_t)m * sa_ld + g] = ((int)(xorshift32(seed) % 19) - 9) * 0.003f + 0.01f;
    }
    for (size_t i = 0; i < wb; ++i) hW[i] = (uint8_t)(xorshift32(seed) & 0xFFu);
    uint32_t* ab = (uint32_t*)(hW.data() + aux_off(f, N, K));
    ab[0] = 0x00A5B37Du;
    ab[1] = 0x13572468u;

    if (sc_kind == kRowF32) {
        float* rs = (float*)hS.data();
        for (int n = 0; n < N; ++n) rs[n] = ((int)(xorshift32(seed) % 15) - 7) * 0.01f + 0.05f;
        float* cf = (float*)(hS.data() + cf_off(f, N, K));
        for (int g = 0; g < nkb; ++g) cf[g] = 0.02f + (float)(g % 7) * 0.005f;
    } else if (sc_kind == kBf16) {
        uint16_t* bs = (uint16_t*)hS.data();
        for (size_t i = 0; i < sb / 2u; ++i)
            bs[i] = host_f32_to_bf16(((int)(xorshift32(seed) % 17) - 8) * 0.004f + 0.02f);
    } else {
        for (size_t i = 0; i < (size_t)N * nkb; ++i) {
            uint8_t code = (uint8_t)(xorshift32(seed) & 0x7Eu);
            if ((code & 0x7Fu) == 0x7Fu) code = 0x38u;
            hS[i] = code;
        }
        float* s2 = (float*)(hS.data() + s2_off(f, N, K));
        s2[0] = 0.015f;
    }

    /* Reference CPU matmul (exact float accumulation order). */
    std::vector<float> acc((size_t)M * N, 0.0f);
    for (int rt = 0; rt < N / 16; ++rt) {
        for (int kb = 0; kb < nkb; ++kb) {
            int8_t tile[16][128];
            host_decode_mad_tile(hW.data(), B, 16u, (uint32_t)nkb, (uint32_t)rt, (uint32_t)kb,
                                 ab[0], ab[1], tile);
            float sb_v[16];
            for (int r = 0; r < 16; ++r) {
                if (sc_kind == kRowF32) {
                    const float* cf = (const float*)(hS.data() + cf_off(f, N, K));
                    sb_v[r] = cf[kb];
                } else if (sc_kind == kBf16) {
                    const uint16_t* bs = (const uint16_t*)hS.data();
                    sb_v[r] = host_bf16_to_f32(bs[((size_t)rt * nkb + kb) * 16u + r]);
                } else {
                    const float* s2 = (const float*)(hS.data() + s2_off(f, N, K));
                    const uint8_t c = hS[((size_t)rt * nkb + kb) * 16u + r];
                    sb_v[r] = host_bf16_to_f32(host_f32_to_bf16(s2[0] * host_e4m3_to_f32(c)));
                }
            }
            for (int m = 0; m < M; ++m) {
                const float sa = hAS[(size_t)m * sa_ld + kb];
                const int8_t* ar = hA.data() + (size_t)m * a_ld + (size_t)kb * 128u;
                for (int r = 0; r < 16; ++r) {
                    int32_t dot = 0;
                    for (int k = 0; k < 128; ++k) dot += (int32_t)ar[k] * (int32_t)tile[r][k];
                    acc[(size_t)m * N + (rt * 16 + r)] += (float)dot * (sb_v[r] * sa);
                }
            }
        }
    }
    std::vector<uint16_t> hRef((size_t)M * N, 0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const float rs = (sc_kind == kRowF32) ? ((const float*)hS.data())[n] : 1.0f;
            hRef[(size_t)m * N + n] = host_f32_to_bf16(acc[(size_t)m * N + n] * rs);
        }
    }

    /* Run GPU kernel. */
    void *dA = nullptr, *dAS = nullptr, *dW = nullptr, *dS = nullptr, *dY = nullptr;
    check_hip(hipMalloc(&dA, hA.size()), "dA");
    check_hip(hipMalloc(&dAS, hAS.size() * 4), "dAS");
    check_hip(hipMalloc(&dW, wb), "dW");
    check_hip(hipMalloc(&dS, sb), "dS");
    check_hip(hipMalloc(&dY, (size_t)M * y_ld * 2), "dY");
    check_hip(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice), "cpA");
    check_hip(hipMemcpy(dAS, hAS.data(), hAS.size() * 4, hipMemcpyHostToDevice), "cpAS");
    check_hip(hipMemcpy(dW, hW.data(), wb, hipMemcpyHostToDevice), "cpW");
    check_hip(hipMemcpy(dS, hS.data(), sb, hipMemcpyHostToDevice), "cpS");
    check_hip(hipMemset(dY, 0xCC, (size_t)M * y_ld * 2), "msY");

    RadTensor t[5] = {};
    t[0] = { dA, RAD_I8, 2, {M, K}, {a_ld, 1} };
    t[1] = { dAS, RAD_F32, 2, {M, nkb}, {sa_ld, 1} };
    t[2] = { dW, V10_DT_IQR_W | ww, 2, {N, K}, {K, 1} };
    t[3] = { dS, V10_DT_IQR_S | ww, 2, {N, nkb}, {nkb, 1} };
    t[4] = { dY, RAD_BF16, 2, {M, N}, {y_ld, 1} };
    RadParam ps[5] = {
        RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
        RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
    };
    RadArgs args{};
    args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;

    hipStream_t st = nullptr;
    check_hip(hipStreamCreate(&st), "st");
    const int rc = fn(&args, (RadStream)st);
    check_hip(hipStreamSynchronize(st), "sync");

    std::vector<uint16_t> hOut((size_t)M * y_ld, 0);
    check_hip(hipMemcpy(hOut.data(), dY, hOut.size() * 2, hipMemcpyDeviceToHost), "cpY");

    int mism = 0;
    if (rc != RAD_OK) {
        std::fprintf(stderr, "FAIL [%s]: rc=%d\n", name, rc);
        mism = 1;
    } else {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const uint16_t got = hOut[(size_t)m * y_ld + n];
                const uint16_t exp = hRef[(size_t)m * N + n];
                if (got != exp) {
                    if (mism < 5)
                        std::fprintf(stderr, "FAIL [%s] m=%d n=%d got=0x%04x (%g) exp=0x%04x (%g)\n",
                                     name, m, n, got, host_bf16_to_f32(got), exp, host_bf16_to_f32(exp));
                    ++mism;
                }
            }
        }
    }

    (void)hipStreamDestroy(st);
    (void)hipFree(dA); (void)hipFree(dAS); (void)hipFree(dW); (void)hipFree(dS); (void)hipFree(dY);
    if (mism == 0) { std::printf("PASS [%s]\n", name); ++g_pass; return true; }
    ++g_fail;
    return false;
}

static bool test_s4_t4_case(GemmFn fn, const char* name, bool is_table,
                            int M, int N, int K, int a_pad, uint32_t seed) {
    const int G = K / 128;
    const int a_ld = K + a_pad;
    const int sa_ld = G + (a_pad ? 2 : 0);
    const int y_ld = N + (a_pad ? 4 : 0);
    const Form f{ is_table ? kTable : kSigned, 4u, 0u, 0u, 0u, kBf16, 0u, 0u };
    const uint32_t ww = word(f);
    const size_t wb = weight_bytes(f, N, K);
    const size_t sb = scale_bytes(f, N, K);

    std::vector<int8_t> hA((size_t)M * a_ld, 0);
    std::vector<float> hAS((size_t)M * sa_ld, 0.0f);
    std::vector<uint8_t> hW(wb, 0);
    std::vector<uint16_t> hS(sb / 2u, 0);

    static const int8_t kLut16[16] = { -115, -92, -73, -55, -39, -24, -12, -3, 3, 12, 24, 39, 55, 73, 92, 115 };
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) hA[(size_t)m * a_ld + k] = (int8_t)((int)(xorshift32(seed) % 255) - 127);
        for (int g = 0; g < G; ++g) hAS[(size_t)m * sa_ld + g] = ((int)(xorshift32(seed) % 17) - 8) * 0.0025f + 0.01f;
    }
    const size_t b_rb = (size_t)K / 2u;
    std::vector<uint8_t> hRawNib((size_t)N * K, 0);
    for (int n = 0; n < N; ++n) {
        uint32_t* wdw = (uint32_t*)(hW.data() + (size_t)n * b_rb);
        for (int k0 = 0; k0 < K; k0 += 8) {
            uint32_t raw8 = 0u;
            for (int j = 0; j < 8; ++j) {
                const uint32_t nib = xorshift32(seed) & 0xFu;
                hRawNib[(size_t)n * K + k0 + j] = (uint8_t)nib;
                raw8 |= nib << (4 * j);
            }
            wdw[k0 >> 3] = is_table ? t4_pack8(raw8) : i4_pack8(raw8);
        }
        for (int g = 0; g < G; ++g)
            hS[(size_t)n * G + g] = host_f32_to_bf16(((int)(xorshift32(seed) % 15) - 7) * 0.005f + 0.02f);
    }
    if (is_table) {
        std::memcpy(hW.data() + aux_off(f, N, K), kLut16, 16);
    }

    std::vector<uint16_t> hRef((size_t)M * N, 0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int g = 0; g < G; ++g) {
                int32_t dot = 0;
                for (int k = 0; k < 128; ++k) {
                    const int col = g * 128 + k;
                    const uint8_t nib = hRawNib[(size_t)n * K + col];
                    const int8_t wv = is_table ? kLut16[nib] : (int8_t)((int)((nib & 8u) ? (nib | 0xF0u) : nib));
                    dot += (int32_t)hA[(size_t)m * a_ld + col] * (int32_t)wv;
                }
                const float sa = hAS[(size_t)m * sa_ld + g];
                const float sb_v = host_bf16_to_f32(hS[(size_t)n * G + g]);
                acc = acc + ((float)dot * sa) * sb_v;
            }
            hRef[(size_t)m * N + n] = host_f32_to_bf16(acc);
        }
    }

    void *dA = nullptr, *dAS = nullptr, *dW = nullptr, *dS = nullptr, *dY = nullptr;
    check_hip(hipMalloc(&dA, hA.size()), "dA");
    check_hip(hipMalloc(&dAS, hAS.size() * 4), "dAS");
    check_hip(hipMalloc(&dW, wb), "dW");
    check_hip(hipMalloc(&dS, sb), "dS");
    check_hip(hipMalloc(&dY, (size_t)M * y_ld * 2), "dY");
    check_hip(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice), "cpA");
    check_hip(hipMemcpy(dAS, hAS.data(), hAS.size() * 4, hipMemcpyHostToDevice), "cpAS");
    check_hip(hipMemcpy(dW, hW.data(), wb, hipMemcpyHostToDevice), "cpW");
    check_hip(hipMemcpy(dS, hS.data(), sb, hipMemcpyHostToDevice), "cpS");
    check_hip(hipMemset(dY, 0xCC, (size_t)M * y_ld * 2), "msY");

    RadTensor t[5] = {};
    t[0] = { dA, RAD_I8, 2, {M, K}, {a_ld, 1} };
    t[1] = { dAS, RAD_F32, 2, {M, G}, {sa_ld, 1} };
    t[2] = { dW, V10_DT_IQR_W | ww, 2, {N, K}, {K, 1} };
    t[3] = { dS, V10_DT_IQR_S | ww, 2, {N, G}, {G, 1} };
    t[4] = { dY, RAD_BF16, 2, {M, N}, {y_ld, 1} };
    RadParam ps[5] = {
        RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
        RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
    };
    RadArgs args{};
    args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;

    hipStream_t st = nullptr;
    check_hip(hipStreamCreate(&st), "st");
    const int rc = fn(&args, (RadStream)st);
    check_hip(hipStreamSynchronize(st), "sync");

    std::vector<uint16_t> hOut((size_t)M * y_ld, 0);
    check_hip(hipMemcpy(hOut.data(), dY, hOut.size() * 2, hipMemcpyDeviceToHost), "cpY");

    int mism = 0;
    if (rc != RAD_OK) {
        std::fprintf(stderr, "FAIL [%s]: rc=%d\n", name, rc);
        mism = 1;
    } else {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const uint16_t got = hOut[(size_t)m * y_ld + n];
                const uint16_t exp = hRef[(size_t)m * N + n];
                if (got != exp) {
                    if (mism < 5)
                        std::fprintf(stderr, "FAIL [%s] m=%d n=%d got=0x%04x (%g) exp=0x%04x (%g)\n",
                                     name, m, n, got, host_bf16_to_f32(got), exp, host_bf16_to_f32(exp));
                    ++mism;
                }
            }
        }
    }

    (void)hipStreamDestroy(st);
    (void)hipFree(dA); (void)hipFree(dAS); (void)hipFree(dW); (void)hipFree(dS); (void)hipFree(dY);
    if (mism == 0) { std::printf("PASS [%s]\n", name); ++g_pass; return true; }
    ++g_fail;
    return false;
}

static void test_neg_guards(GemmFn fn) {
    const Form f{ kSigned, 4u, 0u, 0u, 0u, kBf16, 0u, 0u };
    const uint32_t ww = word(f);
    void *dDummy = nullptr;
    check_hip(hipMalloc(&dDummy, 4096), "dummy");

    /* 1. M > 65535 * 64 must return RAD_E_SHAPE without launching. */
    {
        const int64_t M_big = 65535LL * 64LL + 1LL;
        RadTensor t[5] = {};
        t[0] = { dDummy, RAD_I8, 2, {M_big, 128}, {128, 1} };
        t[1] = { dDummy, RAD_F32, 2, {M_big, 1}, {1, 1} };
        t[2] = { dDummy, V10_DT_IQR_W | ww, 2, {16, 128}, {128, 1} };
        t[3] = { dDummy, V10_DT_IQR_S | ww, 2, {16, 1}, {1, 1} };
        t[4] = { dDummy, RAD_BF16, 2, {M_big, 16}, {16, 1} };
        RadParam ps[5] = {
            RAD_INT("M", M_big), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        const int rc = fn(&args, nullptr);
        if (rc == RAD_E_SHAPE) { std::printf("PASS [guard_m_gt_65535x64]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [guard_m_gt_65535x64]: rc=%d\n", rc); ++g_fail; }
    }

    /* 2. a_ld > INT32_MAX must return RAD_E_STRIDE without launching. */
    {
        const int64_t big_ld = (1LL << 31);
        RadTensor t[5] = {};
        t[0] = { dDummy, RAD_I8, 2, {2, 128}, {big_ld, 1} };
        t[1] = { dDummy, RAD_F32, 2, {2, 1}, {1, 1} };
        t[2] = { dDummy, V10_DT_IQR_W | ww, 2, {16, 128}, {128, 1} };
        t[3] = { dDummy, V10_DT_IQR_S | ww, 2, {16, 1}, {1, 1} };
        t[4] = { dDummy, RAD_BF16, 2, {2, 16}, {16, 1} };
        RadParam ps[5] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        const int rc = fn(&args, nullptr);
        if (rc == RAD_E_STRIDE) { std::printf("PASS [guard_a_ld_gt_int32max]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [guard_a_ld_gt_int32max]: rc=%d\n", rc); ++g_fail; }
    }

    /* 3. sa_ld > INT32_MAX must return RAD_E_STRIDE without launching. */
    {
        const int64_t big_ld = (1LL << 31);
        RadTensor t[5] = {};
        t[0] = { dDummy, RAD_I8, 2, {2, 128}, {128, 1} };
        t[1] = { dDummy, RAD_F32, 2, {2, 1}, {big_ld, 1} };
        t[2] = { dDummy, V10_DT_IQR_W | ww, 2, {16, 128}, {128, 1} };
        t[3] = { dDummy, V10_DT_IQR_S | ww, 2, {16, 1}, {1, 1} };
        t[4] = { dDummy, RAD_BF16, 2, {2, 16}, {16, 1} };
        RadParam ps[5] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        const int rc = fn(&args, nullptr);
        if (rc == RAD_E_STRIDE) { std::printf("PASS [guard_sa_ld_gt_int32max]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [guard_sa_ld_gt_int32max]: rc=%d\n", rc); ++g_fail; }
    }

    /* 4. y_ld > INT32_MAX must return RAD_E_STRIDE without launching. */
    {
        const int64_t big_ld = (1LL << 31);
        RadTensor t[5] = {};
        t[0] = { dDummy, RAD_I8, 2, {2, 128}, {128, 1} };
        t[1] = { dDummy, RAD_F32, 2, {2, 1}, {1, 1} };
        t[2] = { dDummy, V10_DT_IQR_W | ww, 2, {16, 128}, {128, 1} };
        t[3] = { dDummy, V10_DT_IQR_S | ww, 2, {16, 1}, {1, 1} };
        t[4] = { dDummy, RAD_BF16, 2, {2, 16}, {big_ld, 1} };
        RadParam ps[5] = {
            RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128),
            RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
        };
        RadArgs args{}; args.t = t; args.n_t = 5; args.p = ps; args.n_p = 5;
        const int rc = fn(&args, nullptr);
        if (rc == RAD_E_STRIDE) { std::printf("PASS [guard_y_ld_gt_int32max]\n"); ++g_pass; }
        else { std::fprintf(stderr, "FAIL [guard_y_ld_gt_int32max]: rc=%d\n", rc); ++g_fail; }
    }

    (void)hipFree(dDummy);
}

}  /* namespace */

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
    if (!h) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 1;
    }
    GemmFn fn = (GemmFn)dlsym(h, "v10_rad_gemm_iqr");
    if (!fn) {
        std::fprintf(stderr, "dlsym(v10_rad_gemm_iqr) failed\n");
        return 1;
    }

    /* MAD Trellis cases covering TM in {16, 32, 64}, B in {2, 3, 4, 5}, all scale kinds,
     * unaligned A pitch, non-multiple-of-64 N, and L2-swizzle partial tail (M=540). */
    test_trellis_case(fn, "mad_b4_rowf32_tm16_m16_n80",     4, kRowF32,     16,  80, 256, 0, 101);
    test_trellis_case(fn, "mad_b4_rowf32_tm16_m7_unalign",  4, kRowF32,      7,  80, 256, 4, 111);
    test_trellis_case(fn, "mad_b4_rowf32_tm64_m600_gm2",    4, kRowF32,    600, 144, 256, 0, 112);
    test_trellis_case(fn, "mad_b4_rowf32_tm32_m25_n144",    4, kRowF32,     25, 144, 256, 0, 102);
    test_trellis_case(fn, "mad_b4_rowf32_tm64_m65_n144",    4, kRowF32,     65, 144, 384, 0, 103);
    test_trellis_case(fn, "mad_b4_rowf32_tm64_m540_swz",    4, kRowF32,    540, 144, 256, 0, 104);
    test_trellis_case(fn, "mad_b4_rowf32_tm64_unaligned",   4, kRowF32,     70,  80, 256, 4, 105);
    test_trellis_case(fn, "mad_b3_rowf32_tm64_m540_swz",    3, kRowF32,    540, 144, 256, 0, 106);
    test_trellis_case(fn, "mad_b2_bf16_tm32_m32_n48",       2, kBf16,       32,  48, 256, 4, 107);
    test_trellis_case(fn, "mad_b5_bf16_tm64_m65_n80",       5, kBf16,       65,  80, 256, 0, 108);
    test_trellis_case(fn, "mad_b4_e4m3_tm64_m65_n80",       4, kE4m3Tensor, 65,  80, 256, 0, 109);
    test_trellis_case(fn, "mad_b4_rowf32_tm64_n16_k128",    4, kRowF32,     64,  16, 128, 0, 110);

    /* kSigned i4 and kTable t4 double-buffered prefill cases. */
    test_s4_t4_case(fn, "s4_tm64_m33_n144_k256",       false,  33, 144, 256, 0, 201);
    test_s4_t4_case(fn, "s4_tm64_m64_n80_k384",        false,  64,  80, 384, 0, 202);
    test_s4_t4_case(fn, "s4_tm64_m65_unaligned",       false,  65,  80, 256, 4, 203);
    test_s4_t4_case(fn, "s4_tm64_m540_swz_tail",       false, 540, 144, 256, 0, 204);
    test_s4_t4_case(fn, "s4_tm64_m64_n16_k128",        false,  64,  16, 128, 0, 205);
    test_s4_t4_case(fn, "t4_tm64_m33_n144_k256",       true,   33, 144, 256, 0, 206);
    test_s4_t4_case(fn, "t4_tm64_m65_unaligned",       true,   65,  80, 256, 4, 207);
    test_s4_t4_case(fn, "t4_tm64_m540_swz_tail",       true,  540, 144, 256, 0, 208);
    test_s4_t4_case(fn, "s4_tm64_m600_swz_gm2",        false, 600, 144, 256, 0, 209);
    test_s4_t4_case(fn, "t4_tm64_m600_swz_gm2",        true,  600, 144, 256, 0, 210);

    /* Negative guards. */
    test_neg_guards(fn);

    std::printf("v10_iqr_prefill_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

