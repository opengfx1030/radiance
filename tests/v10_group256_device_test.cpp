/* v10_group256_device_test.cpp -- Live gfx900 (MI25) parity & guard test for libv10
 * group=256 / IQ8R support across quantisers, plain/IQ8R i8a8 GEMM, and TP2 collectives.
 *
 * Skips cleanly (exit 77) when no gfx900 HIP device is visible.
 */
#include "device_test_util.h"
#include "rad_abi.h"
#include "rad_encoding.h"
#include "rad_planes.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace rad_devtest;

namespace {

uint64_t g_rng = 0x517cc1b727220a95ull;
uint32_t rng_u32() {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ull) >> 32);
}
float rng_f32(float lo = -1.5f, float hi = 1.5f) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00ffffffu) / (float)0x01000000u);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0)
        return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32_to_f16(float x) {
    _Float16 h = (_Float16)x;
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

std::vector<uint16_t> rand_bf16(size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng_f32(lo, hi));
    return v;
}
std::vector<float> rand_f32(size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng_f32(lo, hi);
    return v;
}
std::vector<int8_t> rand_i8(size_t n) {
    std::vector<int8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (int8_t)((int)(rng_u32() % 255u) - 127);
    return v;
}
std::vector<uint8_t> rand_u8(size_t n, uint8_t lo = 1, uint8_t hi = 255) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = (uint8_t)(lo + (rng_u32() % (uint32_t)(hi - lo + 1)));
    return v;
}

int g_pass = 0;
int g_fail = 0;

void fail_msg(const char* name, const char* msg) {
    std::fprintf(stderr, "FAIL [%s]: %s\n", name, msg);
    ++g_fail;
}
void pass_msg(const char* name) {
    std::printf("PASS [%s]\n", name);
    ++g_pass;
}

const RadKernelInfo* find_row(const KernelPlugin& p, const char* row_name) {
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        if (k && k->name && std::strcmp(k->name, row_name) == 0) return k;
    }
    return nullptr;
}
const RadKernelInfo* find_op(const KernelPlugin& p, const char* op_name) {
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        if (k && k->op && std::strcmp(k->op, op_name) == 0) return k;
    }
    return nullptr;
}

/* Compare quantized int8 codes and f32 scales against libref.
 * Allows <= 1 LSB code diff on half-way tie-breaks and <= 1e-5 relative scale diff. */
bool check_i8_scale_parity(const char* name,
                           const std::vector<int8_t>& q_got, const std::vector<int8_t>& q_ref,
                           const std::vector<float>& s_got, const std::vector<float>& s_ref,
                           int max_code_diff_allow = 1, float max_scale_rel = 1e-5f) {
    if (q_got.size() != q_ref.size() || s_got.size() != s_ref.size()) {
        fail_msg(name, "output vector size mismatch");
        return false;
    }
    int worst_q = 0;
    size_t n_diff = 0;
    for (size_t i = 0; i < q_got.size(); ++i) {
        int d = std::abs((int)q_got[i] - (int)q_ref[i]);
        if (d > 0) ++n_diff;
        if (d > worst_q) worst_q = d;
    }
    float worst_s = 0.0f;
    for (size_t i = 0; i < s_got.size(); ++i) {
        if (!std::isfinite(s_got[i]) || !std::isfinite(s_ref[i])) {
            fail_msg(name, "non-finite scale");
            return false;
        }
        float denom = std::max(1e-7f, std::fabs(s_ref[i]));
        float rel = std::fabs(s_got[i] - s_ref[i]) / denom;
        if (rel > worst_s) worst_s = rel;
    }
    if (worst_q > max_code_diff_allow || worst_s > max_scale_rel) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "worst_q=%d (n_diff=%zu/%zu, allow=%d) worst_scale_rel=%.3e (allow=%.3e)",
                      worst_q, n_diff, q_got.size(), max_code_diff_allow, worst_s, max_scale_rel);
        fail_msg(name, buf);
        return false;
    }
    return true;
}

bool check_bf16_parity(const char* name,
                       const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                       float max_abs_tol, float max_rel_tol = 2e-2f) {
    if (got.size() != ref.size()) {
        fail_msg(name, "bf16 size mismatch");
        return false;
    }
    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = bf16_to_f32(got[i]);
        float r = bf16_to_f32(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            fail_msg(name, "non-finite bf16 output");
            return false;
        }
        float a = std::fabs(g - r);
        float rel = a / std::max(1e-3f, std::fabs(r));
        if (a > worst_abs) worst_abs = a;
        if (rel > worst_rel) worst_rel = rel;
        if (a > max_abs_tol && rel > max_rel_tol) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "idx=%zu got=%.6f ref=%.6f abs=%.6f (tol %.6f) rel=%.4e",
                          i, g, r, a, max_abs_tol, rel);
            fail_msg(name, buf);
            return false;
        }
    }
    return true;
}

RadEncoding make_iq8r_enc(int64_t group, uint32_t s2_dt, bool rot) {
    RadEncoding enc{};
    std::snprintf(enc.scheme, RAD_ENC_STR, "affine");
    if (rot) std::snprintf(enc.transform, RAD_ENC_STR, "fwht128");
    enc.n_planes = 3;
    std::snprintf(enc.plane[0].role, RAD_ENC_STR, "codes");
    enc.plane[0].kind = RAD_PLANE_TILED;
    enc.plane[0].dtype = RAD_I8;
    enc.plane[0].block[0] = 1;
    enc.plane[0].block[1] = 1;

    std::snprintf(enc.plane[1].role, RAD_ENC_STR, "scale");
    enc.plane[1].kind = RAD_PLANE_TILED;
    enc.plane[1].dtype = RAD_U8;
    enc.plane[1].block[0] = 1;
    enc.plane[1].block[1] = group;

    std::snprintf(enc.plane[2].role, RAD_ENC_STR, "scale.1");
    enc.plane[2].kind = RAD_PLANE_TILED;
    enc.plane[2].dtype = s2_dt;
    enc.plane[2].block[0] = 1;
    enc.plane[2].block[1] = 0;
    return enc;
}

RadEncoding make_single_i8_enc(int64_t group, uint32_t s_dt, bool rot) {
    RadEncoding enc{};
    std::snprintf(enc.scheme, RAD_ENC_STR, "affine");
    if (rot) std::snprintf(enc.transform, RAD_ENC_STR, "fwht128");
    enc.n_planes = 2;
    std::snprintf(enc.plane[0].role, RAD_ENC_STR, "codes");
    enc.plane[0].kind = RAD_PLANE_TILED;
    enc.plane[0].dtype = RAD_I8;
    enc.plane[0].block[0] = 1;
    enc.plane[0].block[1] = 1;

    std::snprintf(enc.plane[1].role, RAD_ENC_STR, "scale");
    enc.plane[1].kind = RAD_PLANE_TILED;
    enc.plane[1].dtype = s_dt;
    enc.plane[1].block[0] = 1;
    enc.plane[1].block[1] = group;
    return enc;
}

/* ================================================================== 1. Layout hooks */
void test_layout_hooks(const KernelPlugin& v10) {
    const RadKernelInfo* kg256 = find_row(v10, "v10_gemm_i8a8_g256");
    const RadKernelInfo* kg128 = find_row(v10, "v10_gemm_i8a8");
    if (!kg256 || !kg128 || !kg256->layout || !kg256->relayout || !kg256->unrelayout ||
        !kg128->layout || !kg128->relayout || !kg128->unrelayout) {
        fail_msg("layout_rows_present", "missing v10_gemm_i8a8 / v10_gemm_i8a8_g256 layout hooks");
        return;
    }

    const int64_t N = 37, K = 768, grp = 256, G = K / grp;
    const RadParam ps[] = {
        RAD_INT("M", 1), RAD_INT("N", N), RAD_INT("K", K),
        RAD_INT("group", grp), RAD_STR("dtype", "i8a8h")
    };

    const uint32_t s2_dts[3] = { RAD_BF16, RAD_F16, RAD_F32 };
    for (uint32_t s2_dt : s2_dts) {
        for (int rev = 0; rev < 2; ++rev) {
            RadEncoding enc = make_iq8r_enc(grp, s2_dt, true);
            std::vector<int8_t> codes = rand_i8((size_t)(N * K));
            std::vector<uint8_t> s1 = rand_u8((size_t)(N * G));
            std::vector<uint8_t> s2_bytes((size_t)(N * (s2_dt == RAD_F32 ? 4 : 2)));
            for (size_t i = 0; i < s2_bytes.size(); ++i) s2_bytes[i] = (uint8_t)(rng_u32() & 0xffu);

            /* Codes operand -> RAD_E_UNSUPPORTED (canonical row-major kept) */
            int sel_b[1] = { 0 };
            RadTensor tb[1] = { tens(codes.data(), RAD_I8, { N, K }) };
            RadLayout lay_b{};
            int rc = kg256->layout(ps, 5, 2, &enc, sel_b, tb, 1, &lay_b);
            if (rc != RAD_E_UNSUPPORTED) {
                fail_msg("layout_iq8r_codes", "expected RAD_E_UNSUPPORTED for IL_B");
                return;
            }

            /* Bscale operand -> RAD_OK with tag "rad.planes", bit-exact relayout/unrelayout */
            int sel_s[2] = { rev ? 2 : 1, rev ? 1 : 2 };
            RadTensor ts[2];
            ts[rev ? 1 : 0] = tens(s1.data(), RAD_U8, { N, G });
            ts[rev ? 0 : 1] = tens(s2_bytes.data(), s2_dt, { N, 1 });
            RadLayout lay_s{};
            rc = kg256->layout(ps, 5, 3, &enc, sel_s, ts, 2, &lay_s);
            if (rc != RAD_OK || !lay_s.tag || std::strcmp(lay_s.tag, RAD_PLANES_TAG) != 0 ||
                lay_s.rank != 1 || lay_s.bytes <= 0) {
                fail_msg("layout_iq8r_bscale", "expected RAD_OK + rad.planes layout");
                return;
            }

            std::vector<uint8_t> packed((size_t)lay_s.bytes, 0xA5);
            rc = kg256->relayout(ps, 5, 3, &enc, sel_s, ts, 2, packed.data(), lay_s.bytes);
            if (rc != RAD_OK) {
                fail_msg("relayout_iq8r_bscale", "relayout failed");
                return;
            }

            std::vector<uint8_t> s1_out((size_t)(N * G), 0);
            std::vector<uint8_t> s2_out(s2_bytes.size(), 0);
            RadTensor ts_out[2];
            ts_out[rev ? 1 : 0] = tens(s1_out.data(), RAD_U8, { N, G });
            ts_out[rev ? 0 : 1] = tens(s2_out.data(), s2_dt, { N, 1 });
            rc = kg256->unrelayout(ps, 5, 3, &enc, sel_s, packed.data(), lay_s.bytes, ts_out, 2);
            if (rc != RAD_OK || s1_out != s1 || s2_out != s2_bytes) {
                fail_msg("unrelayout_iq8r_bscale", "unrelayout roundtrip mismatch");
                return;
            }
        }
    }

    /* Negative layout guards */
    {
        RadEncoding bad_tr = make_iq8r_enc(grp, RAD_BF16, false);
        int sel_s[2] = { 1, 2 };
        std::vector<uint8_t> s1((size_t)(N * G), 1);
        std::vector<uint16_t> s2((size_t)N, 0x3f80);
        RadTensor ts[2] = { tens(s1.data(), RAD_U8, { N, G }), tens(s2.data(), RAD_BF16, { N, 1 }) };
        RadLayout lay{};
        if (kg256->layout(ps, 5, 3, &bad_tr, sel_s, ts, 2, &lay) != RAD_E_DTYPE) {
            fail_msg("layout_neg_transform", "expected RAD_E_DTYPE for unrotated weight under i8a8h");
            return;
        }
        RadEncoding good = make_iq8r_enc(grp, RAD_BF16, true);
        if (kg256->layout(ps, 5, 3, &good, sel_s, ts, 2, nullptr) != RAD_E_INVAL) {
            fail_msg("layout_neg_null_out", "expected RAD_E_INVAL when out == nullptr");
            return;
        }
        const RadParam bad_k[] = {
            RAD_INT("M", 1), RAD_INT("N", N), RAD_INT("K", 384),
            RAD_INT("group", 256), RAD_STR("dtype", "i8a8h")
        };
        if (kg256->layout(bad_k, 5, 3, &good, sel_s, ts, 2, &lay) != RAD_E_SHAPE) {
            fail_msg("layout_neg_k384", "expected RAD_E_SHAPE for K=384, group=256");
            return;
        }
    }

    /* Single-level scale layout keeps canonical row-major (RAD_E_UNSUPPORTED) for valid encoding */
    {
        RadEncoding s1_enc = make_single_i8_enc(grp, RAD_BF16, true);
        int sel1[1] = { 1 };
        std::vector<uint16_t> sc((size_t)(N * G), 0x3f80);
        RadTensor ts1[1] = { tens(sc.data(), RAD_BF16, { N, G }) };
        RadLayout lay{};
        if (kg256->layout(ps, 5, 3, &s1_enc, sel1, ts1, 1, &lay) != RAD_E_UNSUPPORTED) {
            fail_msg("layout_single_level_g256", "expected RAD_E_UNSUPPORTED for single-level scale");
            return;
        }
    }

    pass_msg("layout_hooks_iq8r_roundtrip_and_guards");
}

/* ================================================================== 2. had_quant_act_i8g */
void test_had_quant_act(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* kv256 = find_row(v10, "v10_had_quant_act_i8g_g256");
    const RadKernelInfo* kv128 = find_row(v10, "v10_had_quant_act_i8g");
    const RadKernelInfo* kref  = find_op(ref, "had_quant_act_i8g");
    if (!kv256 || !kv128 || !kref) {
        fail_msg("had_quant_act_rows", "missing rows");
        return;
    }

    struct Case { int64_t M, n, grp; bool zero_row; int64_t x_pad, q_pad, s_pad; const char* tag; };
    const Case cases[] = {
        { 1,  256, 256, false, 0, 0, 0, "had_g256_m1_n256" },
        { 5,  256, 256, true,  0, 0, 0, "had_g256_m5_n256_zero" },
        { 7,  768, 256, false, 0, 0, 0, "had_g256_m7_n768_odd_ng" },
        { 3,  768, 256, false, 2, 2, 1, "had_g256_m3_n768_unaligned_pitch" },
        { 4, 4096, 256, false, 0, 0, 0, "had_g256_m4_n4096_thr512" },
        { 3, 5120, 256, true,  0, 0, 0, "had_g256_m3_n5120_q38" },
        { 3,  128, 128, false, 0, 0, 0, "had_g128_m3_n128_nonreg" },
        { 4,  256, 128, false, 0, 0, 0, "had_g128_m4_n256_nonreg" },
        { 3,  384, 128, false, 0, 0, 0, "had_g128_m3_n384_nonreg" },
        { 2, 2048, 128, false, 0, 0, 0, "had_g128_m2_n2048_nonreg" },
    };

    for (const auto& c : cases) {
        const int64_t nsc = c.n / c.grp;
        const int64_t x_ld = c.n + c.x_pad;
        const int64_t q_ld = c.n + c.q_pad;
        const int64_t s_ld = nsc + c.s_pad;

        std::vector<uint16_t> hx = rand_bf16((size_t)(c.M * x_ld));
        if (c.zero_row && c.M >= 2) {
            for (int64_t j = 0; j < c.n; ++j) hx[(size_t)(1 * x_ld + j)] = 0;
        }
        std::vector<int8_t> hq_ref((size_t)(c.M * q_ld), 0);
        std::vector<float>  hs_ref((size_t)(c.M * s_ld), 0.0f);

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", c.grp), RAD_STR("dtype", "bf16")
        };
        {
            RadTensor ts[3] = {
                tens(hx.data(), RAD_BF16, { c.M, c.n }, { x_ld, 1 }),
                tens(hq_ref.data(), RAD_I8, { c.M, c.n }, { q_ld, 1 }),
                tens(hs_ref.data(), RAD_F32, { c.M, nsc }, { s_ld, 1 }),
            };
            RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 4;
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); return; }
        }

        Device<uint16_t> dx(hx);
        Device<int8_t>   dq(std::vector<int8_t>((size_t)(c.M * q_ld), 0));
        Device<float>    ds(std::vector<float>((size_t)(c.M * s_ld), 0.0f));
        {
            RadTensor ts[3] = {
                tens(dx.p, RAD_BF16, { c.M, c.n }, { x_ld, 1 }),
                tens(dq.p, RAD_I8,   { c.M, c.n }, { q_ld, 1 }),
                tens(ds.p, RAD_F32,  { c.M, nsc }, { s_ld, 1 }),
            };
            RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 4;
            const RadKernelInfo* kv = (c.grp == 256) ? kv256 : kv128;
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 launch failed"); return; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }

        auto hq_got = dq.get();
        auto hs_got = ds.get();
        std::vector<int8_t> qg, qr;
        std::vector<float>  sg, sr;
        for (int64_t m = 0; m < c.M; ++m) {
            for (int64_t j = 0; j < c.n; ++j) {
                qg.push_back(hq_got[(size_t)(m * q_ld + j)]);
                qr.push_back(hq_ref[(size_t)(m * q_ld + j)]);
            }
            for (int64_t g = 0; g < nsc; ++g) {
                sg.push_back(hs_got[(size_t)(m * s_ld + g)]);
                sr.push_back(hs_ref[(size_t)(m * s_ld + g)]);
            }
        }
        if (check_i8_scale_parity(c.tag, qg, qr, sg, sr)) pass_msg(c.tag);
    }

    /* Negative guards */
    {
        Device<uint16_t> dx(std::vector<uint16_t>(384, 0));
        Device<int8_t>   dq(std::vector<int8_t>(384, 0));
        Device<float>    ds(std::vector<float>(2, 0.0f));
        const RadParam bad_n[] = { RAD_INT("M", 1), RAD_INT("n", 384), RAD_INT("group", 256), RAD_STR("dtype", "bf16") };
        RadTensor ts[3] = { tens(dx.p, RAD_BF16, {1, 384}), tens(dq.p, RAD_I8, {1, 384}), tens(ds.p, RAD_F32, {1, 2}) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = bad_n; a.n_p = 4;
        if (kv256->launch(&a, nullptr) != RAD_E_SHAPE)
            fail_msg("had_neg_n384", "expected RAD_E_SHAPE for n=384 group=256");
        else
            pass_msg("had_neg_n384");
    }
}

/* ================================================================== 3. rmsnorm_had_quant_i8g */
void ref_unfused_rmsnorm_had_quant(const RadKernelInfo* k_had,
                                   const std::vector<uint16_t>& x,
                                   std::vector<uint16_t>* res,
                                   const uint16_t* w_bf16, const float* w_f32,
                                   int64_t M, int64_t n, int64_t grp, double eps, double wadd,
                                   std::vector<uint16_t>& y_out,
                                   std::vector<int8_t>& q_out, std::vector<float>& s_out) {
    y_out.resize((size_t)(M * n));
    for (int64_t m = 0; m < M; ++m) {
        double ss = 0.0;
        std::vector<float> xv((size_t)n);
        for (int64_t j = 0; j < n; ++j) {
            size_t idx = (size_t)(m * n + j);
            uint16_t h = x[idx];
            if (res) {
                h = f32_to_bf16(bf16_to_f32((*res)[idx]) + bf16_to_f32(x[idx]));
                (*res)[idx] = h;
            }
            float f = bf16_to_f32(h);
            xv[(size_t)j] = f;
            ss += (double)f * (double)f;
        }
        float rs = 1.0f / std::sqrt((float)(ss / (double)n) + (float)eps);
        for (int64_t j = 0; j < n; ++j) {
            float g = w_f32 ? w_f32[j] : bf16_to_f32(w_bf16[j]);
            y_out[(size_t)(m * n + j)] = f32_to_bf16(xv[(size_t)j] * rs * (g + (float)wadd));
        }
    }
    const int64_t nsc = n / grp;
    q_out.assign((size_t)(M * n), 0);
    s_out.assign((size_t)(M * nsc), 0.0f);
    const RadParam ps[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp), RAD_STR("dtype", "bf16")
    };
    RadTensor ts[3] = {
        tens(y_out.data(), RAD_BF16, { M, n }),
        tens(q_out.data(), RAD_I8,   { M, n }),
        tens(s_out.data(), RAD_F32,  { M, nsc }),
    };
    RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 4;
    if (k_had->launch(&a, nullptr) != RAD_OK) {
        std::fprintf(stderr, "FATAL: ref_had_quant_act_i8g failed in rmsnorm ref\n");
        std::exit(1);
    }
}

void test_rmsnorm_had_quant(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* kv256 = find_row(v10, "v10_rmsnorm_had_quant_i8g_g256");
    const RadKernelInfo* kv128 = find_row(v10, "v10_rmsnorm_had_quant_i8g");
    const RadKernelInfo* khad  = find_op(ref, "had_quant_act_i8g");
    if (!kv256 || !kv128 || !khad) { fail_msg("rmsnorm_rows", "missing rows"); return; }

    struct Case { int64_t M, n, grp; bool wf32, res, out_bf16, alias_y_x; double wadd; const char* tag; };
    const Case cases[] = {
        { 2,   256, 256, false, false, false, false, 0.0, "rms_g256_n256_bf16w" },
        { 3,  2048, 256, true,  true,  true,  false, 1.0, "rms_g256_n2048_f32w_res_out" },
        { 3,  5120, 256, false, true,  true,  false, 0.0, "rms_g256_n5120_q38_fast" },
        { 2,  5120, 256, false, false, true,  true,  0.0, "rms_g256_n5120_alias_yx" },
        { 2, 10240, 256, true,  true,  true,  false, 0.0, "rms_g256_n10240_fallback" },
        { 2,   128, 128, false, false, false, false, 0.0, "rms_g128_n128_nonreg" },
        { 3,  2048, 128, true,  true,  true,  false, 0.0, "rms_g128_n2048_nonreg" },
    };

    for (const auto& c : cases) {
        const int64_t nsc = c.n / c.grp;
        auto hx = rand_bf16((size_t)(c.M * c.n));
        auto hr_init = rand_bf16((size_t)(c.M * c.n));
        auto hw_bf16 = rand_bf16((size_t)c.n, 0.5f, 1.5f);
        auto hw_f32  = rand_f32((size_t)c.n, 0.5f, 1.5f);

        auto hr_ref = hr_init;
        auto hx_ref = hx;
        std::vector<int8_t>   hq_ref((size_t)(c.M * c.n), 0);
        std::vector<float>    hs_ref((size_t)(c.M * nsc), 0.0f);
        std::vector<uint16_t> hy_ref((size_t)(c.M * c.n), 0);

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", c.grp),
            RAD_STR("dtype", "bf16"), RAD_F64("eps", 1e-6), RAD_F64("wadd", c.wadd)
        };
        ref_unfused_rmsnorm_had_quant(khad, hx_ref, c.res ? &hr_ref : nullptr,
                                      c.wf32 ? nullptr : hw_bf16.data(),
                                      c.wf32 ? hw_f32.data() : nullptr,
                                      c.M, c.n, c.grp, 1e-6, c.wadd,
                                      c.alias_y_x ? hx_ref : hy_ref, hq_ref, hs_ref);

        Device<uint16_t> dx(hx), dr(hr_init), dwb(hw_bf16), dy(std::vector<uint16_t>((size_t)(c.M * c.n), 0));
        Device<float>    dwf(hw_f32), ds(std::vector<float>((size_t)(c.M * nsc), 0.0f));
        Device<int8_t>   dq(std::vector<int8_t>((size_t)(c.M * c.n), 0));
        {
            RadTensor ts[6]{};
            ts[0] = tens(dx.p, RAD_BF16, { c.M, c.n });
            if (c.res) ts[1] = tens(dr.p, RAD_BF16, { c.M, c.n });
            ts[2] = c.wf32 ? tens(dwf.p, RAD_F32, { c.n })
                           : tens(dwb.p, RAD_BF16, { c.n });
            ts[3] = tens(dq.p, RAD_I8, { c.M, c.n });
            ts[4] = tens(ds.p, RAD_F32, { c.M, nsc });
            if (c.out_bf16) ts[5] = tens(c.alias_y_x ? dx.p : dy.p, RAD_BF16, { c.M, c.n });
            RadArgs a{}; a.t = ts; a.n_t = c.out_bf16 ? 6 : 5; a.p = ps; a.n_p = 6;
            const RadKernelInfo* kv = (c.grp == 256) ? kv256 : kv128;
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 failed"); return; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }

        bool ok = check_i8_scale_parity(c.tag, dq.get(), hq_ref, ds.get(), hs_ref);
        if (ok && c.res) ok = check_bf16_parity(c.tag, dr.get(), hr_ref, 0.0f, 0.0f);
        if (ok && c.out_bf16) {
            auto ygot = c.alias_y_x ? dx.get() : dy.get();
            const auto& yref = c.alias_y_x ? hx_ref : hy_ref;
            ok = check_bf16_parity(c.tag, ygot, yref, 0.02f, 2e-2f);
        }
        if (ok) pass_msg(c.tag);
    }
}

/* ================================================================== 4. gated & gate quant */
void test_gated_and_gate(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* kv_gd256 = find_row(v10, "v10_gated_had_quant_i8g_g256");
    const RadKernelInfo* kv_gd128 = find_row(v10, "v10_gated_had_quant_i8g");
    const RadKernelInfo* kv_gt256 = find_row(v10, "v10_gate_had_quant_i8g_g256");
    const RadKernelInfo* kv_gt128 = find_row(v10, "v10_gate_had_quant_i8g");
    const RadKernelInfo* khad     = find_op(ref, "had_quant_act_i8g");
    if (!kv_gd256 || !kv_gd128 || !kv_gt256 || !kv_gt128 || !khad) {
        fail_msg("gated_gate_rows", "missing rows");
        return;
    }

    struct GdCase { int64_t M, n, grp; const char* act; bool out_bf16; const char* tag; };
    const GdCase gd_cases[] = {
        { 3,  256, 256, "silu",    true,  "gated_g256_n256_silu" },
        { 3,  768, 256, "sigmoid", true,  "gated_g256_n768_sigmoid" },
        { 2, 5120, 256, "silu",    false, "gated_g256_n5120_silu" },
        { 2,  128, 128, "silu",    true,  "gated_g128_n128_nonreg" },
        { 2,  256, 128, "sigmoid", false, "gated_g128_n256_nonreg" },
    };
    for (const auto& c : gd_cases) {
        const int64_t nsc = c.n / c.grp;
        auto hgu = rand_bf16((size_t)(c.M * 2 * c.n));
        std::vector<int8_t> hq_ref((size_t)(c.M * c.n), 0);
        std::vector<float>  hs_ref((size_t)(c.M * nsc), 0.0f);
        std::vector<uint16_t> hy_ref((size_t)(c.M * c.n), 0);
        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", c.grp),
            RAD_STR("dtype", "bf16"), RAD_STR("act", c.act)
        };
        {
            const bool is_silu = std::strcmp(c.act, "silu") == 0;
            for (int64_t m = 0; m < c.M; ++m) {
                for (int64_t j = 0; j < c.n; ++j) {
                    float g = bf16_to_f32(hgu[(size_t)(m * 2 * c.n + j)]);
                    float u = bf16_to_f32(hgu[(size_t)(m * 2 * c.n + c.n + j)]);
                    float actv = is_silu ? (g / (1.0f + std::exp(-g))) : (1.0f / (1.0f + std::exp(-g)));
                    hy_ref[(size_t)(m * c.n + j)] = f32_to_bf16(actv * u);
                }
            }
            const RadParam hps[] = { RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", c.grp), RAD_STR("dtype", "bf16") };
            RadTensor hts[3] = {
                tens(hy_ref.data(), RAD_BF16, { c.M, c.n }),
                tens(hq_ref.data(), RAD_I8, { c.M, c.n }),
                tens(hs_ref.data(), RAD_F32, { c.M, nsc }),
            };
            RadArgs ha{}; ha.t = hts; ha.n_t = 3; ha.p = hps; ha.n_p = 4;
            if (khad->launch(&ha, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); return; }
        }
        Device<uint16_t> dgu(hgu), dy(std::vector<uint16_t>((size_t)(c.M * c.n), 0));
        Device<int8_t> dq(std::vector<int8_t>((size_t)(c.M * c.n), 0));
        Device<float>  ds(std::vector<float>((size_t)(c.M * nsc), 0.0f));
        {
            RadTensor ts[4]{};
            ts[0] = tens(dgu.p, RAD_BF16, { c.M, 2 * c.n });
            ts[1] = tens(dq.p, RAD_I8, { c.M, c.n });
            ts[2] = tens(ds.p, RAD_F32, { c.M, nsc });
            if (c.out_bf16) ts[3] = tens(dy.p, RAD_BF16, { c.M, c.n });
            RadArgs a{}; a.t = ts; a.n_t = c.out_bf16 ? 4 : 3; a.p = ps; a.n_p = 5;
            const RadKernelInfo* kv = (c.grp == 256) ? kv_gd256 : kv_gd128;
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 failed"); return; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }
        bool ok = check_i8_scale_parity(c.tag, dq.get(), hq_ref, ds.get(), hs_ref);
        if (ok && c.out_bf16) ok = check_bf16_parity(c.tag, dy.get(), hy_ref, 0.02f, 2e-2f);
        if (ok) pass_msg(c.tag);
    }

    struct GtCase { int64_t M, n, grp; const char* act; bool out_bf16, inplace, pitched_g; const char* tag; };
    const GtCase gt_cases[] = {
        { 3,  256, 256, "sigmoid", true,  false, true,  "gate_g256_n256_sig_pitched" },
        { 3,  768, 256, "silu",    true,  true,  false, "gate_g256_n768_silu_inplace" },
        { 2, 2048, 256, "none",    false, false, false, "gate_g256_n2048_none" },
        { 2,  128, 128, "sigmoid", true,  false, false, "gate_g128_n128_nonreg" },
        { 2,  256, 128, "sigmoid", false, false, false, "gate_g128_n256_nonreg" },
    };
    for (const auto& c : gt_cases) {
        const int64_t nsc = c.n / c.grp;
        const int64_t g_ld = c.pitched_g ? (2 * c.n) : c.n;
        auto hg = rand_bf16((size_t)(c.M * g_ld));
        auto hx = rand_bf16((size_t)(c.M * c.n));
        auto hx_ref = hx;
        std::vector<int8_t> hq_ref((size_t)(c.M * c.n), 0);
        std::vector<float>  hs_ref((size_t)(c.M * nsc), 0.0f);
        std::vector<uint16_t> hy_ref((size_t)(c.M * c.n), 0);
        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", c.grp),
            RAD_STR("dtype", "bf16"), RAD_STR("act", c.act)
        };
        {
            std::vector<uint16_t>& ybuf = c.inplace ? hx_ref : hy_ref;
            const bool is_none = std::strcmp(c.act, "none") == 0;
            const bool is_silu = std::strcmp(c.act, "silu") == 0;
            for (int64_t m = 0; m < c.M; ++m) {
                for (int64_t j = 0; j < c.n; ++j) {
                    float g = bf16_to_f32(hg[(size_t)(m * g_ld + j)]);
                    float xv = bf16_to_f32(hx[(size_t)(m * c.n + j)]);
                    uint16_t out_h;
                    if (is_none) {
                        out_h = f32_to_bf16(g * xv);
                    } else {
                        uint16_t ab = f32_to_bf16(is_silu ? (g / (1.0f + std::exp(-g)))
                                                          : (1.0f / (1.0f + std::exp(-g))));
                        out_h = f32_to_bf16(bf16_to_f32(ab) * xv);
                    }
                    ybuf[(size_t)(m * c.n + j)] = out_h;
                }
            }
            const RadParam hps[] = { RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", c.grp), RAD_STR("dtype", "bf16") };
            RadTensor hts[3] = {
                tens(ybuf.data(), RAD_BF16, { c.M, c.n }),
                tens(hq_ref.data(), RAD_I8, { c.M, c.n }),
                tens(hs_ref.data(), RAD_F32, { c.M, nsc }),
            };
            RadArgs ha{}; ha.t = hts; ha.n_t = 3; ha.p = hps; ha.n_p = 4;
            if (khad->launch(&ha, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); return; }
        }
        Device<uint16_t> dg(hg), dx(hx), dy(std::vector<uint16_t>((size_t)(c.M * c.n), 0));
        Device<int8_t> dq(std::vector<int8_t>((size_t)(c.M * c.n), 0));
        Device<float>  ds(std::vector<float>((size_t)(c.M * nsc), 0.0f));
        {
            RadTensor ts[5]{};
            ts[0] = tens(dg.p, RAD_BF16, { c.M, c.n }, { g_ld, 1 });
            ts[1] = tens(dx.p, RAD_BF16, { c.M, c.n });
            ts[2] = tens(dq.p, RAD_I8, { c.M, c.n });
            ts[3] = tens(ds.p, RAD_F32, { c.M, nsc });
            if (c.out_bf16) ts[4] = tens(c.inplace ? dx.p : dy.p, RAD_BF16, { c.M, c.n });
            RadArgs a{}; a.t = ts; a.n_t = c.out_bf16 ? 5 : 4; a.p = ps; a.n_p = 5;
            const RadKernelInfo* kv = (c.grp == 256) ? kv_gt256 : kv_gt128;
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 failed"); return; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }
        bool ok = check_i8_scale_parity(c.tag, dq.get(), hq_ref, ds.get(), hs_ref);
        if (ok && c.out_bf16) {
            auto ygot = c.inplace ? dx.get() : dy.get();
            const auto& yref = c.inplace ? hx_ref : hy_ref;
            ok = check_bf16_parity(c.tag, ygot, yref, 0.02f, 2e-2f);
        }
        if (ok) pass_msg(c.tag);
    }
}

/* ================================================================== 5. GEMM i8a8 & IQ8R */
void test_gemm_i8a8_iq8r(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* kv256 = find_row(v10, "v10_gemm_i8a8_g256");
    const RadKernelInfo* kv128 = find_row(v10, "v10_gemm_i8a8");
    const RadKernelInfo* kref  = find_op(ref, "gemm_nt_q");
    if (!kv256 || !kv128 || !kref) { fail_msg("gemm_rows", "missing rows"); return; }

    struct Case {
        int64_t M, N, K, grp;
        bool two_level;
        uint32_t s_dt;    /* scale dtype for single-level, or scale.1 dtype for two-level */
        bool rev_planes;
        bool rot;
        int64_t a_pad, b_pad;
        const char* tag;
    };
    const Case cases[] = {
        /* Stream NT (M <= 4) IQ8R group=256 */
        {  1,    1,  256, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m1_n1_k256" },
        {  1,   37,  768, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m1_n37_k768" },
        {  2,  256, 2048, 256, true,  RAD_F16,  true,  true,  0, 0, "gemm_iq8r_g256_m2_f16_rev" },
        {  3,   73,  768, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m3_tail4" },
        {  4,  129,  512, 256, true,  RAD_F32,  false, false, 4, 4, "gemm_iq8r_g256_m4_f32_unaligned" },
        /* Tiled M16 (5 <= M <= 16) IQ8R group=256 */
        {  5,   71,  512, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m5_tn32_n71" },
        { 16,  256,  768, 256, true,  RAD_BF16, false, true,  4, 0, "gemm_iq8r_g256_m16_tn32_aal4" },
        {  8, 8224,  256, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m8_tn64_n8224" },
        /* Tiled M64 (M > 16) IQ8R group=256 */
        { 17,   71,  512, 256, true,  RAD_BF16, false, true,  0, 4, "gemm_iq8r_g256_m17_bal4" },
        { 65,  144,  512, 256, true,  RAD_F32,  true,  true,  0, 0, "gemm_iq8r_g256_m65_f32_rev" },
        /* Single-level group=256 (bf16 / f16 / f32) */
        {  1,   64,  512, 256, false, RAD_BF16, false, true,  0, 0, "gemm_s1_g256_m1_bf16" },
        {  8,   64,  512, 256, false, RAD_F16,  false, true,  0, 0, "gemm_s1_g256_m8_f16" },
        { 20,   64,  512, 256, false, RAD_F32,  false, false, 0, 0, "gemm_s1_g256_m20_f32" },
        /* group=128 non-regression (single-level & two-level) */
        {  1,   64,  512, 128, false, RAD_BF16, false, true,  0, 0, "gemm_g128_m1_s1_nonreg" },
        {  8,   64,  512, 128, false, RAD_BF16, false, true,  0, 0, "gemm_g128_m8_s1_nonreg" },
        { 20,   64,  512, 128, true,  RAD_BF16, false, true,  0, 0, "gemm_g128_m20_iq8r_nonreg" },
        /* Optimized dispatch branch coverage (NR=2 large-N, KW4 KC128 TN=16, KW4 TN=32,
         * TM=32/64 B_NT, and TM=64 L2-swizzled multi-group M with partial swizzle tail). */
        {  1, 1041, 1280, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m1_nr2_n1041" },
        {  6, 1041, 1280, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m6_kc128_tn16" },
        {  6, 1041, 1280, 256, true,  RAD_F16,  true,  false, 4, 4, "gemm_iq8r_g256_m6_kc128_unaligned" },
        { 12, 1041, 1280, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m12_kw4_tn32" },
        { 12, 1041, 1280, 256, true,  RAD_F32,  false, true,  4, 0, "gemm_iq8r_g256_m12_kw4_tn32_aal4" },
        { 48,  135, 1024, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m48_tm64_nt" },
        {540,  195,  512, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m540_swz_tail" },
        {  6, 1040,  640, 128, false, RAD_BF16, false, true,  0, 0, "gemm_g128_m6_kc128_tn16_nonreg" },
        { 12, 1040,  640, 128, true,  RAD_BF16, false, true,  0, 0, "gemm_g128_m12_kw4_tn32_nonreg" },
        {540,  192,  384, 128, true,  RAD_BF16, false, true,  0, 0, "gemm_g128_m540_swz_tail_nonreg" },
        {  2, 1041, 1280, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m2_nr2_n1041" },
        {  4, 1041, 1280, 256, true,  RAD_F16,  false, true,  0, 0, "gemm_iq8r_g256_m4_nr2_n1041" },
        { 12, 1041,  512, 256, true,  RAD_BF16, false, true,  0, 0, "gemm_iq8r_g256_m12_kw4_tn32_g2" },
    };

    for (const auto& c : cases) {
        const int64_t G = c.K / c.grp;
        const int64_t a_ld = c.K + c.a_pad;
        const int64_t b_ld = c.K + c.b_pad;

        auto hA  = rand_i8((size_t)(c.M * a_ld));
        auto hAS = rand_f32((size_t)(c.M * G), 0.002f, 0.02f);
        auto hB  = rand_i8((size_t)(c.N * b_ld));
        std::vector<uint16_t> hY_ref((size_t)(c.M * c.N), 0);

        const RadKernelInfo* kv = (c.grp == 256) ? kv256 : kv128;
        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N), RAD_INT("K", c.K),
            RAD_INT("group", c.grp), RAD_STR("dtype", c.rot ? "i8a8h" : "i8a8")
        };

        std::vector<uint8_t> hBS_buf;
        RadTensor bs_host{};

        if (c.two_level) {
            auto hs1 = rand_u8((size_t)(c.N * G), 1, 200);
            std::vector<uint8_t> hs2((size_t)(c.N * (c.s_dt == RAD_F32 ? 4 : 2)));
            for (int64_t n = 0; n < c.N; ++n) {
                float v = rng_f32(1e-5f, 5e-4f);
                if (c.s_dt == RAD_BF16) {
                    uint16_t b = f32_to_bf16(v);
                    std::memcpy(hs2.data() + (size_t)n * 2, &b, 2);
                } else if (c.s_dt == RAD_F16) {
                    uint16_t h = f32_to_f16(v);
                    std::memcpy(hs2.data() + (size_t)n * 2, &h, 2);
                } else {
                    std::memcpy(hs2.data() + (size_t)n * 4, &v, 4);
                }
            }
            RadEncoding enc = make_iq8r_enc(c.grp, c.s_dt, c.rot);
            int sel[2] = { c.rev_planes ? 2 : 1, c.rev_planes ? 1 : 2 };
            RadTensor pls[2];
            pls[c.rev_planes ? 1 : 0] = tens(hs1.data(), RAD_U8, { c.N, G });
            pls[c.rev_planes ? 0 : 1] = tens(hs2.data(), c.s_dt, { c.N, 1 });
            RadLayout lay{};
            if (kv->layout(ps, 5, 3, &enc, sel, pls, 2, &lay) != RAD_OK) {
                fail_msg(c.tag, "layout failed");
                return;
            }
            hBS_buf.resize((size_t)lay.bytes, 0);
            if (kv->relayout(ps, 5, 3, &enc, sel, pls, 2, hBS_buf.data(), lay.bytes) != RAD_OK) {
                fail_msg(c.tag, "relayout failed");
                return;
            }
            bs_host = tens(hBS_buf.data(), lay.dtype, { lay.bytes });
        } else {
            const size_t eb = (c.s_dt == RAD_F32) ? 4 : 2;
            hBS_buf.resize((size_t)(c.N * G) * eb);
            for (int64_t i = 0; i < c.N * G; ++i) {
                float v = rng_f32(0.002f, 0.02f);
                if (c.s_dt == RAD_BF16) {
                    uint16_t b = f32_to_bf16(v);
                    std::memcpy(hBS_buf.data() + (size_t)i * 2, &b, 2);
                } else if (c.s_dt == RAD_F16) {
                    uint16_t h = f32_to_f16(v);
                    std::memcpy(hBS_buf.data() + (size_t)i * 2, &h, 2);
                } else {
                    std::memcpy(hBS_buf.data() + (size_t)i * 4, &v, 4);
                }
            }
            bs_host = tens(hBS_buf.data(), c.s_dt, { c.N, G });
        }

        /* libref */
        {
            RadTensor ts[5] = {
                tens(hA.data(), RAD_I8, { c.M, c.K }, { a_ld, 1 }),
                tens(hAS.data(), RAD_F32, { c.M, G }),
                tens(hB.data(), RAD_I8, { c.N, c.K }, { b_ld, 1 }),
                bs_host,
                tens(hY_ref.data(), RAD_BF16, { c.M, c.N }),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); return; }
        }

        /* libv10 */
        Device<int8_t>   dA(hA), dB(hB);
        Device<float>    dAS(hAS);
        Device<uint8_t>  dBS(hBS_buf);
        Device<uint16_t> dY(std::vector<uint16_t>((size_t)(c.M * c.N), 0));
        {
            RadTensor bs_dev = bs_host;
            bs_dev.data = dBS.p;
            RadTensor ts[5] = {
                tens(dA.p, RAD_I8, { c.M, c.K }, { a_ld, 1 }),
                tens(dAS.p, RAD_F32, { c.M, G }),
                tens(dB.p, RAD_I8, { c.N, c.K }, { b_ld, 1 }),
                bs_dev,
                tens(dY.p, RAD_BF16, { c.M, c.N }),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 failed"); return; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }

        /* Allow tiny float reduction order diff in stream_nt (tree reduction vs sequential). */
        if (check_bf16_parity(c.tag, dY.get(), hY_ref, 0.05f, 1.5e-2f)) pass_msg(c.tag);
    }

    /* Negative GEMM guards: bad group, K%256!=0, truncated BS, corrupt magic (must not fault) */
    {
        Device<int8_t>   dA(std::vector<int8_t>(384, 0)), dB(std::vector<int8_t>(384 * 16, 0));
        Device<float>    dAS(std::vector<float>(2, 0.0f));
        Device<uint8_t>  dBS_small(std::vector<uint8_t>(16, 0));
        Device<uint8_t>  dBS_bad(std::vector<uint8_t>(256, 0xFF));
        Device<uint16_t> dY(std::vector<uint16_t>(16, 0));

        const RadParam p_k384[] = { RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 384), RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") };
        RadTensor ts[5] = {
            tens(dA.p, RAD_I8, {1, 384}), tens(dAS.p, RAD_F32, {1, 2}),
            tens(dB.p, RAD_I8, {16, 384}), tens(dBS_bad.p, RAD_U8, {256}),
            tens(dY.p, RAD_BF16, {1, 16})
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = p_k384; a.n_p = 5;
        if (kv256->launch(&a, nullptr) != RAD_E_SHAPE) {
            fail_msg("gemm_neg_k384", "expected RAD_E_SHAPE");
            return;
        }

        const RadParam p_ok[] = { RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 256), RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") };
        ts[0] = tens(dA.p, RAD_I8, {1, 256});
        ts[1] = tens(dAS.p, RAD_F32, {1, 1});
        ts[2] = tens(dB.p, RAD_I8, {16, 256});
        ts[3] = tens(dBS_small.p, RAD_U8, {16});
        a.p = p_ok;
        if (kv256->launch(&a, nullptr) != RAD_E_SHAPE) {
            fail_msg("gemm_neg_trunc_bs", "expected RAD_E_SHAPE for truncated rad.planes BS");
            return;
        }

        /* Reject unsupported 2D scale dtype (RAD_I32 [N, G]) with RAD_E_DTYPE, and logical [N/2, K] with RAD_E_SHAPE. */
        ts[3] = tens(dBS_bad.p, RAD_I32, {16, 1});
        if (kv256->launch(&a, nullptr) != RAD_E_DTYPE) {
            fail_msg("gemm_neg_2d_i32_scale", "expected RAD_E_DTYPE for 2D I32 [N, G] BS");
            return;
        }
        ts[3] = tens(dBS_bad.p, RAD_U8, {8, 256});
        if (kv256->launch(&a, nullptr) != RAD_E_SHAPE) {
            fail_msg("gemm_neg_logical_nk_short_rows", "expected RAD_E_SHAPE for logical [N/2, K] BS");
            return;
        }
        ts[3] = tens(dBS_bad.p, RAD_U8, {16, 256}, {260, 1});
        if (kv256->launch(&a, nullptr) != RAD_E_STRIDE) {
            fail_msg("gemm_neg_logical_nk_noncontig", "expected RAD_E_STRIDE for non-contiguous logical [N, K] BS");
            return;
        }

        /* Reject rank-0 RAD_U8, zero-col {N,0}, bad-col {N,1} when G>1, and negative dims. */
        {
            const RadParam p_n1[] = { RAD_INT("M", 1), RAD_INT("N", 1), RAD_INT("K", 256), RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") };
            RadTensor ts0[5] = {
                tens(dA.p, RAD_I8, {1, 256}), tens(dAS.p, RAD_F32, {1, 1}),
                tens(dB.p, RAD_I8, {1, 256}), tens(dBS_bad.p, RAD_U8, {}),
                tens(dY.p, RAD_BF16, {1, 1})
            };
            RadArgs a0{}; a0.t = ts0; a0.n_t = 5; a0.p = p_n1; a0.n_p = 5;
            if (kv256->launch(&a0, nullptr) != RAD_E_SHAPE) {
                fail_msg("gemm_neg_rank0_u8", "expected RAD_E_SHAPE for rank-0 RAD_U8 BS");
                return;
            }
        }
        {
            RadTensor t_z = tens(dBS_bad.p, RAD_U8, {16, 0});
            t_z.stride[0] = 0; t_z.stride[1] = 1;
            ts[3] = t_z;
            if (kv256->launch(&a, nullptr) != RAD_E_SHAPE) {
                fail_msg("gemm_neg_zero_col_u8", "expected RAD_E_SHAPE for {N, 0} RAD_U8 BS");
                return;
            }
            RadTensor t_neg = tens(dBS_bad.p, RAD_U8, {-1, -16, 256});
            ts[3] = t_neg;
            if (kv256->launch(&a, nullptr) != RAD_E_SHAPE) {
                fail_msg("gemm_neg_negative_dim_u8", "expected RAD_E_SHAPE for negative dim BS");
                return;
            }
        }
        {
            Device<int8_t> dA4(std::vector<int8_t>(1024, 0)), dB4(std::vector<int8_t>(16 * 1024, 0));
            Device<float>  dAS4(std::vector<float>(4, 0.0f));
            const RadParam p_k1024[] = { RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 1024), RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") };
            RadTensor ts4[5] = {
                tens(dA4.p, RAD_I8, {1, 1024}), tens(dAS4.p, RAD_F32, {1, 4}),
                tens(dB4.p, RAD_I8, {16, 1024}), tens(dBS_bad.p, RAD_U8, {16, 1}),
                tens(dY.p, RAD_BF16, {1, 16})
            };
            RadArgs a4{}; a4.t = ts4; a4.n_t = 5; a4.p = p_k1024; a4.n_p = 5;
            if (kv256->launch(&a4, nullptr) != RAD_E_SHAPE) {
                fail_msg("gemm_neg_bad_cols_u8", "expected RAD_E_SHAPE for {N, 1} RAD_U8 BS when G=4");
                return;
            }
        }

        /* Corrupt magic in rad.planes must exit cleanly on device without GPU memory fault. */
        ts[3] = tens(dBS_bad.p, RAD_U8, {256});
        if (kv256->launch(&a, nullptr) != RAD_OK) {
            fail_msg("gemm_neg_corrupt_magic_launch", "launch unexpectedly failed");
            return;
        }
        hipcheck(hipDeviceSynchronize(), "gemm_neg_corrupt_magic_sync");
        /* M > 65535 * 64 must return RAD_E_SHAPE (gfx900 gridDim.y <= 65535 guard). */
        {
            const int64_t bigM = 65535LL * 64LL + 1LL;
            RadTensor tb[5] = {
                tens(dA.p, RAD_I8, {bigM, 256}),
                tens(dAS.p, RAD_F32, {bigM, 1}),
                tens(dB.p, RAD_I8, {16, 256}),
                tens(dBS_bad.p, RAD_BF16, {16, 1}),
                tens(dY.p, RAD_BF16, {bigM, 16})
            };
            const RadParam pb[] = { RAD_INT("M", bigM), RAD_INT("N", 16), RAD_INT("K", 256),
                                    RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") };
            RadArgs ab{}; ab.t = tb; ab.n_t = 5; ab.p = pb; ab.n_p = 5;
            if (kv256->launch(&ab, nullptr) != RAD_E_SHAPE) {
                fail_msg("gemm_neg_big_m_grid_y", "expected RAD_E_SHAPE");
                return;
            }
        }
        /* Leading dimension > INT32_MAX must return RAD_E_STRIDE (no 32-bit int truncation). */
        {
            const int64_t bigLd = 0x80000000LL;
            RadTensor tA_bad = tens(dA.p, RAD_I8, {2, 256});
            tA_bad.stride[0] = bigLd; tA_bad.stride[1] = 1;
            RadTensor tb[5] = {
                tA_bad,
                tens(dAS.p, RAD_F32, {2, 1}),
                tens(dB.p, RAD_I8, {16, 256}),
                tens(dBS_bad.p, RAD_BF16, {16, 1}),
                tens(dY.p, RAD_BF16, {2, 16})
            };
            const RadParam pb[] = { RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 256),
                                    RAD_INT("group", 256), RAD_STR("dtype", "i8a8h") };
            RadArgs ab{}; ab.t = tb; ab.n_t = 5; ab.p = pb; ab.n_p = 5;
            if (kv256->launch(&ab, nullptr) != RAD_E_STRIDE) {
                fail_msg("gemm_neg_big_ld_trunc", "expected RAD_E_STRIDE");
                return;
            }
        }
        pass_msg("gemm_neg_guards_and_corrupt_header_safe");
    }

    /* Logical [N, K] rad.planes BS descriptor parity (engine / rad-kbench kf_describe_laid ABI). */
    {
        const int64_t M = 9, N = 67, K = 1024, G = K / 256;
        auto hA  = rand_i8((size_t)(M * K));
        auto hB  = rand_i8((size_t)(N * K));
        auto hAS = rand_f32((size_t)(M * G), 0.005f, 0.03f);
        std::vector<uint8_t> hs1((size_t)(N * G));
        std::vector<uint8_t> hs2((size_t)N * 2);
        for (int64_t i = 0; i < N * G; ++i) hs1[(size_t)i] = (uint8_t)(1 + (rng_u32() % 250));
        for (int64_t n = 0; n < N; ++n) {
            uint16_t b = f32_to_bf16(rng_f32(1e-4f, 1e-3f));
            std::memcpy(hs2.data() + (size_t)n * 2, &b, 2);
        }
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("group", 256), RAD_STR("dtype", "i8a8h")
        };
        RadEncoding enc = make_iq8r_enc(256, RAD_BF16, true);
        int sel[2] = { 1, 2 };
        RadTensor pls[2] = { tens(hs1.data(), RAD_U8, {N, G}), tens(hs2.data(), RAD_BF16, {N, 1}) };
        RadLayout lay{};
        if (kv256->layout(ps, 5, 3, &enc, sel, pls, 2, &lay) != RAD_OK) {
            fail_msg("gemm_logical_nk_bs", "layout failed");
            return;
        }
        std::vector<uint8_t> hBS((size_t)lay.bytes, 0);
        if (kv256->relayout(ps, 5, 3, &enc, sel, pls, 2, hBS.data(), lay.bytes) != RAD_OK) {
            fail_msg("gemm_logical_nk_bs", "relayout failed");
            return;
        }
        std::vector<uint16_t> hY_ref((size_t)(M * N), 0);
        {
            RadTensor ts[5] = {
                tens(hA.data(), RAD_I8, {M, K}), tens(hAS.data(), RAD_F32, {M, G}),
                tens(hB.data(), RAD_I8, {N, K}), tens(hBS.data(), RAD_U8, {lay.bytes}),
                tens(hY_ref.data(), RAD_BF16, {M, N})
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg("gemm_logical_nk_bs", "libref failed"); return; }
        }
        Device<int8_t> dA(hA), dB(hB);
        Device<float> dAS(hAS);
        Device<uint8_t> dBS(hBS);
        Device<uint16_t> dY(std::vector<uint16_t>((size_t)(M * N), 0));
        {
            RadTensor ts[5] = {
                tens(dA.p, RAD_I8, {M, K}), tens(dAS.p, RAD_F32, {M, G}),
                tens(dB.p, RAD_I8, {N, K}), tens(dBS.p, RAD_U8, {N, K}),
                tens(dY.p, RAD_BF16, {M, N})
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
            if (kv256->launch(&a, nullptr) != RAD_OK) { fail_msg("gemm_logical_nk_bs", "libv10 failed"); return; }
            hipcheck(hipDeviceSynchronize(), "gemm_logical_nk_bs");
        }
        if (check_bf16_parity("gemm_logical_nk_bs", dY.get(), hY_ref, 0.05f, 1.5e-2f))
            pass_msg("gemm_logical_nk_bs");

        /* Also logical [N, G] RAD_U8 descriptor (rad-kbench kf_describe_laid ABI). */
        Device<uint16_t> dY2(std::vector<uint16_t>((size_t)(M * N), 0));
        {
            RadTensor ts[5] = {
                tens(dA.p, RAD_I8, {M, K}), tens(dAS.p, RAD_F32, {M, G}),
                tens(dB.p, RAD_I8, {N, K}), tens(dBS.p, RAD_U8, {N, G}),
                tens(dY2.p, RAD_BF16, {M, N})
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
            if (kv256->launch(&a, nullptr) != RAD_OK) { fail_msg("gemm_logical_ng_bs", "libv10 failed"); return; }
            hipcheck(hipDeviceSynchronize(), "gemm_logical_ng_bs");
        }
        if (check_bf16_parity("gemm_logical_ng_bs", dY2.get(), hY_ref, 0.05f, 1.5e-2f))
            pass_msg("gemm_logical_ng_bs");

        /* Reversed plane order {scale.1 (F32), scale (U8)} must canonicalize lay.dtype to RAD_U8
         * and work with logical [N, G] descriptor without misclassifying as single-level F32. */
        {
            std::vector<uint8_t> hs2_f32((size_t)N * 4);
            for (int64_t n = 0; n < N; ++n) {
                float v = rng_f32(1e-4f, 1e-3f);
                std::memcpy(hs2_f32.data() + (size_t)n * 4, &v, 4);
            }
            RadEncoding enc_f32 = make_iq8r_enc(256, RAD_F32, true);
            int sel_rev[2] = { 2, 1 };
            RadTensor pls_rev[2] = { tens(hs2_f32.data(), RAD_F32, {N, 1}), tens(hs1.data(), RAD_U8, {N, G}) };
            RadLayout lay_rev{};
            if (kv256->layout(ps, 5, 3, &enc_f32, sel_rev, pls_rev, 2, &lay_rev) != RAD_OK ||
                lay_rev.dtype != RAD_U8) {
                fail_msg("gemm_logical_ng_bs_rev_f32", "reversed layout failed or lay.dtype != RAD_U8");
                return;
            }
            std::vector<uint8_t> hBS_rev((size_t)lay_rev.bytes, 0);
            if (kv256->relayout(ps, 5, 3, &enc_f32, sel_rev, pls_rev, 2, hBS_rev.data(), lay_rev.bytes) != RAD_OK) {
                fail_msg("gemm_logical_ng_bs_rev_f32", "reversed relayout failed");
                return;
            }
            std::vector<uint16_t> hY_rev_ref((size_t)(M * N), 0);
            {
                RadTensor ts[5] = {
                    tens(hA.data(), RAD_I8, {M, K}), tens(hAS.data(), RAD_F32, {M, G}),
                    tens(hB.data(), RAD_I8, {N, K}), tens(hBS_rev.data(), RAD_U8, {lay_rev.bytes}),
                    tens(hY_rev_ref.data(), RAD_BF16, {M, N})
                };
                RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
                if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg("gemm_logical_ng_bs_rev_f32", "libref failed"); return; }
            }
            Device<uint8_t> dBS_rev(hBS_rev);
            Device<uint16_t> dY_rev(std::vector<uint16_t>((size_t)(M * N), 0));
            {
                RadTensor ts[5] = {
                    tens(dA.p, RAD_I8, {M, K}), tens(dAS.p, RAD_F32, {M, G}),
                    tens(dB.p, RAD_I8, {N, K}), tens(dBS_rev.p, lay_rev.dtype, {N, G}),
                    tens(dY_rev.p, RAD_BF16, {M, N})
                };
                RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
                if (kv256->launch(&a, nullptr) != RAD_OK) { fail_msg("gemm_logical_ng_bs_rev_f32", "libv10 failed"); return; }
                hipcheck(hipDeviceSynchronize(), "gemm_logical_ng_bs_rev_f32");
            }
            if (check_bf16_parity("gemm_logical_ng_bs_rev_f32", dY_rev.get(), hY_rev_ref, 0.05f, 1.5e-2f))
                pass_msg("gemm_logical_ng_bs_rev_f32");
        }

        /* Flat 1D BF16 single-level BS [N * G] non-regression. */
        {
            auto hBS1 = rand_bf16((size_t)(N * G), 0.002f, 0.02f);
            std::vector<uint16_t> hY_s1_ref((size_t)(M * N), 0);
            {
                RadTensor ts[5] = {
                    tens(hA.data(), RAD_I8, {M, K}), tens(hAS.data(), RAD_F32, {M, G}),
                    tens(hB.data(), RAD_I8, {N, K}), tens(hBS1.data(), RAD_BF16, {N, G}),
                    tens(hY_s1_ref.data(), RAD_BF16, {M, N})
                };
                RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
                if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg("gemm_s1_g256_flat1d_nonreg", "libref failed"); return; }
            }
            Device<uint16_t> dBS1(hBS1);
            Device<uint16_t> dY1(std::vector<uint16_t>((size_t)(M * N), 0));
            {
                RadTensor ts[5] = {
                    tens(dA.p, RAD_I8, {M, K}), tens(dAS.p, RAD_F32, {M, G}),
                    tens(dB.p, RAD_I8, {N, K}), tens(dBS1.p, RAD_BF16, {N * G}),
                    tens(dY1.p, RAD_BF16, {M, N})
                };
                RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 5;
                if (kv256->launch(&a, nullptr) != RAD_OK) { fail_msg("gemm_s1_g256_flat1d_nonreg", "libv10 failed"); return; }
                hipcheck(hipDeviceSynchronize(), "gemm_s1_g256_flat1d_nonreg");
            }
            if (check_bf16_parity("gemm_s1_g256_flat1d_nonreg", dY1.get(), hY_s1_ref, 0.05f, 1.5e-2f))
                pass_msg("gemm_s1_g256_flat1d_nonreg");
        }
    }
}

/* ================================================================== 6. TP2 ar_rmsnorm_had_quant_i8g (group=256) */
void test_tp2_ar_group256(const KernelPlugin& v10, const KernelPlugin& ref) {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 2) {
        std::printf("SKIP [tp2_ar_g256]: fewer than 2 devices visible (%d)\n", ndev);
        return;
    }
    int gfx900_cnt = 0;
    for (int d = 0; d < 2; ++d) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, d) == hipSuccess &&
            std::strstr(prop.gcnArchName, "gfx900"))
            ++gfx900_cnt;
    }
    if (gfx900_cnt < 2) {
        std::printf("SKIP [tp2_ar_g256]: devices 0..1 are not both gfx900\n");
        return;
    }

    const RadKernelInfo* k_host = find_row(v10, "v10_ar_rmsnorm_had_quant_i8g_g256_host");
    const RadKernelInfo* k_p2p  = find_row(v10, "v10_ar_rmsnorm_had_quant_i8g_g256");
    const RadKernelInfo* k_had  = find_op(ref, "had_quant_act_i8g");
    if (!k_host || !k_p2p || !k_had) { fail_msg("tp2_ar_rows", "missing rows"); return; }

    int can_p2p = 0;
    if (hipDeviceCanAccessPeer(&can_p2p, 0, 1) != hipSuccess) can_p2p = 0;

    struct Case { int64_t M, n; bool res; bool use_p2p; int wire; const char* tag; };
    const Case cases[] = {
        { 1, 2048, false, false, 0, "tp2_ar_g256_host_m1_n2048" },
        { 3, 5120, true,  false, 0, "tp2_ar_g256_host_m3_n5120_res" },
        { 2, 2048, true,  true,  0, "tp2_ar_g256_p2p_m2_n2048_res" },
        { 2, 2048, true,  true,  6, "tp2_ar_g256_p2p_wht6_m2_n2048_res" },
    };

    int tp_group_id = 9001;
    for (const auto& c : cases) {
        if (c.use_p2p && !can_p2p) {
            std::printf("SKIP [%s]: P2P not available\n", c.tag);
            continue;
        }
        const RadKernelInfo* kv = c.use_p2p ? k_p2p : k_host;
        const int64_t nsc = c.n / 256;

        auto hx0 = rand_bf16((size_t)(c.M * c.n), -1.0f, 1.0f);
        auto hx1 = rand_bf16((size_t)(c.M * c.n), -1.0f, 1.0f);
        auto hres = rand_bf16((size_t)(c.M * c.n), -1.0f, 1.0f);
        auto hw   = rand_bf16((size_t)c.n, 0.5f, 1.5f);

        /* Exact sum x0 + x1 in bf16 (f32 sum rounded to bf16) then libref rmsnorm_had_quant_i8g */
        std::vector<uint16_t> hsum((size_t)(c.M * c.n));
        for (size_t i = 0; i < hsum.size(); ++i)
            hsum[i] = f32_to_bf16(bf16_to_f32(hx0[i]) + bf16_to_f32(hx1[i]));
        auto hres_ref = hres;
        std::vector<int8_t> hq_ref((size_t)(c.M * c.n), 0);
        std::vector<float>  hs_ref((size_t)(c.M * nsc), 0.0f);
        std::vector<uint16_t> hy_ref;
        ref_unfused_rmsnorm_had_quant(k_had, hsum, c.res ? &hres_ref : nullptr,
                                      hw.data(), nullptr,
                                      c.M, c.n, 256, 1e-6, 0.0,
                                      hy_ref, hq_ref, hs_ref);

        const int grp_id = tp_group_id++;
        const RadParam init_ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", 256),
            RAD_STR("dtype", "bf16"), RAD_INT("world_size", 2), RAD_INT("tp_group", grp_id)
        };
        const RadParam run_ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("group", 256),
            RAD_STR("dtype", "bf16"), RAD_F64("eps", 1e-6), RAD_F64("wadd", 0.0),
            RAD_INT("world_size", 2), RAD_INT("wire", c.wire)
        };

        void* inst[2] = { nullptr, nullptr };
        int init_rc[2] = { -1, -1 };
        int launch_rc[2] = { -1, -1 };
        std::vector<int8_t> got_q[2];
        std::vector<float>  got_s[2];

        auto worker = [&](int r) {
            hipcheck(hipSetDevice(r), "setDevice");
            init_rc[r] = kv->init(init_ps, 6, r, 2, &inst[r]);
            if (init_rc[r] != RAD_OK) return;

            hipStream_t st = nullptr;
            hipcheck(hipStreamCreate(&st), "streamCreate");

            Device<uint16_t> dx(r == 0 ? hx0 : hx1), dr(hres), dw(hw);
            Device<int8_t>   dq(std::vector<int8_t>((size_t)(c.M * c.n), 0));
            Device<float>    ds(std::vector<float>((size_t)(c.M * nsc), 0.0f));

            RadTensor ts[5]{};
            ts[0] = tens(dx.p, RAD_BF16, { c.M, c.n });
            if (c.res) ts[1] = tens(dr.p, RAD_BF16, { c.M, c.n });
            ts[2] = tens(dw.p, RAD_BF16, { c.n });
            ts[3] = tens(dq.p, RAD_I8, { c.M, c.n });
            ts[4] = tens(ds.p, RAD_F32, { c.M, nsc });

            RadArgs a{};
            a.t = ts; a.n_t = 5; a.p = run_ps; a.n_p = 8;
            a.instance = inst[r]; a.rank = r; a.world_size = 2;
            launch_rc[r] = kv->launch(&a, (RadStream)st);
            hipcheck(hipStreamSynchronize(st), "streamSync");

            got_q[r] = dq.get();
            got_s[r] = ds.get();

            hipcheck(hipStreamDestroy(st), "streamDestroy");
            kv->fini(inst[r]);
        };

        std::thread t0(worker, 0), t1(worker, 1);
        t0.join(); t1.join();
        hipcheck(hipSetDevice(0), "restoreDev0");

        if (init_rc[0] != RAD_OK || init_rc[1] != RAD_OK ||
            launch_rc[0] != RAD_OK || launch_rc[1] != RAD_OK) {
            fail_msg(c.tag, "TP2 init or launch failed");
            continue;
        }
        bool ok = false;
        if (c.wire == 6) {
            /* wire=6 uses 6-bit lossy WHT transport compression: check finite dequantized
             * agreement against exact reference on both ranks and rank-0/rank-1 consistency. */
            auto check_wht6 = [&](int r) -> bool {
                double err2 = 0.0, ref2 = 0.0;
                for (int64_t m = 0; m < c.M; ++m) {
                    for (int64_t j = 0; j < c.n; ++j) {
                        const int64_t gi = m * nsc + j / 256;
                        const float sg = got_s[r][(size_t)gi];
                        const float sr = hs_ref[(size_t)gi];
                        if (!std::isfinite(sg) || sg <= 0.0f) return false;
                        const double gval = (double)got_q[r][(size_t)(m * c.n + j)] * (double)sg;
                        const double rval = (double)hq_ref[(size_t)(m * c.n + j)] * (double)sr;
                        const double d = gval - rval;
                        err2 += d * d;
                        ref2 += rval * rval;
                    }
                }
                const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
                if (rel > 0.08) {
                    std::fprintf(stderr, "FAIL [%s] rank %d wht6 rel_l2=%.4f > 0.08\n", c.tag, r, rel);
                    ++g_fail;
                    return false;
                }
                return true;
            };
            ok = check_wht6(0) && check_wht6(1);
        } else {
            ok = check_i8_scale_parity(c.tag, got_q[0], hq_ref, got_s[0], hs_ref) &&
                 check_i8_scale_parity(c.tag, got_q[1], hq_ref, got_s[1], hs_ref);
        }
        if (ok) pass_msg(c.tag);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <libv10.so> <libref.so>\n", argv[0]);
        return 2;
    }

    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("no HIP device visible: skipped\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess || !std::strstr(prop.gcnArchName, "gfx900")) {
        std::printf("device 0 (%s) is not gfx900: skipped\n", prop.gcnArchName);
        return 77;
    }

    KernelPlugin v10, ref;
    if (!v10.open(argv[1], false) || !ref.open(argv[2], false)) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }

    test_layout_hooks(v10);
    test_had_quant_act(v10, ref);
    test_rmsnorm_had_quant(v10, ref);
    test_gated_and_gate(v10, ref);
    test_gemm_i8a8_iq8r(v10, ref);
    test_tp2_ar_group256(v10, ref);

    std::printf("v10_group256_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
