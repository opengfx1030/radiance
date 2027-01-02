/* v10_moe_device_test.cpp -- live gfx900 parity and guard test for libv10 MoE kernels:
 *   - moe_scatter / moe_scatter_inv (small 1-WG & large 3-pass, expert_base, protect, drops)
 *   - router_gemm_topk_scatter (bf16 router GEMM, gate, exact tie-breaking, NaN/Inf, guards)
 *   - moe_gather / moe_gather_inv (self-scan & scratch-inv, bf16/f32 ew, shared arm none/sigmoid)
 *   - moe_gemm_q (i8a8/i8a8h, layout guard hook, stream decode & tiled prefill, token/sorted,
 *                 a_group 128/256, pointer-table & stacked, bf16/f16/f32 scales, unequal parts)
 *   - moe_gemm (bf16, stream decode & tiled prefill, token/sorted, K=704/768/2816/8, drops)
 *
 * Skips cleanly (exit 77) when no gfx900 GPU is visible.
 */
#include "device_test_util.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace rad_devtest;

namespace {

int g_pass = 0;
int g_fail = 0;

void pass_msg(const char* tag) {
    ++g_pass;
    std::printf("PASS [%s]\n", tag);
}

void fail_msg(const char* tag, const char* msg) {
    ++g_fail;
    std::fprintf(stderr, "FAIL [%s]: %s\n", tag, msg);
}

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint32_t rng_u32() {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ull) >> 32);
}

float rng_f32(float lo = -1.2f, float hi = 1.2f) {
    return lo + (hi - lo) * ((float)(rng_u32() & 0x00ffffffu) / (float)0x01000000u);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t r = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + r) >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x007fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

std::vector<uint16_t> rand_bf16(size_t n, float lo = -1.2f, float hi = 1.2f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng_f32(lo, hi));
    return v;
}

std::vector<float> rand_f32(size_t n, float lo = -1.2f, float hi = 1.2f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng_f32(lo, hi);
    return v;
}

std::vector<int8_t> rand_i8(size_t n) {
    std::vector<int8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (int8_t)((int)(rng_u32() % 255u) - 127);
    return v;
}

RadTensor tens(void* data, uint32_t dt, std::initializer_list<int64_t> sh,
               std::initializer_list<int64_t> st = {}) {
    RadTensor t{};
    t.data  = data;
    t.dtype = dt;
    t.rank  = (uint32_t)sh.size();
    size_t i = 0;
    for (int64_t d : sh) t.shape[i++] = d;
    if (st.size() == sh.size()) {
        size_t j = 0;
        for (int64_t s : st) t.stride[j++] = s;
    } else {
        rad_tensor_pack(&t);
    }
    return t;
}

const RadKernelInfo* find_row(const KernelPlugin& p, const char* name) {
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

const RadKernelInfo* find_op(const KernelPlugin& p, const char* op) {
    for (int i = 0; i < p.count(); ++i) {
        const RadKernelInfo* k = p.at(i);
        if (k && k->op && std::strcmp(k->op, op) == 0) return k;
    }
    return nullptr;
}

bool check_bf16_parity(const char* tag, const std::vector<uint16_t>& got,
                       const std::vector<uint16_t>& ref, float max_abs_lim, float rel_l2_lim) {
    if (got.size() != ref.size()) {
        fail_msg(tag, "size mismatch");
        return false;
    }
    double err2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    float worst_excess = 0.0f;
    size_t worst_idx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = bf16_to_f32(got[i]);
        const float r = bf16_to_f32(ref[i]);
        if (!std::isfinite(g)) {
            fail_msg(tag, "non-finite bf16 output");
            return false;
        }
        const float d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        const float el_lim = max_abs_lim + 2.5e-2f * std::fabs(r);
        if (d > el_lim && (d - el_lim) > worst_excess) {
            worst_excess = d - el_lim;
            worst_idx = i;
        }
        err2 += (double)d * (double)d;
        ref2 += (double)r * (double)r;
    }
    const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    if (worst_excess > 0.0f || rel > rel_l2_lim) {
        std::fprintf(stderr,
                     "FAIL [%s] max_abs=%.5f (el_excess=%.5f at %zu) rel_l2=%.5e (lim %.5e)\n",
                     tag, max_abs, worst_excess, worst_idx, rel, rel_l2_lim);
        ++g_fail;
        return false;
    }
    return true;
}

/* ================================================================== 1. moe_scatter / _inv */

void test_moe_scatter(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* k_sc   = find_row(v10, "v10_moe_scatter_i32");
    const RadKernelInfo* k_sci  = find_row(v10, "v10_moe_scatter_inv_i32");
    const RadKernelInfo* k_ref  = find_op(ref, "moe_scatter");
    if (!k_sc || !k_sci || !k_ref) { fail_msg("scatter_rows", "missing rows"); return; }

    struct Case {
        int64_t M, top_k, n_expert, base;
        int id_lo, id_hi;
        const char* protect;
        bool test_inv;
        const char* tag;
    };
    const Case cases[] = {
        {   1, 8, 128,   0,   0, 128, nullptr,       false, "scatter_small_m1_e128" },
        {  16, 8, 128,   0,   0, 128, nullptr,       true,  "scatter_small_m16_e128_inv" },
        { 128, 8, 512,   0,   0, 512, nullptr,       true,  "scatter_small_boundary_t1024_e512" },
        {  32, 8,  64,  64,   0, 160, "0,15,63",     true,  "scatter_small_base64_protect_drops" },
        {   4, 4,  16,  10, -20,  40, "1,5,14",      true,  "scatter_small_neg_ids" },
        { 200, 8, 128,   0,   0, 128, nullptr,       true,  "scatter_large_t1600_e128_inv" },
        { 256, 8, 512,  32,   0, 600, "2,100,511",   true,  "scatter_large_t2048_e512_base_prot" },
    };

    for (const auto& c : cases) {
        const int64_t T = c.M * c.top_k;
        std::vector<int32_t> h_ids((size_t)T);
        for (int64_t i = 0; i < T; ++i) {
            const uint32_t span = (uint32_t)(c.id_hi - c.id_lo);
            h_ids[(size_t)i] = c.id_lo + (int32_t)(rng_u32() % span);
        }
        if (c.M == 4) {
            h_ids[0] = INT32_MIN; /* verify int64 subtraction avoids signed overflow */
            h_ids[1] = INT32_MAX;
        }

        std::vector<RadParam> ps = {
            RAD_INT("M", c.M), RAD_INT("n_expert", c.n_expert),
            RAD_INT("top_k", c.top_k), RAD_INT("expert_base", c.base)
        };
        if (c.protect) ps.push_back(RAD_STR("protect", c.protect));

        std::vector<int32_t> ref_sorted((size_t)T, -99), ref_off((size_t)(c.n_expert + 1), -99),
                             ref_cnt((size_t)c.n_expert, -99);
        {
            RadTensor ts[4] = {
                tens(h_ids.data(), RAD_I32, {c.M, c.top_k}),
                tens(ref_sorted.data(), RAD_I32, {T}),
                tens(ref_off.data(), RAD_I32, {c.n_expert + 1}),
                tens(ref_cnt.data(), RAD_I32, {c.n_expert}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps.data(); a.n_p = (int)ps.size();
            if (k_ref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
        }

        const RadKernelInfo* kv = c.test_inv ? k_sci : k_sc;
        RadArgs sa{}; sa.p = ps.data(); sa.n_p = (int)ps.size();
        const int64_t sbytes = kv->scratch(&sa);
        if ((T <= 1024 && sbytes != 0) || (T > 1024 && sbytes <= 0)) {
            fail_msg(c.tag, "unexpected scratch size");
            continue;
        }

        Device<int32_t> d_ids(h_ids);
        Device<int32_t> d_sorted(std::vector<int32_t>((size_t)T, -77));
        Device<int32_t> d_off(std::vector<int32_t>((size_t)(c.n_expert + 1), -77));
        Device<int32_t> d_cnt(std::vector<int32_t>((size_t)c.n_expert, -77));
        Device<int32_t> d_inv(std::vector<int32_t>((size_t)T, -77));
        Device<uint8_t> d_scr(std::vector<uint8_t>((size_t)(sbytes > 0 ? sbytes : 16), 0));

        RadTensor ts[5] = {
            tens(d_ids.p, RAD_I32, {c.M, c.top_k}),
            tens(d_sorted.p, RAD_I32, {T}),
            tens(d_off.p, RAD_I32, {c.n_expert + 1}),
            tens(d_cnt.p, RAD_I32, {c.n_expert}),
            tens(d_inv.p, RAD_I32, {T}),
        };
        RadArgs a{};
        a.t = ts; a.n_t = c.test_inv ? 5 : 4;
        a.p = ps.data(); a.n_p = (int)ps.size();
        a.scratch = sbytes > 0 ? d_scr.p : nullptr;
        a.scratch_bytes = sbytes;
        if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 launch failed"); continue; }
        hipcheck(hipDeviceSynchronize(), c.tag);

        auto got_sorted = d_sorted.get();
        auto got_off    = d_off.get();
        auto got_cnt    = d_cnt.get();
        if (got_sorted != ref_sorted || got_off != ref_off || got_cnt != ref_cnt) {
            fail_msg(c.tag, "sorted/off/cnt mismatch vs libref");
            continue;
        }
        if (c.test_inv) {
            auto got_inv = d_inv.get();
            std::vector<int32_t> ref_inv((size_t)T, -1);
            for (int64_t i = 0; i < T; ++i)
                if (ref_sorted[(size_t)i] >= 0) ref_inv[(size_t)ref_sorted[(size_t)i]] = (int32_t)i;
            if (got_inv != ref_inv) {
                fail_msg(c.tag, "inv mismatch vs reference inverse");
                continue;
            }
        }
        pass_msg(c.tag);
    }

    /* Negative guards: missing scratch on large T, bad protect, n_expert > 512 */
    {
        Device<int32_t> d_ids(std::vector<int32_t>(1600, 0)), d_s(std::vector<int32_t>(1600, 0)),
                        d_o(std::vector<int32_t>(129, 0)), d_c(std::vector<int32_t>(128, 0));
        RadParam ps[] = { RAD_INT("M", 200), RAD_INT("n_expert", 128), RAD_INT("top_k", 8) };
        RadTensor ts[4] = { tens(d_ids.p, RAD_I32, {200, 8}), tens(d_s.p, RAD_I32, {1600}),
                            tens(d_o.p, RAD_I32, {129}), tens(d_c.p, RAD_I32, {128}) };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 3;
        if (k_sc->launch(&a, nullptr) != RAD_E_SCRATCH) {
            fail_msg("scatter_neg_scratch", "expected RAD_E_SCRATCH");
            return;
        }
        RadParam ps_badp[] = { RAD_INT("M", 1), RAD_INT("n_expert", 8), RAD_INT("top_k", 2),
                               RAD_STR("protect", "5,3") };
        a.p = ps_badp; a.n_p = 4;
        if (k_sc->launch(&a, nullptr) != RAD_E_SHAPE) {
            fail_msg("scatter_neg_protect", "expected RAD_E_SHAPE for non-ascending protect");
            return;
        }
        pass_msg("scatter_neg_guards");
    }
}

/* ================================================================== 1b. router_gemm_topk_scatter */

void test_router_gemm_topk_scatter(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* kv   = find_row(v10, "v10_router_gemm_topk_scatter_bf16");
    const RadKernelInfo* kref = find_op(ref, "router_gemm_topk_scatter");
    if (!kv || !kref) { fail_msg("router_gemm_topk_scatter_rows", "missing rows"); return; }

    struct Case {
        int64_t M, K, ne, nl, top_k, base;
        int norm;
        bool with_gate;
        bool f32_w;
        const char* protect;
        const char* tag;
    };
    const Case cases[] = {
        { 1, 2816, 128, 128, 8,  0, 1, false, false, nullptr,   "router_fused_gemma4_m1_e128" },
        { 8, 2816, 128,  64, 8, 64, 1, false, false, "0,15,63", "router_fused_gemma4_ep_m8_prot" },
        { 4,  512,  64,  64, 4,  0, 0, true,  false, nullptr,   "router_fused_with_gate_norm0" },
        { 2,  256, 512, 256, 10, 0, 1, true,  true,  "2,100",   "router_fused_e512_gate_f32w" },
    };

    for (const auto& c : cases) {
        const int64_t T = c.M * c.top_k;
        auto hA  = rand_bf16((size_t)(c.M * c.K), -0.5f, 0.5f);
        auto hB  = rand_bf16((size_t)(c.ne * c.K), -0.5f, 0.5f);
        auto hGB = rand_bf16((size_t)c.K, -0.5f, 0.5f);

        std::vector<RadParam> ps = {
            RAD_INT("M", c.M), RAD_INT("K", c.K), RAD_INT("n_expert", c.ne),
            RAD_INT("n_local", c.nl), RAD_INT("top_k", c.top_k),
            RAD_INT("norm", c.norm), RAD_STR("dtype", "bf16"),
            RAD_INT("expert_base", c.base)
        };
        if (c.protect) ps.push_back(RAD_STR("protect", c.protect));

        std::vector<uint16_t> r_lg((size_t)(c.M * c.ne), 0), r_ew_bf((size_t)T, 0), r_gate((size_t)c.M, 0);
        std::vector<float>    r_ew_f32((size_t)T, 0.0f);
        std::vector<int32_t>  r_ids((size_t)T, -99), r_st((size_t)T, -99),
                              r_off((size_t)(c.nl + 1), -99), r_cnt((size_t)c.nl, -99);
        {
            RadTensor ts[10]{};
            ts[0] = tens(hA.data(), RAD_BF16, {c.M, c.K});
            ts[1] = tens(hB.data(), RAD_BF16, {c.ne, c.K});
            if (c.with_gate) ts[2] = tens(hGB.data(), RAD_BF16, {1, c.K});
            ts[3] = tens(r_lg.data(), RAD_BF16, {c.M, c.ne});
            ts[4] = tens(r_ids.data(), RAD_I32, {c.M, c.top_k});
            ts[5] = c.f32_w ? tens(r_ew_f32.data(), RAD_F32, {c.M, c.top_k})
                            : tens(r_ew_bf.data(), RAD_BF16, {c.M, c.top_k});
            ts[6] = tens(r_st.data(), RAD_I32, {T});
            ts[7] = tens(r_off.data(), RAD_I32, {c.nl + 1});
            ts[8] = tens(r_cnt.data(), RAD_I32, {c.nl});
            if (c.with_gate) ts[9] = tens(r_gate.data(), RAD_BF16, {c.M, 1});
            RadArgs a{}; a.t = ts; a.n_t = c.with_gate ? 10 : 9; a.p = ps.data(); a.n_p = (int)ps.size();
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
        }

        Device<uint16_t> dA(hA), dB(hB), dGB(hGB),
                         dLG(std::vector<uint16_t>((size_t)(c.M * c.ne), 0)),
                         dEW_bf(std::vector<uint16_t>((size_t)T, 0)),
                         dG(std::vector<uint16_t>((size_t)c.M, 0));
        Device<float>    dEW_f32(std::vector<float>((size_t)T, 0.0f));
        Device<int32_t>  dIDS(std::vector<int32_t>((size_t)T, -77)),
                         dST(std::vector<int32_t>((size_t)T, -77)),
                         dOF(std::vector<int32_t>((size_t)(c.nl + 1), -77)),
                         dCN(std::vector<int32_t>((size_t)c.nl, -77));
        {
            RadTensor ts[10]{};
            ts[0] = tens(dA.p, RAD_BF16, {c.M, c.K});
            ts[1] = tens(dB.p, RAD_BF16, {c.ne, c.K});
            if (c.with_gate) ts[2] = tens(dGB.p, RAD_BF16, {1, c.K});
            ts[3] = tens(dLG.p, RAD_BF16, {c.M, c.ne});
            ts[4] = tens(dIDS.p, RAD_I32, {c.M, c.top_k});
            ts[5] = c.f32_w ? tens(dEW_f32.p, RAD_F32, {c.M, c.top_k})
                            : tens(dEW_bf.p, RAD_BF16, {c.M, c.top_k});
            ts[6] = tens(dST.p, RAD_I32, {T});
            ts[7] = tens(dOF.p, RAD_I32, {c.nl + 1});
            ts[8] = tens(dCN.p, RAD_I32, {c.nl});
            if (c.with_gate) ts[9] = tens(dG.p, RAD_BF16, {c.M, 1});
            RadArgs a{}; a.t = ts; a.n_t = c.with_gate ? 10 : 9; a.p = ps.data(); a.n_p = (int)ps.size();
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 failed"); continue; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }

        bool ok = check_bf16_parity(c.tag, dLG.get(), r_lg, 0.05f, 1.5e-2f);
        if (ok && c.with_gate) ok = check_bf16_parity(c.tag, dG.get(), r_gate, 0.05f, 1.5e-2f);
        if (ok && (dIDS.get() != r_ids || dST.get() != r_st || dOF.get() != r_off || dCN.get() != r_cnt)) {
            fail_msg(c.tag, "ids/sorted/off/cnt mismatch vs libref");
            ok = false;
        }
        if (ok) {
            if (c.f32_w) {
                auto gw = dEW_f32.get();
                for (size_t i = 0; i < gw.size(); ++i) {
                    if (std::fabs(gw[i] - r_ew_f32[i]) > 1e-2f) {
                        fail_msg(c.tag, "f32 expert_w mismatch");
                        ok = false;
                        break;
                    }
                }
            } else {
                ok = check_bf16_parity(c.tag, dEW_bf.get(), r_ew_bf, 0.02f, 1.5e-2f);
            }
        }
        if (ok) pass_msg(c.tag);
    }
}

/* ================================================================== 2. moe_gather / _inv */

void test_moe_gather(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* k_g    = find_row(v10, "v10_moe_gather_bf16");
    const RadKernelInfo* k_gi   = find_row(v10, "v10_moe_gather_inv_bf16");
    const RadKernelInfo* k_ref  = find_op(ref, "moe_gather");
    if (!k_g || !k_gi || !k_ref) { fail_msg("gather_rows", "missing rows"); return; }

    struct Case {
        int64_t M, n, top_k;
        bool f32_w;
        bool shared;
        const char* act;
        bool drop_some;
        int64_t pad_cols;
        const char* tag;
    };
    const Case cases[] = {
        {   1, 2816,  8, false, false, "none",    false, 0, "gather_self_m1_gemma4_bf16w" },
        {  16,  768,  8, true,  false, "none",    true,  4, "gather_self_m16_f32w_drops_pitched" },
        {  64,  512,  8, false, true,  "none",    false, 0, "gather_self_t512_shared_none" },
        {  12,  300,  8, false, true,  "sigmoid", true,  0, "gather_self_shared_sigmoid_drops" },
        { 128,  512,  8, false, false, "none",    true,  0, "gather_large_t1024_scratch_inv" },
        {   4,  128, 80, true,  true,  "sigmoid", true,  0, "gather_topk80_gt64_scratch_inv" },
    };

    for (const auto& c : cases) {
        const int64_t T = c.M * c.top_k;
        const int64_t ye_ld = c.n + c.pad_cols;
        const int64_t y_ld  = c.n + c.pad_cols;

        auto h_ye = rand_bf16((size_t)(T * ye_ld), -1.0f, 1.0f);
        auto h_ew_bf = rand_bf16((size_t)T, 0.0f, 1.0f);
        auto h_ew_f32 = rand_f32((size_t)T, 0.0f, 1.0f);
        auto h_sh = rand_bf16((size_t)(c.M * c.n), -1.0f, 1.0f);
        auto h_sg = rand_bf16((size_t)c.M, -2.0f, 2.0f);

        /* Random permutation of [0, T), optionally dropping ~25% slots */
        std::vector<int32_t> perm((size_t)T);
        for (int64_t i = 0; i < T; ++i) perm[(size_t)i] = (int32_t)i;
        for (int64_t i = T - 1; i > 0; --i) std::swap(perm[(size_t)i], perm[(size_t)(rng_u32() % (uint32_t)(i + 1))]);
        int64_t live = c.drop_some ? (T * 3 / 4) : T;
        std::vector<int32_t> h_sorted((size_t)T, -1);
        std::vector<int32_t> h_inv((size_t)T, -1);
        for (int64_t i = 0; i < live; ++i) {
            h_sorted[(size_t)i] = perm[(size_t)i];
            h_inv[(size_t)perm[(size_t)i]] = (int32_t)i;
        }

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("n", c.n), RAD_INT("top_k", c.top_k),
            RAD_STR("dtype", "bf16"), RAD_STR("act", c.act)
        };

        std::vector<uint16_t> h_y_ref((size_t)(c.M * y_ld), 0);
        {
            RadTensor ts[6]{};
            ts[0] = tens(h_ye.data(), RAD_BF16, {T, c.n}, {ye_ld, 1});
            ts[1] = c.f32_w ? tens(h_ew_f32.data(), RAD_F32, {c.M, c.top_k})
                            : tens(h_ew_bf.data(), RAD_BF16, {c.M, c.top_k});
            ts[2] = tens(h_sorted.data(), RAD_I32, {T});
            if (c.shared) {
                ts[3] = tens(h_sh.data(), RAD_BF16, {c.M, c.n});
                ts[4] = tens(h_sg.data(), RAD_BF16, {c.M});
            }
            ts[5] = tens(h_y_ref.data(), RAD_BF16, {c.M, c.n}, {y_ld, 1});
            RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 5;
            if (k_ref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
        }

        Device<uint16_t> d_ye(h_ye), d_ew_bf(h_ew_bf), d_sh(h_sh), d_sg(h_sg);
        Device<float>    d_ew_f32(h_ew_f32);
        Device<int32_t>  d_sorted(h_sorted), d_inv(h_inv);

        /* Test both moe_gather and moe_gather_inv */
        RadArgs sa{}; sa.p = ps; sa.n_p = 5;
        const int64_t sbytes = k_g->scratch(&sa);
        Device<uint8_t> d_scr(std::vector<uint8_t>((size_t)(sbytes > 0 ? sbytes : 16), 0));

        std::vector<uint16_t> got_g, got_gi;
        for (int pass = 0; pass < 2; ++pass) {
            const bool use_inv = (pass == 1);
            Device<uint16_t> d_y(std::vector<uint16_t>((size_t)(c.M * y_ld), 0));
            RadTensor ts[6]{};
            ts[0] = tens(d_ye.p, RAD_BF16, {T, c.n}, {ye_ld, 1});
            ts[1] = c.f32_w ? tens(d_ew_f32.p, RAD_F32, {c.M, c.top_k})
                            : tens(d_ew_bf.p, RAD_BF16, {c.M, c.top_k});
            ts[2] = tens(use_inv ? d_inv.p : d_sorted.p, RAD_I32, {T});
            if (c.shared) {
                ts[3] = tens(d_sh.p, RAD_BF16, {c.M, c.n});
                ts[4] = tens(d_sg.p, RAD_BF16, {c.M});
            }
            ts[5] = tens(d_y.p, RAD_BF16, {c.M, c.n}, {y_ld, 1});
            RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 5;
            if (!use_inv && sbytes > 0) { a.scratch = d_scr.p; a.scratch_bytes = sbytes; }
            if ((use_inv ? k_gi : k_g)->launch(&a, nullptr) != RAD_OK) {
                fail_msg(c.tag, use_inv ? "moe_gather_inv failed" : "moe_gather failed");
                goto next_gather;
            }
            hipcheck(hipDeviceSynchronize(), c.tag);
            if (use_inv) got_gi = d_y.get(); else got_g = d_y.get();
        }

        if (got_g != got_gi) {
            fail_msg(c.tag, "moe_gather and moe_gather_inv outputs differ");
            continue;
        }
        /* Compare only active columns [0, n) per row */
        {
            std::vector<uint16_t> g_act((size_t)(c.M * c.n)), r_act((size_t)(c.M * c.n));
            for (int64_t m = 0; m < c.M; ++m) {
                std::memcpy(&g_act[(size_t)(m * c.n)], &got_g[(size_t)(m * y_ld)], (size_t)c.n * 2);
                std::memcpy(&r_act[(size_t)(m * c.n)], &h_y_ref[(size_t)(m * y_ld)], (size_t)c.n * 2);
            }
            if (check_bf16_parity(c.tag, g_act, r_act, 0.02f, 5e-3f)) pass_msg(c.tag);
        }
    next_gather:;
    }

    /* Negative guards: sh without sg, bad act, missing scratch on T > 512 */
    {
        Device<uint16_t> d_ye(std::vector<uint16_t>(1024 * 64, 0)), d_ew(std::vector<uint16_t>(1024, 0)),
                         d_sh(std::vector<uint16_t>(128 * 64, 0)), d_y(std::vector<uint16_t>(128 * 64, 0));
        Device<int32_t>  d_st(std::vector<int32_t>(1024, 0));
        const RadParam ps[] = { RAD_INT("M", 128), RAD_INT("n", 64), RAD_INT("top_k", 8), RAD_STR("dtype", "bf16") };
        RadTensor ts[6]{};
        ts[0] = tens(d_ye.p, RAD_BF16, {1024, 64});
        ts[1] = tens(d_ew.p, RAD_BF16, {128, 8});
        ts[2] = tens(d_st.p, RAD_I32, {1024});
        ts[5] = tens(d_y.p, RAD_BF16, {128, 64});
        RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 4;
        if (k_g->launch(&a, nullptr) != RAD_E_SCRATCH) {
            fail_msg("gather_neg_scratch", "expected RAD_E_SCRATCH");
            return;
        }
        ts[3] = tens(d_sh.p, RAD_BF16, {128, 64});
        if (k_g->launch(&a, nullptr) != RAD_E_INVAL) {
            fail_msg("gather_neg_half_shared", "expected RAD_E_INVAL for sh without sg");
            return;
        }
        pass_msg("gather_neg_guards");
    }
}

/* Build deterministic sorted_tok & expert_offset with optional empty experts and dropped tail */
void make_routing(int64_t M, int64_t top_k, int64_t ne, bool drop_some,
                  std::vector<int32_t>& sorted, std::vector<int32_t>& off) {
    const int64_t T = M * top_k;
    std::vector<std::vector<int32_t>> buckets((size_t)ne);
    for (int64_t i = 0; i < T; ++i) {
        if (drop_some && (i % 7 == 3)) continue;
        /* Concentrate slots to create both multi-token runs and empty experts */
        int64_t e = (int64_t)(rng_u32() % (uint32_t)ne);
        if (ne >= 4 && (i % 3 == 0)) e = e & ~1LL; /* bias even experts, leave some odd empty */
        buckets[(size_t)e].push_back((int32_t)i);
    }
    off.assign((size_t)(ne + 1), 0);
    sorted.assign((size_t)T, -1);
    int64_t pos = 0;
    for (int64_t e = 0; e < ne; ++e) {
        off[(size_t)e] = (int32_t)pos;
        for (int32_t s : buckets[(size_t)e]) sorted[(size_t)pos++] = s;
    }
    off[(size_t)ne] = (int32_t)pos;
}

/* ================================================================== 3. moe_gemm_q (i8a8 / i8a8h) */

void test_moe_gemm_i8a8(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* kv   = find_row(v10, "v10_moe_gemm_i8a8");
    const RadKernelInfo* kref = find_op(ref, "moe_gemm_q");
    if (!kv || !kref) { fail_msg("moe_gemm_i8_rows", "missing rows"); return; }

    struct Case {
        int64_t M, top_k, ne;
        int64_t N_even, K_even, N_odd, K_odd, parts;
        int64_t a_group;
        bool a_sorted;
        bool ptr_table;
        uint32_t s_dt;
        bool drop_some;
        int64_t a_pad;
        const char* tag;
    };
    const Case cases[] = {
        /* Decode stream path (T <= 32) */
        {  1, 8,  16, 1536, 2816, 1536, 2816, 1, 128, false, true,  RAD_BF16, false, 0, "moe_i8_dec_gemma4_gu_ptrtab" },
        {  1, 8,  16, 2816,  768, 2816,  768, 1, 128, true,  true,  RAD_BF16, false, 0, "moe_i8_dec_gemma4_dn_sorted" },
        {  2, 4,   8,   73,  512,   73,  512, 1, 256, false, false, RAD_F16,  true,  4, "moe_i8_dec_ag256_f16_oddN_drops" },
        {  3, 2,   1,    1,  256,    1,  256, 1, 256, true,  false, RAD_F32,  false, 0, "moe_i8_dec_ne1_n1_f32_ag256" },
        {  2, 4,   6,  128,  512,   64,  256, 2, 128, false, true,  RAD_BF16, true,  0, "moe_i8_dec_unequal_parts2" },
        /* Prefill tiled path (T > 32) */
        {  8, 8,  16,  256,  512,  256,  512, 1, 128, false, true,  RAD_BF16, true,  0, "moe_i8_pre_t64_token_ptrtab_drops" },
        { 10, 4,  12,  192,  768,  192,  768, 1, 128, true,  false, RAD_BF16, false, 4, "moe_i8_pre_t40_sorted_stacked" },
        { 17, 4,   8,  137,  512,  137,  512, 1, 256, false, true,  RAD_F16,  true,  0, "moe_i8_pre_t68_ag256_f16_oddN" },
        { 12, 4,   6,  128,  512,   64,  256, 2, 256, false, true,  RAD_F32,  true,  0, "moe_i8_pre_t48_unequal_parts2_f32" },
    };

    for (const auto& c : cases) {
        const int64_t T     = c.M * c.top_k;
        const int64_t N_out = std::max(c.N_even, c.N_odd);
        const int64_t K_max = std::max(c.K_even, c.K_odd);
        const int64_t AR    = c.a_sorted ? T : c.M;
        const int64_t a_ld  = K_max + c.a_pad;
        const int64_t sa_c  = K_max / c.a_group;
        const int64_t ne0   = (c.ne + 1) / 2;
        const int64_t ne1   = c.ne / 2;
        const int64_t g0    = c.K_even / 128;
        const int64_t g1    = c.K_odd / 128;
        const size_t  eb    = (c.s_dt == RAD_F32) ? 4u : 2u;

        std::vector<int32_t> h_sorted, h_off;
        make_routing(c.M, c.top_k, c.ne, c.drop_some, h_sorted, h_off);

        auto hA  = rand_i8((size_t)(AR * a_ld));
        auto hAS = rand_f32((size_t)(AR * sa_c), 0.004f, 0.025f);
        auto hW0 = rand_i8((size_t)(ne0 * c.N_even * c.K_even));
        auto hW1 = rand_i8((size_t)(std::max<int64_t>(1, ne1) * c.N_odd * c.K_odd));

        auto make_sc = [&](int64_t cnt) {
            std::vector<uint8_t> buf((size_t)cnt * eb);
            for (int64_t i = 0; i < cnt; ++i) {
                float v = rng_f32(0.002f, 0.02f);
                if (c.s_dt == RAD_BF16) {
                    uint16_t b = f32_to_bf16(v);
                    std::memcpy(buf.data() + (size_t)i * 2, &b, 2);
                } else if (c.s_dt == RAD_F16) {
                    uint16_t h = f32_to_f16(v);
                    std::memcpy(buf.data() + (size_t)i * 2, &h, 2);
                } else {
                    std::memcpy(buf.data() + (size_t)i * 4, &v, 4);
                }
            }
            return buf;
        };
        auto hS0 = make_sc(ne0 * c.N_even * g0);
        auto hS1 = make_sc(std::max<int64_t>(1, ne1) * c.N_odd * g1);

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N_even), RAD_INT("K", c.K_even),
            RAD_INT("N_odd", c.N_odd), RAD_INT("K_odd", c.K_odd), RAD_INT("parts", c.parts),
            RAD_INT("n_expert", c.ne), RAD_INT("top_k", c.top_k),
            RAD_INT("group", 128), RAD_INT("a_group", c.a_group),
            RAD_STR("a_order", c.a_sorted ? "sorted" : "token"),
            RAD_STR("dtype", "i8a8h")
        };

        /* libref (stacked weight tables) */
        std::vector<uint16_t> hY_ref((size_t)(T * N_out), 0xBEEFu);
        {
            RadTensor ts[9] = {
                tens(hA.data(), RAD_I8, {AR, K_max}, {a_ld, 1}),
                tens(hAS.data(), RAD_F32, {AR, sa_c}),
                tens(hW0.data(), RAD_I8, {ne0, c.N_even, c.K_even}),
                tens(hS0.data(), c.s_dt, {ne0, c.N_even, g0}),
                tens(h_sorted.data(), RAD_I32, {T}),
                tens(h_off.data(), RAD_I32, {c.ne + 1}),
                tens(hW1.data(), RAD_I8, {ne1, c.N_odd, c.K_odd}),
                tens(hS1.data(), c.s_dt, {ne1, c.N_odd, g1}),
                tens(hY_ref.data(), RAD_BF16, {T, N_out}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 12;
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
        }

        /* libv10 (pointer-array or stacked weight tables) */
        Device<int8_t>   dA(hA), dW0(hW0), dW1(hW1);
        Device<float>    dAS(hAS);
        Device<uint8_t>  dS0(hS0), dS1(hS1);
        Device<int32_t>  dST(h_sorted), dOF(h_off);
        Device<uint16_t> dY(std::vector<uint16_t>((size_t)(T * N_out), 0xBEEFu));

        std::vector<const void*> pw0((size_t)ne0), ps0((size_t)ne0),
                                 pw1((size_t)std::max<int64_t>(1, ne1)),
                                 ps1((size_t)std::max<int64_t>(1, ne1));
        for (int64_t i = 0; i < ne0; ++i) {
            pw0[(size_t)i] = dW0.p + (size_t)(i * c.N_even * c.K_even);
            ps0[(size_t)i] = dS0.p + (size_t)(i * c.N_even * g0) * eb;
        }
        for (int64_t i = 0; i < ne1; ++i) {
            pw1[(size_t)i] = dW1.p + (size_t)(i * c.N_odd * c.K_odd);
            ps1[(size_t)i] = dS1.p + (size_t)(i * c.N_odd * g1) * eb;
        }
        Device<const void*> dPW0(pw0), dPS0(ps0), dPW1(pw1), dPS1(ps1);

        {
            RadTensor tw0 = c.ptr_table
                ? tens(dPW0.p, RAD_I8, {ne0, c.N_even, c.K_even}, {0, c.K_even, 1})
                : tens(dW0.p, RAD_I8, {ne0, c.N_even, c.K_even});
            RadTensor ts0 = c.ptr_table
                ? tens(dPS0.p, c.s_dt, {ne0, c.N_even, g0}, {0, g0, 1})
                : tens(dS0.p, c.s_dt, {ne0, c.N_even, g0});
            RadTensor tw1{}, ts1{};
            if (ne1 > 0) {
                tw1 = c.ptr_table
                    ? tens(dPW1.p, RAD_I8, {ne1, c.N_odd, c.K_odd}, {0, c.K_odd, 1})
                    : tens(dW1.p, RAD_I8, {ne1, c.N_odd, c.K_odd});
                ts1 = c.ptr_table
                    ? tens(dPS1.p, c.s_dt, {ne1, c.N_odd, g1}, {0, g1, 1})
                    : tens(dS1.p, c.s_dt, {ne1, c.N_odd, g1});
            }
            RadTensor ts[9] = {
                tens(dA.p, RAD_I8, {AR, K_max}, {a_ld, 1}),
                tens(dAS.p, RAD_F32, {AR, sa_c}),
                tw0, ts0,
                tens(dST.p, RAD_I32, {T}),
                tens(dOF.p, RAD_I32, {c.ne + 1}),
                tw1, ts1,
                tens(dY.p, RAD_BF16, {T, N_out}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 12;
            const int64_t sb = kv->scratch ? kv->scratch(&a) : 0;
            if (sb < 0) { fail_msg(c.tag, "negative scratch for i8a8"); continue; }
            Device<uint8_t> dScr(std::vector<uint8_t>((size_t)(sb > 0 ? sb : 16), 0));
            if (sb > 0) { a.scratch = dScr.p; a.scratch_bytes = sb; }
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 launch failed"); continue; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }

        const std::vector<uint16_t> got_y = dY.get();
        bool zero_ok = true;
        const int64_t active = (int64_t)h_off[(size_t)c.ne];
        for (int64_t s = active; s < T && zero_ok; ++s) {
            for (int64_t col = 0; col < N_out; ++col) {
                if (got_y[(size_t)(s * N_out + col)] != 0u) {
                    fail_msg(c.tag, "dropped row not exact 0u");
                    zero_ok = false;
                    break;
                }
            }
        }
        if (zero_ok && c.N_even != c.N_odd) {
            const int64_t p_out = N_out / c.parts;
            for (int64_t e = 0; e < c.ne && zero_ok; ++e) {
                const int64_t n_cls = (e & 1) ? c.N_odd : c.N_even;
                const int64_t p_cls = n_cls / c.parts;
                if (p_cls >= p_out) continue;
                for (int64_t s = h_off[(size_t)e]; s < h_off[(size_t)(e + 1)] && zero_ok; ++s) {
                    for (int64_t pt = 0; pt < c.parts && zero_ok; ++pt) {
                        for (int64_t col = p_cls; col < p_out; ++col) {
                            if (got_y[(size_t)(s * N_out + pt * p_out + col)] != 0u) {
                                fail_msg(c.tag, "padded part column not exact 0u");
                                zero_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (zero_ok && check_bf16_parity(c.tag, got_y, hY_ref, 0.05f, 1.5e-2f)) pass_msg(c.tag);
    }

    /* Negative guards for moe_gemm_i8a8 */
    {
        Device<int8_t>   dA(std::vector<int8_t>(256, 0)), dW(std::vector<int8_t>(16 * 256, 0));
        Device<float>    dAS(std::vector<float>(2, 0.0f));
        Device<uint16_t> dS(std::vector<uint16_t>(16 * 2, 0)), dY(std::vector<uint16_t>(16, 0));
        Device<int32_t>  dST(std::vector<int32_t>(1, 0)), dOF(std::vector<int32_t>(3, 0));
        RadTensor ts[9] = {
            tens(dA.p, RAD_I8, {1, 256}), tens(dAS.p, RAD_F32, {1, 2}),
            tens(dW.p, RAD_I8, {1, 16, 256}), tens(dS.p, RAD_BF16, {1, 16, 2}),
            tens(dST.p, RAD_I32, {1}), tens(dOF.p, RAD_I32, {3}),
            RadTensor{}, RadTensor{},
            tens(dY.p, RAD_BF16, {1, 16}),
        };
        const RadParam p_miss_odd[] = {
            RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 256),
            RAD_INT("n_expert", 2), RAD_INT("top_k", 1), RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
        };
        RadArgs a{}; a.t = ts; a.n_t = 9; a.p = p_miss_odd; a.n_p = 7;
        if (kv->launch(&a, nullptr) != RAD_E_INVAL) {
            fail_msg("moe_i8_neg_missing_odd", "expected RAD_E_INVAL");
            return;
        }
        const RadParam p_bad_grp[] = {
            RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 256),
            RAD_INT("n_expert", 1), RAD_INT("top_k", 1), RAD_INT("group", 256), RAD_STR("dtype", "i8a8h")
        };
        a.p = p_bad_grp;
        if (kv->launch(&a, nullptr) != RAD_E_SHAPE) {
            fail_msg("moe_i8_neg_bad_group", "expected RAD_E_SHAPE");
            return;
        }
        pass_msg("moe_i8_neg_guards");
    }
}

/* ================================================================== 4. moe_gemm (bf16) */

void test_moe_gemm_bf16(const KernelPlugin& v10, const KernelPlugin& ref) {
    const RadKernelInfo* kv   = find_row(v10, "v10_moe_gemm_bf16");
    const RadKernelInfo* kref = find_op(ref, "moe_gemm");
    if (!kv || !kref) { fail_msg("moe_gemm_bf16_rows", "missing rows"); return; }

    struct Case {
        int64_t M, top_k, ne, N, K;
        bool a_sorted;
        bool ptr_table;
        bool drop_some;
        int64_t a_pad;
        const char* tag;
    };
    const Case cases[] = {
        /* Decode stream path (T <= 32) */
        {  1, 8, 16, 2816,  704, true,  true,  false, 0, "moe_bf16_dec_gemma4_unpad_k704" },
        {  2, 4,  8,   73,  768, false, true,  true,  2, "moe_bf16_dec_k768_oddN_drops" },
        {  3, 2,  4,    1,    8, true,  false, false, 0, "moe_bf16_dec_min_n1_k8" },
        /* Prefill tiled path (T > 32) */
        {  8, 8, 16,  256,  704, true,  true,  true,  0, "moe_bf16_pre_t64_k704_ptrtab_drops" },
        { 12, 4, 12,  137,  520, false, false, true,  2, "moe_bf16_pre_t48_k520_oddN_stacked" },
        {  5, 8,  8,  128,   24, true,  true,  false, 0, "moe_bf16_pre_t40_k24_subtile" },
    };

    for (const auto& c : cases) {
        const int64_t T    = c.M * c.top_k;
        const int64_t AR   = c.a_sorted ? T : c.M;
        const int64_t a_ld = c.K + c.a_pad;

        std::vector<int32_t> h_sorted, h_off;
        make_routing(c.M, c.top_k, c.ne, c.drop_some, h_sorted, h_off);

        auto hA = rand_bf16((size_t)(AR * a_ld), -0.5f, 0.5f);
        auto hW = rand_bf16((size_t)(c.ne * c.N * c.K), -0.5f, 0.5f);

        const RadParam ps[] = {
            RAD_INT("M", c.M), RAD_INT("N", c.N), RAD_INT("K", c.K),
            RAD_INT("n_expert", c.ne), RAD_INT("top_k", c.top_k),
            RAD_STR("a_order", c.a_sorted ? "sorted" : "token"),
            RAD_STR("dtype", "bf16")
        };

        std::vector<uint16_t> hY_ref((size_t)(T * c.N), 0xBEEFu);
        {
            RadTensor ts[5] = {
                tens(hA.data(), RAD_BF16, {AR, c.K}, {a_ld, 1}),
                tens(hW.data(), RAD_BF16, {c.ne, c.N, c.K}),
                tens(h_sorted.data(), RAD_I32, {T}),
                tens(h_off.data(), RAD_I32, {c.ne + 1}),
                tens(hY_ref.data(), RAD_BF16, {T, c.N}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 7;
            if (kref->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libref failed"); continue; }
        }

        Device<uint16_t> dA(hA), dW(hW);
        Device<int32_t>  dST(h_sorted), dOF(h_off);
        Device<uint16_t> dY(std::vector<uint16_t>((size_t)(T * c.N), 0xBEEFu));
        std::vector<const void*> pw((size_t)c.ne);
        for (int64_t e = 0; e < c.ne; ++e) pw[(size_t)e] = dW.p + (size_t)(e * c.N * c.K);
        Device<const void*> dPW(pw);

        {
            RadTensor tw = c.ptr_table
                ? tens(dPW.p, RAD_BF16, {c.ne, c.N, c.K}, {0, c.K, 1})
                : tens(dW.p, RAD_BF16, {c.ne, c.N, c.K});
            RadTensor ts[5] = {
                tens(dA.p, RAD_BF16, {AR, c.K}, {a_ld, 1}),
                tw,
                tens(dST.p, RAD_I32, {T}),
                tens(dOF.p, RAD_I32, {c.ne + 1}),
                tens(dY.p, RAD_BF16, {T, c.N}),
            };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 7;
            const int64_t sb = kv->scratch ? kv->scratch(&a) : 0;
            if (sb < 0) { fail_msg(c.tag, "negative scratch for bf16"); continue; }
            Device<uint8_t> dScr(std::vector<uint8_t>((size_t)(sb > 0 ? sb : 16), 0));
            if (sb > 0) { a.scratch = dScr.p; a.scratch_bytes = sb; }
            if (kv->launch(&a, nullptr) != RAD_OK) { fail_msg(c.tag, "libv10 launch failed"); continue; }
            hipcheck(hipDeviceSynchronize(), c.tag);
        }

        const std::vector<uint16_t> got_y = dY.get();
        bool zero_ok = true;
        const int64_t active = (int64_t)h_off[(size_t)c.ne];
        for (int64_t s = active; s < T && zero_ok; ++s) {
            for (int64_t col = 0; col < c.N; ++col) {
                if (got_y[(size_t)(s * c.N + col)] != 0u) {
                    fail_msg(c.tag, "dropped row not exact 0u");
                    zero_ok = false;
                    break;
                }
            }
        }
        if (zero_ok && check_bf16_parity(c.tag, got_y, hY_ref, 0.05f, 1.5e-2f)) pass_msg(c.tag);
    }

    /* Negative guard: K % 8 != 0 */
    {
        Device<uint16_t> dA(std::vector<uint16_t>(12, 0)), dW(std::vector<uint16_t>(16 * 12, 0)),
                         dY(std::vector<uint16_t>(16, 0));
        Device<int32_t>  dST(std::vector<int32_t>(1, 0)), dOF(std::vector<int32_t>(2, 0));
        RadTensor ts[5] = {
            tens(dA.p, RAD_BF16, {1, 12}), tens(dW.p, RAD_BF16, {1, 16, 12}),
            tens(dST.p, RAD_I32, {1}), tens(dOF.p, RAD_I32, {2}), tens(dY.p, RAD_BF16, {1, 16})
        };
        const RadParam ps[] = {
            RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 12),
            RAD_INT("n_expert", 1), RAD_INT("top_k", 1), RAD_STR("dtype", "bf16")
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 6;
        if (kv->launch(&a, nullptr) != RAD_E_SHAPE) {
            fail_msg("moe_bf16_neg_k12", "expected RAD_E_SHAPE for K=12");
            return;
        }
        pass_msg("moe_bf16_neg_guards");
    }
}

/* ================================================================== 6. Extra review edge cases */

void test_review_edge_cases(const KernelPlugin& v10, const KernelPlugin& ref) {
    /* 6a. v10_moe_gemm_i8a8 layout encoding/rotation guard hook */
    {
        const RadKernelInfo* ki = find_row(v10, "v10_moe_gemm_i8a8");
        if (!ki || !ki->layout) {
            fail_msg("moe_i8_layout_hook", "missing layout hook on v10_moe_gemm_i8a8");
        } else {
            auto make_enc = [](uint32_t cdt, uint32_t sdt, int64_t br, int64_t bc,
                               const char* rot) {
                RadEncoding e{};
                std::strncpy(e.scheme, "affine", RAD_ENC_STR - 1);
                std::strncpy(e.transform, rot, RAD_ENC_STR - 1);
                e.n_planes = 2;
                std::strncpy(e.plane[0].role, "codes", RAD_ENC_STR - 1);
                e.plane[0].dtype = cdt;
                e.plane[0].kind = RAD_PLANE_TILED;
                e.plane[0].block[0] = 1;
                e.plane[0].block[1] = 1;
                std::strncpy(e.plane[1].role, "scale", RAD_ENC_STR - 1);
                e.plane[1].dtype = sdt;
                e.plane[1].kind = RAD_PLANE_TILED;
                e.plane[1].block[0] = br;
                e.plane[1].block[1] = bc;
                return e;
            };
            const RadParam ps_h[] = {
                RAD_INT("N", 64), RAD_INT("K", 256), RAD_INT("N_odd", 48), RAD_INT("K_odd", 128),
                RAD_INT("group", 128), RAD_INT("parts", 2), RAD_STR("dtype", "i8a8h")
            };
            const RadParam ps_p[] = {
                RAD_INT("N", 64), RAD_INT("K", 256), RAD_INT("group", 128), RAD_STR("dtype", "i8a8")
            };
            RadLayout out{};
            int sel0 = 0, sel1 = 1;
            RadTensor pl_c0 = tens(nullptr, RAD_I8, {64, 256});
            RadTensor pl_s0 = tens(nullptr, RAD_BF16, {64, 2});
            RadTensor pl_c1 = tens(nullptr, RAD_I8, {48, 128});
            RadTensor pl_s1 = tens(nullptr, RAD_F32, {48, 1});
            RadEncoding enc_h_bf16 = make_enc(RAD_I8, RAD_BF16, 1, 128, "fwht128");
            RadEncoding enc_h_f16  = make_enc(RAD_I8, RAD_F16,  1, 128, "fwht128");
            RadEncoding enc_h_f32  = make_enc(RAD_I8, RAD_F32,  1, 128, "fwht128");
            RadEncoding enc_p_bf16 = make_enc(RAD_I8, RAD_BF16, 1, 128, "");
            RadEncoding enc_blk128 = make_enc(RAD_I8, RAD_BF16, 128, 128, "fwht128");
            RadEncoding enc_fp8    = make_enc(RAD_F8E4M3, RAD_BF16, 1, 128, "fwht128");
            bool ok = true;
            /* Valid in-place row-major weights return RAD_E_UNSUPPORTED (not RAD_E_DTYPE). */
            ok &= (ki->layout(ps_h, 7, 2, &enc_h_bf16, &sel0, &pl_c0, 1, &out) == RAD_E_UNSUPPORTED);
            ok &= (ki->layout(ps_h, 7, 3, &enc_h_f16,  &sel1, &pl_s0, 1, &out) == RAD_E_UNSUPPORTED);
            ok &= (ki->layout(ps_h, 7, 6, &enc_h_f32,  &sel0, &pl_c1, 1, &out) == RAD_E_UNSUPPORTED);
            ok &= (ki->layout(ps_h, 7, 7, &enc_h_f32,  &sel1, &pl_s1, 1, &out) == RAD_E_UNSUPPORTED);
            ok &= (ki->layout(ps_p, 4, 2, &enc_p_bf16, &sel0, &pl_c0, 1, &out) == RAD_E_UNSUPPORTED);
            /* Mismatched rotation / block / dtype MUST return RAD_E_DTYPE. */
            ok &= (ki->layout(ps_h, 7, 2, &enc_p_bf16, &sel0, &pl_c0, 1, &out) == RAD_E_DTYPE);
            ok &= (ki->layout(ps_p, 4, 2, &enc_h_bf16, &sel0, &pl_c0, 1, &out) == RAD_E_DTYPE);
            ok &= (ki->layout(ps_h, 7, 2, &enc_blk128, &sel0, &pl_c0, 1, &out) == RAD_E_DTYPE);
            ok &= (ki->layout(ps_h, 7, 2, &enc_fp8,    &sel0, &pl_c0, 1, &out) == RAD_E_DTYPE);
            /* Wrong shape returns RAD_E_SHAPE. */
            ok &= (ki->layout(ps_h, 7, 6, &enc_h_bf16, &sel0, &pl_c0, 1, &out) == RAD_E_SHAPE);
            if (ok) pass_msg("moe_i8_layout_hook");
            else    fail_msg("moe_i8_layout_hook", "unexpected return code from v10_rad_layout_moe_i8");
        }
    }

    /* 6b. router_gemm_topk_scatter: exact lower-id tie-breaking, NaN/-Inf/+Inf safety, neg guards */
    {
        const RadKernelInfo* kv = find_row(v10, "v10_router_gemm_topk_scatter_bf16");
        if (!kv) { fail_msg("router_edge_rows", "missing row"); return; }

        /* Exact tie-breaking: all 128 experts get identical logit 1.0 -> must pick 0,1,2,3,4,5,6,7. */
        {
            const int64_t M = 2, K = 32, ne = 128, top_k = 8;
            Device<uint16_t> dA(std::vector<uint16_t>((size_t)(M * K), f32_to_bf16(0.25f)));
            Device<uint16_t> dB(std::vector<uint16_t>((size_t)(ne * K), f32_to_bf16(0.125f)));
            Device<uint16_t> dLG(std::vector<uint16_t>((size_t)(M * ne), 0));
            Device<uint16_t> dEW(std::vector<uint16_t>((size_t)(M * top_k), 0));
            Device<int32_t>  dIDS(std::vector<int32_t>((size_t)(M * top_k), -9));
            Device<int32_t>  dST(std::vector<int32_t>((size_t)(M * top_k), -9));
            Device<int32_t>  dOF(std::vector<int32_t>((size_t)(ne + 1), -9));
            Device<int32_t>  dCN(std::vector<int32_t>((size_t)ne, -9));
            const RadTensor ts[] = {
                tens(dA.p, RAD_BF16, {M, K}), tens(dB.p, RAD_BF16, {ne, K}),
                RadTensor{}, tens(dLG.p, RAD_BF16, {M, ne}),
                tens(dIDS.p, RAD_I32, {M, top_k}), tens(dEW.p, RAD_BF16, {M, top_k}),
                tens(dST.p, RAD_I32, {M * top_k}), tens(dOF.p, RAD_I32, {ne + 1}),
                tens(dCN.p, RAD_I32, {ne}), RadTensor{}
            };
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", ne),
                RAD_INT("n_local", ne), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                RAD_INT("expert_base", 0), RAD_STR("dtype", "bf16")
            };
            RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps; a.n_p = 8;
            const int rc = kv->launch(&a, nullptr);
            hipcheck(hipDeviceSynchronize(), "router_tie");
            const std::vector<int32_t> got_ids = dIDS.get();
            bool ok = (rc == RAD_OK);
            for (int64_t m = 0; m < M && ok; ++m)
                for (int64_t r = 0; r < top_k; ++r)
                    if (got_ids[(size_t)(m * top_k + r)] != (int32_t)r) ok = false;
            if (ok) pass_msg("router_fused_exact_tie_break");
            else    fail_msg("router_fused_exact_tie_break", "ties not broken to lowest expert id");
        }

        /* NaN / -Inf / +Inf logit resilience: no NaN weights, no lost finite experts. */
        {
            const int64_t K = 16, ne = 16, top_k = 4;
            bool ok = true;
            /* Subcase A: expert 0 gets qNaN, experts 1..15 finite -> picks 15,14,13,12, finite ew. */
            {
                const int64_t M = 1;
                std::vector<uint16_t> hA((size_t)(M * K), f32_to_bf16(0.0f));
                std::vector<uint16_t> hB((size_t)(ne * K), f32_to_bf16(0.0f));
                hA[0] = f32_to_bf16(1.0f);
                hB[0] = 0x7FC0u; /* qNaN in bf16 */
                for (int64_t e = 1; e < ne; ++e) hB[(size_t)(e * K)] = f32_to_bf16((float)e * 0.1f);
                Device<uint16_t> dA(hA), dB(hB), dLG(std::vector<uint16_t>((size_t)(M * ne), 0));
                Device<float>    dEW(std::vector<float>((size_t)(M * top_k), -1.0f));
                Device<int32_t>  dIDS(std::vector<int32_t>((size_t)(M * top_k), -9));
                Device<int32_t>  dST(std::vector<int32_t>((size_t)(M * top_k), -9));
                Device<int32_t>  dOF(std::vector<int32_t>((size_t)(ne + 1), -9));
                Device<int32_t>  dCN(std::vector<int32_t>((size_t)ne, -9));
                const RadTensor ts[] = {
                    tens(dA.p, RAD_BF16, {M, K}), tens(dB.p, RAD_BF16, {ne, K}),
                    RadTensor{}, tens(dLG.p, RAD_BF16, {M, ne}),
                    tens(dIDS.p, RAD_I32, {M, top_k}), tens(dEW.p, RAD_F32, {M, top_k}),
                    tens(dST.p, RAD_I32, {M * top_k}), tens(dOF.p, RAD_I32, {ne + 1}),
                    tens(dCN.p, RAD_I32, {ne}), RadTensor{}
                };
                const RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", ne),
                    RAD_INT("n_local", ne), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                    RAD_INT("expert_base", 0), RAD_STR("dtype", "bf16")
                };
                RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps; a.n_p = 8;
                ok &= (kv->launch(&a, nullptr) == RAD_OK);
                hipcheck(hipDeviceSynchronize(), "router_nan");
                const std::vector<int32_t> got_ids = dIDS.get();
                const std::vector<float>   got_ew  = dEW.get();
                if (got_ids[0] != 15 || got_ids[1] != 14 || got_ids[2] != 13 || got_ids[3] != 12)
                    ok = false;
                for (float w : got_ew) if (!std::isfinite(w)) ok = false;
            }
            /* Subcase B: Row 0 all -Inf; Row 1 expert 3 = +Inf and others = -Inf (no NaN logits). */
            {
                const int64_t M = 2;
                std::vector<uint16_t> hA((size_t)(M * K), f32_to_bf16(0.0f));
                std::vector<uint16_t> hB((size_t)(ne * K), f32_to_bf16(0.0f));
                hA[0 * K + 0] = 0xFF80u; /* -Inf */
                hA[1 * K + 1] = 0x7F80u; /* +Inf */
                for (int64_t e = 0; e < ne; ++e) {
                    hB[(size_t)(e * K + 0)] = f32_to_bf16(1.0f);
                    hB[(size_t)(e * K + 1)] = f32_to_bf16(e == 3 ? 1.0f : -1.0f);
                }
                Device<uint16_t> dA(hA), dB(hB), dLG(std::vector<uint16_t>((size_t)(M * ne), 0));
                Device<float>    dEW(std::vector<float>((size_t)(M * top_k), -1.0f));
                Device<int32_t>  dIDS(std::vector<int32_t>((size_t)(M * top_k), -9));
                Device<int32_t>  dST(std::vector<int32_t>((size_t)(M * top_k), -9));
                Device<int32_t>  dOF(std::vector<int32_t>((size_t)(ne + 1), -9));
                Device<int32_t>  dCN(std::vector<int32_t>((size_t)ne, -9));
                const RadTensor ts[] = {
                    tens(dA.p, RAD_BF16, {M, K}), tens(dB.p, RAD_BF16, {ne, K}),
                    RadTensor{}, tens(dLG.p, RAD_BF16, {M, ne}),
                    tens(dIDS.p, RAD_I32, {M, top_k}), tens(dEW.p, RAD_F32, {M, top_k}),
                    tens(dST.p, RAD_I32, {M * top_k}), tens(dOF.p, RAD_I32, {ne + 1}),
                    tens(dCN.p, RAD_I32, {ne}), RadTensor{}
                };
                const RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", ne),
                    RAD_INT("n_local", ne), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                    RAD_INT("expert_base", 0), RAD_STR("dtype", "bf16")
                };
                RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps; a.n_p = 8;
                ok &= (kv->launch(&a, nullptr) == RAD_OK);
                hipcheck(hipDeviceSynchronize(), "router_inf");
                const std::vector<int32_t> got_ids = dIDS.get();
                const std::vector<float>   got_ew  = dEW.get();
                if (got_ids[0] != 0 || got_ids[1] != 1 || got_ids[2] != 2 || got_ids[3] != 3)
                    ok = false;
                if (got_ids[top_k + 0] != 3) ok = false;
                for (float w : got_ew) if (!std::isfinite(w)) ok = false;
            }
            if (ok) pass_msg("router_fused_nan_inf_safe");
            else    fail_msg("router_fused_nan_inf_safe", "NaN weight or corrupted top-k on NaN/Inf logits");
        }

        /* Router negative guards: M>64, M*top_k>1024, top_k>32, top_k>n_expert, gate_b without gate */
        {
            Device<uint16_t> dA(std::vector<uint16_t>(65 * 16, 0));
            Device<uint16_t> dB(std::vector<uint16_t>(64 * 16, 0));
            Device<uint16_t> dLG(std::vector<uint16_t>(65 * 64, 0));
            Device<uint16_t> dEW(std::vector<uint16_t>(65 * 33, 0));
            Device<int32_t>  dIDS(std::vector<int32_t>(65 * 33, 0));
            Device<int32_t>  dST(std::vector<int32_t>(65 * 33, 0));
            Device<int32_t>  dOF(std::vector<int32_t>(65, 0));
            Device<int32_t>  dCN(std::vector<int32_t>(64, 0));
            auto try_r = [&](int64_t M, int64_t ne, int64_t tk, bool bad_gate) {
                const RadTensor ts[] = {
                    tens(dA.p, RAD_BF16, {M, 16}), tens(dB.p, RAD_BF16, {ne, 16}),
                    bad_gate ? tens(dB.p, RAD_BF16, {1, 16}) : RadTensor{},
                    tens(dLG.p, RAD_BF16, {M, ne}),
                    tens(dIDS.p, RAD_I32, {M, tk}), tens(dEW.p, RAD_BF16, {M, tk}),
                    tens(dST.p, RAD_I32, {M * tk}), tens(dOF.p, RAD_I32, {ne + 1}),
                    tens(dCN.p, RAD_I32, {ne}), RadTensor{}
                };
                const RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("K", 16), RAD_INT("n_expert", ne),
                    RAD_INT("n_local", ne), RAD_INT("top_k", tk), RAD_INT("norm", 1),
                    RAD_INT("expert_base", 0), RAD_STR("dtype", "bf16")
                };
                RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps; a.n_p = 8;
                return kv->launch(&a, nullptr);
            };
            bool ok = true;
            ok &= (try_r(65, 16, 4, false)  == RAD_E_SHAPE);  /* M > 64 */
            ok &= (try_r(64, 64, 17, false) == RAD_E_SHAPE);  /* M * top_k = 1088 > 1024 */
            ok &= (try_r(1,  64, 33, false) == RAD_E_SHAPE);  /* top_k > 32 */
            ok &= (try_r(1,  4,  8,  false) == RAD_E_SHAPE);  /* top_k > n_expert */
            ok &= (try_r(1,  16, 4,  true)  == RAD_E_INVAL);  /* gate_b without gate */
            if (ok) pass_msg("router_fused_neg_guards");
            else    fail_msg("router_fused_neg_guards", "negative guard failed");
        }
    }

    /* 6c. Scatter T=1025 boundary + all-dropped + misaligned scratch */
    {
        const RadKernelInfo* k_sc  = find_row(v10, "v10_moe_scatter_i32");
        const RadKernelInfo* k_ref = find_op(ref, "moe_scatter");
        const int64_t M = 205, top_k = 5, T = M * top_k, ne = 32; /* T = 1025 */
        std::vector<int32_t> h_ids((size_t)T, -1); /* all dropped */
        Device<int32_t> d_ids(h_ids);
        Device<int32_t> d_st(std::vector<int32_t>((size_t)T, 99));
        Device<int32_t> d_off(std::vector<int32_t>((size_t)(ne + 1), 99));
        Device<int32_t> d_cnt(std::vector<int32_t>((size_t)ne, 99));
        const RadTensor ts[] = {
            tens(d_ids.p, RAD_I32, {M, top_k}), tens(d_st.p, RAD_I32, {T}),
            tens(d_off.p, RAD_I32, {ne + 1}), tens(d_cnt.p, RAD_I32, {ne})
        };
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n_expert", ne), RAD_INT("top_k", top_k), RAD_INT("expert_base", 0)
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 4;
        const int64_t sb = k_sc->scratch(&a);
        Device<uint8_t> d_scr(std::vector<uint8_t>((size_t)(sb + 16), 0));
        a.scratch = d_scr.p + 1; a.scratch_bytes = sb;
        const int rc_mis = k_sc->launch(&a, nullptr);
        a.scratch = d_scr.p; a.scratch_bytes = sb;
        const int rc_ok = k_sc->launch(&a, nullptr);
        hipcheck(hipDeviceSynchronize(), "scatter_t1025");
        std::vector<int32_t> r_st((size_t)T), r_off((size_t)(ne + 1)), r_cnt((size_t)ne);
        const RadTensor rts[] = {
            tens(h_ids.data(), RAD_I32, {M, top_k}), tens(r_st.data(), RAD_I32, {T}),
            tens(r_off.data(), RAD_I32, {ne + 1}), tens(r_cnt.data(), RAD_I32, {ne})
        };
        RadArgs ra{}; ra.t = rts; ra.n_t = 4; ra.p = ps; ra.n_p = 4;
        k_ref->launch(&ra, nullptr);
        const bool ok = (sb > 0 && rc_mis == RAD_E_ALIGN && rc_ok == RAD_OK &&
                         d_st.get() == r_st && d_off.get() == r_off && d_cnt.get() == r_cnt);
        if (ok) pass_msg("scatter_t1025_all_dropped_align");
        else    fail_msg("scatter_t1025_all_dropped_align", "T=1025 boundary/all-dropped/align check failed");
    }

    /* 6d. Gather T=512 (self-scan) vs T=513 (scratch-inv) boundary + misaligned scratch */
    {
        const RadKernelInfo* k_g   = find_row(v10, "v10_moe_gather_bf16");
        const RadKernelInfo* k_ref = find_op(ref, "moe_gather");
        bool ok = true;
        for (int64_t T : { (int64_t)512, (int64_t)513 }) {
            const int64_t top_k = 1, M = T, n = 64;
            std::vector<uint16_t> h_ye = rand_bf16((size_t)(T * n), -0.5f, 0.5f);
            std::vector<uint16_t> h_ew((size_t)T, f32_to_bf16(0.5f));
            std::vector<uint16_t> h_y((size_t)(M * n), 0);
            std::vector<int32_t>  h_st((size_t)T);
            for (int64_t i = 0; i < T; ++i) h_st[(size_t)i] = (int32_t)((T - 1) - i);
            Device<uint16_t> d_ye(h_ye), d_ew(h_ew), d_y(std::vector<uint16_t>((size_t)(M * n), 0xBEEFu));
            Device<int32_t>  d_st(h_st);
            const RadTensor ts[] = {
                tens(d_ye.p, RAD_BF16, {T, n}), tens(d_ew.p, RAD_BF16, {M, top_k}),
                tens(d_st.p, RAD_I32, {T}), RadTensor{}, RadTensor{},
                tens(d_y.p, RAD_BF16, {M, n})
            };
            const RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("top_k", top_k), RAD_STR("dtype", "bf16") };
            RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 4;
            const int64_t sb = k_g->scratch(&a);
            if (T == 512 && sb != 0) ok = false;
            if (T == 513 && sb <= 0) ok = false;
            Device<uint8_t> d_scr(std::vector<uint8_t>((size_t)(sb + 16), 0));
            if (T == 513) {
                a.scratch = d_scr.p + 2; a.scratch_bytes = sb;
                if (k_g->launch(&a, nullptr) != RAD_E_ALIGN) ok = false;
                a.scratch = d_scr.p; a.scratch_bytes = sb;
            }
            if (k_g->launch(&a, nullptr) != RAD_OK) ok = false;
            hipcheck(hipDeviceSynchronize(), "gather_t512_513");
            const RadTensor rts[] = {
                tens(h_ye.data(), RAD_BF16, {T, n}), tens(h_ew.data(), RAD_BF16, {M, top_k}),
                tens(h_st.data(), RAD_I32, {T}), RadTensor{}, RadTensor{},
                tens(h_y.data(), RAD_BF16, {M, n})
            };
            RadArgs ra{}; ra.t = rts; ra.n_t = 6; ra.p = ps; ra.n_p = 4;
            k_ref->launch(&ra, nullptr);
            ok &= check_bf16_parity("gather_t512_513", d_y.get(), h_y, 0.02f, 5e-3f);
        }
        if (ok) pass_msg("gather_t512_vs_t513_and_align");
        else    fail_msg("gather_t512_vs_t513_and_align", "T=512/513 boundary or align check failed");
    }

    /* 6e. moe_gemm_i8a8 & moe_gemm_bf16: T=32/33 boundary, all-dropped exact 0u, T/top_k & stacked align guards */
    {
        const RadKernelInfo* ki8  = find_row(v10, "v10_moe_gemm_i8a8");
        const RadKernelInfo* kbf  = find_row(v10, "v10_moe_gemm_bf16");
        const RadKernelInfo* ri8  = find_op(ref, "moe_gemm_q");
        const RadKernelInfo* rbf  = find_op(ref, "moe_gemm");
        bool ok = true;
        const int64_t ne = 4, N = 32, K = 128;

        for (int64_t T : { (int64_t)32, (int64_t)33 }) {
            const int64_t top_k = 1, M = T;
            std::vector<int8_t> hA = rand_i8((size_t)(M * K));
            std::vector<float>  hAS((size_t)M, 0.02f);
            std::vector<int8_t> hW0 = rand_i8((size_t)(2 * N * K));
            std::vector<int8_t> hW1 = rand_i8((size_t)(2 * N * K));
            std::vector<uint16_t> hWS0((size_t)(2 * N), f32_to_bf16(0.02f));
            std::vector<uint16_t> hWS1((size_t)(2 * N), f32_to_bf16(0.02f));
            std::vector<int32_t> hST((size_t)T), hOF((size_t)(ne + 1), 0);
            for (int64_t i = 0; i < T; ++i) hST[(size_t)i] = (int32_t)i;
            hOF[0] = 0; hOF[1] = 8; hOF[2] = 16; hOF[3] = 24; hOF[4] = (int32_t)T;

            Device<int8_t>   dA(hA), dW0(hW0), dW1(hW1);
            Device<float>    dAS(hAS);
            Device<uint16_t> dWS0(hWS0), dWS1(hWS1);
            Device<uint16_t> dY(std::vector<uint16_t>((size_t)(T * N), 0xBEEFu));
            Device<int32_t>  dST(hST), dOF(hOF);
            const RadTensor ts[] = {
                tens(dA.p, RAD_I8, {M, K}), tens(dAS.p, RAD_F32, {M, 1}),
                tens(dW0.p, RAD_I8, {2, N, K}), tens(dWS0.p, RAD_BF16, {2, N, 1}),
                tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {ne + 1}),
                tens(dW1.p, RAD_I8, {2, N, K}), tens(dWS1.p, RAD_BF16, {2, N, 1}),
                tens(dY.p, RAD_BF16, {T, N})
            };
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128),
                RAD_INT("n_expert", ne), RAD_INT("top_k", top_k), RAD_STR("dtype", "i8a8")
            };
            RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 7;
            const int64_t sb8 = ki8->scratch ? ki8->scratch(&a) : 0;
            Device<uint8_t> dScr8(std::vector<uint8_t>((size_t)(sb8 > 0 ? sb8 : 16), 0));
            a.scratch = dScr8.p; a.scratch_bytes = sb8;
            if (ki8->launch(&a, nullptr) != RAD_OK) ok = false;
            hipcheck(hipDeviceSynchronize(), "moe_i8_t32_33");
            std::vector<uint16_t> rY((size_t)(T * N), 0);
            const RadTensor rts[] = {
                tens(hA.data(), RAD_I8, {M, K}), tens(hAS.data(), RAD_F32, {M, 1}),
                tens(hW0.data(), RAD_I8, {2, N, K}), tens(hWS0.data(), RAD_BF16, {2, N, 1}),
                tens(hST.data(), RAD_I32, {T}), tens(hOF.data(), RAD_I32, {ne + 1}),
                tens(hW1.data(), RAD_I8, {2, N, K}), tens(hWS1.data(), RAD_BF16, {2, N, 1}),
                tens(rY.data(), RAD_BF16, {T, N})
            };
            RadArgs ra{}; ra.t = rts; ra.n_t = 9; ra.p = ps; ra.n_p = 7;
            ri8->launch(&ra, nullptr);
            ok &= check_bf16_parity("moe_i8_t32_t33", dY.get(), rY, 0.05f, 1.5e-2f);

            /* All-dropped (off = {0,0,0,0,0}) must zero every output uint16 to exact 0u */
            Device<int32_t>  dOF0(std::vector<int32_t>((size_t)(ne + 1), 0));
            Device<int32_t>  dST0(std::vector<int32_t>((size_t)T, -1));
            Device<uint16_t> dY0(std::vector<uint16_t>((size_t)(T * N), 0xBEEFu));
            const RadTensor ts0[] = {
                tens(dA.p, RAD_I8, {M, K}), tens(dAS.p, RAD_F32, {M, 1}),
                tens(dW0.p, RAD_I8, {2, N, K}), tens(dWS0.p, RAD_BF16, {2, N, 1}),
                tens(dST0.p, RAD_I32, {T}), tens(dOF0.p, RAD_I32, {ne + 1}),
                tens(dW1.p, RAD_I8, {2, N, K}), tens(dWS1.p, RAD_BF16, {2, N, 1}),
                tens(dY0.p, RAD_BF16, {T, N})
            };
            RadArgs a0{}; a0.t = ts0; a0.n_t = 9; a0.p = ps; a0.n_p = 7;
            a0.scratch = dScr8.p; a0.scratch_bytes = sb8;
            if (ki8->launch(&a0, nullptr) != RAD_OK) ok = false;
            hipcheck(hipDeviceSynchronize(), "moe_i8_all_dropped");
            for (uint16_t v : dY0.get()) if (v != 0u) ok = false;

            /* BF16 T=32/33 + all-dropped */
            std::vector<uint16_t> bA = rand_bf16((size_t)(M * K), -0.3f, 0.3f);
            std::vector<uint16_t> bW = rand_bf16((size_t)(ne * N * K), -0.3f, 0.3f);
            std::vector<uint16_t> bY((size_t)(T * N), 0);
            Device<uint16_t> dbA(bA), dbW(bW);
            Device<uint16_t> dbY(std::vector<uint16_t>((size_t)(T * N), 0xBEEFu));
            const RadTensor bts[] = {
                tens(dbA.p, RAD_BF16, {M, K}), tens(dbW.p, RAD_BF16, {ne, N, K}),
                tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {ne + 1}),
                tens(dbY.p, RAD_BF16, {T, N})
            };
            const RadParam bps[] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("n_expert", ne), RAD_INT("top_k", top_k), RAD_STR("dtype", "bf16")
            };
            RadArgs ba{}; ba.t = bts; ba.n_t = 5; ba.p = bps; ba.n_p = 6;
            const int64_t sb_bf = kbf->scratch ? kbf->scratch(&ba) : 0;
            Device<uint8_t> dScrBf(std::vector<uint8_t>((size_t)(sb_bf > 0 ? sb_bf : 16), 0));
            ba.scratch = dScrBf.p; ba.scratch_bytes = sb_bf;
            if (kbf->launch(&ba, nullptr) != RAD_OK) ok = false;
            hipcheck(hipDeviceSynchronize(), "moe_bf16_t32_33");
            const RadTensor rbts[] = {
                tens(bA.data(), RAD_BF16, {M, K}), tens(bW.data(), RAD_BF16, {ne, N, K}),
                tens(hST.data(), RAD_I32, {T}), tens(hOF.data(), RAD_I32, {ne + 1}),
                tens(bY.data(), RAD_BF16, {T, N})
            };
            RadArgs rba{}; rba.t = rbts; rba.n_t = 5; rba.p = bps; rba.n_p = 6;
            rbf->launch(&rba, nullptr);
            ok &= check_bf16_parity("moe_bf16_t32_t33", dbY.get(), bY, 0.05f, 1.5e-2f);

            Device<uint16_t> dbY0(std::vector<uint16_t>((size_t)(T * N), 0xBEEFu));
            const RadTensor bts0[] = {
                tens(dbA.p, RAD_BF16, {M, K}), tens(dbW.p, RAD_BF16, {ne, N, K}),
                tens(dST0.p, RAD_I32, {T}), tens(dOF0.p, RAD_I32, {ne + 1}),
                tens(dbY0.p, RAD_BF16, {T, N})
            };
            RadArgs ba0{}; ba0.t = bts0; ba0.n_t = 5; ba0.p = bps; ba0.n_p = 6;
            ba0.scratch = dScrBf.p; ba0.scratch_bytes = sb_bf;
            if (kbf->launch(&ba0, nullptr) != RAD_OK) ok = false;
            hipcheck(hipDeviceSynchronize(), "moe_bf16_all_dropped");
            for (uint16_t v : dbY0.get()) if (v != 0u) ok = false;
        }
        if (ok) pass_msg("moe_gemm_t32_t33_all_dropped");
        else    fail_msg("moe_gemm_t32_t33_all_dropped", "T=32/33 boundary or all-dropped zero check failed");

        /* T < top_k, T % top_k != 0, misaligned stacked stride[0], misaligned stacked base pointer */
        {
            Device<int8_t>   dA(std::vector<int8_t>(16 * 128, 0));
            Device<int8_t>   dW0(std::vector<int8_t>(2 * 16 * 128 + 16, 0));
            Device<int8_t>   dW1(std::vector<int8_t>(2 * 16 * 128 + 16, 0));
            Device<float>    dAS(std::vector<float>(16, 0.0f));
            Device<uint16_t> dWS0(std::vector<uint16_t>(2 * 16, 0));
            Device<uint16_t> dWS1(std::vector<uint16_t>(2 * 16, 0));
            Device<uint16_t> dY(std::vector<uint16_t>(16 * 16, 0));
            Device<uint16_t> dbA(std::vector<uint16_t>(16 * 128, 0));
            Device<uint16_t> dbW(std::vector<uint16_t>(2 * 16 * 128 + 16, 0));
            Device<int32_t>  dST(std::vector<int32_t>(16, 0));
            Device<int32_t>  dOF(std::vector<int32_t>(5, 0));
            bool gok = true;
            /* i8a8: T=4 < top_k=8 -> RAD_E_SHAPE */
            {
                const RadTensor ts[] = {
                    tens(dA.p, RAD_I8, {1, 128}), tens(dAS.p, RAD_F32, {1, 1}),
                    tens(dW0.p, RAD_I8, {2, 16, 128}), tens(dWS0.p, RAD_BF16, {2, 16, 1}),
                    tens(dST.p, RAD_I32, {4}), tens(dOF.p, RAD_I32, {5}),
                    tens(dW1.p, RAD_I8, {2, 16, 128}), tens(dWS1.p, RAD_BF16, {2, 16, 1}),
                    tens(dY.p, RAD_BF16, {4, 16})
                };
                const RadParam ps[] = {
                    RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 128), RAD_INT("group", 128),
                    RAD_INT("n_expert", 4), RAD_INT("top_k", 8), RAD_STR("dtype", "i8a8")
                };
                RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 7;
                gok &= (ki8->launch(&a, nullptr) == RAD_E_SHAPE);
            }
            /* i8a8: T=9 % top_k=8 != 0 -> RAD_E_SHAPE */
            {
                const RadTensor ts[] = {
                    tens(dA.p, RAD_I8, {2, 128}), tens(dAS.p, RAD_F32, {2, 1}),
                    tens(dW0.p, RAD_I8, {2, 16, 128}), tens(dWS0.p, RAD_BF16, {2, 16, 1}),
                    tens(dST.p, RAD_I32, {9}), tens(dOF.p, RAD_I32, {5}),
                    tens(dW1.p, RAD_I8, {2, 16, 128}), tens(dWS1.p, RAD_BF16, {2, 16, 1}),
                    tens(dY.p, RAD_BF16, {9, 16})
                };
                const RadParam ps[] = {
                    RAD_INT("M", 2), RAD_INT("N", 16), RAD_INT("K", 128), RAD_INT("group", 128),
                    RAD_INT("n_expert", 4), RAD_INT("top_k", 8), RAD_STR("dtype", "i8a8")
                };
                RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 7;
                gok &= (ki8->launch(&a, nullptr) == RAD_E_SHAPE);
            }
            /* i8a8: stacked W0 with non-4B-aligned stride[0] -> RAD_E_STRIDE, unaligned data -> RAD_E_ALIGN */
            {
                RadTensor w0_bad_s = tens(dW0.p, RAD_I8, {2, 16, 128});
                w0_bad_s.stride[0] = 16 * 128 + 1;
                RadTensor ts[] = {
                    tens(dA.p, RAD_I8, {1, 128}), tens(dAS.p, RAD_F32, {1, 1}),
                    w0_bad_s, tens(dWS0.p, RAD_BF16, {2, 16, 1}),
                    tens(dST.p, RAD_I32, {2}), tens(dOF.p, RAD_I32, {5}),
                    tens(dW1.p, RAD_I8, {2, 16, 128}), tens(dWS1.p, RAD_BF16, {2, 16, 1}),
                    tens(dY.p, RAD_BF16, {2, 16})
                };
                const RadParam ps[] = {
                    RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 128), RAD_INT("group", 128),
                    RAD_INT("n_expert", 4), RAD_INT("top_k", 2), RAD_STR("dtype", "i8a8")
                };
                RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 7;
                gok &= (ki8->launch(&a, nullptr) == RAD_E_STRIDE);
                ts[2] = tens(dW0.p + 1, RAD_I8, {2, 16, 128});
                gok &= (ki8->launch(&a, nullptr) == RAD_E_ALIGN);
            }
            /* bf16: T=4 < top_k=8 -> RAD_E_SHAPE; bad stride[0] -> RAD_E_STRIDE; unaligned -> RAD_E_ALIGN */
            {
                const RadTensor ts1[] = {
                    tens(dbA.p, RAD_BF16, {1, 128}), tens(dbW.p, RAD_BF16, {2, 16, 128}),
                    tens(dST.p, RAD_I32, {4}), tens(dOF.p, RAD_I32, {3}), tens(dY.p, RAD_BF16, {4, 16})
                };
                const RadParam ps1[] = {
                    RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 128),
                    RAD_INT("n_expert", 2), RAD_INT("top_k", 8), RAD_STR("dtype", "bf16")
                };
                RadArgs a1{}; a1.t = ts1; a1.n_t = 5; a1.p = ps1; a1.n_p = 6;
                gok &= (kbf->launch(&a1, nullptr) == RAD_E_SHAPE);

                RadTensor w_bad_s = tens(dbW.p, RAD_BF16, {2, 16, 128});
                w_bad_s.stride[0] = 16 * 128 + 1; /* odd bf16 elements -> 2B misaligned */
                RadTensor ts2[] = {
                    tens(dbA.p, RAD_BF16, {1, 128}), w_bad_s,
                    tens(dST.p, RAD_I32, {2}), tens(dOF.p, RAD_I32, {3}), tens(dY.p, RAD_BF16, {2, 16})
                };
                const RadParam ps2[] = {
                    RAD_INT("M", 1), RAD_INT("N", 16), RAD_INT("K", 128),
                    RAD_INT("n_expert", 2), RAD_INT("top_k", 2), RAD_STR("dtype", "bf16")
                };
                RadArgs a2{}; a2.t = ts2; a2.n_t = 5; a2.p = ps2; a2.n_p = 6;
                gok &= (kbf->launch(&a2, nullptr) == RAD_E_STRIDE);
                ts2[1] = tens(dbW.p + 1, RAD_BF16, {2, 16, 128});
                gok &= (kbf->launch(&a2, nullptr) == RAD_E_ALIGN);
            }
            if (gok) pass_msg("moe_gemm_extra_neg_guards");
            else     fail_msg("moe_gemm_extra_neg_guards", "T/top_k or stacked alignment guard failed");
        }

        /* 6f. Optimized tier coverage + scratch/align guards (direct, stream, tiled16/32/64) */
        {
            bool sok = true;
            /* Scratch & alignment negative guards (T=20 > 16 requires blockmap scratch) */
            const int64_t T = 20, ne = 4, N = 16, K = 128;
            Device<int8_t>   dA(std::vector<int8_t>((size_t)(T * K), 1));
            Device<float>    dAS(std::vector<float>((size_t)T, 0.02f));
            Device<int8_t>   dW0(std::vector<int8_t>((size_t)(2 * N * K), 1)), dW1(std::vector<int8_t>((size_t)(2 * N * K), 1));
            Device<uint16_t> dWS0(std::vector<uint16_t>((size_t)(2 * N), f32_to_bf16(0.02f))),
                             dWS1(std::vector<uint16_t>((size_t)(2 * N), f32_to_bf16(0.02f)));
            Device<uint16_t> dY(std::vector<uint16_t>((size_t)(T * N), 0));
            Device<int32_t>  dST(std::vector<int32_t>((size_t)T, 0)), dOF(std::vector<int32_t>((size_t)(ne + 1), 0));
            const RadTensor ts8[] = {
                tens(dA.p, RAD_I8, {T, K}), tens(dAS.p, RAD_F32, {T, 1}),
                tens(dW0.p, RAD_I8, {2, N, K}), tens(dWS0.p, RAD_BF16, {2, N, 1}),
                tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {ne + 1}),
                tens(dW1.p, RAD_I8, {2, N, K}), tens(dWS1.p, RAD_BF16, {2, N, 1}),
                tens(dY.p, RAD_BF16, {T, N})
            };
            const RadParam ps8[] = {
                RAD_INT("M", T), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128),
                RAD_INT("n_expert", ne), RAD_INT("top_k", 1), RAD_STR("dtype", "i8a8")
            };
            RadArgs a8{}; a8.t = ts8; a8.n_t = 9; a8.p = ps8; a8.n_p = 7;
            const int64_t sb8 = ki8->scratch(&a8);
            sok &= (sb8 > 0);
            sok &= (ki8->launch(&a8, nullptr) == RAD_E_SCRATCH); /* null scratch */
            Device<uint8_t> dScr(std::vector<uint8_t>((size_t)(sb8 + 16), 0));
            a8.scratch = dScr.p; a8.scratch_bytes = sb8 - 1;
            sok &= (ki8->launch(&a8, nullptr) == RAD_E_SCRATCH); /* undersized scratch */
            a8.scratch = dScr.p + 1; a8.scratch_bytes = sb8;
            sok &= (ki8->launch(&a8, nullptr) == RAD_E_ALIGN);   /* misaligned scratch */

            Device<uint16_t> dbA(std::vector<uint16_t>((size_t)(T * K), 0)),
                             dbW(std::vector<uint16_t>((size_t)(ne * N * K), 0));
            const RadTensor tsb[] = {
                tens(dbA.p, RAD_BF16, {T, K}), tens(dbW.p, RAD_BF16, {ne, N, K}),
                tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {ne + 1}), tens(dY.p, RAD_BF16, {T, N})
            };
            const RadParam psb[] = {
                RAD_INT("M", T), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("n_expert", ne), RAD_INT("top_k", 1), RAD_STR("dtype", "bf16")
            };
            RadArgs ab{}; ab.t = tsb; ab.n_t = 5; ab.p = psb; ab.n_p = 6;
            const int64_t sbb = kbf->scratch(&ab);
            sok &= (sbb > 0);
            sok &= (kbf->launch(&ab, nullptr) == RAD_E_SCRATCH);
            ab.scratch = dScr.p; ab.scratch_bytes = sbb - 1;
            sok &= (kbf->launch(&ab, nullptr) == RAD_E_SCRATCH);
            ab.scratch = dScr.p + 2; ab.scratch_bytes = sbb;
            sok &= (kbf->launch(&ab, nullptr) == RAD_E_ALIGN);

            if (sok) pass_msg("moe_gemm_scratch_and_align_guards");
            else     fail_msg("moe_gemm_scratch_and_align_guards", "scratch/align guard mismatch");
        }

        /* 6g. All i8a8 dispatch tiers: direct(8/16/64), stream(kshort/kw2/kw4), tiled(16/32/64) */
        {
            struct TierCase { int64_t M, top_k, ne, N, K; const char* tag; };
            const TierCase tcs[] = {
                {   1, 8, 4, 32,  384, "i8_tier_direct_kshort" },
                {   1, 8, 4, 32, 1536, "i8_tier_direct_kw16"   },
                {   1, 8, 4, 32, 2048, "i8_tier_direct_kw64"   },
                {   6, 4, 4, 32,  384, "i8_tier_stream_kshort" },
                {   6, 4, 4, 32, 1536, "i8_tier_stream_kw2"    },
                {   6, 4, 4, 32, 2048, "i8_tier_stream_kw4"    },
                {  16, 2, 2, 64,  256, "i8_tier_tiled16"       }, /* avg=16 -> TM=16 */
                {  32, 2, 2, 64,  256, "i8_tier_tiled32"       }, /* avg=32 -> TM=32 */
                {  50, 2, 2, 64,  256, "i8_tier_tiled64"       }, /* avg=50 -> TM=64 */
            };
            bool all_ok = true;
            for (const auto& tc : tcs) {
                const int64_t T = tc.M * tc.top_k, G = tc.K / 128, ne2 = tc.ne / 2;
                std::vector<int32_t> hST, hOF;
                make_routing(tc.M, tc.top_k, tc.ne, true, hST, hOF);
                auto hA   = rand_i8((size_t)(tc.M * tc.K));
                std::vector<float> hAS((size_t)(tc.M * G), 0.015f);
                auto hW0  = rand_i8((size_t)(ne2 * tc.N * tc.K));
                auto hW1  = rand_i8((size_t)(ne2 * tc.N * tc.K));
                std::vector<uint16_t> hWS0((size_t)(ne2 * tc.N * G), f32_to_bf16(0.015f));
                std::vector<uint16_t> hWS1((size_t)(ne2 * tc.N * G), f32_to_bf16(0.015f));
                std::vector<uint16_t> rY((size_t)(T * tc.N), 0xBEEFu);
                const RadParam ps[] = {
                    RAD_INT("M", tc.M), RAD_INT("N", tc.N), RAD_INT("K", tc.K),
                    RAD_INT("group", 128), RAD_INT("n_expert", tc.ne), RAD_INT("top_k", tc.top_k),
                    RAD_STR("a_order", "token"), RAD_STR("dtype", "i8a8")
                };
                const RadTensor rts[] = {
                    tens(hA.data(), RAD_I8, {tc.M, tc.K}), tens(hAS.data(), RAD_F32, {tc.M, G}),
                    tens(hW0.data(), RAD_I8, {ne2, tc.N, tc.K}), tens(hWS0.data(), RAD_BF16, {ne2, tc.N, G}),
                    tens(hST.data(), RAD_I32, {T}), tens(hOF.data(), RAD_I32, {tc.ne + 1}),
                    tens(hW1.data(), RAD_I8, {ne2, tc.N, tc.K}), tens(hWS1.data(), RAD_BF16, {ne2, tc.N, G}),
                    tens(rY.data(), RAD_BF16, {T, tc.N})
                };
                RadArgs ra{}; ra.t = rts; ra.n_t = 9; ra.p = ps; ra.n_p = 8;
                if (ri8->launch(&ra, nullptr) != RAD_OK) { all_ok = false; continue; }

                Device<int8_t> dA(hA), dW0(hW0), dW1(hW1);
                Device<float> dAS(hAS);
                Device<uint16_t> dWS0(hWS0), dWS1(hWS1), dY(std::vector<uint16_t>((size_t)(T * tc.N), 0xBEEFu));
                Device<int32_t> dST(hST), dOF(hOF);
                const RadTensor dts[] = {
                    tens(dA.p, RAD_I8, {tc.M, tc.K}), tens(dAS.p, RAD_F32, {tc.M, G}),
                    tens(dW0.p, RAD_I8, {ne2, tc.N, tc.K}), tens(dWS0.p, RAD_BF16, {ne2, tc.N, G}),
                    tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {tc.ne + 1}),
                    tens(dW1.p, RAD_I8, {ne2, tc.N, tc.K}), tens(dWS1.p, RAD_BF16, {ne2, tc.N, G}),
                    tens(dY.p, RAD_BF16, {T, tc.N})
                };
                RadArgs da{}; da.t = dts; da.n_t = 9; da.p = ps; da.n_p = 8;
                const int64_t sb = ki8->scratch(&da);
                if (T <= 16) all_ok &= (sb == 0);
                else         all_ok &= (sb > 0);
                Device<uint8_t> dScr(std::vector<uint8_t>((size_t)(sb > 0 ? sb : 16), 0));
                if (sb > 0) { da.scratch = dScr.p; da.scratch_bytes = sb; }
                if (ki8->launch(&da, nullptr) != RAD_OK) { all_ok = false; continue; }
                hipcheck(hipDeviceSynchronize(), tc.tag);
                all_ok &= check_bf16_parity(tc.tag, dY.get(), rY, 0.05f, 1.5e-2f);
            }
            if (all_ok) pass_msg("moe_i8_all_tiers_and_k_modes");
            else        fail_msg("moe_i8_all_tiers_and_k_modes", "one or more i8a8 dispatch tiers failed");
        }

        /* 6h. All bf16 dispatch tiers: direct(K<=512), stream, tiled(16/32/64) */
        {
            struct BfTier { int64_t M, top_k, ne, N, K; const char* tag; };
            const BfTier bcs[] = {
                {   1, 8, 4, 64, 352, "bf16_tier_direct_k352" },
                {   1, 8, 4, 64, 704, "bf16_tier_stream_k704" },
                {   6, 4, 4, 64, 352, "bf16_tier_stream_m6"   },
                {  16, 2, 2, 64, 128, "bf16_tier_tiled16"     }, /* avg=16 -> TM=16 */
                {  32, 2, 2, 64, 128, "bf16_tier_tiled32"     }, /* avg=32 -> TM=32 */
                {  50, 2, 2, 64, 128, "bf16_tier_tiled64"     }, /* avg=50 -> TM=64 */
            };
            bool all_ok = true;
            for (const auto& bc : bcs) {
                const int64_t T = bc.M * bc.top_k;
                std::vector<int32_t> hST, hOF;
                make_routing(bc.M, bc.top_k, bc.ne, true, hST, hOF);
                auto hA = rand_bf16((size_t)(T * bc.K), -0.3f, 0.3f);
                auto hW = rand_bf16((size_t)(bc.ne * bc.N * bc.K), -0.3f, 0.3f);
                std::vector<uint16_t> rY((size_t)(T * bc.N), 0xBEEFu);
                const RadParam ps[] = {
                    RAD_INT("M", bc.M), RAD_INT("N", bc.N), RAD_INT("K", bc.K),
                    RAD_INT("n_expert", bc.ne), RAD_INT("top_k", bc.top_k),
                    RAD_STR("a_order", "sorted"), RAD_STR("dtype", "bf16")
                };
                const RadTensor rts[] = {
                    tens(hA.data(), RAD_BF16, {T, bc.K}), tens(hW.data(), RAD_BF16, {bc.ne, bc.N, bc.K}),
                    tens(hST.data(), RAD_I32, {T}), tens(hOF.data(), RAD_I32, {bc.ne + 1}),
                    tens(rY.data(), RAD_BF16, {T, bc.N})
                };
                RadArgs ra{}; ra.t = rts; ra.n_t = 5; ra.p = ps; ra.n_p = 7;
                if (rbf->launch(&ra, nullptr) != RAD_OK) { all_ok = false; continue; }

                Device<uint16_t> dA(hA), dW(hW), dY(std::vector<uint16_t>((size_t)(T * bc.N), 0xBEEFu));
                Device<int32_t> dST(hST), dOF(hOF);
                const RadTensor dts[] = {
                    tens(dA.p, RAD_BF16, {T, bc.K}), tens(dW.p, RAD_BF16, {bc.ne, bc.N, bc.K}),
                    tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {bc.ne + 1}),
                    tens(dY.p, RAD_BF16, {T, bc.N})
                };
                RadArgs da{}; da.t = dts; da.n_t = 5; da.p = ps; da.n_p = 7;
                const int64_t sb = kbf->scratch(&da);
                if (T <= 16 && bc.K <= 512) all_ok &= (sb == 0);
                else                        all_ok &= (sb > 0);
                Device<uint8_t> dScr(std::vector<uint8_t>((size_t)(sb > 0 ? sb : 16), 0));
                if (sb > 0) { da.scratch = dScr.p; da.scratch_bytes = sb; }
                if (kbf->launch(&da, nullptr) != RAD_OK) { all_ok = false; continue; }
                hipcheck(hipDeviceSynchronize(), bc.tag);
                all_ok &= check_bf16_parity(bc.tag, dY.get(), rY, 0.05f, 1.5e-2f);
            }
            if (all_ok) pass_msg("moe_bf16_all_tiers");
            else        fail_msg("moe_bf16_all_tiers", "one or more bf16 dispatch tiers failed");
        }

        /* 6i. Adversarial review regression tests: 3D Y scratch sizing, cap > 65535 grid.x, layout N_odd=0 */
        {
            bool rok = true;
            /* 3D Y = {4, 8, 32} (T=32 > 16 while Y.shape[0]=4 <= 16) on both i8a8 and bf16 */
            {
                const int64_t M = 4, top_k = 8, T = 32, ne = 4, N = 32, K = 128;
                std::vector<int32_t> hST, hOF;
                make_routing(M, top_k, ne, false, hST, hOF);
                auto hA8 = rand_i8((size_t)(M * K));
                std::vector<float> hAS((size_t)M, 0.02f);
                auto hW0 = rand_i8((size_t)(2 * N * K)), hW1 = rand_i8((size_t)(2 * N * K));
                std::vector<uint16_t> hWS0((size_t)(2 * N), f32_to_bf16(0.02f)),
                                      hWS1((size_t)(2 * N), f32_to_bf16(0.02f));
                std::vector<uint16_t> rY((size_t)(T * N), 0);
                const RadParam ps8[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128),
                    RAD_INT("n_expert", ne), RAD_INT("top_k", top_k), RAD_STR("a_order", "token"), RAD_STR("dtype", "i8a8")
                };
                const RadTensor rts8[] = {
                    tens(hA8.data(), RAD_I8, {M, K}), tens(hAS.data(), RAD_F32, {M, 1}),
                    tens(hW0.data(), RAD_I8, {2, N, K}), tens(hWS0.data(), RAD_BF16, {2, N, 1}),
                    tens(hST.data(), RAD_I32, {T}), tens(hOF.data(), RAD_I32, {ne + 1}),
                    tens(hW1.data(), RAD_I8, {2, N, K}), tens(hWS1.data(), RAD_BF16, {2, N, 1}),
                    tens(rY.data(), RAD_BF16, {T, N})
                };
                RadArgs ra8{}; ra8.t = rts8; ra8.n_t = 9; ra8.p = ps8; ra8.n_p = 8;
                ri8->launch(&ra8, nullptr);

                Device<int8_t> dA8(hA8), dW0(hW0), dW1(hW1);
                Device<float> dAS(hAS);
                Device<uint16_t> dWS0(hWS0), dWS1(hWS1), dY(std::vector<uint16_t>((size_t)(T * N), 0xBEEFu));
                Device<int32_t> dST(hST), dOF(hOF);
                const RadTensor dts8[] = {
                    tens(dA8.p, RAD_I8, {M, K}), tens(dAS.p, RAD_F32, {M, 1}),
                    tens(dW0.p, RAD_I8, {2, N, K}), tens(dWS0.p, RAD_BF16, {2, N, 1}),
                    tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {ne + 1}),
                    tens(dW1.p, RAD_I8, {2, N, K}), tens(dWS1.p, RAD_BF16, {2, N, 1}),
                    tens(dY.p, RAD_BF16, {M, top_k, N})
                };
                RadArgs da8{}; da8.t = dts8; da8.n_t = 9; da8.p = ps8; da8.n_p = 8;
                const int64_t sb8 = ki8->scratch(&da8);
                rok &= (sb8 > 0);
                Device<uint8_t> dScr8(std::vector<uint8_t>((size_t)(sb8 > 0 ? sb8 : 16), 0));
                da8.scratch = dScr8.p; da8.scratch_bytes = sb8;
                rok &= (ki8->launch(&da8, nullptr) == RAD_OK);
                hipcheck(hipDeviceSynchronize(), "moe_i8_3d_y");
                rok &= check_bf16_parity("moe_i8_3d_y", dY.get(), rY, 0.05f, 1.5e-2f);

                /* 3D Y on bf16 */
                auto hAb = rand_bf16((size_t)(T * K), -0.3f, 0.3f);
                auto hWb = rand_bf16((size_t)(ne * N * K), -0.3f, 0.3f);
                std::vector<uint16_t> rYb((size_t)(T * N), 0);
                const RadParam psb[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("n_expert", ne), RAD_INT("top_k", top_k), RAD_STR("a_order", "sorted"), RAD_STR("dtype", "bf16")
                };
                const RadTensor rtsb[] = {
                    tens(hAb.data(), RAD_BF16, {T, K}), tens(hWb.data(), RAD_BF16, {ne, N, K}),
                    tens(hST.data(), RAD_I32, {T}), tens(hOF.data(), RAD_I32, {ne + 1}), tens(rYb.data(), RAD_BF16, {T, N})
                };
                RadArgs rab{}; rab.t = rtsb; rab.n_t = 5; rab.p = psb; rab.n_p = 7;
                rbf->launch(&rab, nullptr);

                Device<uint16_t> dAb(hAb), dWb(hWb), dYb(std::vector<uint16_t>((size_t)(T * N), 0xBEEFu));
                const RadTensor dtsb[] = {
                    tens(dAb.p, RAD_BF16, {T, K}), tens(dWb.p, RAD_BF16, {ne, N, K}),
                    tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {ne + 1}), tens(dYb.p, RAD_BF16, {M, top_k, N})
                };
                RadArgs dab{}; dab.t = dtsb; dab.n_t = 5; dab.p = psb; dab.n_p = 7;
                const int64_t sbb = kbf->scratch(&dab);
                rok &= (sbb > 0);
                Device<uint8_t> dScrb(std::vector<uint8_t>((size_t)(sbb > 0 ? sbb : 16), 0));
                dab.scratch = dScrb.p; dab.scratch_bytes = sbb;
                rok &= (kbf->launch(&dab, nullptr) == RAD_OK);
                hipcheck(hipDeviceSynchronize(), "moe_bf16_3d_y");
                rok &= check_bf16_parity("moe_bf16_3d_y", dYb.get(), rYb, 0.05f, 1.5e-2f);
            }

            /* cap = 65536 > 65535 (ne = 65536, T = 65536, aliased pointer table -> < 4 MiB VRAM) */
            {
                const int64_t ne = 65536, T = 65536, N = 16, K = 128;
                std::vector<int32_t> hST((size_t)T), hOF((size_t)(ne + 1));
                for (int64_t i = 0; i < T; ++i) hST[(size_t)i] = (int32_t)i;
                for (int64_t e = 0; e <= ne; ++e) hOF[(size_t)e] = (int32_t)e;
                Device<int8_t> dA1(std::vector<int8_t>((size_t)(T * K), 1));
                Device<float> dAS1(std::vector<float>((size_t)T, 0.25f));
                Device<int8_t> dW1(std::vector<int8_t>((size_t)(N * K), 1));
                Device<uint16_t> dWS1(std::vector<uint16_t>((size_t)N, f32_to_bf16(0.25f)));
                std::vector<const void*> pw((size_t)(ne / 2), dW1.p);
                std::vector<const void*> ps_ptr((size_t)(ne / 2), dWS1.p);
                Device<const void*> dPW(pw), dPS(ps_ptr);
                Device<int32_t> dST(hST), dOF(hOF);
                Device<uint16_t> dY(std::vector<uint16_t>((size_t)(T * N), 0));
                const RadParam ps8[] = {
                    RAD_INT("M", T), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128),
                    RAD_INT("n_expert", ne), RAD_INT("top_k", 1), RAD_STR("a_order", "sorted"), RAD_STR("dtype", "i8a8")
                };
                const RadTensor dts8[] = {
                    tens(dA1.p, RAD_I8, {T, K}), tens(dAS1.p, RAD_F32, {T, 1}),
                    tens(dPW.p, RAD_I8, {ne / 2, N, K}, {0, K, 1}), tens(dPS.p, RAD_BF16, {ne / 2, N, 1}, {0, 1, 1}),
                    tens(dST.p, RAD_I32, {T}), tens(dOF.p, RAD_I32, {ne + 1}),
                    tens(dPW.p, RAD_I8, {ne / 2, N, K}, {0, K, 1}), tens(dPS.p, RAD_BF16, {ne / 2, N, 1}, {0, 1, 1}),
                    tens(dY.p, RAD_BF16, {T, N})
                };
                RadArgs da8{}; da8.t = dts8; da8.n_t = 9; da8.p = ps8; da8.n_p = 8;
                const int64_t sb = ki8->scratch(&da8);
                rok &= (sb > 0);
                Device<uint8_t> dScr(std::vector<uint8_t>((size_t)(sb > 0 ? sb : 16), 0));
                da8.scratch = dScr.p; da8.scratch_bytes = sb;
                rok &= (ki8->launch(&da8, nullptr) == RAD_OK);
                hipcheck(hipDeviceSynchronize(), "moe_i8_cap65536");
                auto got = dY.get();
                const uint16_t want = f32_to_bf16(128.0f * 0.25f * 0.25f); /* 8.0f */
                rok &= (got[0] == want && got[(size_t)((T - 1) * N + (N - 1))] == want);
            }

            /* layout hook explicit N_odd = 0 -> RAD_E_SHAPE */
            {
                RadEncoding enc{};
                std::strncpy(enc.scheme, "affine", RAD_ENC_STR - 1);
                std::strncpy(enc.transform, "fwht128", RAD_ENC_STR);
                enc.n_planes = 2;
                std::strncpy(enc.plane[0].role, "codes", RAD_ENC_STR);
                enc.plane[0].dtype = RAD_I8; enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
                std::strncpy(enc.plane[1].role, "scale", RAD_ENC_STR);
                enc.plane[1].dtype = RAD_BF16; enc.plane[1].kind = RAD_PLANE_TILED;
                enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 128;
                const int sel[1] = { 0 };
                RadTensor pl = tens(nullptr, RAD_I8, {16, 128});
                const RadParam lp[] = {
                    RAD_INT("N", 16), RAD_INT("K", 128), RAD_INT("N_odd", 0),
                    RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")
                };
                RadLayout lo{};
                rok &= (ki8->layout(lp, 5, 6, &enc, sel, &pl, 1, &lo) == RAD_E_SHAPE);
            }

            if (rok) pass_msg("moe_gemm_3d_y_and_cap65536");
            else     fail_msg("moe_gemm_3d_y_and_cap65536", "3D Y scratch, cap=65536 grid.x, or layout N_odd=0 failed");
        }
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

    test_moe_scatter(v10, ref);
    test_router_gemm_topk_scatter(v10, ref);
    test_moe_gather(v10, ref);
    test_moe_gemm_i8a8(v10, ref);
    test_moe_gemm_bf16(v10, ref);
    test_review_edge_cases(v10, ref);

    std::printf("v10_moe_device_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
