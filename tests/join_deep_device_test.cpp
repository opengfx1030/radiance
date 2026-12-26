/* join_deep_device_test.cpp -- Gemma 4's sandwich joins and expert_scale at decode heights, on the card.
 *
 * libgeneric serves a launch of at most 64 rows with the 1024-thread join kernels (and, where the row
 * resolved with `chain`, their chained forms), and a taller one with the 256-thread kernels. Rows are
 * independent, so a 65-row launch over the same rows is the 256-thread oracle: every output of the
 * short launch (the residual written in place, the next norm, the router input, the expert codes and
 * their scales) must equal the tall launch's rows byte for byte. Covered: norm_add_norm, its route
 * forms (E4M3 and rotated int8 expert codes), join_add_scale with and without the next norm, at
 * n = 2816 (Gemma 4 26B-A4B, 12 elements a thread), 5376 (the 31B, the 24-element kernels), both sides of
 * the 12/24 split (3072, 3200) and the widest row (6144), a ragged n for the plain forms, pitched rows,
 * rows whose wave partials differ widely (so a changed summation order shows), 1..64 rows, and with and
 * without `chain` (outside the engine
 * the chained form finds no record and runs as the plain one). expert_scale is held to its formula,
 * an out-of-table id included, at 1..65 rows chained and not. Every output is checked for writes past
 * the launch's rows. Off gfx1030 libgeneric keeps the 256-thread kernels at every height, where the
 * comparison would hold the kernel against itself, so the test exits 77 (skipped) there.
 *
 * Usage: join_deep_device_test libgeneric.so */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Fn = int (*)(const RadArgs*, RadStream);

namespace {

int failures = 0, cases = 0;

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::launch;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::require_hip_device;
using rad_devtest::tens;

constexpr int64_t kTall = 65;   /* one row past the 1024-thread kernels' bound: the 256-thread oracle */

uint16_t bf16(float f) { return rad_f32_to_bf16(f); }

/* Deterministic values with a spread of magnitudes, so the row sums and the int8 / E4M3 scales vary. With
 * g_skew each 32-column wave's share of a row doubles from wave to wave (2x per 32 columns, period 256), so
 * the eight wave partials of a row sum differ by up to 4^7 and their order changes the rounded sum. */
bool g_skew = false;
float val(int64_t r, int64_t c, int salt) {
    const double t = 0.61 * (double)c + 1.7 * (double)r + 0.37 * salt;
    const double k = g_skew ? std::ldexp(1.0, (int)((c % 256) / 32)) : 1.0;
    return (float)(k * std::sin(t) * (1.0 + 3.0 * std::fabs(std::cos(0.013 * (double)c + salt))));
}

std::vector<uint16_t> rows_bf16(int64_t M, int64_t n, int64_t P, int salt) {
    std::vector<uint16_t> v((size_t)(M * P), 0);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < n; ++c) v[(size_t)(r * P + c)] = bf16(val(r, c, salt));
    return v;
}
std::vector<float> gain(int64_t n, int salt) {
    std::vector<float> g((size_t)n);
    for (int64_t c = 0; c < n; ++c) g[(size_t)c] = 0.5f + 0.5f * (float)std::cos(0.07 * (double)c + salt);
    return g;
}

/* The first M rows (of `cols` elements at pitch P, `es` bytes each) of a and b, compared byte for byte. */
bool same_rows(const void* a, const void* b, int64_t M, int64_t cols, int64_t P, size_t es) {
    for (int64_t r = 0; r < M; ++r)
        if (std::memcmp((const char*)a + r * P * es, (const char*)b + r * P * es, (size_t)cols * es)) return false;
    return true;
}
/* Every byte from row `from` on is still zero: a launch over `from` rows wrote nothing past them. */
template <class T>
bool zero_from(const std::vector<T>& v, int64_t from, int64_t P) {
    for (size_t i = (size_t)(from * P); i < v.size(); ++i)
        if (v[i] != T(0)) return false;
    return true;
}

/* form 0 norm_add_norm, 1 norm_add_norm_route (E4M3), 2 norm_add_norm_route_i8g */
void norm_case(Fn fn, int form, int64_t M, int64_t n, int64_t P, bool chain) {
    const int64_t G = n / 128, PS = G + 3;   /* the scales' row pitch, past G */
    std::vector<uint16_t> a = rows_bf16(kTall, n, P, 1), x = rows_bf16(kTall, n, P, 2);
    std::vector<float> wa = gain(n, 3), wy = gain(n, 4), wr = gain(n, 5), we = gain(n, 6);
    struct Out { std::vector<uint16_t> x, y, rt; std::vector<uint8_t> q; std::vector<float> qs; };
    auto run = [&](int64_t rows, bool ch, Out& o) {
        Device<uint16_t> da(a), dx(x), dy(std::vector<uint16_t>((size_t)(kTall * P), 0)),
            drt(std::vector<uint16_t>((size_t)(kTall * P), 0));
        Device<float> dwa(wa), dwy(wy), dwr(wr), dwe(we), dqs(std::vector<float>((size_t)(kTall * PS), 0.0f));
        Device<uint8_t> dq(std::vector<uint8_t>((size_t)(kTall * P), 0));
        const uint32_t qdt = form == 2 ? RAD_I8 : RAD_F8E4M3;
        int rc;
        if (form == 0)
            rc = launch(fn, { tens(da.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwa.p, RAD_F32, { n }),
                              tens(dx.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwy.p, RAD_F32, { n }),
                              tens(dy.p, RAD_BF16, { rows, n }, { P, 1 }) },
                        { pint("n", n), pf64("eps", 1e-6), pint("chain", ch) });
        else
            rc = launch(fn, { tens(da.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwa.p, RAD_F32, { n }),
                              tens(dx.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwy.p, RAD_F32, { n }),
                              tens(dy.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwr.p, RAD_F32, { n }),
                              tens(drt.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwe.p, RAD_F32, { n }),
                              tens(dq.p, qdt, { rows, n }, { P, 1 }), tens(dqs.p, RAD_F32, { rows, G }, { PS, 1 }) },
                        { pint("n", n), pf64("eps", 1e-6), pint("group", 128), pf64("mult", 0.0625),
                          pint("chain", ch) });
        hipcheck(hipDeviceSynchronize());
        o = { dx.get(), dy.get(), drt.get(), dq.get(), dqs.get() };
        return rc;
    };
    Out tall, shrt;
    const int rt = run(kTall, false, tall), rs = run(M, chain, shrt);
    bool ok = rt == RAD_OK && rs == RAD_OK && same_rows(tall.x.data(), shrt.x.data(), M, n, P, 2) &&
              same_rows(tall.y.data(), shrt.y.data(), M, n, P, 2);
    if (form)
        ok = ok && same_rows(tall.rt.data(), shrt.rt.data(), M, n, P, 2) &&
             same_rows(tall.q.data(), shrt.q.data(), M, n, P, 1) &&
             same_rows(tall.qs.data(), shrt.qs.data(), M, G, PS, 4);
    /* the short launch wrote nothing past its rows */
    ok = ok && same_rows(x.data() + M * P, shrt.x.data() + M * P, kTall - M, n, P, 2) && zero_from(shrt.y, M, P);
    if (form) ok = ok && zero_from(shrt.rt, M, P) && zero_from(shrt.q, M, P) && zero_from(shrt.qs, M, PS);
    static const char* const names[] = { "norm_add_norm", "norm_add_norm_route", "norm_add_norm_route_i8g" };
    ++cases;
    if (!ok) {
        ++failures;
        std::printf("  FAIL %-24s M %2lld n %lld P %lld chain %d%s (rc %d / %d)\n", names[form], (long long)M,
                    (long long)n, (long long)P, chain, g_skew ? " skew" : "", rt, rs);
    }
}

void join_case(Fn fn, bool next, int64_t M, int64_t n, int64_t P, bool chain) {
    std::vector<uint16_t> d = rows_bf16(kTall, n, P, 7), r = rows_bf16(kTall, n, P, 8), x = rows_bf16(kTall, n, P, 9);
    std::vector<float> wd = gain(n, 10), wr = gain(n, 11), wj = gain(n, 12), wn = gain(n, 13);
    const std::vector<uint16_t> sc = { bf16(0.8125f) };
    auto run = [&](int64_t rows, bool ch, std::vector<uint16_t>& ox, std::vector<uint16_t>& oy) {
        Device<uint16_t> dd(d), dr(r), dx(x), dsc(sc), dy(std::vector<uint16_t>((size_t)(kTall * P), 0));
        Device<float> dwd(wd), dwr(wr), dwj(wj), dwn(wn);
        int rc;
        if (next)
            rc = launch(fn, { tens(dd.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwd.p, RAD_F32, { n }),
                              tens(dr.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwr.p, RAD_F32, { n }),
                              tens(dwj.p, RAD_F32, { n }), tens(dx.p, RAD_BF16, { rows, n }, { P, 1 }),
                              tens(dsc.p, RAD_BF16, { 1 }), tens(dwn.p, RAD_F32, { n }),
                              tens(dy.p, RAD_BF16, { rows, n }, { P, 1 }) },
                        { pint("n", n), pf64("eps", 1e-6), pint("chain", ch) });
        else
            rc = launch(fn, { tens(dd.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwd.p, RAD_F32, { n }),
                              tens(dr.p, RAD_BF16, { rows, n }, { P, 1 }), tens(dwr.p, RAD_F32, { n }),
                              tens(dwj.p, RAD_F32, { n }), tens(dx.p, RAD_BF16, { rows, n }, { P, 1 }),
                              tens(dsc.p, RAD_BF16, { 1 }) },
                        { pint("n", n), pf64("eps", 1e-6), pint("chain", ch) });
        hipcheck(hipDeviceSynchronize());
        ox = dx.get();
        oy = dy.get();
        return rc;
    };
    std::vector<uint16_t> tx, ty, sx, sy;
    const int rt = run(kTall, false, tx, ty), rs = run(M, chain, sx, sy);
    bool ok = rt == RAD_OK && rs == RAD_OK && same_rows(tx.data(), sx.data(), M, n, P, 2) &&
              (!next || same_rows(ty.data(), sy.data(), M, n, P, 2)) &&
              same_rows(x.data() + M * P, sx.data() + M * P, kTall - M, n, P, 2) && zero_from(sy, M, P);
    ++cases;
    if (!ok) {
        ++failures;
        std::printf("  FAIL join_add_scale%-10s M %2lld n %lld P %lld chain %d%s (rc %d / %d)\n", next ? " (next)" : "",
                    (long long)M, (long long)n, (long long)P, chain, g_skew ? " skew" : "", rt, rs);
    }
}

void escale_case(Fn fn, int64_t M, bool chain) {
    const int64_t k = 8, ne = 128, ld = 11;   /* row pitch past k */
    /* One canary row past M, which the launch must leave as it is. */
    std::vector<int32_t> ids((size_t)((M + 1) * ld), 0);
    std::vector<uint16_t> w((size_t)((M + 1) * ld), 0), tab((size_t)ne);
    for (int64_t e = 0; e < ne; ++e) tab[(size_t)e] = bf16(0.25f + 0.0117f * (float)e);
    for (int64_t r = 0; r <= M; ++r)
        for (int64_t c = 0; c < k; ++c) {
            ids[(size_t)(r * ld + c)] = (int32_t)((r * 37 + c * 11) % ne);
            w[(size_t)(r * ld + c)] = bf16(val(r, c, 14));
        }
    ids[0] = -1;                                   /* out of the table: a zero scale */
    if (M > 1) ids[(size_t)ld + 3] = (int32_t)ne;
    Device<int32_t> di(ids);
    Device<uint16_t> dt(tab), dw(w);
    const int rc = launch(fn, { tens(di.p, RAD_I32, { M, k }, { ld, 1 }), tens(dt.p, RAD_BF16, { ne }),
                                tens(dw.p, RAD_BF16, { M, k }, { ld, 1 }) },
                          { pint("top_k", k), pint("n_expert", ne), pint("chain", chain) });
    hipcheck(hipDeviceSynchronize());
    const std::vector<uint16_t> got = dw.get();
    bool ok = rc == RAD_OK;
    for (int64_t r = 0; r <= M && ok; ++r)
        for (int64_t c = 0; c < ld; ++c) {
            const size_t i = (size_t)(r * ld + c);
            uint16_t want = w[i];                  /* past k, and the canary row: untouched */
            if (c < k && r < M) {
                const int32_t id = ids[i];
                const float s = id >= 0 && id < ne ? rad_bf16_to_f32(tab[(size_t)id]) : 0.0f;
                want = bf16(rad_bf16_to_f32(w[i]) * s);
            }
            if (got[i] != want) { ok = false; break; }
        }
    ++cases;
    if (!ok) {
        ++failures;
        std::printf("  FAIL expert_scale M %2lld chain %d (rc %d)\n", (long long)M, chain, rc);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s libgeneric.so\n", argv[0]); return 77; }
    if (int skip = require_hip_device(argv[1])) return skip;
    {   /* the deep forms are taken on gfx1030 only (gen_chain.h, gen_decode_forms_gfx1030) */
        int dev = 0;
        hipDeviceProp_t pr{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&pr, dev) != hipSuccess) return 77;
        const bool gfx1030 = std::strncmp(pr.gcnArchName, "gfx1030", 7) == 0 &&
                             (pr.gcnArchName[7] == '\0' || pr.gcnArchName[7] == ':');
        if (!gfx1030) {
            std::printf("skipped: %s is not gfx1030, where libgeneric keeps the 256-thread kernels\n",
                        pr.gcnArchName);
            return 77;
        }
    }
    KernelPlugin plug;
    if (!plug.open_raw(argv[1])) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    const char* const names[] = { "gen_rad_norm_add_norm_bf16", "gen_rad_norm_add_norm_route_bf16",
                                  "gen_rad_norm_add_norm_route_i8g_bf16", "gen_rad_join_add_scale_bf16",
                                  "gen_rad_expert_scale_bf16" };
    Fn fn[5];
    for (int i = 0; i < 5; ++i)
        if (!(fn[i] = plug.sym<Fn>(names[i]))) {
            std::fprintf(stderr, "dlsym %s: %s\n", names[i], dlerror());
            return 1;
        }

    std::printf("sandwich joins and expert_scale at decode heights, against the 256-thread kernels:\n");
    for (const bool chain : { false, true })
        for (const int64_t M : { 1, 3, 8, 64 }) {
            /* 2816 the 26B, 3072 the widest 12-element row, 3200 the narrowest 24-element row, 5376 the 31B,
             * 6144 the widest the joins take */
            for (const int64_t n : { 2816, 3072, 3200, 5376, 6144 })
                for (const int64_t P : { n, n + 64 }) {
                    for (int form = 0; form < 3; ++form) norm_case(fn[form], form, M, n, P, chain);
                    join_case(fn[3], true, M, n, P, chain);
                    join_case(fn[3], false, M, n, P, chain);
                }
            /* ragged: no whole 128-column groups (the route forms refuse it) */
            norm_case(fn[0], 0, M, 2900, 2900, chain);
            join_case(fn[3], true, M, 2900, 2900, chain);
            join_case(fn[3], false, M, 2900, 2900, chain);
        }
    /* Skewed rows: the summation order shows in the bytes. */
    g_skew = true;
    for (const bool chain : { false, true })
        for (const int64_t n : { 2816, 5376 }) {
            for (int form = 0; form < 3; ++form) norm_case(fn[form], form, 64, n, n, chain);
            join_case(fn[3], true, 64, n, n, chain);
            join_case(fn[3], false, 64, n, n, chain);
        }
    g_skew = false;
    for (const bool chain : { false, true })
        for (const int64_t M : { 1, 3, 64, 65 }) escale_case(fn[4], M, chain);
    std::printf("sandwich joins and expert_scale: %d of %d case(s) failed\n", failures, cases);
    return failures ? 1 : 0;
}
