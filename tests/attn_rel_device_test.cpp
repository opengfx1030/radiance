/* Inkling 2's attn_paged_rel on the card: libr4d's rows (r4d_attn_rel.hip, reached through the
 * plugin's own launch entries), or libhalo's or libgfx1030's, against libref's launch of the same
 * op, on the cases of tests/r4d_emu/test_rel.cpp plus a ragged prefill of three thousand rows. Both
 * plugins are dlopen'd and each row is found by its name in the plugin's kernel table, so the device
 * answer is the one the engine would reach. Build with hipcc, pass the plugin under test (libr4d.so,
 * libhalo.so or libgfx1030.so), libref.so and its prefix; exits 77 when no card is visible. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;

constexpr int HD = 128, BS = 16, E = 1024;

std::mt19937 rng(91);
float nrm() { static std::normal_distribution<float> d(0.f, 1.f); return d(rng); }

struct Case {
    const char* name;
    std::vector<int> qlen, ctx;
    int kvh, gqa, window, extent;
    bool i8 = false;
    bool cu = true;
    int rpitch = 0;
    int sink_every = 0;   /* a sink of 40 in every such row: it must take the row */
    int used = 0;         /* host KV bound (RadArgs::kv_used_max_h); 0 leaves it unset */
    int max_ctx = 0;      /* model bound passed as a parameter; 0 omits it */
    int wgps = 0;
    int want_splits = -1; /* decode split count the card must report; -1 skips the check */
    bool scratch = false;
    int dr = 16;          /* d_rel: 16 takes the kernels' WMMA bias, other widths the scalar one */
    int want_splits_halo = -2;  /* libhalo's count where its split rule differs; -2: want_splits */
    int q_bound = 0;      /* frozen band ceiling for ragged Q, if different from live */
    int want_splits_r2d = -2;   /* libgfx1030's count where its split rule differs; -2: want_splits */
};

/* Every operand of one case on the host: the same values feed both plugins. */
struct Data {
    int rows = 0, nh = 0, n_seq = 0, maxb = 0, nblocks = 0, rstride = 0;
    std::vector<uint16_t> q, kvb, r, rp, out;
    std::vector<uint8_t> kvi;
    std::vector<float> sk;
    std::vector<int32_t> bt, su, cu;
};

Data make(const Case& c) {
    Data d;
    d.n_seq = (int)c.qlen.size();
    d.nh = c.kvh * c.gqa;
    std::vector<int> cu(d.n_seq + 1, 0), nb(d.n_seq);
    for (int s = 0; s < d.n_seq; ++s) cu[s + 1] = cu[s] + c.qlen[s];
    d.rows = cu[d.n_seq];
    for (int s = 0; s < d.n_seq; ++s) { nb[s] = (c.ctx[s] + BS - 1) / BS; d.maxb = std::max(d.maxb, nb[s]); }
    d.bt.assign((size_t)d.n_seq * d.maxb, -1);
    int base = 0;
    for (int s = 0; s < d.n_seq; ++s) {
        for (int b = 0; b < nb[s]; ++b) d.bt[(size_t)s * d.maxb + b] = base + (nb[s] - 1 - b);
        base += nb[s];
    }
    d.nblocks = base;
    d.su.assign(c.ctx.begin(), c.ctx.end());
    d.cu.assign(cu.begin(), cu.end());

    const size_t slots = (size_t)d.nblocks * c.kvh * BS;
    if (c.i8) {
        d.kvi.assign(slots * (2 * HD + 4), 0);
        for (size_t row = 0; row < slots; ++row)
            for (int half = 0; half < 2; ++half) {
                float x[HD], am = 0.f;
                for (int k = 0; k < HD; ++k) { x[k] = nrm() * (half ? 0.8f : 1.0f); am = std::max(am, std::fabs(x[k])); }
                const uint16_t sh = rad_f32_to_f16(std::min(am / 127.f, 515.f));
                const float sc = rad_f16_to_f32(sh);
                uint8_t* p = d.kvi.data() + row * (2 * HD + 4);
                for (int k = 0; k < HD; ++k) {
                    const float qv = sc > 0 ? std::nearbyint(x[k] / sc) : 0.f;
                    p[half * HD + k] = (uint8_t)(int8_t)std::max(-127.f, std::min(127.f, qv));
                }
                std::memcpy(p + 2 * HD + 2 * half, &sh, 2);
            }
    } else {
        d.kvb.resize(slots * 2 * HD);
        for (auto& v : d.kvb) v = rad_f32_to_bf16(nrm());
    }

    d.q.resize((size_t)d.rows * d.nh * HD);
    for (auto& v : d.q) v = rad_f32_to_bf16(nrm());
    const int DR = c.dr;
    d.rstride = d.nh * DR + c.rpitch;
    d.r.assign((size_t)d.rows * d.rstride, rad_f32_to_bf16(9.0f));   /* the pitch's extra columns */
    for (int t = 0; t < d.rows; ++t)
        for (int k = 0; k < d.nh * DR; ++k) d.r[(size_t)t * d.rstride + k] = rad_f32_to_bf16(nrm());
    d.rp.resize((size_t)DR * E);
    for (auto& v : d.rp) v = rad_f32_to_bf16(0.3f * nrm());
    d.sk.resize((size_t)d.rows * d.nh);
    for (int t = 0; t < d.rows; ++t)
        for (int h = 0; h < d.nh; ++h) {
            float v = 1.5f * nrm();
            if (c.sink_every && t % c.sink_every == 0) v = 40.f;
            d.sk[(size_t)t * d.nh + h] = v;
        }
    d.out.assign((size_t)d.rows * d.nh * HD, 0);
    return d;
}

/* The operands of one case as RadTensors over the given buffers (host or device). */
struct Bufs {
    const void *q, *kv, *bt, *su, *cu, *r, *rp, *sk;
    void* out;
};

RadTensor tensor(const void* p, uint32_t dt, std::vector<int64_t> shape, std::vector<int64_t> strides = {}) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = strides.empty() ? st : strides[i];
        st *= shape[i];
    }
    return t;
}

struct Params {
    std::vector<RadParam> p;
    void i(const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void f(const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); }
    void s(const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); }
};

/* Launch one row (`fn`) over the case's operands. `scratch` is the card's split partials. */
int launch(const Case& c, const Data& d, const Bufs& b, int (*fn)(const RadArgs*, RadStream),
           void* scratch = nullptr, int64_t scratch_bytes = 0) {
    const int kv_w = c.i8 ? 2 * HD + 4 : 2 * HD;
    RadTensor t[11] = {};
    t[0] = tensor(b.q, RAD_BF16, {d.rows, d.nh, HD});
    t[1] = c.i8 ? tensor(b.kv, RAD_I8, {d.nblocks, c.kvh, BS, kv_w})
                : tensor(b.kv, RAD_BF16, {d.nblocks, c.kvh, BS, kv_w});
    t[2] = tensor(b.bt, RAD_I32, {d.n_seq, d.maxb});
    t[3] = tensor(b.su, RAD_I32, {d.n_seq});
    if (c.cu) t[6] = tensor(b.cu, RAD_I32, {d.n_seq + 1});
    const int DR = c.dr;
    t[7] = c.rpitch ? tensor(b.r, RAD_BF16, {d.rows, d.nh, DR}, {d.rstride, DR, 1})
                    : tensor(b.r, RAD_BF16, {d.rows, d.nh, DR});
    t[8] = tensor(b.rp, RAD_BF16, {DR, E});
    t[9] = tensor(b.sk, RAD_F32, {d.rows, d.nh});
    t[10] = tensor(b.out, RAD_BF16, {d.rows, d.nh, HD});

    Params P;
    const int qmax = *std::max_element(c.qlen.begin(), c.qlen.end());
    P.i("q_len", c.q_bound ? c.q_bound : c.cu ? qmax : c.qlen[0]);
    P.i("head_dim", HD); P.i("gqa", c.gqa); P.i("block_size", BS); P.i("causal", 1);
    P.i("window", c.window); P.s("q_dtype", "bf16"); P.s("kv_dtype", c.i8 ? "i8" : "bf16");
    P.i("n_head", d.nh); P.i("max_seqs", d.n_seq); P.i("d_rel", DR); P.i("extent", E);
    P.f("scale", 1.0 / std::sqrt((double)HD));
    if (c.max_ctx > 0) P.i("max_ctx", c.max_ctx);

    RadArgs a{};
    a.t = t;
    a.n_t = 11;
    a.p = P.p.data();
    a.n_p = (int)P.p.size();
    a.scratch = scratch;
    a.scratch_bytes = scratch_bytes;
    a.kv_used_max_h = c.used;
    a.wgp_count = c.wgps;
    return fn(&a, nullptr);
}

/* rel_l2 of the device's output against libref's, in f32. */
double rel_l2(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = rad_bf16_to_f32(ref[i]), g = rad_bf16_to_f32(got[i]);
        se += (g - r) * (g - r);
        sr += r * r;
    }
    return std::sqrt(se / std::max(sr, 1e-30));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s plugin.so libref.so [r4d|halo|r2d [--no-packed]]\n", argv[0]);
        return 2;
    }
    /* The scratch hook's and split counter's prefix: `halo` for libhalo, `r2d` for libgfx1030.
     * --no-packed names a library whose verify takes the decode kernel (a port without the packed
     * WMMA verify): the packed-verify cases still run against libref, but their split counts are
     * the packed kernel's and are not checked. */
    const std::string pfx = argc > 3 ? argv[3] : "r4d";
    const bool no_packed = argc > 4 && std::strcmp(argv[4], "--no-packed") == 0;
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;

    KernelPlugin r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;

    /* Variants 2 and 3 of the compact band take more splits than the pinned 8. */
    const char* ve = std::getenv("RADIANCE_REL_VARIANT");
    const int adaptive_splits = ve && std::atoi(ve) >= 2 ? -1 : 8;
    const std::vector<Case> cases = {
        { "decode 1500 keys, gqa 3, full (extent 1024)", { 1 }, { 1500 }, 1, 3, 0, E },
        { "decode 1500 keys, gqa 3, window 1024", { 1 }, { 1500 }, 1, 3, 1024, E },
        { "decode 1500 keys, gqa 8, window 1024", { 1 }, { 1500 }, 1, 8, 1024, E },
        { "decode x2 (1500, 90), gqa 1, 2 kv heads", { 1, 1 }, { 1500, 90 }, 2, 1, 1024, E },
        { "verify 4 and 8 rows, gqa 4, full", { 4, 8 }, { 300, 1500 }, 1, 4, 0, E },
        { "ragged prefill 1500, 1000, 500 rows (2000 keys), gqa 2, full", { 1500, 1000, 500 }, { 2000, 1100, 700 }, 1, 2, 0, E, false, true, 0, 0, 0, 0, 0, -1, false, 16, -2, 0, /* WMMA prefill */ 0 },
        { "ragged prefill 1500, 1000, 500 rows (2000 keys), gqa 2, window 1024", { 1500, 1000, 500 }, { 2000, 1100, 700 }, 1, 2, 1024, E, false, true, 0, 0, 0, 0, 0, -1, false, 16, -2, 0, /* WMMA prefill */ 0 },
        { "int8 cache, gqa 3, full", { 2, 1 }, { 900, 500 }, 1, 3, 0, E, true },
        /* Prefill (the WMMA kernel where a library has one) at the int8 cache, and at widths of
         * r that take the scalar bias rather than the d_rel 16 WMMA one. */
        { "ragged prefill 700, 300 rows, int8 cache, gqa 3, full", { 700, 300 }, { 900, 400 }, 1, 3, 0, E, true, true,
          0, 0, 0, 0, 0, -1, false, 16, -2, 0, /* WMMA prefill */ 0 },
        { "ragged prefill 1500, 1000, 500 rows, d_rel 32, gqa 2, full", { 1500, 1000, 500 }, { 2000, 1100, 700 },
          1, 2, 0, E, false, true, 0, 0, 0, 0, 0, -1, false, 32, -2, 0, /* WMMA prefill */ 0 },
        { "ragged prefill 600, 300 rows, d_rel 8, int8 cache, gqa 3, window 1024", { 600, 300 }, { 900, 500 },
          1, 3, 1024, E, true, true, 0, 0, 0, 0, 0, -1, false, 8, -2, 0, /* WMMA prefill */ 0 },
        { "r as a column slice of a wider row, gqa 3", { 3 }, { 700 }, 1, 3, 0, E, false, true, 5 },
        { "sink far above the scores, gqa 2", { 1, 1 }, { 300, 40 }, 1, 2, 0, E, false, true, 0, 1 },
        /* The model bound is 262144. The split must follow the live bound, and a 10000-key
         * one-row launch at four KV heads must take more than one wave of 32 splits. */
        { "split 10000 keys, 4 kv heads, live 10000 not max_ctx", { 1 }, { 10000 }, 4, 3, 0, E,
          false, true, 0, 0, 10000, 262144, 32, 39, true },
        { "split 64 keys stays one piece despite max_ctx 262144", { 1 }, { 64 }, 4, 3, 0, E,
          false, true, 0, 0, 64, 262144, 32, 1, true },
        { "window ignores a 250000 live bound", { 1 }, { 1500 }, 4, 3, 1024, E,
          false, true, 0, 0, 250000, 262144, 32, 4, true },
        { "split 1500 keys, one kv head, five pieces", { 1 }, { 1500 }, 1, 3, 0, E,
          false, true, 0, 0, 1500, 262144, 32, 5, true },
        /* A verify packs its rows and group heads into one WMMA block a KV head; its partials
         * are rows * kv heads * gqa slots, which bounds the splits (21 here), and the last keys
         * carry the bias. */
        { "packed verify 8 rows, 10000 keys, 8 kv heads, gqa 3, split", { 8 }, { 10000 }, 8, 3, 0, E,
          false, true, 0, 0, 10000, 262144, 32, 21, true, 16, 39, 0,
          /* libgfx1030, as libhalo: 625 key tiles / 16 */ 39 },
        { "packed verify int8, 4 and 7 rows, window 1024, split", { 4, 7 }, { 3000, 2500 }, 2, 3,
          1024, E, true, true, 0, 0, 3000, 262144, 32, 4, true },
        { "packed verify 5 rows, gqa 8 (three waves), split", { 5 }, { 4000 }, 1, 8, 0, E,
          false, true, 0, 0, 4000, 262144, 32, 15, true },
        /* Over 64 columns: the packed verify's largest block where a library sizes it to them. */
        { "packed verify 12 rows, gqa 8 (96 columns), split", { 12 }, { 3000 }, 1, 8, 0, E,
          true, true, 0, 0, 3000, 262144, 32, -1, true },
        /* Use a decode context bucket with unequal live spans to exercise the four-way merge. */
        { "packed long verify, 8 x 8 rows, i8", std::vector<int>(8, 8),
          { 199, 173, 252, 128, 160, 178, 197, 233 }, 8, 3, 0, E,
          true, true, 0, 0, 45000, 262144, 32, 4, true, 16, -2, 0,
          /* libgfx1030's rel_verify_splits: 2048 x 8 parts over 64 rows x 8 heads x 3 */ 10 },
        { "long adaptive verify, 1 to 3 rows, i8", { 1, 2, 3, 3, 1, 2, 2, 3 },
          { 199, 173, 252, 128, 160, 178, 197, 233 }, 8, 3, 0, E,
          true, true, 0, 0, 45000, 262144, 32, adaptive_splits, true, 16, -1, 8,
          /* libgfx1030 has no compact band and reads no RADIANCE_REL_VARIANT: its
           * rel_verify_splits stops at 32 WGPs' fill over 64 blocks, 16 */ 16 },
        /* The compact band at realistic lengths (a span over 8192, 8 sequences x 8 KV heads, gqa 3),
         * for every RADIANCE_REL_VARIANT: contexts well past the bias extent, one- and two-wave
         * rows, a ragged tail and a context ending inside a tile. Run once a variant; the split count
         * is not pinned because variants 2 and 3 change it. */
        { "compact band, 8 x Q2 over 12000-14000 keys, i8", std::vector<int>(8, 2),
          { 12000, 12500, 13000, 13500, 14000, 12100, 12700, 13300 }, 8, 3, 0, E,
          true, true, 0, 0, 14000, 262144, 32, -1, true, 16, -1, 8 },
        { "compact band, ragged Q1..Q8 over 9000-16400 keys, i8", { 1, 2, 3, 4, 5, 6, 7, 8 },
          { 9000, 11111, 16400, 10001, 15999, 12345, 9999, 14321 }, 8, 3, 0, E,
          true, true, 0, 0, 16400, 262144, 32, -1, true, 16, -1, 8 },
        /* One and two sequences over long spans: the rows RADIANCE_REL_COMPACT_MIN=1 moves onto the compact
         * band (and, with RADIANCE_REL_VARIANT, onto the direct kernel). Unset, they take the paths they always
         * did; Q2 and Q3 stay on the decode kernel either way. */
        { "one conversation, Q8 over 60000 keys, i8", { 8 }, { 60000 }, 8, 3, 0, E,
          true, true, 0, 0, 60000, 262144, 32, -1, true, 16, -1, 8 },
        { "one conversation, Q5 over 95003 keys, i8", { 5 }, { 95003 }, 8, 3, 0, E,
          true, true, 0, 0, 95003, 262144, 32, -1, true, 16, -1, 8 },
        { "one conversation, Q2 over 30000 keys, i8", { 2 }, { 30000 }, 8, 3, 0, E,
          true, true, 0, 0, 30000, 262144, 32, -1, true, 16, -1, 8 },
        { "one conversation, Q3 over 47111 keys, i8", { 3 }, { 47111 }, 8, 3, 0, E,
          true, true, 0, 0, 47111, 262144, 32, -1, true, 16, -1, 8 },
        { "one conversation, Q8 over 40001 keys, i8, even rows", { 8 }, { 40001 }, 8, 3, 0, E,
          true, false, 0, 0, 40001, 262144, 32, -1, true },
        { "two conversations, Q3 and Q8 over 50000 and 20011 keys, i8", { 3, 8 }, { 50000, 20011 }, 8, 3, 0, E,
          true, true, 0, 0, 50000, 262144, 32, -1, true, 16, -1, 8 },
        /* libgfx1030's WMMA prefill guard (qmax >= 32 and at least 16 rows a sequence): its route
         * reports no split (0), every other route at least one (1 here: no scratch), so a guard
         * moved either way turns one of these red. Appended last, so the cases above keep their
         * random operands. */
        { "prefill guard: 32 rows, one sequence (WMMA prefill)", { 32 }, { 100 }, 1, 1, 0, E,
          false, true, 0, 0, 0, 0, 0, -1, false, 16, -2, 0, /* libgfx1030 */ 0 },
        { "prefill guard: 31 rows, one sequence (below qmax 32)", { 31 }, { 100 }, 1, 1, 0, E,
          false, true, 0, 0, 0, 0, 0, -1, false, 16, -2, 0, /* libgfx1030 */ 1 },
        { "prefill guard: 32, 1, 1 rows (34 rows under 16 a sequence)", { 32, 1, 1 }, { 100, 50, 50 }, 1, 1, 0, E,
          false, true, 0, 0, 0, 0, 0, -1, false, 16, -2, 0, /* libgfx1030 */ 1 },
        /* The other cache type at each block size, and an int8 verify on the scalar bias: the K
         * staging loop's trip count follows the cache type and the block's thread count. At 8 KV
         * heads over 20000 keys libgfx1030's packed split (rel_verify_splits) differs from its decode
         * kernel's (13, 6 and 11), so a case that left the packed kernel would fail. Appended last, so
         * the cases above keep their random operands. */
        { "packed verify int8, 5 rows, gqa 8 (40 columns), split", { 5 }, { 20000 }, 8, 8, 0, E,
          true, true, 0, 0, 20000, 262144, 32, -1, true, 16, -2, 0, /* 2048 x 8 / 320 slots */ 51 },
        { "packed verify bf16, 12 rows, gqa 8 (96 columns), split", { 12 }, { 20000 }, 8, 8, 0, E,
          false, true, 0, 0, 20000, 262144, 32, -1, true, 16, -2, 0, /* 2048 x 8 / 768 slots */ 21 },
        { "packed verify int8, 6 rows, d_rel 8, gqa 3, split", { 6 }, { 20000 }, 8, 3, 0, E,
          true, true, 0, 0, 20000, 262144, 32, -1, true, 8, -2, 0, /* 1250 tiles / 16 */ 78 },
    };

    int fails = 0;
    double worst = 0;
    for (const Case& c : cases) {
        const Data d = make(c);
        /* libref's answer on the host buffers. */
        const RadKernelInfo* ref_k = ref.row("ref_attn_paged_rel");
        if (!ref_k || !ref_k->launch) { std::fprintf(stderr, "libref has no ref_attn_paged_rel\n"); return 1; }
        std::vector<uint16_t> ref_out(d.out.size(), 0);
        Bufs hb{ d.q.data(), c.i8 ? (const void*)d.kvi.data() : (const void*)d.kvb.data(), d.bt.data(),
                 d.su.data(), c.cu ? (const void*)d.cu.data() : nullptr, d.r.data(), d.rp.data(),
                 d.sk.data(), ref_out.data() };
        if (launch(c, d, hb, ref_k->launch) != RAD_OK) { std::printf("  %-64s libref refused\n", c.name); ++fails; continue; }

        /* The card's row for this geometry. */
        const std::string row = "attn_rel_h128_gqa" + std::to_string(c.gqa) + (c.i8 ? "_i8kv" : "_bf16kv");
        const RadKernelInfo* dev_k = r4d.row(row.c_str());
        if (!dev_k || !dev_k->launch) { std::printf("  %-64s no row %s in libr4d\n", c.name, row.c_str()); ++fails; continue; }
        Device<uint16_t> dq(d.q), dr(d.r), drp(d.rp), dout(d.out);
        Device<uint8_t> dkvi(d.kvi);
        Device<uint16_t> dkvb(d.kvb);
        Device<int32_t> dbt(d.bt), dsu(d.su), dcu(d.cu);
        Device<float> dsk(d.sk);
        Bufs db{ dq.p, c.i8 ? (const void*)dkvi.p : (const void*)dkvb.p, dbt.p, dsu.p,
                 c.cu ? (const void*)dcu.p : nullptr, dr.p, drp.p, dsk.p, dout.p };
        void* scratch = nullptr;
        int64_t scratch_bytes = 0;
        if (c.scratch) {
            auto scratch_fn = r4d.sym<int64_t (*)(const RadArgs*)>((pfx + "_rad_attn_rel_scratch").c_str());
            if (!scratch_fn) { std::printf("  %-64s no scratch hook\n", c.name); ++fails; continue; }
            scratch_bytes = scratch_fn(nullptr);
            hipcheck(hipMalloc(&scratch, (size_t)scratch_bytes), "scratch");
        }
        if (launch(c, d, db, dev_k->launch, scratch, scratch_bytes) != RAD_OK) {
            std::printf("  %-64s card row refused\n", c.name); ++fails;
            if (scratch) (void)hipFree(scratch);
            continue;
        }
        hipcheck(hipDeviceSynchronize(), "sync");
        int splits = -1;
        bool splits_ok = true;
        const bool packed_case = std::strncmp(c.name, "packed", 6) == 0;
        /* libhalo's packed verify runs smaller blocks and so more splits (halo_attn_rel.hip,
         * rel_verify_splits): where its count differs the case names it. */
        const int want = (pfx == "halo" && c.want_splits_halo != -2) ? c.want_splits_halo
                       : (pfx == "r2d" && c.want_splits_r2d != -2) ? c.want_splits_r2d
                                                                   : c.want_splits;
        if (want >= 0 && !(no_packed && packed_case)) {
            auto last = r4d.sym<int (*)()>((pfx + "_attn_rel_last_splits").c_str());
            splits = last ? last() : -1;
            splits_ok = splits == want;
        }
        if (scratch) (void)hipFree(scratch);
        const double e = rel_l2(ref_out, dout.get());
        /* A zero reference would match a zero card output for free: it must be a real answer. */
        double ref_norm = 0;
        for (uint16_t v : ref_out) ref_norm += (double)rad_bf16_to_f32(v) * rad_bf16_to_f32(v);
        const bool ok = e < 2e-3 && ref_norm > 0 && splits_ok;
        worst = std::max(worst, e);
        std::printf("  %-64s rel_l2 %.2e  rows %d  splits %d  %s\n", c.name, e, d.rows, splits,
                    ok ? "PASS" : "FAIL");
        fails += ok ? 0 : 1;
    }
    std::printf("attn_paged_rel on the card: %zu case(s), %d failure(s), max rel_l2 %.3e\n",
                cases.size(), fails, worst);
    return fails ? 1 : 0;
}
