/* mistrallarge5_moe_test.cpp -- NemoChonk-Nano's feed-forward blocks (arch/mistrallarge5/rad_block_latent_moe.h:
 * the latent shortcut MoE and the dense FFN, BF16 trunk + MXFP4 routed experts), asserted
 * statically against the recording builder of arch_fakes.h, plus GateQuant/MoeQ's clamped relu^2
 * arm. The op's numerics are ref_test's (op_relu2_clamped_matches_torch). */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/mistrallarge5/rad_block_latent_moe.h"
#include "../arch/common/rad_expert_order.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>

using namespace rad::arch;

namespace {

/* The native container: MXFP4 experts as stored, every trunk linear plain BF16 (no encoding). */
enum ExpertEnc { kMx, kFp8, kBf16 };
void nc_encs(RadBuilder& b, ExpertEnc enc = kMx) {
    const auto exps = enc == kMx   ? rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32)
                    : enc == kFp8  ? rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128)
                                   : rad_enc_plain(RAD_BF16);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps } };
}

Geom nc_geom(int world = 1, int rank = 0, int64_t max_tok = 256, bool w_bf16 = true) {
    Geom g{};
    g.n_layer = 72;
    g.n_embd = 3072;
    g.n_ff = g.n_ff_all = 12288;
    g.world = world;
    g.rank = rank;
    g.max_tok = max_tok;
    g.max_seqs = 8;
    g.max_ctx = 4096;
    g.eps = 1e-5f;
    g.wire_exact = 1;
    g.w_bf16 = w_bf16;
    return g;
}

/* The two block inputs the arch plugin writes (shortcut_moe_pre_norm's and ffn_norm's outputs),
 * each a plain rmsnorm of one persistent row here, and the block output. */
struct Input {
    rad_buf    x0 = 0, out = 0;
    ActQ       shortcut{}, in{};
    rad_weight gs = 0, gf = 0;
    rad_op     ns = 0, nf = 0;
    int declare(RadBuilder* b, Names& nm, const Geom& g) {
        x0 = decl_b(b, nm.f("x0"), RAD_BF16, { g.max_tok, g.n_embd }, RAD_BUF_PERSIST);
        out = decl_b(b, nm.f("block_out"), RAD_BF16, { g.max_tok, g.n_embd });
        shortcut.x = decl_b(b, nm.f("shortcut"), RAD_BF16, { g.max_tok, g.n_embd });
        in.x = decl_b(b, nm.f("ffn_in"), RAD_BF16, { g.max_tok, g.n_embd });
        RAD_ARCH_TRY(shortcut.declare_qs(b, nm, g, "shortcut", g.n_embd));
        RAD_ARCH_TRY(in.declare_qs(b, nm, g, "ffn_in", g.n_embd));
        gs = decl_w(b, nm.f("shortcut_norm.weight"), RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_layer(0));
        gf = decl_w(b, nm.f("ffn_norm.weight"), RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp_layer(0));
        if (!x0 || !out || !shortcut.x || !in.x || !gs || !gf) return RAD_E_INVAL;
        auto norm = [&](rad_weight w, rad_buf y) {
            return rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w)),
                      { x0 }, { y });
        };
        ns = norm(gs, shortcut.x);
        nf = norm(gf, in.x);
        return ns && nf ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, ns, T, brows(x0, T), RAD_W(gs), brows(shortcut.x, T));
        RAD_ISSUE_N(c, nf, T, brows(x0, T), RAD_W(gf), brows(in.x, T));
    }
};

struct MoeRig {
    Geom g{};
    Names nm{};
    Input in{};
    NemoChonkFfnShape s{};
    NemoChonkMoe::Config cfg{};
    NemoChonkMoe::Wire w{};
    std::vector<NemoChonkMoe> layers;
    /* Layers at the checkpoint's first MoE mixer indices (5, 7, ...), numbered 1.. here. */
    int declare(RadBuilder* b, const Geom& geom, int n = 1, int64_t rows = 0,
                bool combine = true) {
        g = geom;
        RAD_ARCH_TRY(NemoChonkMoe::expert_window(s, g.world, g.rank, &cfg));
        cfg.rows = rows;
        cfg.combine = combine;
        RAD_ARCH_TRY(in.declare(b, nm, g));
        w.shortcut = in.shortcut;
        w.in = in.in;
        w.out = in.out;
        RAD_ARCH_TRY(NemoChonkMoe::declare_wire(b, nm, g, s, cfg, &w));
        layers.resize((size_t)n);
        for (int l = 1; l <= n; ++l)
            RAD_ARCH_TRY(layers[(size_t)l - 1].declare(b, nm, g, l, s, cfg, w,
                                                       nm.ckpt("layers.%d", 3 + 2 * l)));
        return RAD_OK;
    }
};

struct DenseRig {
    Geom g{};
    Names nm{};
    Input in{};
    NemoChonkFfnShape s{};
    NemoChonkDense::Wire w{};
    NemoChonkDense blk{};
    int declare(RadBuilder* b, const Geom& geom) {
        g = geom;
        RAD_ARCH_TRY(in.declare(b, nm, g));
        w.in = in.in;
        w.out = in.out;
        RAD_ARCH_TRY(NemoChonkDense::declare_wire(b, nm, g, s, &w));
        return blk.declare(b, nm, g, 1, s, w, nm.ckpt("layers.1"));
    }
};

const MoeRig* g_moe = nullptr;
const DenseRig* g_dense = nullptr;
void moe_step(RadCtx* c, const RadBatch* batch) {
    g_moe->in.step(c, batch->n_tok);
    for (const NemoChonkMoe& m : g_moe->layers) m.step(c, batch);
}
void dense_step(RadCtx* c, const RadBatch* batch) {
    g_dense->in.step(c, batch->n_tok);
    g_dense->blk.step(c, batch);
}

std::vector<std::unique_ptr<Kit>> step_kits(const RadBuilder& b) {
    std::vector<std::unique_ptr<Kit>> k;
    k.push_back(kit(b, { 1, 1, 1, 1 }, {}));
    k.push_back(kit(b, { 1, 1 }, { 150 }, 40));
    k.push_back(kit(b, {}, { 256 }));
    return k;
}

int count_against_schemas(const RadBuilder& b, const std::vector<std::unique_ptr<RadCtx>>& v,
                          std::set<std::string>* uncovered) {
    const LoadedSchemas& lib = loaded_schemas();
    int wrong = 0;
    for (const RecOp& r : b.ops) {
        auto it = lib.ops.find(r.op);
        if (it == lib.ops.end()) { uncovered->insert(r.op); continue; }
        const OpSpec& s = it->second;
        const int n_w = (int)r.w.size();
        const bool ok = s.n_tab > 0 ? n_w - s.w_max >= s.n_tab : n_w >= s.w_req && n_w <= s.w_max;
        if (!ok) {
            fprintf(stderr, "    '%s' declares %d weights; the schema has %d (%d required), %d "
                            "tables\n", r.op.c_str(), n_w, s.w_max, s.w_req, s.n_tab);
            ++wrong;
        }
    }
    for (const auto& c : v)
        for (const RecIssue& is : c->issues) {
            const RecOp* op = b.op_of(is.op);
            if (!op) { ++wrong; continue; }
            auto it = lib.ops.find(op->op);
            if (it == lib.ops.end()) { uncovered->insert(op->op); continue; }
            const int n = (int)is.opd.size();
            if (n > it->second.n_operands || n < it->second.n_required) {
                fprintf(stderr, "    '%s' issued with %d operands; the schema declares %d (%d "
                                "required)\n", op->op.c_str(), n, it->second.n_operands,
                        it->second.n_required);
                ++wrong;
            }
        }
    return wrong;
}

const RecOp* nth_op(const RadBuilder& b, const char* name, int nth) { return find_op(b, name, nth); }

std::string nm_exp(int l, int64_t e) {
    return "blk." + std::to_string(l) + ".ffn_gate_up_exps." + std::to_string(e) + ".weight";
}

}  /* namespace */

TEST(mistrallarge5_moe_declares_latent_router_experts_norm_up_shared_and_combine_in_order) {
    RadBuilder b;
    nc_encs(b);
    MoeRig r;
    REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
    const std::vector<std::string> want = {
        "rmsnorm", "rmsnorm",                                     /* the plugin's two inputs */
        "gemm_nt", "quant_act_fp8",                               /* down_proj, MXFP8 codes */
        "gemm_nt_f32", "router_sigmoid_topk",                     /* the router over shortcut */
        "moe_scatter_inv", "moe_gemm_q", "relu2_clamped_quant_fp8", "moe_gemm_q_relu2_fp8",
        "moe_gemm_q", "moe_gather_inv",
        "router_sigmoid_topk_scatter",
        "rmsnorm", "gemm_nt",                                     /* latent norm, up_proj */
        "gemm_nt", "relu2_clamped", "gemm_nt",                    /* the shared expert */
        "add" };
    const std::vector<std::string> got = op_names(b);
    if (join(got) != join(want)) fprintf(stderr, "    declared: %s\n", join(got).c_str());
    CHECK_EQ(join(got), join(want));

    /* The router: F32 projection of the BF16 gate over the hidden-width shortcut, the F32 bias for
     * selection, top 10 of 512 renormalised x 3.16 (§4.2). */
    const RecOp* rg = find_op(b, "gemm_nt_f32");
    CHECK_EQ(pint(rg, "N"), 512);
    CHECK_EQ(pint(rg, "K"), 3072);
    const RecOp* tk = find_op(b, "router_sigmoid_topk");
    CHECK_EQ(pint(tk, "n_expert"), 512);
    CHECK_EQ(pint(tk, "top_k"), 10);
    CHECK_EQ(pint(tk, "norm"), 1);
    CHECK_NEAR(pflt(tk, "route_scale"), 3.16, 1e-12);
    REQUIRE(find_map(b, "blk.1.glm_router.weight"));
    CHECK_EQ(join(find_map(b, "blk.1.glm_router.weight")->src),
             std::string("layers.5.gate.weight"));
    CHECK_EQ(join(find_map(b, "blk.1.glm_router.correction")->src),
             std::string("layers.5.router_biases"));
    CHECK_EQ(find_w(b, "blk.1.glm_router.correction")->d.dtype, (uint32_t)RAD_F32);
    /* The router reads the shortcut, not the latent nor the ffn input. */
    CHECK(rg->reads.size() >= 1 && rg->reads[0] == r.w.shortcut.x);

    /* The latent projections are plain BF16 linears (§6.3), down over the shortcut. */
    const RecOp* fc1 = nth_op(b, "gemm_nt", 0);
    const RecOp* fc2 = nth_op(b, "gemm_nt", 1);
    CHECK_EQ(pint(fc1, "N"), 768);
    CHECK_EQ(pint(fc1, "K"), 3072);
    CHECK(fc1->reads.size() >= 1 && fc1->reads[0] == r.w.shortcut.x);
    CHECK_EQ(pint(fc2, "N"), 3072);
    CHECK_EQ(pint(fc2, "K"), 768);
    CHECK_EQ(join(find_map(b, "blk.1.ffn_latent_in.weight")->src),
             std::string("layers.5.routed_expert_down_proj.weight"));
    CHECK_EQ(join(find_map(b, "blk.1.ffn_latent_out.weight")->src),
             std::string("layers.5.routed_expert_up_proj.weight"));

    /* MXFP8 activations (32, E8M0) and MXFP4 experts on both GEMMs, ungated: w1 is expert_ff
     * wide, read from `w1`, and the expert activation is the fused bf16-rounded clamp + FP8 quant. */
    const RecOp* q_lat = nth_op(b, "quant_act_fp8", 0);
    const RecOp* q_eff = nth_op(b, "relu2_clamped_quant_fp8", 0);
    REQUIRE(q_lat != nullptr && q_eff != nullptr);
    for (const RecOp* q : { q_lat, q_eff }) {
        CHECK_EQ(pint(q, "group"), 32);
        CHECK_EQ(pint(q, "ue8m0"), 1);
    }
    CHECK_EQ(pint(q_lat, "n"), 768);
    CHECK_EQ(pint(q_eff, "n"), 4096);
    CHECK_EQ(param(q_eff, "M")->ihi, 256 * 10);
    CHECK_NEAR(pflt(q_eff, "limit"), 16.0, 0);
    CHECK_EQ(pint(q_eff, "round"), 1);
    const RecOp* eg = nth_op(b, "moe_gemm_q", 0);
    const RecOp* ed = nth_op(b, "moe_gemm_q", 1);
    CHECK_EQ(pstr(eg, "dtype"), std::string("mxfp4a8"));
    CHECK_EQ(pint(eg, "N"), 4096);
    CHECK_EQ(pint(eg, "K"), 768);
    CHECK_EQ(pint(eg, "a_group"), 32);
    CHECK_EQ(pstr(ed, "dtype"), std::string("mxfp4a8"));
    CHECK_EQ(pint(ed, "N"), 768);
    CHECK_EQ(pint(ed, "K"), 4096);
    CHECK_EQ(pint(ed, "a_group"), 32);
    const RecOp* ef = find_op(b, "moe_gemm_q_relu2_fp8");
    REQUIRE(ef != nullptr);
    CHECK_EQ(pstr(ef, "dtype"), std::string("mxfp4a8"));
    CHECK_EQ(pint(ef, "N"), 4096);
    CHECK_EQ(pint(ef, "K"), 768);
    CHECK_EQ(pint(ef, "a_group"), 32);
    CHECK_EQ(pint(ef, "parts"), 1);
    CHECK_NEAR(pflt(ef, "limit"), 16.0, 0);
    CHECK_EQ(pint(ef, "round"), 1);
    CHECK_EQ(pint(ef, "out_group"), 32);
    CHECK_EQ(pint(ef, "ue8m0"), 1);
    CHECK_EQ(join(find_map(b, nm_exp(1, 0).c_str())->src),
             std::string("layers.5.experts.0.w1.weight"));
    const RecOp* sa = nth_op(b, "relu2_clamped", 0);
    REQUIRE(sa != nullptr);
    CHECK_NEAR(pflt(sa, "limit"), 16.0, 0);
    CHECK(!param(sa, "round"));
    CHECK_EQ(pint(sa, "n"), 4096);

    /* routed_expert_norm over the latent at eps 1e-5, then up; the shared expert's clamp squares
     * in f32 (no `round`), and the combine adds it into the block output. */
    const RecOp* ln = nth_op(b, "rmsnorm", 2);
    CHECK_EQ(pint(ln, "n"), 768);
    CHECK_NEAR(pflt(ln, "eps"), 1e-5, 1e-12);
    CHECK_EQ(join(find_map(b, "blk.1.ffn_latent_norm.weight")->src),
             std::string("layers.5.routed_expert_norm.weight"));
    CHECK_EQ(pint(nth_op(b, "gemm_nt", 2), "N"), 4096);
    CHECK_EQ(pint(nth_op(b, "gemm_nt", 3), "K"), 4096);
    CHECK(nth_op(b, "gemm_nt", 2)->reads[0] == r.w.in.x);
    CHECK_EQ(join(find_map(b, "blk.1.ffn_up_shexp.weight")->src),
             std::string("layers.5.shared_experts.w1.weight"));
    CHECK_EQ(join(find_map(b, "blk.1.ffn_down_shexp.weight")->src),
             std::string("layers.5.shared_experts.w2.weight"));
    CHECK_EQ(count_op(b, "all_reduce"), 0);
    CHECK_EQ(count_op(b, "act_mul"), 0);
    CHECK_EQ(find_b(b, "mistrallarge5_moe.latent.s")->d.shape[1], 768 / 32);
    CHECK_EQ(find_b(b, "mistrallarge5_moe.eff.s")->d.shape[1], 4096 / 32);
    CHECK_EQ(find_b(b, "mistrallarge5_moe.egu")->d.shape[1], 4096);
    CHECK_EQ(find_b(b, "mistrallarge5_moe.ecnt")->d.kind, (int)RAD_BUF_PERSIST);
}

TEST(mistrallarge5_moe_steps_in_declaration_order_and_lint_clean) {
    for (int64_t rows : { (int64_t)0, (int64_t)64 })
        for (bool combine : { true, false }) {
            RadBuilder b;
            nc_encs(b);
            MoeRig r;
            REQUIRE_EQ(r.declare(&b, nc_geom(), 2, rows, combine), RAD_OK);
            CHECK_EQ(count_op(b, "add"), combine ? 2 : 0);
            g_moe = &r;
            auto kits = step_kits(b);
            for (const auto& k : kits) {
                auto v = run_passes(b, moe_step, { k.get() });
                CHECK_PASSES(b, v);
                const std::vector<std::string> got = issued_ops(b, *v[0]);
                const int64_t T = k->b.n_tok;
                const int64_t passes = rows > 0 ? (T + rows - 1) / rows : 1;
                /* Per layer: down_proj, quant, routed pass (router + fused topk_scatter or
                 * topk+scatter + moe_gemm_q_relu2_fp8 + gemm + gather), norm, up_proj,
                 * shared 3, add. */
                CHECK_EQ(count_issued(got, "moe_gemm_q_relu2_fp8"), (int)(2 * passes));
                CHECK_EQ(count_issued(got, "relu2_clamped_quant_fp8"), 0);
                CHECK_EQ(count_issued(got, "relu2_clamped"), 2);
            }
        }
}

TEST(mistrallarge5_moe_expert_window_and_latent_reduce_before_the_norm) {
    for (int world : { 2, 4, 8 })
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            nc_encs(b);
            MoeRig r;
            REQUIRE_EQ(r.declare(&b, nc_geom(world, rank)), RAD_OK);
            const int64_t ne = 512 / world, base = rank * ne;
            const RecOp* sc = find_op(b, "moe_scatter_inv");
            CHECK_EQ(pint(sc, "n_expert"), ne);
            CHECK_EQ(pint(sc, "expert_base"), base);
            for (int i = 0; i < 2; ++i)
                CHECK_EQ(pint(nth_op(b, "moe_gemm_q", i), "n_expert"), ne);
            const RecOp* ef = find_op(b, "moe_gemm_q_relu2_fp8");
            REQUIRE(ef != nullptr);
            CHECK_EQ(pint(ef, "n_expert"), ne);
            CHECK_EQ(pint(ef, "no_zero_tail"), 1);
            CHECK(find_w(b, nm_exp(1, base)) != nullptr);
            CHECK(find_w(b, nm_exp(1, base + ne - 1)) != nullptr);
            if (base > 0) CHECK(find_w(b, nm_exp(1, base - 1)) == nullptr);
            if (base + ne < 512) CHECK(find_w(b, nm_exp(1, base + ne)) == nullptr);
            /* Two collectives: the 768-wide latent sum between gather and norm, plus one combined
             * 3072-wide all-reduce after fc2 + shared partial sum. */
            REQUIRE_EQ(count_op(b, "all_reduce"), 2);
            const RecOp* ar = nth_op(b, "all_reduce", 0);
            const RecOp* ar2 = nth_op(b, "all_reduce", 1);
            CHECK_EQ(param(ar, "numel")->ival, 768);
            CHECK_EQ(pint(ar, "world_size"), world);
            CHECK_EQ(param(ar2, "numel")->ival, 3072);
            CHECK_EQ(pint(ar2, "world_size"), world);
            g_moe = &r;
            auto kits = step_kits(b);
            for (const auto& k : kits) {
                auto v = run_passes(b, moe_step, { k.get() }, rank, world);
                CHECK_PASSES(b, v);
                const std::vector<std::string> got = issued_ops(b, *v[0]);
                CHECK_EQ(count_issued(got, "all_reduce"), 2);
                const auto at = std::find(got.begin(), got.end(), "all_reduce") - got.begin();
                REQUIRE(at > 0 && (size_t)at + 1 < got.size());
                CHECK_EQ(got[(size_t)at - 1], std::string("moe_gather_inv"));
                CHECK_EQ(got[(size_t)at + 1], std::string("rmsnorm"));
            }
        }
    /* 512 experts do not split evenly over three ranks. */
    NemoChonkFfnShape s;
    NemoChonkMoe::Config c;
    CHECK_EQ(NemoChonkMoe::expert_window(s, 3, 0, &c), RAD_E_UNSUPPORTED);
}

TEST(mistrallarge5_dense_is_bf16_w1_clamped_relu2_in_f32_and_w2) {
    RadBuilder b;
    DenseRig r;
    REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
    CHECK_EQ(join(op_names(b)),
             join({ "rmsnorm", "rmsnorm", "gemm_nt", "relu2_clamped", "gemm_nt" }));
    const RecOp* up = nth_op(b, "gemm_nt", 0);
    const RecOp* dn = nth_op(b, "gemm_nt", 1);
    CHECK_EQ(pint(up, "N"), 12288);
    CHECK_EQ(pint(up, "K"), 3072);
    CHECK_EQ(pint(dn, "N"), 3072);
    CHECK_EQ(pint(dn, "K"), 12288);
    CHECK(up->reads[0] == r.w.in.x);
    const RecOp* a = find_op(b, "relu2_clamped");
    CHECK_NEAR(pflt(a, "limit"), 16.0, 0);
    CHECK(!param(a, "round"));
    CHECK_EQ(join(find_map(b, "blk.1.ffn_up.weight")->src), std::string("layers.1.ffn.ffn.w1.weight"));
    CHECK_EQ(join(find_map(b, "blk.1.ffn_down.weight")->src),
             std::string("layers.1.ffn.ffn.w2.weight"));
    g_dense = &r;
    auto kits = step_kits(b);
    for (const auto& k : kits) {
        auto v = run_passes(b, dense_step, { k.get() });
        CHECK_PASSES(b, v);
        CHECK_EQ(join(issued_ops(b, *v[0])), join(op_names(b)));
    }
}

TEST(mistrallarge5_moe_refuses_other_expert_formats_and_geometries) {
    {
        /* Block fp8 experts: MoeQ's own refusal (a retired encoding). */
        RadBuilder b;
        nc_encs(b, kFp8);
        MoeRig r;
        CHECK_EQ(r.declare(&b, nc_geom()), RAD_E_UNSUPPORTED);
    }
    {
        /* BF16 experts MoeQ would serve, but this block is MXFP4's so far: refused by name. */
        RadBuilder b;
        nc_encs(b, kBf16);
        MoeRig r;
        CHECK_EQ(r.declare(&b, nc_geom()), RAD_E_DTYPE);
    }
    {
        RadBuilder b;
        nc_encs(b);
        MoeRig r;
        r.s.latent = 760;   /* not a whole number of 128-column K blocks */
        CHECK_EQ(r.declare(&b, nc_geom()), RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        nc_encs(b);
        MoeRig r;
        Geom g = nc_geom();
        g.n_embd = 4096;    /* the wire's width must be the shape's */
        CHECK_EQ(r.declare(&b, g), RAD_E_INVAL);
    }
}

/* The building blocks: a relu^2 clamp is MoeQ's only for ungated experts, a SwiGLU clamp is not
 * an ungated one's, and GateQuant's clamped relu^2 on a quantised trunk is relu2_clamped then the
 * activation quantiser at the pair's group (the scale slice issued at that group). */
TEST(clamped_relu2_gate_quant_and_moe_q_contract) {
    {
        RadBuilder b;
        Names nm;
        const Geom g = nc_geom(1, 0, 64, false);
        rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 64, 256 });
        ActQ a{};
        a.x = decl_b(&b, nm.f("ff"), RAD_BF16, { 64, 256 });
        a.group = 32;
        a.ue8m0 = true;
        REQUIRE_EQ(a.declare_qs(&b, nm, g, "ff", 256), RAD_OK);
        GateQuant q;
        q.relu2_round = true;
        REQUIRE_EQ(q.declare(&b, g, gu, a, 256, "relu2", 0, true, false, 16.0), RAD_OK);
        CHECK_EQ(join(op_names(b)), join({ "relu2_clamped_quant_fp8" }));
        CHECK_EQ(pint(find_op(b, "relu2_clamped_quant_fp8"), "round"), 1);
        CHECK_EQ(pint(find_op(b, "relu2_clamped_quant_fp8"), "group"), 32);
        CHECK_EQ(pint(find_op(b, "relu2_clamped_quant_fp8"), "ue8m0"), 1);
        /* SwiGLU's knobs mean nothing to relu^2. */
        GateQuant bad;
        CHECK_EQ(bad.declare(&b, g, gu, a, 256, "relu2", 0, true, false, 16.0, true), RAD_E_INVAL);
        GateQuant oss;
        CHECK_EQ(oss.declare(&b, g, gu, a, 256, "relu2", 0, true, false, 16.0, false, 1.7),
                 RAD_E_INVAL);
    }
    {
        /* Unclamped relu^2 is still act_mul's relu over one tensor twice (Nemotron-H). */
        RadBuilder b;
        Names nm;
        const Geom g = nc_geom(1, 0, 64, true);
        rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 64, 256 });
        ActQ a{};
        a.x = decl_b(&b, nm.f("ff"), RAD_BF16, { 64, 256 });
        GateQuant q;
        REQUIRE_EQ(q.declare(&b, g, gu, a, 256, "relu2", 0, true, false), RAD_OK);
        CHECK_EQ(join(op_names(b)), join({ "act_mul" }));
        CHECK_EQ(pstr(find_op(b, "act_mul"), "act"), std::string("relu"));
    }
    {
        /* MoeQ: a relu^2 clamp on gated experts, and a SwiGLU clamp on ungated ones, refused. */
        for (int which = 0; which < 2; ++which) {
            RadBuilder b;
            nc_encs(b);
            MoeRig r;
            REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
            MoeQ::Src ms{};
            NemoChonkMoe::fill_moe_src(r.nm, r.g, r.s, r.cfg, "layers.5", &ms);
            ms.cfg.expert_mx = 1;
            if (which == 0) ms.cfg.ungated = 0;
            else ms.cfg.swiglu_limit = 7.0;
            MoeQ m;
            Geom ge = mistrallarge5_expert_geom(r.g, 768);
            MoeQ::Wire mw = r.w.moe;
            mw.h = r.w.lat;
            mw.route = r.w.shortcut.x;
            CHECK_EQ(m.declare(&b, r.nm, ge, 9, mw, ms, false, false), RAD_E_INVAL);
        }
    }
}

TEST(mistrallarge5_ffn_issues_every_op_with_the_operand_count_its_schema_declares) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) {
        fprintf(stderr, "    no kernel library under $RADIANCE_HOME/kernels; nothing to count\n");
        return;
    }
    std::set<std::string> op_vocab;
    for (const auto& [name, _] : lib.ops) op_vocab.insert(name);
    std::set<std::string> uncovered;
    {
        RadBuilder b;
        b.vocab = &op_vocab;
        DenseRig r;
        REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
        g_dense = &r;
        auto kits = step_kits(b);
        std::vector<const Kit*> ps;
        for (const auto& k : kits) ps.push_back(k.get());
        auto v = run_passes(b, dense_step, ps);
        CHECK_EQ(count_against_schemas(b, v, &uncovered), 0);
    }
    for (int world : { 1, 2 }) {
        RadBuilder b;
        b.vocab = &op_vocab;
        nc_encs(b);
        MoeRig r;
        REQUIRE_EQ(r.declare(&b, nc_geom(world, 0)), RAD_OK);
        g_moe = &r;
        auto kits = step_kits(b);
        std::vector<const Kit*> ps;
        for (const auto& k : kits) ps.push_back(k.get());
        auto v = run_passes(b, moe_step, ps, 0, world);
        CHECK_EQ(count_against_schemas(b, v, &uncovered), 0);
    }
    /* relu2_clamped is libref's and libavx's: the host vocabulary has every op these blocks use. */
    CHECK(lib.ops.count("relu2_clamped") == 1);
    for (const std::string& u : uncovered) fprintf(stderr, "    uncovered: %s\n", u.c_str());
    CHECK(uncovered.empty());
}

TEST(mistrallarge5_moe_fuses_bf16_router_gemm_at_decode_heights) {
    RadBuilder b;
    nc_encs(b);
    b.encs.push_back({ "glm_router.weight", rad_enc_plain(RAD_BF16) });
    MoeRig r;
    REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
    const RecOp* sg = find_op(b, "router_sigmoid_gemm_topk_scatter");
    REQUIRE(sg != nullptr);
    CHECK_EQ(pint(sg, "K"), 3072);
    CHECK_EQ(pint(sg, "n_expert"), 512);
    CHECK_EQ(pint(sg, "top_k"), 10);
    CHECK_EQ(param(sg, "M")->ihi, 64);

    g_moe = &r;
    auto dec = kit(b, { 1, 1, 1, 1 }, {});
    auto b64 = kit(b, {}, { 64 });
    auto mid = kit(b, {}, { 80 });
    auto big = kit(b, {}, { 256 });
    auto v = run_passes(b, moe_step, { dec.get(), b64.get(), mid.get(), big.get() });
    CHECK_PASSES(b, v);
    /* T=4 and T=64 (<=64): fused GEMM+sigmoid+scatter, no separate gemm_nt_f32 or scatter. */
    for (int idx : { 0, 1 }) {
        const auto got = issued_ops(b, *v[idx]);
        CHECK_EQ(count_issued(got, "router_sigmoid_gemm_topk_scatter"), 1);
        CHECK_EQ(count_issued(got, "gemm_nt_f32"), 0);
        CHECK_EQ(count_issued(got, "router_sigmoid_topk_scatter"), 0);
    }
    /* T=80 (65..102): split gemm_nt_f32 + router_sigmoid_topk_scatter. */
    const auto got_mid = issued_ops(b, *v[2]);
    CHECK_EQ(count_issued(got_mid, "router_sigmoid_gemm_topk_scatter"), 0);
    CHECK_EQ(count_issued(got_mid, "gemm_nt_f32"), 1);
    CHECK_EQ(count_issued(got_mid, "router_sigmoid_topk_scatter"), 1);
    /* T=256 (>102): split gemm_nt_f32 + router_sigmoid_topk + moe_scatter_inv. */
    const auto got_big = issued_ops(b, *v[3]);
    CHECK_EQ(count_issued(got_big, "router_sigmoid_gemm_topk_scatter"), 0);
    CHECK_EQ(count_issued(got_big, "gemm_nt_f32"), 1);
    CHECK_EQ(count_issued(got_big, "router_sigmoid_topk"), 1);
    CHECK_EQ(count_issued(got_big, "moe_scatter_inv"), 1);
}

TEST(mistrallarge5_moe_prefetch_reads_the_router_in_its_stored_type) {
    for (const uint32_t dtype : { RAD_BF16, RAD_F32 }) {
        RadBuilder b;
        nc_encs(b);
        b.encs.push_back({ "glm_router.weight", rad_enc_plain(dtype) });
        MoeRig r;
        REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
        const RadPrefetchNext& next = r.layers[0].moe.xp;
        const RecWeight* router = find_w(b, "blk.1.glm_router.weight");
        REQUIRE(router != nullptr);
        CHECK_EQ(router->d.dtype, dtype);
        CHECK_EQ(next.sigmoid, 1);
        CHECK_EQ(next.router_f32, dtype == RAD_F32 ? 1 : 0);
    }
}

/* NemoChonk's routed layer reaches the CPU tail's post: the layer's gather reads the sort's
 * inverse, so the post is handed that table to rewrite with `sorted` (RadCpuTail::inv). */
TEST(mistrallarge5_moe_posts_to_the_cpu_tail_with_the_sort_inverse) {
    RadBuilder b;
    nc_encs(b);
    b.encs.push_back({ "glm_router.weight", rad_enc_plain(RAD_BF16) });
    MoeRig r;
    REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
    g_moe = &r;
    g_fake_ct_posts.clear();
    g_fake_ct_on = 1;
    auto dec = kit(b, { 1, 1, 1, 1 }, {});
    auto v = run_passes(b, moe_step, { dec.get() });
    g_fake_ct_on = 0;
    CHECK_PASSES(b, v);
    REQUIRE(!g_fake_ct_posts.empty());
    const RadCpuTail& d = g_fake_ct_posts[0];
    CHECK_EQ(d.format, (int)RAD_CPU_TAIL_FMT_MXFP4_RELU2);
    CHECK_EQ((int)d.top_k, 10);
    CHECK_EQ((int)d.n_reg, 512);
    CHECK(d.inv != 0);
    CHECK_EQ(d.inv, r.w.moe.inv);
}

/* At two ranks the default split gives each rank whole experts of its own (expert-split=experts),
 * and the sort drops the other rank's slots. The post kernel would then refuse every pass, so the
 * layer does not post and keeps the routed GEMM it has with the tail off. */
TEST(mistrallarge5_moe_with_whole_experts_a_rank_does_not_post_to_the_cpu_tail) {
    for (int rank : { 0, 1 }) {
        RadBuilder b;
        nc_encs(b);
        b.encs.push_back({ "glm_router.weight", rad_enc_plain(RAD_BF16) });
        MoeRig r;
        REQUIRE_EQ(r.declare(&b, nc_geom(2, rank)), RAD_OK);
        g_moe = &r;
        g_fake_ct_posts.clear();
        g_fake_ct_on = 1;
        auto dec = kit(b, { 1, 1, 1, 1 }, {});
        auto v = run_passes(b, moe_step, { dec.get() }, rank, 2);
        g_fake_ct_on = 0;
        CHECK_PASSES(b, v);
        CHECK(g_fake_ct_posts.empty());
        CHECK_EQ(count_issued(issued_ops(b, *v[0]), "moe_gemm_q_relu2_fp8"), 1);
    }
}

/* A merge that cannot be issued fails the step: its post already took the CPU's rows out of the
 * grouped GEMMs. */
TEST(mistrallarge5_moe_fails_the_step_whose_cpu_tail_merge_is_refused) {
    RadBuilder b;
    nc_encs(b);
    b.encs.push_back({ "glm_router.weight", rad_enc_plain(RAD_BF16) });
    MoeRig r;
    REQUIRE_EQ(r.declare(&b, nc_geom()), RAD_OK);
    g_moe = &r;
    auto dec = kit(b, { 1, 1, 1, 1 }, {});
    for (int rc : { RAD_OK, RAD_E_DEVICE }) {
        g_fake_ct_posts.clear();
        g_fake_ct_on = g_fake_ct_takes = 1;
        g_fake_ct_merge = rc;
        auto v = run_passes(b, moe_step, { dec.get() });
        g_fake_ct_on = g_fake_ct_takes = 0;
        g_fake_ct_merge = RAD_OK;
        REQUIRE(!g_fake_ct_posts.empty());
        CHECK_EQ(v[0]->step_fail.empty(), rc == RAD_OK);
    }
}

TEST(mistrallarge5_iq8r_fuses_fc1_quant_fp8_and_up_relu2_at_decode_heights) {
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");

    auto setup_i8_encs = [&](RadBuilder& b, bool with_moe) {
        if (with_moe) nc_encs(b);
        for (const char* stem : { "ffn_latent_in.weight", "ffn_latent_out.weight",
                                  "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                                  "ffn_up.weight", "ffn_down.weight" })
            b.encs.push_back({ stem, i8h });
    };

    auto make_i8_geom = [&](int world = 2) {
        Geom g = nc_geom(world, 0, 256, false);
        g.i8_group = 128;
        return g;
    };

    /* MoE: fuses fc1 + lat_q into gemm_nt_q_quant_fp8 and shared up + act into
     * gemm_nt_q_relu2_had_i8g for T <= 64, falling back for T > 64. */
    {
        RadBuilder b;
        setup_i8_encs(b, true);
        MoeRig r;
        const Geom g = make_i8_geom(2);
        r.g = g;
        REQUIRE_EQ(NemoChonkMoe::expert_window(r.s, g.world, g.rank, &r.cfg), RAD_OK);
        REQUIRE_EQ(r.in.declare(&b, r.nm, g), RAD_OK);
        /* Mimic the arch plugin's rotated-int8 producer feeding shortcut and in. */
        r.in.shortcut.q8_fed = r.in.shortcut.q8_rot = true;
        r.in.shortcut.g8 = 128;
        r.in.shortcut.q8 = decl_b(&b, r.nm.f("shortcut.q8"), RAD_I8, { g.max_tok, g.n_embd });
        r.in.shortcut.s8 = decl_b(&b, r.nm.f("shortcut.s8"), RAD_F32, { g.max_tok, g.n_embd / 128 });
        r.in.in.q8_fed = r.in.in.q8_rot = true;
        r.in.in.g8 = 128;
        r.in.in.q8 = decl_b(&b, r.nm.f("ffn_in.q8"), RAD_I8, { g.max_tok, g.n_embd });
        r.in.in.s8 = decl_b(&b, r.nm.f("ffn_in.s8"), RAD_F32, { g.max_tok, g.n_embd / 128 });
        r.w.shortcut = r.in.shortcut;
        r.w.in = r.in.in;
        r.w.out = r.in.out;
        REQUIRE_EQ(NemoChonkMoe::declare_wire(&b, r.nm, g, r.s, r.cfg, &r.w), RAD_OK);
        r.layers.resize(1);
        REQUIRE_EQ(r.layers[0].declare(&b, r.nm, g, 1, r.s, r.cfg, r.w, "layers.5"), RAD_OK);

        const RecOp* fc1f = find_op(b, "gemm_nt_q_quant_fp8");
        const RecOp* upf  = find_op(b, "gemm_nt_q_relu2_had_i8g");
        REQUIRE(fc1f != nullptr && upf != nullptr);
        CHECK_EQ(param(fc1f, "M")->ihi, g.max_tok);
        CHECK_EQ(pint(fc1f, "N"), 768);
        CHECK_EQ(pint(fc1f, "K"), 3072);
        CHECK_EQ(pint(fc1f, "out_group"), 32);
        CHECK_EQ(pint(fc1f, "ue8m0"), 1);
        CHECK_EQ(param(upf, "M")->ihi, g.max_tok);
        CHECK_EQ(pint(upf, "N"), 2048);
        CHECK_EQ(pint(upf, "K"), 3072);
        CHECK_NEAR(pflt(upf, "limit"), 16.0, 0);
        CHECK_EQ(pint(upf, "round"), 0);

        g_moe = &r;
        auto dec = kit(b, { 1, 1, 1, 1 }, {});
        auto pre = kit(b, {}, { 128 });
        auto v = run_passes(b, moe_step, { dec.get(), pre.get() }, 0, 2);
        const auto got_dec = issued_ops(b, *v[0]);
        const auto got_pre = issued_ops(b, *v[1]);
        CHECK_EQ(count_issued(got_dec, "gemm_nt_q_quant_fp8"), 1);
        CHECK_EQ(count_issued(got_dec, "quant_act_fp8"), 0);
        CHECK_EQ(count_issued(got_dec, "gemm_nt_q_relu2_had_i8g"), 1);
        CHECK_EQ(count_issued(got_dec, "relu2_clamped_had_quant_i8g"), 0);
        CHECK_EQ(count_issued(got_pre, "gemm_nt_q_quant_fp8"), 1);
        CHECK_EQ(count_issued(got_pre, "quant_act_fp8"), 0);
        CHECK_EQ(count_issued(got_pre, "gemm_nt_q_relu2_had_i8g"), 1);
        CHECK_EQ(count_issued(got_pre, "relu2_clamped_had_quant_i8g"), 0);
    }

    /* Dense FFN: fuses up + act into gemm_nt_q_relu2_had_i8g for both decode and prefill (C2). */
    {
        RadBuilder b;
        setup_i8_encs(b, false);
        DenseRig r;
        const Geom g = make_i8_geom(2);
        r.g = g;
        REQUIRE_EQ(r.in.declare(&b, r.nm, g), RAD_OK);
        r.in.in.q8_fed = r.in.in.q8_rot = true;
        r.in.in.g8 = 128;
        r.in.in.q8 = decl_b(&b, r.nm.f("ffn_in.q8"), RAD_I8, { g.max_tok, g.n_embd });
        r.in.in.s8 = decl_b(&b, r.nm.f("ffn_in.s8"), RAD_F32, { g.max_tok, g.n_embd / 128 });
        r.w.in = r.in.in;
        r.w.out = r.in.out;
        REQUIRE_EQ(NemoChonkDense::declare_wire(&b, r.nm, g, r.s, &r.w), RAD_OK);
        REQUIRE_EQ(r.blk.declare(&b, r.nm, g, 1, r.s, r.w, "layers.1"), RAD_OK);

        const RecOp* upf = find_op(b, "gemm_nt_q_relu2_had_i8g");
        REQUIRE(upf != nullptr);
        CHECK_EQ(pint(upf, "N"), 6144);
        CHECK_EQ(pint(upf, "K"), 3072);

        g_dense = &r;
        auto dec = kit(b, { 1, 1, 1, 1 }, {});
        auto pre = kit(b, {}, { 128 });
        auto v = run_passes(b, dense_step, { dec.get(), pre.get() }, 0, 2);
        const auto got_dec = issued_ops(b, *v[0]);
        const auto got_pre = issued_ops(b, *v[1]);
        CHECK_EQ(count_issued(got_dec, "gemm_nt_q_relu2_had_i8g"), 1);
        CHECK_EQ(count_issued(got_dec, "relu2_clamped_had_quant_i8g"), 0);
        CHECK_EQ(count_issued(got_pre, "gemm_nt_q_relu2_had_i8g"), 1);
        CHECK_EQ(count_issued(got_pre, "relu2_clamped_had_quant_i8g"), 0);
    }
}

/* router_bias_logit ("sigmoid_logit") preserves router_fuse and declares both fused sigmoid
 * scatter ops with logit_bias=1. */
TEST(nemochonk_moe_sigmoid_logit_preserves_router_fuse) {
    RadBuilder b;
    nc_encs(b, kMx);
    b.encs.push_back({ "", rad_enc_plain(RAD_BF16) });
    MoeRig r;
    r.s.router_bias_logit = true;
    const Geom g = nc_geom(1, 0, 256, true);
    REQUIRE_EQ(r.declare(&b, g, 1, 0, true), RAD_OK);

    const RecOp* sig_sc = find_op(b, "router_sigmoid_topk_scatter");
    const RecOp* sig_gm = find_op(b, "router_sigmoid_gemm_topk_scatter");
    REQUIRE(sig_sc != nullptr && sig_gm != nullptr);
    CHECK_EQ(pint(sig_sc, "logit_bias"), 1);
    CHECK_EQ(pint(sig_gm, "logit_bias"), 1);

    g_moe = &r;
    auto dec = kit(b, { 1, 1, 1, 1 }, {});
    auto pre = kit(b, {}, { 128 });
    auto v = run_passes(b, moe_step, { dec.get(), pre.get() }, 0, 1);
    CHECK_PASSES(b, v);
    CHECK_EQ(count_issued(issued_ops(b, *v[0]), "router_sigmoid_gemm_topk_scatter"), 1);
}

/* Group-256 clamped relu^2 fusion resolves relu2_clamped_had_quant_i8g when available, and falls
 * back to relu2_clamped + had_quant_act_i8g without a mandatory miss when a backend refuses it. */
TEST(relu2_g256_fusion_and_fallback_without_mandatory_miss) {
    {
        RadBuilder b;
        Names nm;
        Geom g{};
        g.max_tok = 8;
        g.w_bf16 = false;
        rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 8, 256 });
        ActQ a{};
        a.x = decl_b(&b, nm.f("ff"), RAD_BF16, { 8, 256 });
        a.q8_fed = a.q8_rot = true;
        REQUIRE_EQ(a.declare_qs(&b, nm, g, "ff", 256, 0, true, false, RAD_I8_GROUP_WIDE), RAD_OK);

        GateQuant q;
        REQUIRE_EQ(q.declare(&b, g, gu, a, 256, "relu2", 0, false, false, 16.0), RAD_OK);
        const RecOp* fused = find_op(b, "relu2_clamped_had_quant_i8g");
        REQUIRE(fused != nullptr);
        CHECK(fused->resolved);
        CHECK(fused->optional);
        CHECK_EQ(pint(fused, "group"), 256);
        CHECK_EQ(join(op_names(b)), join({ "relu2_clamped_had_quant_i8g" }));
    }
    {
        RadBuilder b;
        b.refuse.insert("relu2_clamped_had_quant_i8g");
        Names nm;
        Geom g{};
        g.max_tok = 8;
        g.w_bf16 = false;
        rad_buf gu = decl_b(&b, nm.f("gu"), RAD_BF16, { 8, 256 });
        ActQ a{};
        a.x = decl_b(&b, nm.f("ff"), RAD_BF16, { 8, 256 });
        a.q8_fed = a.q8_rot = true;
        REQUIRE_EQ(a.declare_qs(&b, nm, g, "ff", 256, 0, true, false, RAD_I8_GROUP_WIDE), RAD_OK);

        GateQuant q;
        REQUIRE_EQ(q.declare(&b, g, gu, a, 256, "relu2", 0, false, false, 16.0), RAD_OK);
        const RecOp* fused = find_op(b, "relu2_clamped_had_quant_i8g");
        REQUIRE(fused != nullptr);
        CHECK(!fused->resolved);
        CHECK(fused->optional);
        CHECK_EQ(pint(fused, "group"), 256);
        CHECK_EQ(join(op_names(b)),
                 join({ "relu2_clamped_had_quant_i8g", "relu2_clamped", "had_quant_act_i8g" }));

        int mandatory_misses = 0;
        for (const RecOp& op : b.ops)
            if (!op.resolved && !op.optional) ++mandatory_misses;
        CHECK_EQ(mandatory_misses, 0);
    }
}

/* ---- trellis experts at more than one code width and expert width (rates_and_widths) ---- */

namespace {

/* IQR-V4's feed-forward form: a MAD trellis at `codes`, one f32 scale a row, rotated. */
RadEncoding trellis_enc(uint32_t codes) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", codes, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = 512;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* Nano's 512 experts, 4096 wide: the first eighth 1536 wide, scattered (every eighth expert), and
 * the rest whole. */
int64_t test_width(int64_t e) { return e % 8 == 3 ? 1536 : 4096; }

void trellis_encs(RadBuilder& b, int layers) {
    b.encs = { { "ffn_gate_up_exps", trellis_enc(RAD_U3) }, { "ffn_down_exps", trellis_enc(RAD_U3) } };
    for (int l = 1; l <= layers; ++l)
        for (int64_t e = 0; e < 512; ++e) {
            const std::string p = "blk." + std::to_string(l) + ".ffn_", n = std::to_string(e);
            b.shapes[p + "gate_up_exps." + n + ".weight"] = { test_width(e), 768 };
            b.shapes[p + "down_exps." + n + ".weight"] = { 768, test_width(e) };
        }
}

struct Windows { std::vector<int64_t> base, count; };
Windows even_windows(int64_t n, int world) {
    Windows w;
    for (int r = 0; r < world; ++r) { w.base.push_back(r * n / world); w.count.push_back(n / world); }
    return w;
}

}  /* namespace */

TEST(expert_order_deals_every_rate_in_even_runs_and_balances_traffic) {
    std::vector<int> rate(512);
    std::vector<float> share(512);
    for (int e = 0; e < 512; ++e) {
        rate[(size_t)e] = e % 32 == 5 ? 2 : e % 8 == 3 ? 1 : 0;    /* 432, 64, 16 */
        share[(size_t)e] = 1.0f / (float)(1 + (e * 37) % 512);
    }
    for (int world : { 2, 4 })
        for (const float* sh : { (const float*)share.data(), (const float*)nullptr }) {
            const Windows w = even_windows(512, world);
            std::vector<int32_t> o;
            REQUIRE(expert_order_by_rate(rate, sh, w.base, w.count, &o));
            std::vector<int> seen(512, 0);
            for (const int32_t e : o) { REQUIRE(e >= 0 && e < 512); ++seen[(size_t)e]; }
            CHECK(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
            std::vector<double> load((size_t)world, 0.0);
            for (int r = 0; r < world; ++r) {
                int runs = 0, len = 0;
                for (int64_t j = 0; j < w.count[(size_t)r]; ++j) {
                    const int32_t e = o[(size_t)(w.base[(size_t)r] + j)];
                    const bool cut = j == 0 || rate[(size_t)e] !=
                                     rate[(size_t)o[(size_t)(w.base[(size_t)r] + j - 1)]];
                    if (cut) { CHECK_EQ(len % 2, 0); len = 0; ++runs; }
                    ++len;
                    load[(size_t)r] += share[(size_t)e];
                }
                CHECK_EQ(len % 2, 0);
                CHECK_EQ(runs, 3);
            }
            const auto [lo, hi] = std::minmax_element(load.begin(), load.end());
            if (sh) CHECK(*hi - *lo < 0.25 * *hi);
        }
    /* Windows that do not tile the experts are refused. */
    std::vector<int32_t> o;
    CHECK(!expert_order_by_rate(rate, nullptr, { 0, 200 }, { 256, 256 }, &o));
    CHECK(!expert_order_by_rate(rate, nullptr, { 0, 256 }, { 256, 128 }, &o));
}

TEST(rate_groups_tell_trellis_experts_of_two_widths_apart) {
    RadBuilder b;
    trellis_encs(b, 1);
    Names nm{};
    std::vector<int> g;
    REQUIRE_EQ(MoeQ::rate_groups(&b, nm, 1, 512, &g), RAD_OK);
    for (int64_t e = 0; e < 512; ++e) CHECK_EQ(g[(size_t)e], test_width(e) == 1536 ? 1 : 0);
    /* All of one width: one group, whatever that width is. */
    for (auto& [n, sh] : b.shapes) sh[n.find("gate_up") != std::string::npos ? 0 : 1] = 4096;
    REQUIRE_EQ(MoeQ::rate_groups(&b, nm, 1, 512, &g), RAD_OK);
    CHECK(std::all_of(g.begin(), g.end(), [](int x) { return x == 0; }));
}

TEST(mistrallarge5_moe_serves_trellis_experts_at_two_widths_on_one_and_two_ranks) {
    for (const auto& [world, rank] : { std::pair<int, int>{ 1, 0 }, { 2, 0 }, { 2, 1 } }) {
        RadBuilder b;
        trellis_encs(b, 2);
        std::vector<int32_t> order;
        MoeRig r;
        r.cfg.expert_a8 = true;
        if (world > 1) {
            Names nm{};
            std::vector<int> rate;
            REQUIRE_EQ(MoeQ::rate_groups(&b, nm, 1, 512, &rate), RAD_OK);
            const Windows w = even_windows(512, world);
            REQUIRE(expert_order_by_rate(rate, nullptr, w.base, w.count, &order));
            r.cfg.expert_order = order.data();
        }
        REQUIRE_EQ(r.declare(&b, nc_geom(world, rank), 2), RAD_OK);
        const MoeQ& q = r.layers[0].moe;
        REQUIRE_EQ(q.cohorts.size(), (size_t)2);
        const int64_t ne = 512 / world, base = rank * ne;
        /* Two GEMM pairs a layer: 7/8 of the experts whole, 1/8 at 1536. */
        for (int l = 0; l < 2; ++l)
            for (int i = 0; i < 2; ++i) {
                const RecOp* up = nth_op(b, "moe_gemm_q", l * 4 + i);
                const RecOp* dn = nth_op(b, "moe_gemm_q", l * 4 + 2 + i);
                REQUIRE(up && dn);
                const int64_t W = pint(up, "N");
                CHECK(W == 4096 || W == 1536);
                CHECK_EQ(pint(up, "N_odd"), W);
                CHECK_EQ(pint(up, "K"), 768);
                CHECK_EQ(pint(dn, "N"), 768);
                CHECK_EQ(pint(dn, "K"), W);
                CHECK_EQ(pint(dn, "K_odd"), W);
                CHECK_EQ(pint(up, "n_expert"), W == 4096 ? ne * 7 / 8 : ne / 8);
                CHECK_EQ(pint(dn, "n_expert"), pint(up, "n_expert"));
            }
        /* Every declared expert has its own stored shape, and the router's rows, its correction and
         * the experts agree on one order. */
        int64_t held = 0;
        for (int64_t e = 0; e < 512; ++e) {
            const RecWeight* w = find_w(b, nm_exp(1, e));
            if (!w) continue;
            ++held;
            CHECK_EQ(w->d.shape[0], test_width(e));
        }
        CHECK_EQ(held, ne);
        int routed = 0;
        for (const RecWeight& w : b.weights) {
            if (w.row_order.empty()) continue;
            ++routed;
            REQUIRE_EQ(w.row_order.size(), (size_t)512);
            for (int64_t j = 0; j < ne; ++j)
                CHECK_EQ((long long)w.row_order[(size_t)(base + j)], q.gid(j));
        }
        CHECK_EQ(routed, 4);   /* the projection and the score bias, two layers */
        g_moe = &r;
        for (const auto& k : step_kits(b)) {
            auto v = run_passes(b, moe_step, { k.get() }, rank, world);
            CHECK_PASSES(b, v);
            /* The kernel takes an operand's width for its own, so the narrow cohort's activation is
             * a column view of the shared buffer: gate_up's output, down's codes and scales. */
            int seen = 0;
            for (const auto& c : v)
                for (const RecIssue& is : c->issues) {
                    const RecOp* op = b.op_of(is.op);
                    if (!op || op->op != "moe_gemm_q") continue;
                    const bool up = pint(op, "K") == 768;
                    const int64_t W = pint(op, up ? "N" : "K"), want = W == 1536 ? 1536 : 0;
                    REQUIRE(is.opd.size() >= 9);
                    CHECK_EQ(is.opd[8].cols, up ? want : 0);
                    CHECK_EQ(is.opd[0].cols, up ? 0 : want);
                    CHECK_EQ(is.opd[1].cols, up ? 0 : want / pint(op, "a_group"));
                    seen += want > 0;
                }
            CHECK(seen > 0);
        }
    }
}

TEST(mistrallarge5_moe_refuses_two_widths_on_two_ranks_without_an_order) {
    RadBuilder b;
    trellis_encs(b, 1);
    MoeRig r;
    r.cfg.expert_a8 = true;
    CHECK_EQ(r.declare(&b, nc_geom(2, 0)), RAD_E_UNSUPPORTED);
}

TEST(width_weights_parser_and_largest_remainder_split) {
    struct ScopedEnv {
        const char* key;
        bool had = false;
        std::string old;
        explicit ScopedEnv(const char* k) : key(k) {
            if (const char* v = std::getenv(key)) { had = true; old = v; }
        }
        ~ScopedEnv() {
            if (had) setenv(key, old.c_str(), 1);
            else unsetenv(key);
        }
        void set(const char* v) { setenv(key, v, 1); }
    };

    ScopedEnv env("RADIANCE_ML5_WIDTH_WEIGHTS");
    std::vector<double> w;

    /* Valid comma and colon weight lists. */
    env.set("1,2,1,1");
    CHECK(NemoChonkMoe::parse_width_weights(4, &w));
    REQUIRE_EQ(w.size(), (size_t)4);
    CHECK_EQ(w[1], 2.0);

    env.set("1.5:0.5:1.5:1.5");
    CHECK(NemoChonkMoe::parse_width_weights(4, &w));
    REQUIRE_EQ(w.size(), (size_t)4);
    CHECK_EQ(w[1], 0.5);

    /* Reject invalid counts, non-positive/non-finite/oversized values, bad/trailing separators. */
    const char* bad[] = {
        "1,2,3", "1,0,1,1", "1,-1,1,1", "1,nan,1,1", "1,inf,1,1",
        "1,1e7,1,1", "1;2;3;4", "1,2,3,4,", "1:2:3:4:", "1:2:",
    };
    for (const char* s : bad) {
        env.set(s);
        CHECK(!NemoChonkMoe::parse_width_weights(4, &w));
    }
    env.set("1");
    CHECK(!NemoChonkMoe::parse_width_weights(1, &w));

    /* Largest-remainder tile distribution invariants. */
    const int64_t unit = 512;
    const int world = 4;
    struct Case { int64_t expert_ff; const char* weights; };
    const Case cases[] = {
        { 4096, "1,0.5,1,1" },
        { 2560, "1,100,1,1" },
    };
    for (const Case& tc : cases) {
        env.set(tc.weights);
        NemoChonkFfnShape sh{};
        sh.expert_ff = tc.expert_ff;
        std::vector<int64_t> lo((size_t)world), hi((size_t)world);
        for (int r = 0; r < world; ++r) {
            Geom g = nc_geom(world, r);
            NemoChonkMoe::Config c{};
            c.width_split = true;
            MoeQ::Config mc{};
            CHECK_EQ(NemoChonkMoe::configure_width_split(g, sh, unit, &c, &mc), RAD_OK);
            CHECK_EQ(c.ff_lo[0], c.ff_lo[1]);
            CHECK_EQ(c.ff_hi[0], c.ff_hi[1]);
            CHECK_EQ(mc.ff_lo[0], c.ff_lo[0]);
            CHECK_EQ(mc.ff_hi[0], c.ff_hi[0]);
            CHECK_EQ(mc.ff_lo[1], c.ff_lo[1]);
            CHECK_EQ(mc.ff_hi[1], c.ff_hi[1]);
            const int64_t width = c.ff_hi[0] - c.ff_lo[0];
            CHECK(width >= unit);
            CHECK_EQ(width % unit, (int64_t)0);
            lo[(size_t)r] = c.ff_lo[0];
            hi[(size_t)r] = c.ff_hi[0];

            /* Determinism: second call produces the same slice. */
            NemoChonkMoe::Config c2{};
            c2.width_split = true;
            CHECK_EQ(NemoChonkMoe::configure_width_split(g, sh, unit, &c2), RAD_OK);
            CHECK_EQ(c2.ff_lo[0], c.ff_lo[0]);
            CHECK_EQ(c2.ff_hi[0], c.ff_hi[0]);
        }
        CHECK_EQ(lo[0], (int64_t)0);
        int64_t tiles = 0;
        for (int r = 0; r < world; ++r) {
            if (r > 0) CHECK_EQ(lo[(size_t)r], hi[(size_t)r - 1]);
            tiles += (hi[(size_t)r] - lo[(size_t)r]) / unit;
        }
        CHECK_EQ(hi[(size_t)world - 1], tc.expert_ff);
        CHECK_EQ(tiles, tc.expert_ff / unit);
    }
}

RAD_TEST_MAIN()
