/* rad_block_wide_resid.h -- NemoChonk's wide ("shortcut") residual: three copies of the hidden
 * state in one packed row, read through learned per-stream gains and written back with retention
 * (nemochonk-ref spec/skeleton.md §3; vLLM's mistral_large5 wide_residual.py is the reference).
 *
 *   state    S = [S_0 | S_1 | S_2]               [T, 3 n], stream k at columns [k n, (k+1) n),
 *                                                bf16 (the release sets no residual_in_fp32)
 *   enter    S_k = e                             the embedding copied into every stream (hc_enter)
 *   read     x = RMSNorm(sum_k sigmoid(r_k) S_k; g)        wres_read, then the port's norm
 *   write    S_k = (1 - m sigmoid(-rho_k)) S_k + 2 sigmoid(w_k) U      wres_write, in place
 *   readout  h = RMSNorm(sum_k sigmoid(r_out,k) S_k; norm)  the final read port and norm
 *
 * The read gains are independent sigmoids (not a softmax, not normalised). Every coefficient is a
 * constant of the layer, so the ops take the logits as weights and compute the gains themselves
 * (libref/ref_wres.cpp holds the rounding rules). m is `max_forget` (0.1); U is the branch output,
 * the same for every stream.
 *
 * A port's norm is a separate op over the read's bf16 output, as in the reference (the read rounds
 * once, then the norm reads it); NormQuant also writes the codes the next linear reads when the
 * trunk is quantised. Every rank holds the whole stream and runs the ports redundantly: the branch
 * outputs a port writes are already summed over the ranks by the block that made them, so the
 * streams stay identical across ranks with no collective here.
 *
 * Who reads where (skeleton.md §3.5): a mixer reads through `attention_connection.reader` and
 * `attention_norm` and writes through `attention_connection.writer`; a dense FFN or the shortcut
 * MoE's shared expert reads through `ffn_connection.reader` and `ffn_norm` after the mixer's write;
 * the shortcut MoE's routed arm reads the BLOCK INPUT (before the mixer writes) through
 * `shortcut_moe_reader` and `shortcut_moe_pre_norm`, which has no write port of its own: the
 * routed and shared outputs are summed (in bf16) and written once through `ffn_connection.writer`
 * (wres_write's optional `u2`).
 *
 * Rounding against the reference's torch path: the norm here is Radiance's `rmsnorm` (one rounding
 * of x * rsqrt * g) where torch's RMSNorm rounds x * rsqrt to bf16 before the gain; a one-ulp class
 * difference. The ops follow the torch path elsewhere (ref_wres.cpp). */
#ifndef RAD_NEMOCHONK_WIDE_RESID_H
#define RAD_NEMOCHONK_WIDE_RESID_H

#include <arch/rad_linear.h>
#include <arch/rad_block_hc.h>

#include <cmath>

namespace rad {
namespace arch {

struct WideResid {
    struct Config {
        int64_t streams    = 3;     /* residual.wide_residual.num_residuals */
        double  max_forget = 0.1;   /* residual.wide_residual.retention.max_forget */
    };
    static bool config_ok(const Config& c) {
        return c.streams >= 1 && c.streams <= 8 && std::isfinite(c.max_forget) &&
               c.max_forget >= 0.0 && c.max_forget <= 1.0;
    }
};

/* The stream's first value: `streams` copies of the embedding (hc_enter). */
struct WideEnter {
    rad_op op = 0;
    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, rad_buf e, rad_buf S) {
        if (!WideResid::config_ok(c) || !e || !S) return RAD_E_INVAL;
        /* hc_enter takes hc > 1; one stream is a plain copy. */
        if (c.streams == 1) {
            op = cast_op(b, g.max_tok, g.n_embd, "bf16", "bf16", e, S);
        } else {
            op = rw(b, RAD_OP(b, "hc_enter",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_INT("hc", c.streams), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { e }, { S });
        }
        return op ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, rad_buf e, rad_buf S, int64_t T) const {
        RAD_ISSUE_N(c, op, T, brows(e, T), brows(S, T));
    }
    void step_slice(RadCtx* c, rad_buf e, int64_t r0, int64_t rows, int64_t n, rad_buf S) const {
        RAD_ISSUE_N(c, op, rows, brow_slice(e, r0, rows, n), brows(S, rows));
    }
};

/* One read port and its RMSNorm: `x` (an ActQ, so the next linear's codes are written too) from
 * the streams. `rd` is the read's bf16 output, a scratch every port may share: each port's norm
 * consumes it before the next port writes it. */
struct WideRead {
    struct Src {
        const char* logit = nullptr;   /* checkpoint: `...reader.read_logit` [streams] */
        const char* gain  = nullptr;   /* checkpoint: the port's RMSNorm weight [n] */
    };
    WideResid::Config cfg{};
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0, op_fused = 0;
    const HcProject* cvec_proj = nullptr;
    NormQuant  norm{};
    ActQ       out_act{};
    rad_buf    S = 0, rd = 0;

    /* `name` is the declared stem ("blk.3.attn_read"); the logit is declared `<name>.logit` and
     * the gain `<name>_norm.weight`. Weights can be declared alone (`declare_weights`) so a
     * WideJunction may fuse this port with the preceding write, or together with its ops via
     * `declare`. */
    int declare_weights(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                        int layer, const char* name, const Src& src, rad_buf streams,
                        rad_buf scratch, const ActQ& out) {
        cfg = c;
        S = streams;
        rd = scratch;
        out_act = out;
        op_read = op_fused = 0;
        const bool i8_only = out.q8_fed && out.q8_rot && out.cq() && out.cs() &&
                             (out.cg() == 128 || out.cg() == 256) && (g.n_embd % out.cg()) == 0 &&
                             (rad_op_declared(b, "wres_read_had_quant_i8g") ||
                              rad_op_declared(b, "ar_wres_write_read_had_quant_i8g"));
        if (!WideResid::config_ok(c) || !name || !src.logit || !src.gain || !S || !rd ||
            (!out.x && !i8_only))
            return RAD_E_INVAL;
        const char* ln = nm.f("%s.logit", name);
        const char* gn = nm.f("%s_norm.weight", name);
        RAD_ARCH_TRY(map_copy(b, ln, src.logit));
        RAD_ARCH_TRY(map_copy(b, gn, src.gain));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_layer(layer));
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_layer(layer));
        return logit && gain ? RAD_OK : RAD_E_INVAL;
    }
    bool i8g_fusable(const Geom& g) const {
        return out_act.q8_fed && out_act.q8_rot && out_act.cq() && out_act.cs() &&
               (out_act.cg() == 128 || out_act.cg() == 256) &&
               (g.n_embd % out_act.cg()) == 0;
    }
    int declare_ops(RadBuilder* b, const Geom& g) {
        op_read = op_fused = 0;
        const bool steered = cvec_proj && cvec_proj->steered();
        if (!steered && out_act.q8_fed && out_act.q8_rot && out_act.cq() && out_act.cs() &&
            (out_act.cg() == 128 || out_act.cg() == 256) && (g.n_embd % out_act.cg()) == 0 &&
            rad_op_declared(b, "wres_read_had_quant_i8g")) {
            op_fused = rw(b, RAD_OP_OPT(b, "wres_read_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                   RAD_INT("streams", cfg.streams),
                                                   RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                                   RAD_INT("group", out_act.cg()),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(logit, gain)),
                          { S }, { out_act.cq(), out_act.cs(), out_act.x });
            if (op_fused) return RAD_OK;
        }
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", cfg.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        if (!op_read) return RAD_E_INVAL;
        return norm.declare(b, g, gain, rd, out_act, g.n_embd);
    }
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf streams, rad_buf scratch,
                const ActQ& out) {
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, layer, name, src, streams, scratch, out));
        return declare_ops(b, g);
    }
    void step(RadCtx* c, int64_t T, const RadBatch* batch = nullptr) const {
        if (op_fused) {
            RAD_ISSUE_N(c, op_fused, T, brows(S, T), RAD_W(logit), RAD_W(gain),
                        brows(out_act.cq(), T), brows(out_act.cs(), T),
                        out_act.x ? brows(out_act.x, T) : RAD_NONE);
            return;
        }
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        if (cvec_proj && cvec_proj->steered()) cvec_proj->step(c, batch, 0, T);
        norm.step(c, T);
    }
};

/* Check whether two WideRead ports over the same wide-residual state can fuse into
 * `wres_read_had_quant_i8g_dual`. */
inline bool wide_read_dual_can_fuse(RadBuilder* b, const Geom& g, const WideResid::Config& c,
                                    const ActQ& a0, const ActQ& a1) {
    return WideResid::config_ok(c) && a0.q8_fed && a0.q8_rot && a0.cq() && a0.cs() &&
           (a0.cg() == 128 || a0.cg() == 256) && a1.q8_fed && a1.q8_rot && a1.cq() && a1.cs() &&
           a1.cg() == a0.cg() && (g.n_embd % a0.cg()) == 0 &&
           rad_op_declared(b, "wres_read_had_quant_i8g_dual") != 0;
}

/* One write port with retention: S_k = gamma_k S_k + beta_k U, U = u (+ u2).
 * When `reduce` is true and two-rank exact `ar_wres_write` is available, fuses the branch
 * all-reduce (and optional local bf16 u + u2) into the wide-residual write in one launch. */
struct WideWrite {
    struct Src {
        const char* write_logit     = nullptr;   /* `...writer.write_logit` [streams] */
        const char* retention_logit = nullptr;   /* `...writer.discount.retention_logit` */
    };
    WideResid::Config cfg{};
    rad_weight wl = 0, rl = 0;
    rad_op     op = 0, op_add = 0, op_ar = 0, op_sp = 0;
    rad_buf    S = 0, u = 0, u2 = 0;
    int64_t    n_embd = 0;
    bool       reduce = false;
    bool       fused_ar = false;
    bool       u2_replicated = false;

    static bool can_fuse_ar(RadBuilder* b, const Geom& g, const WideResid::Config& c) {
        if (g.world == 2)
            return g.wire_exact && (g.n_embd & 7) == 0 && c.streams >= 1 && c.streams <= 8 &&
                   rad_op_declared(b, "ar_wres_write") != 0;
        if (g.world == 4)
            return g.wire_exact && (g.n_embd & 63) == 0 && c.streams >= 1 && c.streams <= 8 &&
                   rad_op_declared(b, "ar_wres_write") != 0;
        return false;
    }

    /* `u2` 0 for a plain branch; the shortcut MoE passes its shared expert's output there.
     * When `u2_rep` is true, `u2` is already replicated across ranks and is added locally after
     * reducing `u`.
     * Weights can be declared alone (`declare_weights`) so a WideJunction may fuse this write
     * with the following read port(s), or together with its op via `declare`. */
    int declare_weights(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                        int layer, const char* name, const Src& src, rad_buf branch,
                        rad_buf branch2, rad_buf streams, bool red = false, bool u2_rep = false) {
        (void)g;
        cfg = c;
        S = streams;
        u = branch;
        u2 = branch2;
        reduce = red;
        u2_replicated = u2_rep && (branch2 != 0);
        op = 0;
        fused_ar = false;
        if (!WideResid::config_ok(c) || !name || !src.write_logit || !src.retention_logit || !S ||
            !u || u == S || u2 == S)
            return RAD_E_INVAL;
        const char* wn = nm.f("%s.write_logit", name);
        const char* rn = nm.f("%s.retention_logit", name);
        RAD_ARCH_TRY(map_copy(b, wn, src.write_logit));
        RAD_ARCH_TRY(map_copy(b, rn, src.retention_logit));
        wl = decl_w(b, wn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        rl = decl_w(b, rn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        return wl && rl ? RAD_OK : RAD_E_INVAL;
    }
    int declare_ops(RadBuilder* b, const Geom& g) {
        n_embd = g.n_embd;
        op = 0;
        op_add = 0;
        op_ar = 0;
        fused_ar = false;
        const rad_weight ws[] = { wl, rl };
        if (reduce) {
            if (!can_fuse_ar(b, g, cfg)) return RAD_E_UNSUPPORTED;
            RadParam ps[7];
            int np = 0;
            ps[np++] = RAD_RANGE("M", 1, g.max_tok);
            ps[np++] = RAD_INT("n", g.n_embd);
            ps[np++] = RAD_INT("streams", cfg.streams);
            ps[np++] = RAD_F64("max_forget", cfg.max_forget);
            ps[np++] = RAD_INT("world_size", g.world);
            ps[np++] = RAD_STR("dtype", "bf16");
            if (u2_replicated) ps[np++] = RAD_INT("u2_rep", 1);
            op = rad_decl_op_optional(b, "ar_wres_write", ps, np, ws, 2);
            if (op) {
                fused_ar = true;
            } else {
                if (u2 && !u2_replicated) {
                    op_add = rw(b, RAD_OP(b, "add",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                     RAD_INT("n", g.n_embd),
                                                     RAD_STR("dtype", "bf16")),
                                          RAD_NOWEIGHTS),
                                { u, u2 }, { u });
                    if (!op_add) return RAD_E_INVAL;
                }
                op_ar = decl_all_reduce(b, g, u);
                if (!op_ar) return RAD_E_INVAL;
                const RadParam wps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_INT("streams", cfg.streams),
                                         RAD_F64("max_forget", cfg.max_forget),
                                         RAD_STR("dtype", "bf16") };
                op = rad_decl_op(b, "wres_write", wps, (int)(sizeof wps / sizeof wps[0]), ws, 2);
            }
        } else {
            const RadParam ps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                    RAD_INT("streams", cfg.streams),
                                    RAD_F64("max_forget", cfg.max_forget),
                                    RAD_STR("dtype", "bf16") };
            op = rad_decl_op(b, "wres_write", ps, (int)(sizeof ps / sizeof ps[0]), ws, 2);
        }
        if (u2 && (!op_ar || u2_replicated)) op = rw(b, op, { u, u2, S }, { S });
        else                                 op = rw(b, op, { u, S }, { S });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf branch, rad_buf branch2,
                rad_buf streams, bool red = false, bool u2_rep = false) {
        RAD_ARCH_TRY(declare_weights(b, nm, g, c, layer, name, src, branch, branch2, streams, red,
                                     u2_rep));
        return declare_ops(b, g);
    }
    void step(RadCtx* c, int64_t T) const {
        if (op_add) RAD_ISSUE_N(c, op_add, T, brows(u, T), brows(u2, T), brows(u, T));
        if (op_ar)  RAD_ISSUE_N(c, op_ar, T * n_embd, brows(u, T), RAD_NONE);
        RAD_ISSUE_N(c, op, T, brows(u, T), (u2 && (!op_ar || u2_replicated)) ? brows(u2, T) : RAD_NONE,
                    RAD_W(wl), RAD_W(rl), brows(S, T));
    }
    int declare_sp_write(RadBuilder* b, const Geom& g, rad_buf sp_u, rad_buf u2_buf) {
        if (u2_buf && !u2_replicated) return RAD_E_INVAL;
        n_embd = g.n_embd;
        const rad_weight ws[] = { wl, rl };
        const RadParam ps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_INT("streams", cfg.streams),
                                RAD_F64("max_forget", cfg.max_forget),
                                RAD_STR("dtype", "bf16") };
        op_sp = rad_decl_op(b, "wres_write", ps, (int)(sizeof ps / sizeof ps[0]), ws, 2);
        if (!op_sp) return RAD_E_INVAL;
        if (u2_buf) op_sp = rw(b, op_sp, { sp_u, u2_buf, S }, { S });
        else        op_sp = rw(b, op_sp, { sp_u, S }, { S });
        return op_sp ? RAD_OK : RAD_E_INVAL;
    }
    void step_sp(RadCtx* c, rad_buf sp_u, int64_t rank, int64_t sp) const {
        RAD_ISSUE_N(c, op_sp, sp, brows(sp_u, sp),
                    u2 ? brow_slice(u2, rank * sp, sp, n_embd) : RAD_NONE,
                    RAD_W(wl), RAD_W(rl), brows(S, sp));
    }
};

/* A wide-residual junction: the write closing one sublayer (or null at block 0's entry) and the
 * 1 or 2 read ports opening the next. When `wr` reduces over two ranks on the exact wire and the
 * read port(s) produce rotated int8 activations (group 128 or 256), fuses the all-reduce, write
 * and 1- or 2-port read + RMSNorm + FWHT128 + quantisation into one `ar_wres_write_read_had_quant_i8g`
 * launch with zero HBM re-read of S. Otherwise emits `wr` followed by `wres_read_had_quant_i8g_dual`
 * (when two fusable ports) or the individual read ops. */
struct WideJunction {
    const WideWrite* w = nullptr;
    const WideRead*  r[2] = {};
    rad_op           op_arw = 0;
    rad_op           op_local_wr = 0;
    rad_op           op_dual = 0;
    rad_op           op_sp_read = 0;
    rad_op           op_sp_dual = 0;
    rad_op           op_sp_wr = 0;

    static bool can_fuse_ar_i8g(RadBuilder* b, const Geom& g, const WideResid::Config& c,
                                const WideWrite* wr, const WideRead* rd0, const WideRead* rd1) {
        if (!wr || !wr->reduce || !rd0) return false;
        if (wr->u2_replicated && g.world != 4) return false;
        if (wr->S != rd0->S || (rd1 && rd1->S != rd0->S)) return false;
        if ((g.world != 2 && g.world != 4) || !g.wire_exact || !WideResid::config_ok(c)) return false;
        if (!rd0->i8g_fusable(g)) return false;
        if (rd1 && (!rd1->i8g_fusable(g) || rd1->out_act.cg() != rd0->out_act.cg())) return false;
        return rad_op_declared(b, "ar_wres_write_read_had_quant_i8g") != 0;
    }

    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, WideWrite* wr,
                WideRead* rd0, WideRead* rd1, bool overlap = false) {
        w = wr;
        r[0] = rd0;
        r[1] = rd1;
        op_arw = 0;
        op_dual = 0;
        if (!rd0) return RAD_E_INVAL;
        const bool any_cvec = (rd0->cvec_proj && rd0->cvec_proj->steered()) ||
                              (rd1 && rd1->cvec_proj && rd1->cvec_proj->steered());
        if (!any_cvec && can_fuse_ar_i8g(b, g, c, wr, rd0, rd1)) {
            RadParam ps[11];
            int np = 0;
            ps[np++] = RAD_RANGE("M", 1, g.max_tok);
            ps[np++] = RAD_INT("n", g.n_embd);
            ps[np++] = RAD_INT("streams", c.streams);
            ps[np++] = RAD_F64("max_forget", c.max_forget);
            ps[np++] = RAD_F64("eps", g.eps);
            ps[np++] = RAD_F64("wadd", g.wadd);
            ps[np++] = RAD_INT("group", rd0->out_act.cg());
            ps[np++] = RAD_INT("world_size", g.world);
            ps[np++] = RAD_STR("dtype", "bf16");
            if (overlap) ps[np++] = RAD_INT("overlap", 1);
            if (wr->u2_replicated) ps[np++] = RAD_INT("u2_rep", 1);
            rad_weight ws[6];
            int nw = 0;
            ws[nw++] = wr->wl;
            ws[nw++] = wr->rl;
            ws[nw++] = rd0->logit;
            ws[nw++] = rd0->gain;
            if (rd1) {
                ws[nw++] = rd1->logit;
                ws[nw++] = rd1->gain;
            }
            op_arw = rad_decl_op_optional(b, "ar_wres_write_read_had_quant_i8g",
                                          ps, np, ws, nw);
            if (op_arw) {
                rad_buf ins[3];
                int nin = 0;
                ins[nin++] = wr->u;
                if (wr->u2) ins[nin++] = wr->u2;
                ins[nin++] = rd0->S;
                rad_buf outs[7];
                int nout = 0;
                outs[nout++] = rd0->S;
                outs[nout++] = rd0->out_act.cq();
                outs[nout++] = rd0->out_act.cs();
                if (rd0->out_act.x) outs[nout++] = rd0->out_act.x;
                if (rd1) {
                    outs[nout++] = rd1->out_act.cq();
                    outs[nout++] = rd1->out_act.cs();
                    if (rd1->out_act.x) outs[nout++] = rd1->out_act.x;
                }
                rad_op_reads(b, op_arw, ins, nin);
                rad_op_writes(b, op_arw, outs, nout);
                return RAD_OK;
            }
        }
        if (wr) RAD_ARCH_TRY(wr->declare_ops(b, g));
        if (!any_cvec && rd1 && wide_read_dual_can_fuse(b, g, c, rd0->out_act, rd1->out_act)) {
            op_dual = rw(b, RAD_OP_OPT(b, "wres_read_had_quant_i8g_dual",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                  RAD_INT("streams", c.streams),
                                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                                  RAD_INT("group", rd0->out_act.cg()),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(rd0->logit, rd0->gain, rd1->logit, rd1->gain)),
                         { rd0->S },
                         { rd0->out_act.cq(), rd0->out_act.cs(), rd0->out_act.x,
                           rd1->out_act.cq(), rd1->out_act.cs(), rd1->out_act.x });
            if (op_dual) return RAD_OK;
        }
        RAD_ARCH_TRY(rd0->declare_ops(b, g));
        if (rd1) RAD_ARCH_TRY(rd1->declare_ops(b, g));
        return RAD_OK;
    }

    void step(RadCtx* c, int64_t T, const RadBatch* batch = nullptr) const {
        if (op_arw) {
            RAD_ISSUE_N(c, op_arw, T,
                        brows(w->u, T), w->u2 ? brows(w->u2, T) : RAD_NONE,
                        RAD_W(w->wl), RAD_W(w->rl), brows(r[0]->S, T),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                        brows(r[0]->out_act.cq(), T), brows(r[0]->out_act.cs(), T),
                        r[0]->out_act.x ? brows(r[0]->out_act.x, T) : RAD_NONE,
                        r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                        r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                        r[1] ? brows(r[1]->out_act.cq(), T) : RAD_NONE,
                        r[1] ? brows(r[1]->out_act.cs(), T) : RAD_NONE,
                        (r[1] && r[1]->out_act.x) ? brows(r[1]->out_act.x, T) : RAD_NONE);
            return;
        }
        if (w) w->step(c, T);
        if (op_dual) {
            RAD_ISSUE_N(c, op_dual, T, brows(r[0]->S, T),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                        RAD_W(r[1]->logit), RAD_W(r[1]->gain),
                        brows(r[0]->out_act.cq(), T), brows(r[0]->out_act.cs(), T),
                        r[0]->out_act.x ? brows(r[0]->out_act.x, T) : RAD_NONE,
                        brows(r[1]->out_act.cq(), T), brows(r[1]->out_act.cs(), T),
                        r[1]->out_act.x ? brows(r[1]->out_act.x, T) : RAD_NONE);
            return;
        }
        if (r[0]) r[0]->step(c, T, batch);
        if (r[1]) r[1]->step(c, T, batch);
    }

    int declare_local_wr(RadBuilder* b, const Geom& g, const WideResid::Config& c,
                         int64_t max_m = 32) {
        op_local_wr = 0;
        if (!op_arw || !w || !r[0] || !w->u2_replicated ||
            !rad_op_declared(b, "wres_write_read_had_quant_i8g"))
            return RAD_OK;
        const int64_t hi = std::min<int64_t>(g.max_tok, max_m);
        RadParam ps[8];
        int np = 0;
        ps[np++] = RAD_RANGE("M", 1, hi);
        ps[np++] = RAD_INT("n", g.n_embd);
        ps[np++] = RAD_INT("streams", c.streams);
        ps[np++] = RAD_F64("max_forget", c.max_forget);
        ps[np++] = RAD_F64("eps", g.eps);
        ps[np++] = RAD_F64("wadd", g.wadd);
        ps[np++] = RAD_INT("group", r[0]->out_act.cg());
        ps[np++] = RAD_STR("dtype", "bf16");
        rad_weight ws[6];
        int nw = 0;
        ws[nw++] = w->wl;
        ws[nw++] = w->rl;
        ws[nw++] = r[0]->logit;
        ws[nw++] = r[0]->gain;
        if (r[1]) {
            ws[nw++] = r[1]->logit;
            ws[nw++] = r[1]->gain;
        }
        op_local_wr = rad_decl_op_optional(b, "wres_write_read_had_quant_i8g", ps, np, ws, nw);
        if (op_local_wr) {
            rad_buf ins[3];
            int nin = 0;
            ins[nin++] = w->u;
            if (w->u2) ins[nin++] = w->u2;
            ins[nin++] = r[0]->S;
            rad_buf outs[7];
            int nout = 0;
            outs[nout++] = r[0]->S;
            outs[nout++] = r[0]->out_act.cq();
            outs[nout++] = r[0]->out_act.cs();
            if (r[0]->out_act.x) outs[nout++] = r[0]->out_act.x;
            if (r[1]) {
                outs[nout++] = r[1]->out_act.cq();
                outs[nout++] = r[1]->out_act.cs();
                if (r[1]->out_act.x) outs[nout++] = r[1]->out_act.x;
            }
            rad_op_reads(b, op_local_wr, ins, nin);
            rad_op_writes(b, op_local_wr, outs, nout);
        }
        return RAD_OK;
    }

    void step_local_wr(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_local_wr, T,
                    brows(w->u, T), w->u2 ? brows(w->u2, T) : RAD_NONE,
                    RAD_W(w->wl), RAD_W(w->rl), brows(r[0]->S, T),
                    RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                    brows(r[0]->out_act.cq(), T), brows(r[0]->out_act.cs(), T),
                    r[0]->out_act.x ? brows(r[0]->out_act.x, T) : RAD_NONE,
                    r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                    r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                    r[1] ? brows(r[1]->out_act.cq(), T) : RAD_NONE,
                    r[1] ? brows(r[1]->out_act.cs(), T) : RAD_NONE,
                    (r[1] && r[1]->out_act.x) ? brows(r[1]->out_act.x, T) : RAD_NONE);
    }

    int declare_sp_ops(RadBuilder* b, const Geom& g, const WideResid::Config& c, WideWrite* wr,
                       rad_buf sp_u, const ActQ& sp_a0, const ActQ& sp_a1) {
        op_sp_read = op_sp_dual = op_sp_wr = 0;
        if (!r[0]) return RAD_E_INVAL;
        auto sp_i8g_ok = [&](const ActQ& a) {
            return a.q8_fed && a.q8_rot && a.cq() && a.cs() &&
                   (a.cg() == 128 || a.cg() == 256) && (g.n_embd % a.cg()) == 0;
        };
        if (wr && (!wr->u2 || wr->u2_replicated) && sp_i8g_ok(sp_a0) &&
            (!r[1] || (sp_i8g_ok(sp_a1) && sp_a1.cg() == sp_a0.cg())) &&
            rad_op_declared(b, "wres_write_read_had_quant_i8g")) {
            wr->n_embd = g.n_embd;
            RadParam ps[8];
            int np = 0;
            ps[np++] = RAD_RANGE("M", 1, g.max_tok);
            ps[np++] = RAD_INT("n", g.n_embd);
            ps[np++] = RAD_INT("streams", c.streams);
            ps[np++] = RAD_F64("max_forget", c.max_forget);
            ps[np++] = RAD_F64("eps", g.eps);
            ps[np++] = RAD_F64("wadd", g.wadd);
            ps[np++] = RAD_INT("group", sp_a0.cg());
            ps[np++] = RAD_STR("dtype", "bf16");
            rad_weight ws[6];
            int nw = 0;
            ws[nw++] = wr->wl;
            ws[nw++] = wr->rl;
            ws[nw++] = r[0]->logit;
            ws[nw++] = r[0]->gain;
            if (r[1]) {
                ws[nw++] = r[1]->logit;
                ws[nw++] = r[1]->gain;
            }
            op_sp_wr = rad_decl_op_optional(b, "wres_write_read_had_quant_i8g", ps, np, ws, nw);
            if (op_sp_wr) {
                rad_buf ins[3];
                int nin = 0;
                ins[nin++] = sp_u;
                if (wr->u2) ins[nin++] = wr->u2;
                ins[nin++] = r[0]->S;
                rad_buf outs[7];
                int nout = 0;
                outs[nout++] = r[0]->S;
                outs[nout++] = sp_a0.cq();
                outs[nout++] = sp_a0.cs();
                if (sp_a0.x) outs[nout++] = sp_a0.x;
                if (r[1]) {
                    outs[nout++] = sp_a1.cq();
                    outs[nout++] = sp_a1.cs();
                    if (sp_a1.x) outs[nout++] = sp_a1.x;
                }
                rad_op_reads(b, op_sp_wr, ins, nin);
                rad_op_writes(b, op_sp_wr, outs, nout);
                return RAD_OK;
            }
        }
        if (wr) RAD_ARCH_TRY(wr->declare_sp_write(b, g, sp_u, wr->u2));
        if (r[1]) {
            if (!sp_i8g_ok(sp_a0) || !sp_i8g_ok(sp_a1) || sp_a0.cg() != sp_a1.cg())
                return RAD_E_INVAL;
            op_sp_dual = rw(b, RAD_OP_OPT(b, "wres_read_had_quant_i8g_dual",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                     RAD_INT("n", g.n_embd),
                                                     RAD_INT("streams", c.streams),
                                                     RAD_F64("eps", g.eps),
                                                     RAD_F64("wadd", g.wadd),
                                                     RAD_INT("group", sp_a0.cg()),
                                                     RAD_STR("dtype", "bf16")),
                                          RAD_WEIGHTS(r[0]->logit, r[0]->gain,
                                                      r[1]->logit, r[1]->gain)),
                            { r[0]->S },
                            { sp_a0.cq(), sp_a0.cs(), sp_a0.x,
                              sp_a1.cq(), sp_a1.cs(), sp_a1.x });
            return op_sp_dual ? RAD_OK : RAD_E_UNSUPPORTED;
        }
        if (!sp_i8g_ok(sp_a0)) return RAD_E_INVAL;
        op_sp_read = rw(b, RAD_OP_OPT(b, "wres_read_had_quant_i8g",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                 RAD_INT("n", g.n_embd),
                                                 RAD_INT("streams", c.streams),
                                                 RAD_F64("eps", g.eps),
                                                 RAD_F64("wadd", g.wadd),
                                                 RAD_INT("group", sp_a0.cg()),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(r[0]->logit, r[0]->gain)),
                        { r[0]->S },
                        { sp_a0.cq(), sp_a0.cs(), sp_a0.x });
        return op_sp_read ? RAD_OK : RAD_E_UNSUPPORTED;
    }

    void step_sp_local(RadCtx* c, rad_buf sp_u, int64_t rank, int64_t sp,
                       const ActQ& sp_a0, const ActQ& sp_a1) const {
        if (op_sp_wr) {
            RAD_ISSUE_N(c, op_sp_wr, sp,
                        brows(sp_u, sp),
                        w->u2 ? brow_slice(w->u2, rank * sp, sp, w->n_embd ? w->n_embd : 0) : RAD_NONE,
                        RAD_W(w->wl), RAD_W(w->rl), brows(r[0]->S, sp),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                        brows(sp_a0.cq(), sp), brows(sp_a0.cs(), sp),
                        sp_a0.x ? brows(sp_a0.x, sp) : RAD_NONE,
                        r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                        r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                        r[1] ? brows(sp_a1.cq(), sp) : RAD_NONE,
                        r[1] ? brows(sp_a1.cs(), sp) : RAD_NONE,
                        (r[1] && sp_a1.x) ? brows(sp_a1.x, sp) : RAD_NONE);
            return;
        }
        if (w) w->step_sp(c, sp_u, rank, sp);
        if (op_sp_dual) {
            RAD_ISSUE_N(c, op_sp_dual, sp, brows(r[0]->S, sp),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                        RAD_W(r[1]->logit), RAD_W(r[1]->gain),
                        brows(sp_a0.cq(), sp), brows(sp_a0.cs(), sp),
                        sp_a0.x ? brows(sp_a0.x, sp) : RAD_NONE,
                        brows(sp_a1.cq(), sp), brows(sp_a1.cs(), sp),
                        sp_a1.x ? brows(sp_a1.x, sp) : RAD_NONE);
            return;
        }
        RAD_ISSUE_N(c, op_sp_read, sp, brows(r[0]->S, sp),
                    RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                    brows(sp_a0.cq(), sp), brows(sp_a0.cs(), sp),
                    sp_a0.x ? brows(sp_a0.x, sp) : RAD_NONE);
    }

    void step_sp_local_slice(RadCtx* c, rad_buf sp_u, int64_t r0, int64_t rows,
                             int64_t E, int64_t streams, const ActQ& sp_a0) const {
        const int64_t ng = E / sp_a0.cg();
        if (op_sp_wr) {
            RAD_ISSUE_N(c, op_sp_wr, rows,
                        brow_slice(sp_u, r0, rows, E),
                        RAD_NONE,
                        RAD_W(w->wl), RAD_W(w->rl),
                        brow_slice(r[0]->S, r0, rows, streams * E),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                        brow_slice(sp_a0.cq(), r0, rows, E),
                        brow_slice(sp_a0.cs(), r0, rows, ng),
                        sp_a0.x ? brow_slice(sp_a0.x, r0, rows, E) : RAD_NONE,
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE);
            return;
        }
        if (w) {
            RAD_ISSUE_N(c, w->op_sp, rows,
                        brow_slice(sp_u, r0, rows, E),
                        RAD_NONE,
                        RAD_W(w->wl), RAD_W(w->rl),
                        brow_slice(r[0]->S, r0, rows, streams * E));
        }
        RAD_ISSUE_N(c, op_sp_read, rows,
                    brow_slice(r[0]->S, r0, rows, streams * E),
                    RAD_W(r[0]->logit), RAD_W(r[0]->gain),
                    brow_slice(sp_a0.cq(), r0, rows, E),
                    brow_slice(sp_a0.cs(), r0, rows, ng),
                    sp_a0.x ? brow_slice(sp_a0.x, r0, rows, E) : RAD_NONE);
    }
};

/* The final read port and the model's norm, into the plain bf16 plane the head gathers from. */
struct WideReadout {
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0, op_norm = 0, op_norm_to = 0;
    rad_buf    S = 0, rd = 0, out = 0, out_to = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                const char* logit_src, const char* gain_src, rad_buf streams, rad_buf scratch,
                rad_buf hidden) {
        S = streams;
        rd = scratch;
        out = hidden;
        if (!WideResid::config_ok(c) || !logit_src || !gain_src || !S || !rd || !out)
            return RAD_E_INVAL;
        const char* ln = nm.f("output_read.logit");
        const char* gn = nm.f("output_norm.weight");
        RAD_ARCH_TRY(map_copy(b, ln, logit_src));
        RAD_ARCH_TRY(map_copy(b, gn, gain_src));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_model());
        if (!logit || !gain) return RAD_E_INVAL;
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", c.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        op_norm = rmsnorm_op(b, g.max_tok, g.n_embd, g.eps, gain, rd, out);
        return op_read && op_norm ? RAD_OK : RAD_E_INVAL;
    }
    int declare_to(RadBuilder* b, const Geom& g, rad_buf dst) {
        op_norm_to = rmsnorm_op(b, g.max_tok, g.n_embd, g.eps, gain, rd, dst);
        out_to = dst;
        return op_norm_to ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        RAD_ISSUE_N(c, op_norm, T, brows(rd, T), RAD_W(gain), brows(out, T));
    }
    void step_to(RadCtx* c, int64_t T, rad_buf dst) const {
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        if (!op_norm_to || dst != out_to) {
            RAD_ISSUE_N(c, op_norm, T, brows(rd, T), RAD_W(gain), brows(out, T));
            return;
        }
        RAD_ISSUE_N(c, op_norm_to, T, brows(rd, T), RAD_W(gain), brows(out_to, T));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_NEMOCHONK_WIDE_RESID_H */
