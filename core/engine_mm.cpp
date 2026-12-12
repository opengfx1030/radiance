/* engine_mm.cpp -- the encoder driver (spec §11).
 *
 * The scheduler holds back a request whose media its prefill reads is not encoded (an item inside
 * the prefix-cache hit it resumes past is never asked for; Scheduler::media_ready) and hands
 * its items here. They are encoded between steps, never inside one: a pass runs with no step in
 * flight, is read back, and the item is marked done, so admission finds its rows in host memory and
 * the batch builder copies them in with the chunk that reaches them. The step path never waits on
 * the tower.
 *
 * A pass holds whole segments: an image is one segment, a video one per temporal group, and the
 * encoder attends within a segment (the processor keeps each within a pass). Several items share a
 * pass when they fit. An audio clip is one segment of the audio encoder, whose passes are separate.
 *
 * Every rank runs the whole tower from its own copy of the patches: every rank embeds every token,
 * so this costs compute per card instead of a transfer between them.
 */
#include "engine_priv.h"

#include "mm/processor.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>

namespace rad {

int Engine::run_encodes() {
    std::vector<std::shared_ptr<mm::Item>> items;
    sched_.take_encodes(&items);
    if (items.empty()) return RAD_OK;
    const auto t0 = std::chrono::steady_clock::now();

    /* Diagnostic: RADIANCE_DEBUG_MM_DUMP=<dir> writes each item's patches (`.pix.bf16`, processor
     * output in merge-block order) and rows (`.bf16`) as raw bf16, named by content key, for
     * comparison against a reference encoder. */
    static const char* const dump_dir = std::getenv("RADIANCE_DEBUG_MM_DUMP");
    auto dump = [&](const mm::Item& it, const char* ext, const uint16_t* p, size_t n) {
        char path[512];
        std::snprintf(path, sizeof path, "%s/mm_%016llx%016llx_%dx%dx%d%s", dump_dir,
                      (unsigned long long)it.key_hi, (unsigned long long)it.key_lo, it.grid_t,
                      it.grid_h, it.grid_w, ext);
        if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(p, sizeof(uint16_t), n, f);
            std::fclose(f);
            RAD_INFO("encoder: wrote %s", path);
        }
    };

    Rank& r0 = *ranks_[0];
    const Program& prog = r0.program;

    /* Diagnostic: RADIANCE_DEBUG_MM_BUFFERS names encoder buffers (comma separated, with an
     * optional `:rows` cap) and each pass writes them, as raw bytes, to `<dump dir>/buf.<name>`.
     * The pass has finished and been read back, so the copy sees each buffer's last writer; the
     * tower's per-stage intermediates are tapped inside the pass instead (rad_block_sam.h). */
    struct DumpBuf { std::string name; int64_t rows; };
    std::vector<DumpBuf> dump_bufs;
    static const char* const dump_list = std::getenv("RADIANCE_DEBUG_MM_BUFFERS");
    if (dump_dir && *dump_dir && dump_list) {
        for (const char* s = dump_list; *s; ) {
            const char* e = s;
            while (*e && *e != ',') ++e;
            std::string want(s, (size_t)(e - s));
            s = *e ? e + 1 : e;
            int64_t rows = 0;
            if (const size_t colon = want.find(':'); colon != std::string::npos) {
                rows = std::strtoll(want.c_str() + colon + 1, nullptr, 10);
                want.resize(colon);
            }
            if (!want.empty()) dump_bufs.push_back({ want, rows });
        }
    }
    auto answers_to = [](const std::string& name, const std::string& want) {
        if (name.size() < want.size() ||
            name.compare(name.size() - want.size(), want.size(), want) != 0) return false;
        return name.size() == want.size() || name[name.size() - want.size() - 1] == '.';
    };
    /* What this pass encodes, for the counters: an item another pass already encoded is not. The
     * pass ends on every return, a failed one included, or the encoder would read busy forever. */
    int64_t n_items = 0, n_patches = 0;
    struct RunEnd {
        Scheduler& s; const int64_t& items; const int64_t& patches;
        std::chrono::steady_clock::time_point t0;
        ~RunEnd() {
            const double wall_s = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0).count();
            s.encodes_done(items, patches, wall_s);
        }
    } run_end{sched_, n_items, n_patches, t0};

    /* Pick the encoder of the first unencoded item and run at most one pass so concurrent decode
     * sequences are not stalled across a multi-item or multi-segment backlog. */
    mm::Item* first_unencoded = nullptr;
    for (auto& ip : items) {
        if (!ip->encoded) { first_unencoded = ip.get(); break; }
    }
    if (!first_unencoded) return RAD_OK;

    const bool audio = first_unencoded->kind == mm::Kind::Audio;
    const RadEncoderDecl& enc = audio ? prog.audio_encoder : prog.encoder;
    const std::string& enc_name = audio ? prog.audio_encoder_name : prog.encoder_name;
    if (enc.modalities == 0) {
        RAD_ERR("encoder: a %s item reached the encoder and this program declares no %s "
                "encoder", audio ? "audio" : "picture", audio ? "audio" : "image");
        return RAD_E_STATE;
    }
    const int64_t max_p = enc.max_patches;
    const int64_t n_embd = enc.n_embd;
    const bool one_grid = enc.one_grid != 0;
    /* While other sequences are running, cap each pass to one non-separator segment so decode
     * lanes step between segments instead of waiting behind a full max_patches batch. */
    const bool one_seg = sched_.has_running();

    std::vector<BatchBuilder::EncoderPart> parts;
    int64_t np = 0;
    int32_t seg_grid = 0;
    int non_sep_segs = 0;
    for (auto& ip : items) {
        mm::Item& it = *ip;
        if (it.cancelled.load(std::memory_order_acquire) ||
            it.encoded || (it.kind == mm::Kind::Audio) != audio) continue;
        if (it.seg_done == 0 && it.embd.empty()) {
            if (it.n_rows() < 0 || enc.n_embd <= 0 || enc.n_aux < 0 ||
                enc.n_aux > RAD_ENCODER_MAX_AUX ||
                it.n_rows() > INT64_MAX / enc.n_embd / (int64_t)sizeof(uint16_t) / (1 + enc.n_aux))
                return RAD_E_INVAL;
            const size_t elements = (size_t)(it.n_rows() * enc.n_embd);
            it.embd.assign(elements, 0);
            it.aux_embd.resize((size_t)enc.n_aux);
            for (auto& plane : it.aux_embd) plane.assign(elements, 0);
            if (dump_dir && *dump_dir) dump(it, ".pix.bf16", it.pixels.data(), it.pixels.size());
        }
        if (it.seg_done >= it.n_seg) {
            it.encoded = true;
            it.pixels.clear();
            it.pixels.shrink_to_fit();
            ++n_items;
            continue;
        }
        const int32_t first = it.seg_done;
        int32_t seg = first;
        for (; seg < it.n_seg; ++seg) {
            const int32_t g = it.seg_h(seg);
            /* The one-output-row view separator (core/mm marks it explicitly) belongs to
             * the pass of the view before it, so it neither breaks at a "grid change" nor
             * sets the pass's grid. A square segment that is a real view (a chunked line
             * of one tile) keeps the ordinary geometry rule below. */
            const bool sep = it.seg_is_sep(seg);
            const int64_t seg_p = it.patch_at(seg + 1) - it.patch_at(seg);
            if (seg_p > max_p) {
                RAD_ERR("encoder: a segment of %lld patches does not fit a pass of %lld",
                        (long long)seg_p, (long long)max_p);
                return RAD_E_STATE;
            }
            if (one_grid && !sep && np > 0 && seg_grid != 0 && g != seg_grid) break;
            if (one_seg && !sep && non_sep_segs > 0) break;
            if (np + seg_p > max_p) break;
            np += seg_p;
            if (!sep) { seg_grid = g; ++non_sep_segs; }
        }
        if (seg == first) break;
        parts.push_back({ &it, first, seg - first });
        if (one_seg && non_sep_segs > 0) break;
    }

    if (!parts.empty()) {
        const RadBatch* b = sched_.build_encoder(parts, enc_step_++, enc);
        if (!b) return RAD_E_STATE;
        /* Hold the per-card step gate across encoder passes (exclusive for TP>=2, shared for
         * TP=1) so TpCardPause waits for encoder GPU work to drain before remapping VMem. */
        const std::vector<int> tp_cards = rank_devices();
        TpStepLock tp_lock(tp_cards, !tp_cards.empty());
        RAD_TRY(prepare_release(b));
        /* Diagnostic: RADIANCE_DEBUG_MM_DUMP also writes the card's pixel staging exactly
         * as the pass reads it, so a bad upload is visible without a host probe. */
        if (dump_dir && *dump_dir && b->enc_pixels && b->enc_n_patch > 0) {
            const int64_t nbytes = (int64_t)b->enc_n_patch * enc.patch_dim *
                                   (int64_t)sizeof(uint16_t);
            std::vector<char> pix((size_t)nbytes);
            if (rad_memcpy_async(pix.data(), b->enc_pixels, nbytes, r0.ctx.stream()) >= 0) {
                rad_stream_sync(r0.ctx.stream());
                char path[512];
                std::snprintf(path, sizeof path, "%s/mm_pix.%016llx%016llx.raw", dump_dir,
                              (unsigned long long)parts.front().item->key_hi,
                              (unsigned long long)parts.front().item->key_lo);
                if (FILE* f = std::fopen(path, "wb")) {
                    std::fwrite(pix.data(), 1, pix.size(), f);
                    std::fclose(f);
                    RAD_INFO("encoder: wrote %s (%lld patches)", path,
                             (long long)b->enc_n_patch);
                }
            }
        }
        /* Read the output address after prepare_release: a pass runs at the arena's full plan
         * (Engine::arena_step), and a buffer's offset differs per level. */
        void* out = r0.ctx.buf_ptr(enc.out);
        if (!out) {
            RAD_ERR("encoder '%s': its output buffer was declared but never planned",
                    enc_name.c_str());
            return RAD_E_STATE;
        }
        /* kIssueModel: the pass only, with no sampler and no tiering tick. */
        issue_what_.store(kIssueModel, std::memory_order_release);
        step_batch_.store(b, std::memory_order_release);
        barrier_->arrive_and_wait();
        barrier_->arrive_and_wait();
        auto finish_copies = [&](int first_error) {
            /* Never release a request's destinations or tp_lock while GPU work from this pass can
             * still be running, even after an error. */
            int fence_error = RAD_OK;
            for (auto& rk : ranks_) {
                const int status = rad_stream_sync(rk->ctx.stream());
                if (status < 0 && fence_error == RAD_OK) fence_error = status;
            }
            if (fence_error < 0) fatal("encoder readback did not drain; request storage is still owned");
            return first_error;
        };
        const int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("encoder pass failed: %s -- the engine cannot continue", rad_strerror(st));
            return finish_copies(st);
        }
        const char* aux[RAD_ENCODER_MAX_AUX]{};
        for (int tap = 0; tap < enc.n_aux; ++tap) {
            aux[tap] = static_cast<const char*>(r0.ctx.buf_ptr(enc.aux_out[tap]));
            if (!aux[tap]) return finish_copies(RAD_E_STATE);
        }
        /* The rows, in pass order: each part's segments are consecutive rows of its item. A
         * typed span (Item::types) covers every span position: its image rows are copied in
         * place from the pass's output, its other rows from the encoder's span_rows table,
         * assembled after the sync below. */
        int64_t row = 0;
        struct TypedPart { mm::Item* it; int64_t off; int64_t rows; };
        std::vector<TypedPart> typed;
        for (const BatchBuilder::EncoderPart& p : parts) {
            mm::Item& it = *const_cast<mm::Item*>(p.item);
            const int64_t first = it.row_at(p.seg0);
            const int64_t rows = it.row_at(p.seg0 + p.n_seg) - first;
            const int64_t bytes = rows * n_embd * (int64_t)sizeof(uint16_t);
            if (!it.types.empty()) {
                if (enc.n_aux > 0) return finish_copies(RAD_E_UNSUPPORTED);
                typed.push_back(TypedPart{ &it, row * n_embd * (int64_t)sizeof(uint16_t), rows });
                row += rows;
                continue;
            }
            const int copy_status = rad_memcpy_async(it.embd.data() + first * n_embd,
                                     static_cast<const char*>(out) +
                                         row * n_embd * (int64_t)sizeof(uint16_t),
                                     bytes, r0.ctx.stream());
            if (copy_status < 0) return finish_copies(copy_status);
            for (int tap = 0; tap < enc.n_aux; ++tap) {
                const int aux_status = rad_memcpy_async(it.aux_embd[(size_t)tap].data() + first * n_embd,
                                         aux[tap] + row * n_embd * (int64_t)sizeof(uint16_t),
                                         bytes, r0.ctx.stream());
                if (aux_status < 0) return finish_copies(aux_status);
            }
            row += rows;
        }
        /* Sync every rank's stream: the next pass rewrites every rank's staging and arena. */
        RAD_TRY(finish_copies(RAD_OK));

        /* Typed spans: the image rows take the pass's output, every other position the
         * encoder's learned row for its type (0 start, 2 newline, 3 end). */
        if (!typed.empty()) {
            int64_t ncopy = 0;
            for (const TypedPart& t : typed)
                ncopy = std::max(ncopy, t.off / (int64_t)sizeof(uint16_t) + t.rows * n_embd);
            /* `out` is the encoder's device buffer. The untyped path copies with
             * rad_memcpy_async; a host memcpy of that pointer faults. */
            std::vector<uint16_t> host_out((size_t)ncopy, 0);
            if (ncopy > 0 &&
                rad_memcpy_async(host_out.data(), out,
                                 host_out.size() * sizeof(uint16_t), r0.ctx.stream()) < 0)
                return RAD_E_STATE;
            auto drain_typed = [&]() {
                if (rad_stream_sync(r0.ctx.stream()) < 0)
                    fatal("encoder typed readback did not drain; host staging is still owned");
            };
            std::vector<uint16_t> sr((size_t)(4 * n_embd), 0);
            if (enc.span_rows) {
                void* sp = r0.ctx.buf_ptr(enc.span_rows);
                if (sp &&
                    rad_memcpy_async(sr.data(), sp, (size_t)(4 * n_embd) * sizeof(uint16_t),
                                     r0.ctx.stream()) < 0) {
                    drain_typed();
                    return RAD_E_STATE;
                }
            }
            drain_typed();
            for (const TypedPart& t : typed) {
                mm::Item& it = *t.it;
                const uint16_t* src = host_out.data() + t.off / (int64_t)sizeof(uint16_t);
                it.embd.assign((size_t)it.expand.size() * (size_t)n_embd, 0);
                int64_t k = 0;
                for (size_t pos = 0; pos < it.types.size() && pos < it.expand.size(); ++pos) {
                    const size_t ty = it.types[pos];
                    const uint16_t* from = src + k * n_embd;
                    if (ty != 1) {
                        if (ty > 3) return RAD_E_INVAL;
                        from = sr.data() + ty * (size_t)n_embd;
                    }
                    std::memcpy(it.embd.data() + pos * (size_t)n_embd, from,
                                (size_t)n_embd * sizeof(uint16_t));
                    if (ty == 1) ++k;
                }
            }
        }

        if (dump_dir && *dump_dir && !dump_bufs.empty()) {
            for (const DumpBuf& d : dump_bufs) {
                for (size_t bi = 1; bi < prog.buffers.size(); ++bi) {
                    const BufferInfo& info = prog.buffers[bi];
                    if (!answers_to(info.name, d.name) || info.bytes <= 0) continue;
                    const int64_t nrow = info.decl.rank >= 1 ? info.decl.shape[0] : 1;
                    const int64_t rowb = nrow > 0 ? info.bytes / nrow : info.bytes;
                    const int64_t rows = d.rows > 0 ? std::min<int64_t>(d.rows, nrow) : nrow;
                    void* ptr = r0.ctx.buf_ptr((rad_buf)bi);
                    std::vector<char> raw((size_t)(rows * rowb));
                    if (!ptr || rad_memcpy_async(raw.data(), ptr, raw.size(),
                                                 r0.ctx.stream()) < 0)
                        continue;
                    rad_stream_sync(r0.ctx.stream());
                    char path[512];
                    std::snprintf(path, sizeof path, "%s/mm_%016llx%016llx_buf.%s.raw",
                                  dump_dir, (unsigned long long)parts.front().item->key_hi,
                                  (unsigned long long)parts.front().item->key_lo,
                                  info.name.c_str());
                    if (FILE* f = std::fopen(path, "wb")) {
                        std::fwrite(raw.data(), 1, raw.size(), f);
                        std::fclose(f);
                        RAD_INFO("encoder: wrote %s (%lld rows of %lld bytes)", path,
                                 (long long)rows, (long long)rowb);
                    }
                }
            }
        }

        n_patches = np;
        for (const BatchBuilder::EncoderPart& p : parts) {
            mm::Item& it = *const_cast<mm::Item*>(p.item);
            it.seg_done = p.seg0 + p.n_seg;
            if (it.seg_done >= it.n_seg && !it.encoded) {
                it.encoded = true;
                it.pixels.clear();
                it.pixels.shrink_to_fit();
                ++n_items;
                if (dump_dir && *dump_dir) dump(it, ".bf16", it.embd.data(), it.embd.size());
            }
        }
    }

    std::vector<std::shared_ptr<mm::Item>> remaining;
    for (auto& ip : items)
        if (!ip->encoded) remaining.push_back(std::move(ip));
    if (!remaining.empty()) sched_.requeue_encodes(&remaining);

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    RAD_DEBUG("encoder: pass encoded %lld patch(es), %lld item(s) done in %.1f ms",
              (long long)n_patches, (long long)n_items, ms);
    return RAD_OK;
}

}  /* namespace rad */
