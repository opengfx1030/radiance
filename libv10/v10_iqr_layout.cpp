/* v10_iqr_layout.cpp -- host weight layout / relayout / unrelayout hooks for Vega 10 (gfx900).
 *
 * Pure host C++ (no HIP headers):
 *   - IQR GEMM weights/scales   (v10_rad_layout_iqr / relayout / unrelayout)
 *   - IQR embedding tables      (v10_rad_layout_iqr_embed / relayout)
 *   - IQR vocab-class heads     (v10_rad_layout_iqr_vocab / relayout / unrelayout)
 *   - Plain bf16 embedding guard(v10_rad_layout_embed_bf16)
 *   - Plain row-major i8 guard  (v10_rad_layout_i8_rowmajor)
 *   - MTP U2 w2a8 weights/sz    (v10_rad_layout_w2a8 / relayout / unrelayout)
 */

#include "v10_iqr.h"
#include "rad_planes.h"
#include "v10_args.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

using namespace v10_iqr;

namespace {

enum { IL_B = 2, IL_BSCALE = 3 };

/* ================================================================== host helpers */

template <typename F>
void par_for(long long n, long long per_thread, F fn) {
    const long long hc = (long long)std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const long long nt = std::max(1ll, std::min(hc, n / std::max(1ll, per_thread)));
    if (nt == 1) {
        fn(0ll, n);
        return;
    }
    const long long per = (n + nt - 1) / nt;
    std::vector<std::thread> th;
    for (long long lo = 0; lo < n; lo += per)
        th.emplace_back(fn, lo, std::min(n, lo + per));
    for (std::thread& t : th) t.join();
}

inline const char* enc_role(const RadEncoding* e, const int* sel, int i) {
    return (e && sel && sel[i] >= 0 && sel[i] < e->n_planes) ? e->plane[sel[i]].role : "";
}

inline bool enc_selects(const RadEncoding* e, const int* sel, int n, const char* a,
                        const char* b = nullptr) {
    const int want = b ? 2 : 1;
    if (n != want) return false;
    if (std::strncmp(enc_role(e, sel, 0), a, RAD_ENC_STR) != 0) return false;
    return !b || std::strncmp(enc_role(e, sel, 1), b, RAD_ENC_STR) == 0;
}

inline const uint8_t* enc_row(const RadTensor& t, int64_t r) {
    return (const uint8_t*)t.data + r * rad_dtype_bytes(t.dtype, t.shape[1]);
}

inline bool enc_dims(const RadTensor& t, int64_t rows, int64_t cols) {
    return t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}

inline bool enc_affine(const RadEncoding* e, uint32_t codes, uint32_t scale, int64_t br, int64_t bc,
                       uint32_t zero = RAD_DT_INVALID, const char* transform = "") {
    if (!e || !rad_enc_is(e, "affine")) return false;
    if (std::strncmp(e->transform, transform, RAD_ENC_STR) != 0) return false;
    if (e->n_planes != (zero != RAD_DT_INVALID ? 3 : 2)) return false;
    if (e->plane[0].dtype != codes || e->plane[0].block[1] != 1) return false;
    const int s = rad_enc_find(e, "scale");
    if (s < 0 || e->plane[s].dtype != scale || e->plane[s].kind != RAD_PLANE_TILED ||
        e->plane[s].block[0] != br || e->plane[s].block[1] != bc)
        return false;
    if (zero != RAD_DT_INVALID) {
        const int z = rad_enc_find(e, "zero");
        if (z < 0 || e->plane[z].dtype != zero || e->plane[z].block[0] != br ||
            e->plane[z].block[1] != bc)
            return false;
    }
    return true;
}

int log2_exact(int64_t v) {
    if (v <= 0 || (v & (v - 1))) return -1;
    int l = 0;
    while (((int64_t)1 << l) < v) ++l;
    return l;
}

int unsigned_bits(uint32_t dt) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int i = 0; i < 8; ++i)
        if (dt == kU[i]) return i + 1;
    return 0;
}

int signed_bits(uint32_t dt) {
    static const uint32_t kS[] = { RAD_I2, RAD_I3, RAD_I4, RAD_I5, RAD_I6, RAD_I7 };
    for (int i = 0; i < 6; ++i)
        if (dt == kS[i]) return i + 2;
    return 0;
}

/* ================================================================== IQR classification */

bool scale_form(const RadEncoding* enc, int want_planes, uint32_t* out) {
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    if (sc && sc->kind == RAD_PLANE_TILED && sc->block[0] == 1 && sc->block[1] == 0 &&
        sc->dtype == RAD_F32 && !s2) {
        const RadEncPlane* cf = rad_enc_plane(enc, "scale.col");
        if (cf && (cf->kind != RAD_PLANE_TILED || cf->dtype != RAD_F32 || cf->block[0] != 0 ||
                   cf->block[1] != 128))
            return false;
        if (enc->n_planes != want_planes + (cf ? 1 : 0)) return false;
        *out = kRowF32;
        return true;
    }
    if (!sc || sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 || sc->block[1] != 128)
        return false;
    if (!s2) {
        if (sc->dtype != RAD_BF16 || enc->n_planes != want_planes) return false;
        *out = kBf16;
        return true;
    }
    if (sc->dtype != RAD_F8E4M3 || enc->n_planes != want_planes + 1) return false;
    if (s2->kind != RAD_PLANE_TILED || (s2->dtype != RAD_F32 && s2->dtype != RAD_BF16) ||
        s2->block[1] != 0 || (s2->block[0] != 0 && s2->block[0] != 1))
        return false;
    *out = (s2->block[0] == 0) ? kE4m3Tensor : kE4m3Row;
    return true;
}

/* Classify an IQR encoding at transform `tr`. Plain i8 codes return false so GEMM dispatch
 * routes plain i8 layers (e.g. MTP blk.64.*) to v10_gemm_i8a8. */
bool classify(const RadEncoding* enc, const char* tr, Form* f, int64_t* entries) {
    *f = Form{};
    *entries = 0;
    if (!enc || std::strncmp(enc->transform, tr, RAD_ENC_STR) != 0) return false;
    const RadEncPlane& cp = enc->plane[0];
    if (std::strncmp(cp.role, "codes", RAD_ENC_STR) != 0) return false;
    if (rad_enc_is(enc, "trellis")) {
        const RadEncPlane* tp = rad_enc_plane(enc, "trellis");
        const RadEncPlane* mp = rad_enc_plane(enc, "trellis.mad");
        const int b = unsigned_bits(cp.dtype);
        uint32_t sc = 0;
        if (!tp || !b || cp.block[0] != 1 || cp.block[1] != 1 || !scale_form(enc, mp ? 4 : 3, &sc))
            return false;
        if (mp && (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1))
            return false;
        const int L    = log2_exact(tp->extent[0]);
        const int lrun = log2_exact(tp->block[0]);
        const int lrb  = tp->block[1] > 1 ? log2_exact(tp->block[1]) : 0;
        if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1 || L <= b ||
            L > (mp ? 16 : 14) || lrun < 4 || lrb < 0 || lrb > lrun)
            return false;
        f->kind  = mp ? kTrellisMad : kTrellis;
        f->bits  = (uint32_t)b;
        f->L     = (uint32_t)L;
        f->lrun  = (uint32_t)lrun;
        f->lrb   = (uint32_t)lrb;
        f->scale = sc;
        *entries = tp->extent[0];
        return span(*f) <= 16;
    }
    if (!rad_enc_is(enc, "affine")) return false;
    uint32_t sc = 0;
    if (cp.block[0] != 1) return false;
    if (cp.block[1] > 1) {
        const RadEncPlane* gr = rad_enc_plane(enc, "grid");
        const int b = unsigned_bits(cp.dtype) ? unsigned_bits(cp.dtype)
                    : cp.dtype == RAD_U9  ? 9
                    : cp.dtype == RAD_U10 ? 10
                    : cp.dtype == RAD_U11 ? 11
                    : cp.dtype == RAD_U12 ? 12 : 0;
        const int lv = log2_exact(cp.block[1]);
        if (!gr || !b || lv < 1 || lv > 2 || !scale_form(enc, 3, &sc) || sc != kBf16 ||
            gr->kind != RAD_PLANE_TABLE || gr->dtype != RAD_I8 || gr->extent[1] != cp.block[1] ||
            gr->extent[0] < 1 || gr->extent[0] > ((int64_t)1 << b) ||
            ((int64_t)1 << b) * cp.block[1] > 16384)
            return false;
        f->kind  = kGrid;
        f->bits  = (uint32_t)b;
        f->lv    = (uint32_t)lv;
        f->scale = kBf16;
        *entries = gr->extent[0];
        return true;
    }
    if (const int b = signed_bits(cp.dtype)) {
        if (!scale_form(enc, 2, &sc) || sc != kBf16) return false;
        f->kind = kSigned;
        f->bits = (uint32_t)b;
        return true;
    }
    const int b = unsigned_bits(cp.dtype);
    if (!b || b > 8 || (b == 8 && !rad_enc_plane(enc, "zero"))) return false;
    if (const RadEncPlane* zp = rad_enc_plane(enc, "zero")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || !unsigned_bits(zp->dtype) ||
            zp->block[0] != 1 || zp->block[1] != 128)
            return false;
        f->kind = kZero;
        f->bits = (uint32_t)b;
        return true;
    }
    if (const RadEncPlane* tp = rad_enc_plane(enc, "table")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || tp->kind != RAD_PLANE_TABLE ||
            tp->dtype != RAD_I8 || tp->extent[0] != 1 || tp->extent[1] < 2 ||
            tp->extent[1] > ((int64_t)1 << b))
            return false;
        f->kind  = kTable;
        f->bits  = (uint32_t)b;
        *entries = tp->extent[1];
        return true;
    }
    return false;
}

struct Geom { long long N, K, nkb; };

inline int mad_value(uint32_t st, uint32_t a, uint32_t b) {
    const uint32_t h = ((st & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
    return (int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126;
}

int iqr_geom(const RadParam* p, int n_p, Geom* g) {
    g->N = v10_pgeti_or(p, n_p, "N", 0);
    g->K = v10_pgeti_or(p, n_p, "K", 0);
    if (g->N <= 0 || g->K <= 0) return RAD_E_SHAPE;
    if (v10_pgeti_or(p, n_p, "group", 128) != 128) return RAD_E_SHAPE;
    if (g->N % 16 || g->K % 128) return RAD_E_SHAPE;
    g->nkb = g->K / 128;
    return RAD_OK;
}

void lfill(RadLayout* out, const char* tag, uint32_t dt, long long d0, long long d1,
           long long bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag      = tag;
    out->dtype    = dt;
    out->rank     = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align    = 256;
    out->bytes    = bytes;
}

struct Planes {
    const RadTensor *codes = nullptr, *aux = nullptr, *scale = nullptr, *scale2 = nullptr,
                    *mad = nullptr, *colf = nullptr;
};

bool planes_of(const RadEncoding* enc, const int* sel, const RadTensor* pl, int n, Planes* o) {
    if (!sel || !pl) return false;
    for (int i = 0; i < n; ++i) {
        const char* r = enc_role(enc, sel, i);
        if (!std::strncmp(r, "codes", RAD_ENC_STR))            o->codes  = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR))       o->scale  = &pl[i];
        else if (!std::strncmp(r, "scale.1", RAD_ENC_STR))     o->scale2 = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) o->mad    = &pl[i];
        else if (!std::strncmp(r, "scale.col", RAD_ENC_STR))   o->colf   = &pl[i];
        else if (!std::strncmp(r, "zero", RAD_ENC_STR)  || !std::strncmp(r, "table", RAD_ENC_STR) ||
                 !std::strncmp(r, "grid", RAD_ENC_STR)  || !std::strncmp(r, "trellis", RAD_ENC_STR))
            o->aux = &pl[i];
        else return false;
    }
    return true;
}

int weight_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                const RadTensor* pl, int n, Geom* g, Form* f, int64_t* entries, Planes* v) {
    const int rc = iqr_geom(p, n_p, g);
    if (rc != RAD_OK) return rc;
    const char* d  = v10_pgets(p, n_p, "dtype");
    const bool rot = d && std::strcmp(d, "i8a8h") == 0;
    if (!classify(enc, rot ? "fwht128" : "", f, entries) || !built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes) return RAD_E_SHAPE;
    const bool has_aux = f->kind != kSigned;
    if (has_aux != (v->aux != nullptr) || (f->kind == kTrellisMad) != (v->mad != nullptr))
        return RAD_E_SHAPE;
    const long long kc = f->kind == kGrid ? (g->K >> f->lv) : g->K;
    if (!enc_dims(*v->codes, g->N, kc)) return RAD_E_SHAPE;
    if (is_trellis(f->kind) && g->N % ((long long)1 << f->lrun)) return RAD_E_SHAPE;
    if (f->kind == kZero && !enc_dims(*v->aux, g->N, g->nkb)) return RAD_E_SHAPE;
    if (f->kind == kTable && (v->aux->dtype != RAD_I8 || !enc_dims(*v->aux, 1, *entries)))
        return RAD_E_SHAPE;
    return RAD_OK;
}

/* ================================================================== bit packing / transpose */

inline uint64_t get_bits(const uint8_t* row, long long o, int n) {
    const uint8_t* b = row + (o >> 3);
    const int sh     = (int)(o & 7);
    const int bytes  = (sh + n + 7) >> 3;
    uint64_t w = 0;
    for (int i = 0; i < bytes; ++i) w |= (uint64_t)b[i] << (8 * i);
    return (w >> sh) & (n == 64 ? ~0ull : ((1ull << n) - 1ull));
}

inline void put_bits(uint8_t* dst, long long o, uint64_t v, int n) {
    uint8_t* b      = dst + (o >> 3);
    const int sh    = (int)(o & 7);
    const int bytes = (sh + n + 7) >> 3;
    v <<= sh;
    for (int i = 0; i < bytes; ++i) b[i] |= (uint8_t)(v >> (8 * i));
}

inline uint32_t peek_bits(const uint8_t* row, long long o, int n, const uint8_t* end) {
    const uint8_t* b = row + (o >> 3);
    uint64_t w = 0;
    if (end - b >= 8) std::memcpy(&w, b, 8);
    else std::memcpy(&w, b, (size_t)(end - b));
    return (uint32_t)((w >> (o & 7)) & ((1ull << n) - 1ull));
}

struct BitOut {
    uint8_t* p;
    uint64_t acc = 0;
    int      n   = 0;
    explicit BitOut(uint8_t* at) : p(at) {}
    void put(uint64_t v, int w) {
        acc |= v << n;
        n += w;
        if (n >= 32) {
            const uint32_t x = (uint32_t)acc;
            std::memcpy(p, &x, 4);
            p += 4;
            acc >>= 32;
            n -= 32;
        }
    }
    void done() {
        for (; n > 0; n -= 8, acc >>= 8) *p++ = (uint8_t)acc;
    }
};

/* Pack one 16-row tile of an IQR trellis weight into its `nkb` stored units (code section matches
 * libr4d/r4d_hsimd_kernels.cpp:iqr_trellis_tile; unit stride `ub` reserves the trailing 256-byte
 * inline continuation tail populated in Pass 2 of weight_relayout). */
void iqr_trellis_tile_scalar(const uint8_t* rows, int64_t rb, int B, int64_t nkb, int64_t ub,
                             uint8_t* out) {
    constexpr int kCodes = 128;
    alignas(64) uint8_t U[16][kCodes];
    alignas(64) uint8_t T[kCodes * 16];
    const int64_t per = 16 * B;
    const uint64_t m  = (1ull << B) - 1ull;

    for (int64_t kb = 0; kb < nkb; ++kb) {
        for (int r = 0; r < 16; ++r) {
            const uint8_t* s = rows + r * rb + kb * per;
            for (int g = 0; g < kCodes / 8; ++g) {
                uint64_t x = 0;
                std::memcpy(&x, s + g * B, (size_t)B);
                for (int i = 0; i < 8; ++i) U[r][g * 8 + i] = (uint8_t)((x >> (i * B)) & m);
            }
        }
        for (int k = 0; k < kCodes; ++k)
            for (int q = 0; q < 16; ++q) T[k * 16 + q] = U[15 - q][k];
        uint8_t* dst = out + kb * ub;
        for (int g = 0; g < (kCodes * 16) / 8; ++g) {
            uint64_t x = 0;
            for (int i = 0; i < 8; ++i) x |= (uint64_t)T[g * 8 + i] << (i * B);
            std::memcpy(dst + g * B, &x, (size_t)B);
        }
    }
}

template <typename V>
void walk_tile(const Form& f, long long K, long long rt, V visit) {
    const long long nkb = K / 128;
    const long long ub  = unit_bytes(f) * 8;
    const int B         = (int)f.bits;
    for (long long kb = 0; kb < nkb; ++kb) {
        const long long u0 = (rt * nkb + kb) * ub;
        for (int lane = 0; lane < 32; ++lane) {
            const long long l0 = u0 + (long long)lane * lane_bits(f);
            const long long k0 = kb * 128 + 4 * lane;
            if (is_trellis(f.kind)) {
                for (int e = 0; e < 4; ++e)
                    for (int q = 0; q < 16; ++q)
                        visit(rt * 16 + 15 - q, k0 + e, l0 + (e * 16 + q) * B);
                continue;
            }
            const int per = f.kind == kGrid ? (4 >> f.lv) : 4;
            for (int r = 0; r < 16; ++r)
                for (int e = 0; e < per; ++e)
                    visit(rt * 16 + r, f.kind == kGrid ? (k0 >> f.lv) + e : k0 + e,
                          l0 + (r * per + e) * B);
        }
    }
}

long long tiles_a_thread(const Form& f, long long K) {
    return std::max(1ll, ((long long)16 << 20) / std::max(1ll, (K / 128) * unit_bytes(f)));
}

int scalar_value(const Form& f, const Planes& v, int64_t entries, long long r, long long c,
                 uint32_t code) {
    if (f.kind == kSigned) return (int)(code << (32 - f.bits)) >> (32 - f.bits);
    if (f.kind == kTable)
        return (int64_t)code < entries ? ((const int8_t*)v.aux->data)[code] : -1000;
    if (f.kind == kZero) {
        const int zb = unsigned_bits(v.aux->dtype);
        return (int)code - (int)rad_load_bits(enc_row(*v.aux, r), zb, c / 128);
    }
    return 0;
}

int weight_relayout(const Form& f, const Geom& g, int64_t entries, const Planes& v, uint8_t* d,
                    int64_t bytes) {
    if (!d) return RAD_E_INVAL;
    if (bytes != weight_bytes(f, g.N, g.K) || !v.codes->data) return RAD_E_SHAPE;
    const int64_t cb = codes_bytes(f, g.N, g.K);
    std::memset(d + cb, 0, (size_t)(bytes - cb));

    /* Dedicated MI25 (gfx900) packed layouts for kSigned B in {2, 3, 4} and kTable B in {3, 4}:
     *   - kSigned/kTable B=4: row-major [N, K/2], i4_pack8 / t4_pack8 per dword
     *   - kSigned B=2: row-major [N, K/4], i2_pack16 per dword (bias ^2 + 4x4 2-bit transpose)
     *   - kSigned/kTable B=3: 16x128 tile-SOA [N/16][nkb][3][64] u32 (768B/tile, 3x256B NT loads) */
    if ((f.kind == kSigned && (f.bits == 2u || f.bits == 3u || f.bits == 4u)) ||
        (f.kind == kTable && (f.bits == 3u || f.bits == 4u))) {
        const long long rb = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
        const uint8_t* c0p = (const uint8_t*)v.codes->data;
        if (f.bits == 4u) {
            if (rb != g.K / 2) return RAD_E_SHAPE;
            const bool is_tbl = (f.kind == kTable);
            uint16_t bad_mask = 0u;
            if (is_tbl) {
                if (!v.aux || !v.aux->data || entries < 2 || entries > 16) return RAD_E_SHAPE;
                const int8_t* tbl = (const int8_t*)v.aux->data;
                for (int c = 0; c < 16; ++c) {
                    if ((int64_t)c >= entries || tbl[c] < -127) bad_mask |= (uint16_t)(1u << c);
                }
            }
            const long long ndw_row     = g.K / 8;
            const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, rb));
            std::atomic<int> bad{ RAD_OK };
            par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
                bool local_bad = false;
                for (long long r = lo; r < hi; ++r) {
                    const uint8_t* srow = c0p + r * rb;
                    uint8_t* drow       = d + r * rb;
                    for (long long j = 0; j < ndw_row; ++j) {
                        uint32_t w;
                        std::memcpy(&w, srow + j * 4, 4);
                        if (is_tbl) {
                            if (bad_mask != 0u && !local_bad) {
                                for (int i = 0; i < 8; ++i) {
                                    if ((bad_mask >> ((w >> (4 * i)) & 0xFu)) & 1u) {
                                        local_bad = true;
                                        break;
                                    }
                                }
                            }
                            w = t4_pack8(w);
                        } else {
                            w = i4_pack8(w);
                        }
                        std::memcpy(drow + j * 4, &w, 4);
                    }
                }
                if (local_bad) bad.store(RAD_E_FORMAT, std::memory_order_relaxed);
            });
            if (bad.load(std::memory_order_relaxed) != RAD_OK) return RAD_E_FORMAT;
            if (is_tbl) {
                std::memcpy(d + aux_off(f, g.N, g.K), v.aux->data, (size_t)entries);
            }
            return RAD_OK;
        }
        if (f.bits == 2u) {
            if (rb != g.K / 4) return RAD_E_SHAPE;
            const long long ndw_row     = g.K / 16;
            const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, rb));
            par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
                for (long long r = lo; r < hi; ++r) {
                    const uint8_t* srow = c0p + r * rb;
                    uint8_t* drow       = d + r * rb;
                    for (long long j = 0; j < ndw_row; ++j) {
                        uint32_t w;
                        std::memcpy(&w, srow + j * 4, 4);
                        w = i2_pack16(w);
                        std::memcpy(drow + j * 4, &w, 4);
                    }
                }
            });
            return RAD_OK;
        }
        /* B == 3 (kSigned i3 or kTable t3) */
        if (rb != (g.K * 3) / 8) return RAD_E_SHAPE;
        const bool is_tbl = (f.kind == kTable);
        uint8_t bad_mask  = 0u;
        if (is_tbl) {
            if (!v.aux || !v.aux->data || entries < 2 || entries > 8) return RAD_E_SHAPE;
            const int8_t* tbl = (const int8_t*)v.aux->data;
            for (int c = 0; c < 8; ++c) {
                if ((int64_t)c >= entries || tbl[c] < -127) bad_mask |= (uint8_t)(1u << c);
            }
        }
        std::atomic<int> bad{ RAD_OK };
        par_for(g.N / 16, tiles_a_thread(f, g.K), [&](long long lo, long long hi) {
            bool local_bad = false;
            for (long long rt = lo; rt < hi; ++rt) {
                const uint8_t* rows = c0p + rt * 16 * rb;
                for (long long kb = 0; kb < g.nkb; ++kb) {
                    uint32_t* tile = (uint32_t*)(d + (rt * g.nkb + kb) * 768ll);
                    for (int r = 0; r < 16; ++r) {
                        const uint8_t* grp = rows + r * rb + kb * 48ll;
                        for (int kl = 0; kl < 4; ++kl) {
                            const uint8_t* src12 = grp + kl * 12;
                            uint32_t w0, w1, w2;
                            if (is_tbl) {
                                if (bad_mask != 0u && !local_bad) {
                                    for (int i = 0; i < 32; ++i) {
                                        const uint32_t c = (uint32_t)rad_load_bits(src12, 3, i);
                                        if ((bad_mask >> c) & 1u) {
                                            local_bad = true;
                                            break;
                                        }
                                    }
                                }
                                t3_pack32(src12, w0, w1, w2);
                            } else {
                                i3_pack32(src12, w0, w1, w2);
                            }
                            const int lane = r * 4 + kl;
                            tile[0   + lane] = w0;
                            tile[64  + lane] = w1;
                            tile[128 + lane] = w2;
                        }
                    }
                }
            }
            if (local_bad) bad.store(RAD_E_FORMAT, std::memory_order_relaxed);
        });
        if (bad.load(std::memory_order_relaxed) != RAD_OK) return RAD_E_FORMAT;
        if (is_tbl) {
            std::memcpy(d + aux_off(f, g.N, g.K), v.aux->data, (size_t)entries);
        }
        return RAD_OK;
    }

    std::atomic<int> bad{ RAD_OK };
    const int B          = (int)f.bits;
    const bool tr        = is_trellis(f.kind);
    const int per        = f.kind == kGrid ? (4 >> f.lv) : 4;
    const int w          = per * B;
    const uint32_t m     = (1u << B) - 1u;
    const long long rb   = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    const uint8_t* c0p   = (const uint8_t*)v.codes->data;
    const uint8_t* end   = c0p + rb * g.N;
    const long long ub   = unit_bytes(f);
    const long long lb   = lane_bits(f) / 8;

    std::vector<uint8_t> refuse;
    if (f.kind == kSigned || f.kind == kTable || f.kind == kGrid) {
        refuse.assign((size_t)1 << B, 0);
        for (uint32_t c = 0; c <= m; ++c) {
            const int val = f.kind == kGrid ? 0 : scalar_value(f, v, entries, 0, 0, c);
            refuse[c] = f.kind == kGrid ? (uint8_t)((int64_t)c >= entries)
                                        : (uint8_t)(val < -127 || val > 127);
        }
    }
    const int zb = f.kind == kZero ? unsigned_bits(v.aux->dtype) : 0;

    par_for(g.N / 16, tiles_a_thread(f, g.K), [&](long long lo, long long hi) {
        uint32_t ch[16];
        int zero[16];
        for (long long rt = lo; rt < hi; ++rt) {
            const uint8_t* rows = c0p + rt * 16 * rb;
            if (tr) {
                iqr_trellis_tile_scalar(rows, rb, B, g.nkb, ub, d + rt * g.nkb * ub);
                continue;
            }
            for (long long kb = 0; kb < g.nkb; ++kb) {
                uint8_t* u = d + (rt * g.nkb + kb) * ub;
                if (f.kind == kZero)
                    for (int r = 0; r < 16; ++r)
                        zero[r] = (int)rad_load_bits(enc_row(*v.aux, rt * 16 + r), zb, kb);
                for (int lane = 0; lane < 32; ++lane) {
                    const long long c = f.kind == kGrid ? ((kb * 128 + 4 * lane) >> f.lv)
                                                        : (kb * 128 + 4 * lane);
                    for (int r = 0; r < 16; ++r) ch[r] = peek_bits(rows + r * rb, c * B, w, end);
                    BitOut o(u + lane * lb);
                    if (!refuse.empty()) {
                        uint32_t any = 0;
                        for (int r = 0; r < 16; ++r)
                            for (int e = 0; e < per; ++e) any |= refuse[(ch[r] >> (e * B)) & m];
                        if (any) bad = RAD_E_FORMAT;
                    } else if (f.kind == kZero) {
                        for (int r = 0; r < 16; ++r)
                            for (int e = 0; e < per; ++e) {
                                const int val = (int)((ch[r] >> (e * B)) & m) - zero[r];
                                if (val < -127 || val > 127) bad = RAD_E_FORMAT;
                            }
                    }
                    for (int r = 0; r < 16; ++r) o.put(ch[r], w);
                    o.done();
                }
            }
        }
    });
    if (bad != RAD_OK) return bad;

    /* Pass 2 (trellis): populate each unit's trailing 256-byte inline continuation tail from its
     * predecessor tile `rp` within the tail-biting run. Because each column e in lane `sub` starts
     * at bit offset e * 16 * B = (e * B) * 16 and needs at most L - B <= 15 <= 16 continuation
     * bits, one uint16_t per (sub, e) captures the exact continuation bits with 100% coalescing. */
    if (tr) {
        const long long run_tiles = (1ll << f.lrun) / 16;
        const long long code_ub   = 256ll * B;
        const long long lane_b    = 8ll * B;
        par_for(g.N / 16, tiles_a_thread(f, g.K), [&](long long lo, long long hi) {
            for (long long rt = lo; rt < hi; ++rt) {
                const long long rp = (rt % run_tiles == 0) ? (rt + run_tiles - 1) : (rt - 1);
                for (long long kb = 0; kb < g.nkb; ++kb) {
                    const uint8_t* src_u = d + (rp * g.nkb + kb) * ub;
                    uint16_t*      dst_t = (uint16_t*)(d + (rt * g.nkb + kb) * ub + code_ub);
                    for (int sub = 0; sub < 32; ++sub) {
                        const uint16_t* lu16 = (const uint16_t*)(src_u + sub * lane_b);
                        dst_t[sub * 4 + 0] = lu16[0 * B];
                        dst_t[sub * 4 + 1] = lu16[1 * B];
                        dst_t[sub * 4 + 2] = lu16[2 * B];
                        dst_t[sub * 4 + 3] = lu16[3 * B];
                    }
                }
            }
        });

        /* Pass 3 (trellis): transpose each (rt, kb) unit in-place from lane-major AoS to 32-lane
         * interleaved 16B SOA chunks (for odd B, the last 2 code dwords + 2 tail dwords form a
         * final full 16B chunk; for even B, a trailing 32x8B chunk holds the 2 tail dwords). */
        const int nd   = 2 * B;
        const int nc_d = B / 2;
        par_for(g.N / 16, tiles_a_thread(f, g.K), [&](long long lo, long long hi) {
            uint32_t tmp[64 * 8]; /* max B=7 -> 64*(7+1) = 512 dwords */
            for (long long rt = lo; rt < hi; ++rt) {
                for (long long kb = 0; kb < g.nkb; ++kb) {
                    uint32_t* unit = (uint32_t*)(d + (rt * g.nkb + kb) * ub);
                    std::memcpy(tmp, unit, (size_t)ub);
                    const uint32_t* src_d = tmp;
                    const uint32_t* src_p = tmp + 64 * B;
                    for (int c = 0; c < nc_d; ++c) {
                        uint32_t* chunk = unit + c * 128;
                        for (int sub = 0; sub < 32; ++sub) {
                            const uint32_t* s = src_d + sub * nd + c * 4;
                            chunk[sub * 4 + 0] = s[0];
                            chunk[sub * 4 + 1] = s[1];
                            chunk[sub * 4 + 2] = s[2];
                            chunk[sub * 4 + 3] = s[3];
                        }
                    }
                    if ((B & 1) != 0) {
                        uint32_t* chunk = unit + nc_d * 128;
                        for (int sub = 0; sub < 32; ++sub) {
                            const uint32_t* s = src_d + sub * nd + nc_d * 4;
                            const uint32_t* p = src_p + sub * 2;
                            chunk[sub * 4 + 0] = s[0];
                            chunk[sub * 4 + 1] = s[1];
                            chunk[sub * 4 + 2] = p[0];
                            chunk[sub * 4 + 3] = p[1];
                        }
                    } else {
                        uint32_t* chunk = unit + nc_d * 128;
                        for (int sub = 0; sub < 32; ++sub) {
                            const uint32_t* p = src_p + sub * 2;
                            chunk[sub * 2 + 0] = p[0];
                            chunk[sub * 2 + 1] = p[1];
                        }
                    }
                }
            }
        });
    }

    uint8_t* aux = d + aux_off(f, g.N, g.K);
    if (f.kind == kTable || f.kind == kGrid || is_trellis(f.kind)) {
        const long long n = f.kind == kGrid ? (entries << f.lv) : entries;
        const int8_t* t   = (const int8_t*)v.aux->data;
        for (long long i = 0; i < n; ++i)
            if (t[i] < -127 && f.kind != kTable) return RAD_E_FORMAT;
        if (f.kind == kTrellisMad) {
            if (!v.mad || !v.mad->data) return RAD_E_SHAPE;
            uint32_t ab[2];
            std::memcpy(ab, v.mad->data, 8);
            for (long long st = 0; st < n; ++st)
                if (mad_value((uint32_t)st, ab[0], ab[1]) != t[st]) return RAD_E_FORMAT;
            std::memcpy(aux, ab, 8);
        } else {
            std::memcpy(aux, t, (size_t)n);
        }
    } else if (f.kind == kZero) {
        const int zb2 = unsigned_bits(v.aux->dtype);
        for (long long r = 0; r < g.N; ++r)
            for (long long kb = 0; kb < g.nkb; ++kb)
                aux[tile_major(r, kb, g.nkb)] = (uint8_t)rad_load_bits(enc_row(*v.aux, r), zb2, kb);
    }
    return RAD_OK;
}

int weight_unrelayout(const Form& f, const Geom& g, int64_t entries, const Planes& v,
                      const uint8_t* s, int64_t bytes) {
    if (!s) return RAD_E_INVAL;
    if (bytes != weight_bytes(f, g.N, g.K) || !v.codes->data) return RAD_E_SHAPE;
    const int B        = (int)f.bits;
    const long long rb = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);

    if ((f.kind == kSigned && (f.bits == 2u || f.bits == 3u || f.bits == 4u)) ||
        (f.kind == kTable && (f.bits == 3u || f.bits == 4u))) {
        uint8_t* dst = (uint8_t*)v.codes->data;
        if (f.bits == 4u) {
            if (rb != g.K / 2) return RAD_E_SHAPE;
            const bool is_tbl = (f.kind == kTable);
            if (is_tbl && (!v.aux || !v.aux->data || entries < 2 || entries > 16)) return RAD_E_SHAPE;
            const long long ndw_row     = g.K / 8;
            const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, rb));
            par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
                for (long long r = lo; r < hi; ++r) {
                    const uint8_t* srow = s + r * rb;
                    uint8_t* drow       = dst + r * rb;
                    for (long long j = 0; j < ndw_row; ++j) {
                        uint32_t w;
                        std::memcpy(&w, srow + j * 4, 4);
                        w = is_tbl ? t4_unpack8(w) : i4_unpack8(w);
                        std::memcpy(drow + j * 4, &w, 4);
                    }
                }
            });
            if (is_tbl) {
                std::memcpy(v.aux->data, s + aux_off(f, g.N, g.K), (size_t)entries);
            }
            return RAD_OK;
        }
        if (f.bits == 2u) {
            if (rb != g.K / 4) return RAD_E_SHAPE;
            const long long ndw_row     = g.K / 16;
            const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, rb));
            par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
                for (long long r = lo; r < hi; ++r) {
                    const uint8_t* srow = s + r * rb;
                    uint8_t* drow       = dst + r * rb;
                    for (long long j = 0; j < ndw_row; ++j) {
                        uint32_t w;
                        std::memcpy(&w, srow + j * 4, 4);
                        w = i2_unpack16(w);
                        std::memcpy(drow + j * 4, &w, 4);
                    }
                }
            });
            return RAD_OK;
        }
        /* B == 3 (kSigned i3 or kTable t3) */
        if (rb != (g.K * 3) / 8) return RAD_E_SHAPE;
        const bool is_tbl = (f.kind == kTable);
        if (is_tbl && (!v.aux || !v.aux->data || entries < 2 || entries > 8)) return RAD_E_SHAPE;
        par_for(g.N / 16, tiles_a_thread(f, g.K), [&](long long lo, long long hi) {
            for (long long rt = lo; rt < hi; ++rt) {
                uint8_t* rows = dst + rt * 16 * rb;
                for (long long kb = 0; kb < g.nkb; ++kb) {
                    const uint32_t* tile = (const uint32_t*)(s + (rt * g.nkb + kb) * 768ll);
                    for (int r = 0; r < 16; ++r) {
                        uint8_t* grp = rows + r * rb + kb * 48ll;
                        for (int kl = 0; kl < 4; ++kl) {
                            const int lane = r * 4 + kl;
                            if (is_tbl) {
                                t3_unpack32(tile[0 + lane], tile[64 + lane], tile[128 + lane],
                                            grp + kl * 12);
                            } else {
                                i3_unpack32(tile[0 + lane], tile[64 + lane], tile[128 + lane],
                                            grp + kl * 12);
                            }
                        }
                    }
                }
            }
        });
        if (is_tbl) {
            std::memcpy(v.aux->data, s + aux_off(f, g.N, g.K), (size_t)entries);
        }
        return RAD_OK;
    }

    std::memset(v.codes->data, 0, (size_t)(rb * g.N));
    if (is_trellis(f.kind)) {
        const long long ub   = unit_bytes(f);
        const int nd         = 2 * B;
        const int nc_d       = B / 2;
        const long long lbit = lane_bits(f);
        par_for(g.N / 16, tiles_a_thread(f, g.K), [&](long long lo, long long hi) {
            uint32_t aos[64 * 8];
            for (long long rt = lo; rt < hi; ++rt) {
                for (long long kb = 0; kb < g.nkb; ++kb) {
                    const uint32_t* unit = (const uint32_t*)(s + (rt * g.nkb + kb) * ub);
                    for (int c = 0; c < nc_d; ++c) {
                        const uint32_t* chunk = unit + c * 128;
                        for (int sub = 0; sub < 32; ++sub) {
                            uint32_t* dst = aos + sub * nd + c * 4;
                            dst[0] = chunk[sub * 4 + 0];
                            dst[1] = chunk[sub * 4 + 1];
                            dst[2] = chunk[sub * 4 + 2];
                            dst[3] = chunk[sub * 4 + 3];
                        }
                    }
                    if ((B & 1) != 0) {
                        const uint32_t* chunk = unit + nc_d * 128;
                        for (int sub = 0; sub < 32; ++sub) {
                            uint32_t* dst = aos + sub * nd + nc_d * 4;
                            dst[0] = chunk[sub * 4 + 0];
                            dst[1] = chunk[sub * 4 + 1];
                        }
                    }
                    const uint8_t* aos_b = (const uint8_t*)aos;
                    for (int sub = 0; sub < 32; ++sub) {
                        const long long l0 = (long long)sub * lbit;
                        const long long k0 = kb * 128 + 4 * sub;
                        for (int e = 0; e < 4; ++e)
                            for (int q = 0; q < 16; ++q)
                                put_bits((uint8_t*)v.codes->data + (rt * 16 + 15 - q) * rb,
                                         (k0 + e) * B, get_bits(aos_b, l0 + (e * 16 + q) * B, B), B);
                    }
                }
            }
        });
    } else {
        par_for(g.N / 16, tiles_a_thread(f, g.K), [&](long long lo, long long hi) {
            for (long long rt = lo; rt < hi; ++rt)
                walk_tile(f, g.K, rt, [&](long long r, long long c, long long bit) {
                    put_bits((uint8_t*)v.codes->data + r * rb, c * B, get_bits(s, bit, B), B);
                });
        });
    }
    const uint8_t* aux = s + aux_off(f, g.N, g.K);
    if (f.kind == kTable || f.kind == kGrid || is_trellis(f.kind)) {
        const long long n = f.kind == kGrid ? (entries << f.lv) : entries;
        if (f.kind == kTrellisMad) {
            uint32_t ab[2];
            std::memcpy(ab, aux, 8);
            for (long long st = 0; st < n; ++st)
                ((int8_t*)v.aux->data)[st] = (int8_t)mad_value((uint32_t)st, ab[0], ab[1]);
            if (v.mad && v.mad->data) std::memcpy(v.mad->data, ab, 8);
        } else {
            std::memcpy(v.aux->data, aux, (size_t)n);
        }
    } else if (f.kind == kZero) {
        const int zb       = unsigned_bits(v.aux->dtype);
        const long long zr = rad_dtype_bytes(v.aux->dtype, v.aux->shape[1]);
        std::memset(v.aux->data, 0, (size_t)(zr * g.N));
        for (long long r = 0; r < g.N; ++r)
            for (long long kb = 0; kb < g.nkb; ++kb)
                rad_store_bits((uint8_t*)v.aux->data + r * zr, zb, kb,
                               aux[tile_major(r, kb, g.nkb)]);
    }
    return RAD_OK;
}

/* ================================================================== IQR scales */

uint16_t own_scale_host(const Form& f, const Planes& v, long long r, long long kb) {
    if (f.scale == kBf16) return ((const uint16_t*)enc_row(*v.scale, r))[kb];
    const uint8_t e = enc_row(*v.scale, r)[kb];
    const float s2  = rad_load_f32(v.scale2->data, v.scale2->dtype, f.scale == kE4m3Row ? r : 0);
    const float x   = s2 * rad_fp8e4m3_to_f32(e);
    return rad_f32_to_bf16(x);
}

int scale_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
               const RadTensor* pl, int n, Geom* g, Form* f, Planes* v) {
    const int rc = iqr_geom(p, n_p, g);
    if (rc != RAD_OK) return rc;
    const char* d   = v10_pgets(p, n_p, "dtype");
    const bool rot  = d && std::strcmp(d, "i8a8h") == 0;
    int64_t entries = 0;
    if (!classify(enc, rot ? "fwht128" : "", f, &entries) || !built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->scale || v->codes || v->aux) return RAD_E_SHAPE;
    if (f->scale == kRowF32) {
        if (v->scale2 || !enc_dims(*v->scale, g->N, 1)) return RAD_E_SHAPE;
        if (v->colf && !enc_dims(*v->colf, 1, g->nkb)) return RAD_E_SHAPE;
        if ((rad_enc_plane(enc, "scale.col") != nullptr) != (v->colf != nullptr))
            return RAD_E_SHAPE;
        return RAD_OK;
    }
    if ((f->scale != kBf16) != (v->scale2 != nullptr)) return RAD_E_SHAPE;
    if (!enc_dims(*v->scale, g->N, g->nkb)) return RAD_E_SHAPE;
    if (v->scale2 && (v->scale2->rank != 2 || v->scale2->shape[1] != 1 ||
                      v->scale2->shape[0] != (f->scale == kE4m3Row ? g->N : 1)))
        return RAD_E_SHAPE;
    return RAD_OK;
}

int scale_relayout(const Form& f, const Geom& g, const Planes& v, uint8_t* d, int64_t bytes) {
    if (!d) return RAD_E_INVAL;
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale->data ||
        (v.colf && !v.colf->data) || (v.scale2 && !v.scale2->data))
        return RAD_E_SHAPE;
    std::memset(d, 0, (size_t)bytes);
    if (f.scale == kRowF32) {
        float* rs = (float*)d;
        float* cf = (float*)(d + cf_off(f, g.N, g.K));
        for (long long r = 0; r < g.N; ++r) std::memcpy(&rs[r], enc_row(*v.scale, r), 4);
        for (long long kb = 0; kb < g.nkb; ++kb)
            cf[kb] = v.colf ? ((const float*)v.colf->data)[kb] : 1.0f;
        return RAD_OK;
    }
    if (is_signed_rowmajor(f)) {
        for (long long r = 0; r < g.N; ++r)
            std::memcpy(d + r * g.nkb * 2, enc_row(*v.scale, r), (size_t)(g.nkb * 2));
        return RAD_OK;
    }
    for (long long r = 0; r < g.N; ++r)
        for (long long kb = 0; kb < g.nkb; ++kb) {
            const long long i = tile_major(r, kb, g.nkb);
            if (f.scale == kBf16) ((uint16_t*)d)[i] = ((const uint16_t*)enc_row(*v.scale, r))[kb];
            else d[i] = enc_row(*v.scale, r)[kb];
        }
    if (f.scale != kBf16) {
        float* s2          = (float*)(d + s2_off(f, g.N, g.K));
        const long long n2 = f.scale == kE4m3Row ? g.N : 1;
        for (long long r = 0; r < n2; ++r)
            s2[r] = rad_load_f32(v.scale2->data, v.scale2->dtype, r);
    }
    if (f.lrb) {
        uint16_t* bp       = (uint16_t*)(d + blk_off(f, g.N, g.K));
        const long long rb = 1ll << f.lrb;
        for (long long b = 0; b < g.N / rb; ++b)
            for (long long kb = 0; kb < g.nkb; ++kb) {
                uint16_t m = 0;
                for (long long r = b * rb; r < b * rb + rb; ++r)
                    m = std::max(m, own_scale_host(f, v, r, kb));
                bp[b * g.nkb + kb] = m;
            }
    }
    return RAD_OK;
}

int scale_unrelayout(const Form& f, const Geom& g, const Planes& v, const uint8_t* s,
                     int64_t bytes) {
    if (!s) return RAD_E_INVAL;
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale->data ||
        (v.colf && !v.colf->data) || (v.scale2 && !v.scale2->data))
        return RAD_E_SHAPE;
    if (f.scale == kRowF32) {
        const float* rs = (const float*)s;
        const float* cf = (const float*)(s + cf_off(f, g.N, g.K));
        for (long long r = 0; r < g.N; ++r)
            std::memcpy((uint8_t*)v.scale->data + r * 4, &rs[r], 4);
        if (v.colf)
            for (long long kb = 0; kb < g.nkb; ++kb) ((float*)v.colf->data)[kb] = cf[kb];
        return RAD_OK;
    }
    if (is_signed_rowmajor(f)) {
        const long long srb = rad_dtype_bytes(v.scale->dtype, g.nkb);
        for (long long r = 0; r < g.N; ++r)
            std::memcpy((uint8_t*)v.scale->data + r * srb, s + r * g.nkb * 2, (size_t)(g.nkb * 2));
        return RAD_OK;
    }
    for (long long r = 0; r < g.N; ++r)
        for (long long kb = 0; kb < g.nkb; ++kb) {
            const long long i = tile_major(r, kb, g.nkb);
            uint8_t* row      = (uint8_t*)v.scale->data + r * rad_dtype_bytes(v.scale->dtype, g.nkb);
            if (f.scale == kBf16) ((uint16_t*)row)[kb] = ((const uint16_t*)s)[i];
            else row[kb] = s[i];
        }
    if (f.scale != kBf16) {
        const float* s2    = (const float*)(s + s2_off(f, g.N, g.K));
        const long long n2 = f.scale == kE4m3Row ? g.N : 1;
        for (long long r = 0; r < n2; ++r) {
            if (v.scale2->dtype == RAD_F32) {
                ((float*)v.scale2->data)[r] = s2[r];
            } else {
                uint32_t u;
                std::memcpy(&u, &s2[r], 4);
                ((uint16_t*)v.scale2->data)[r] = (uint16_t)(u >> 16);
            }
        }
    }
    return RAD_OK;
}

/* ================================================================== vocab / w2 helpers */

int vocab_geom(const RadParam* p, int n_p, int operand, RadParam (&q)[4], int* il) {
    if (operand < 1 || operand > 12 || (operand - 1) % 3 == 2) return RAD_E_UNSUPPORTED;
    static const char* const kRows[] = { "rows0", "rows1", "rows2", "rows3" };
    const int i = (operand - 1) / 3;
    std::memset(q, 0, sizeof q);
    q[0].key  = "N";     q[0].kind = RAD_P_INT; q[0].ival = v10_pgeti_or(p, n_p, kRows[i], 0);
    q[1].key  = "K";     q[1].kind = RAD_P_INT; q[1].ival = v10_pgeti_or(p, n_p, "n_embd", 0);
    q[2].key  = "group"; q[2].kind = RAD_P_INT; q[2].ival = 128;
    q[3].key  = "dtype"; q[3].kind = RAD_P_STR; q[3].sval = "i8a8h";
    *il = ((operand - 1) % 3 == 0) ? IL_B : IL_BSCALE;
    return RAD_OK;
}

struct W2Geom { long long N, K, G; };

inline uint8_t* zero_row(const RadTensor& t, long long r, long long nsz) {
    return (uint8_t*)t.data + r * rad_enc_row_bytes(t.dtype, nsz);
}

int w2_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                  const RadTensor* pl, int n, RadLayout* out, W2Geom* gout) {
    if (!out || !pl) return RAD_E_INVAL;
    const long long N     = v10_pgeti_or(p, n_p, "N", 0);
    const long long K     = v10_pgeti_or(p, n_p, "K", 0);
    const long long group = v10_pgeti_or(p, n_p, "group", 128);
    if (N <= 0 || K <= 0 || group <= 0) return RAD_E_INVAL;
    if (group != 128) return RAD_E_DTYPE;
    if ((N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (!(enc_affine(enc, RAD_U2, RAD_F16, 1, 128, RAD_U8) ||
          enc_affine(enc, RAD_U2, RAD_F16, 1, 128, RAD_U4)))
        return RAD_E_DTYPE;
    const long long G = K / 128;
    if (gout) *gout = W2Geom{ N, K, G };
    if (operand == IL_BSCALE) {
        if (!enc_selects(enc, sel, n, "scale", "zero") || !enc_dims(pl[0], N, G) ||
            !enc_dims(pl[1], N, G))
            return RAD_E_SHAPE;
        lfill(out, "v20.w2a8.sz", V10_DT_W2_SZ, N, G, N * G * 4);
        return RAD_OK;
    }
    if (operand != IL_B) return RAD_E_UNSUPPORTED;
    if (!enc_selects(enc, sel, n, "codes") || !enc_dims(pl[0], N, K)) return RAD_E_SHAPE;
    lfill(out, "v20.w2a8.w", V10_DT_W2_PACK, N, K, N * K / 4);
    return RAD_OK;
}

}  /* namespace */

/* ================================================================== exported IQR GEMM hooks */

extern "C" int v10_rad_layout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                  const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Geom g;
    Form f;
    Planes v;
    if (operand == IL_B) {
        int64_t entries = 0;
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "v20.iqr.w", V10_DT_IQR_W | word(f), g.N, g.K, weight_bytes(f, g.N, g.K));
        return RAD_OK;
    }
    if (operand == IL_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "v20.iqr.s", V10_DT_IQR_S | word(f), g.N, g.nkb, scale_bytes(f, g.N, g.K));
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int v10_rad_relayout_iqr(const RadParam* p, int n_p, int operand,
                                    const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                    int n, void* dst, int64_t dst_bytes) {
    if (!dst) return RAD_E_INVAL;
    Geom g;
    Form f;
    Planes v;
    if (operand == IL_B) {
        int64_t entries = 0;
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        if (v.aux && !v.aux->data) return RAD_E_SHAPE;
        return weight_relayout(f, g, entries, v, (uint8_t*)dst, dst_bytes);
    }
    if (operand == IL_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        if ((v.scale2 && !v.scale2->data) || (v.colf && !v.colf->data)) return RAD_E_SHAPE;
        return scale_relayout(f, g, v, (uint8_t*)dst, dst_bytes);
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int v10_rad_unrelayout_iqr(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel, const void* src,
                                      int64_t src_bytes, const RadTensor* pl, int n) {
    if (!src) return RAD_E_INVAL;
    Geom g;
    Form f;
    Planes v;
    if (operand == IL_B) {
        int64_t entries = 0;
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        if (v.aux && !v.aux->data) return RAD_E_SHAPE;
        return weight_unrelayout(f, g, entries, v, (const uint8_t*)src, src_bytes);
    }
    if (operand == IL_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        if ((v.scale2 && !v.scale2->data) || (v.colf && !v.colf->data)) return RAD_E_SHAPE;
        return scale_unrelayout(f, g, v, (const uint8_t*)src, src_bytes);
    }
    return RAD_E_UNSUPPORTED;
}

/* ================================================================== exported IQR vocab hooks */

extern "C" int v10_rad_layout_iqr_vocab(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                        int n, RadLayout* out) {
    RadParam q[4];
    int il = 0;
    const int rc = vocab_geom(p, n_p, operand, q, &il);
    if (rc != RAD_OK) return rc;
    Form f;
    int64_t entries = 0;
    if (!classify(enc, "fwht128", &f, &entries) || f.kind != kTrellisMad || f.scale != kRowF32 ||
        f.lrb != 0 || f.lrun != 8)
        return RAD_E_DTYPE;
    return v10_rad_layout_iqr(q, 4, il, enc, sel, pl, n, out);
}

extern "C" int v10_rad_relayout_iqr_vocab(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    RadParam q[4];
    int il = 0;
    const int rc = vocab_geom(p, n_p, operand, q, &il);
    if (rc != RAD_OK) return rc;
    return v10_rad_relayout_iqr(q, 4, il, enc, sel, pl, n, dst, dst_bytes);
}

extern "C" int v10_rad_unrelayout_iqr_vocab(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    RadParam q[4];
    int il = 0;
    const int rc = vocab_geom(p, n_p, operand, q, &il);
    if (rc != RAD_OK) return rc;
    return v10_rad_unrelayout_iqr(q, 4, il, enc, sel, src, src_bytes, pl, n);
}

/* ================================================================== plain i8 & IQ8R layout */

static bool i8_float_scale_dt(uint32_t dt) {
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32;
}

extern "C" int v10_rad_layout_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout* out) {
    if (!enc || !sel || !pl || n <= 0) return RAD_E_INVAL;
    const long long N   = v10_pgeti_or(p, n_p, "N", 0);
    const long long K   = v10_pgeti_or(p, n_p, "K", 0);
    const long long grp = v10_pgeti_or(p, n_p, "group", 128);
    if (N <= 0 || K <= 0 || (grp != 128 && grp != 256) || (K % grp) != 0)
        return RAD_E_SHAPE;
    const long long sk = K / grp;
    if (operand != IL_B && operand != IL_BSCALE) return RAD_E_UNSUPPORTED;

    const char* dt = v10_pgets(p, n_p, "dtype");
    if (dt && dt[0] != '\0' && std::strcmp(dt, "i8a8") != 0 && std::strcmp(dt, "i8a8h") != 0)
        return RAD_E_DTYPE;
    const bool rot = dt && std::strcmp(dt, "i8a8h") == 0;
    const char* want_tr = rot ? "fwht128" : "";
    if (!rad_enc_is(enc, "affine") || std::strncmp(enc->transform, want_tr, RAD_ENC_STR) != 0)
        return RAD_E_DTYPE;

    const RadEncPlane* cp = rad_enc_plane(enc, "codes");
    if (!cp || cp->kind != RAD_PLANE_TILED || cp->dtype != RAD_I8 ||
        cp->block[0] != 1 || cp->block[1] != 1)
        return RAD_E_DTYPE;

    if (enc->n_planes == 2) {
        const RadEncPlane* sp = rad_enc_plane(enc, "scale");
        if (!sp || sp->kind != RAD_PLANE_TILED || !i8_float_scale_dt(sp->dtype) ||
            sp->block[0] != 1 || sp->block[1] != grp)
            return RAD_E_DTYPE;
        if (operand == IL_B) {
            if (!enc_selects(enc, sel, n, "codes") || !enc_dims(pl[0], N, K) ||
                pl[0].dtype != RAD_I8)
                return RAD_E_SHAPE;
            return RAD_E_UNSUPPORTED; /* keep row-major i8 [N, K] */
        }
        if (!enc_selects(enc, sel, n, "scale") || !enc_dims(pl[0], N, sk) ||
            pl[0].dtype != sp->dtype)
            return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED; /* keep row-major single-level scale [N, K/grp] */
    }

    if (enc->n_planes == 3) {
        const RadEncPlane* s1 = rad_enc_plane(enc, "scale");
        const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
        if (!s1 || !s2 ||
            s1->kind != RAD_PLANE_TILED || s1->dtype != RAD_U8 ||
            s1->block[0] != 1 || s1->block[1] != grp ||
            s2->kind != RAD_PLANE_TILED || !i8_float_scale_dt(s2->dtype) ||
            s2->block[0] != 1 || s2->block[1] != 0)
            return RAD_E_DTYPE;
        if (operand == IL_B) {
            if (!enc_selects(enc, sel, n, "codes") || !enc_dims(pl[0], N, K) ||
                pl[0].dtype != RAD_I8)
                return RAD_E_SHAPE;
            return RAD_E_UNSUPPORTED; /* keep row-major i8 [N, K] */
        }
        if (n != 2) return RAD_E_SHAPE;
        int i_s1 = -1, i_s2 = -1;
        for (int i = 0; i < 2; ++i) {
            if (sel[i] < 0 || sel[i] >= enc->n_planes) return RAD_E_INVAL;
            const char* role = enc->plane[sel[i]].role;
            if (std::strncmp(role, "scale", RAD_ENC_STR) == 0)        i_s1 = i;
            else if (std::strncmp(role, "scale.1", RAD_ENC_STR) == 0) i_s2 = i;
            else return RAD_E_DTYPE;
        }
        if (i_s1 < 0 || i_s2 < 0) return RAD_E_DTYPE;
        if (pl[i_s1].dtype != RAD_U8 || !enc_dims(pl[i_s1], N, sk)) return RAD_E_SHAPE;
        if (pl[i_s2].dtype != s2->dtype || !enc_dims(pl[i_s2], N, 1)) return RAD_E_SHAPE;
        if (!out) return RAD_E_INVAL;
        /* Canonicalize to {scale, scale.1} so lay.dtype is always RAD_U8 regardless of caller order. */
        const int csel[2] = { sel[i_s1], sel[i_s2] };
        const RadTensor cpl[2] = { pl[i_s1], pl[i_s2] };
        return rad_planes_layout(enc, csel, cpl, 2, out);
    }

    return RAD_E_DTYPE;
}

static bool i8_iq8r_canon_order(const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                int n, int csel[2], RadTensor cpl[2]) {
    if (!enc || !sel || !pl || n != 2) return false;
    int i_s1 = -1, i_s2 = -1;
    for (int i = 0; i < 2; ++i) {
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return false;
        const char* role = enc->plane[sel[i]].role;
        if (std::strncmp(role, "scale", RAD_ENC_STR) == 0)        i_s1 = i;
        else if (std::strncmp(role, "scale.1", RAD_ENC_STR) == 0) i_s2 = i;
    }
    if (i_s1 < 0 || i_s2 < 0) return false;
    csel[0] = sel[i_s1]; csel[1] = sel[i_s2];
    cpl[0]  = pl[i_s1];  cpl[1]  = pl[i_s2];
    return true;
}

extern "C" int v10_rad_relayout_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const RadTensor* pl, int n,
                                            void* dst, int64_t dst_bytes) {
    RadLayout lay{};
    const int rc = v10_rad_layout_i8_rowmajor(p, n_p, operand, enc, sel, pl, n, &lay);
    if (rc != RAD_OK) return rc;
    int csel[2];
    RadTensor cpl[2];
    if (!i8_iq8r_canon_order(enc, sel, pl, n, csel, cpl)) return RAD_E_INVAL;
    return rad_planes_relayout(enc, csel, cpl, 2, dst, dst_bytes);
}

extern "C" int v10_rad_unrelayout_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                              const RadEncoding* enc, const int* sel,
                                              const void* src, int64_t src_bytes,
                                              const RadTensor* pl, int n) {
    RadLayout lay{};
    const int rc = v10_rad_layout_i8_rowmajor(p, n_p, operand, enc, sel, pl, n, &lay);
    if (rc != RAD_OK) return rc;
    int csel[2];
    RadTensor cpl[2];
    if (!i8_iq8r_canon_order(enc, sel, pl, n, csel, cpl)) return RAD_E_INVAL;
    return rad_planes_unrelayout(enc, csel, src, src_bytes, cpl, 2);
}

/* ================================================================== exported w2a8 hooks */

extern "C" int v10_rad_layout_w2a8(const RadParam* p, int n_p, int operand,
                                   const RadEncoding* enc, const int* sel,
                                   const RadTensor* pl, int n, RadLayout* out) {
    return w2_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr);
}

extern "C" int v10_rad_relayout_w2a8(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel,
                                     const RadTensor* pl, int n, void* dst,
                                     int64_t dst_bytes) {
    RadLayout L;
    W2Geom g;
    const int rc = w2_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !dst) return RAD_E_SHAPE;
    if (operand == IL_BSCALE) {
        if (!pl[0].data || !pl[1].data) return RAD_E_SHAPE;
        const uint16_t* sc_in = (const uint16_t*)pl[0].data;
        uint32_t* sz_out      = (uint32_t*)dst;
        for (long long r = 0; r < g.N; ++r) {
            const uint8_t* zr = zero_row(pl[1], r, g.G);
            for (long long gi = 0; gi < g.G; ++gi) {
                const int z = (int)rad_load_f32(zr, pl[1].dtype, gi);
                if (z < 0 || z > 255) return RAD_E_FORMAT;
                sz_out[r * g.G + gi] = (uint32_t)sc_in[r * g.G + gi] | ((uint32_t)z << 16);
            }
        }
        return RAD_OK;
    }
    if (!pl[0].data) return RAD_E_SHAPE;
    const long long ndw_row = g.K / 16; /* 16 u2 codes per uint32_t */
    const uint8_t* src_b    = (const uint8_t*)pl[0].data;
    uint8_t* dst_b          = (uint8_t*)dst;
    const long long rb      = g.K / 4;
    const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, rb));
    par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
        for (long long r = lo; r < hi; ++r) {
            const uint8_t* srow = src_b + r * rb;
            uint8_t* drow       = dst_b + r * rb;
            for (long long d = 0; d < ndw_row; ++d) {
                uint32_t w;
                std::memcpy(&w, srow + d * 4, 4);
                w = w2_transpose4x4(w);
                std::memcpy(drow + d * 4, &w, 4);
            }
        }
    });
    return RAD_OK;
}

extern "C" int v10_rad_unrelayout_w2a8(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const void* src, int64_t src_bytes,
                                       const RadTensor* pl, int n) {
    RadLayout L;
    W2Geom g;
    const int rc = w2_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !src) return RAD_E_SHAPE;
    if (operand == IL_BSCALE) {
        if (!pl[0].data || !pl[1].data) return RAD_E_SHAPE;
        const uint32_t* sz_in = (const uint32_t*)src;
        uint16_t* sc_out      = (uint16_t*)pl[0].data;
        const long long zrb   = rad_enc_row_bytes(pl[1].dtype, g.G);
        std::memset(pl[1].data, 0, (size_t)(g.N * zrb));
        for (long long r = 0; r < g.N; ++r) {
            uint8_t* zr = zero_row(pl[1], r, g.G);
            for (long long gi = 0; gi < g.G; ++gi) {
                const uint32_t dw    = sz_in[r * g.G + gi];
                sc_out[r * g.G + gi] = (uint16_t)(dw & 0xFFFFu);
                rad_store_code(zr, pl[1].dtype, gi, (int)((dw >> 16) & 0xFFu));
            }
        }
        return RAD_OK;
    }
    if (!pl[0].data) return RAD_E_SHAPE;
    const long long ndw_row = g.K / 16;
    const uint8_t* src_b    = (const uint8_t*)src;
    uint8_t* dst_b          = (uint8_t*)pl[0].data;
    const long long rb      = g.K / 4;
    const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, rb));
    par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
        for (long long r = lo; r < hi; ++r) {
            const uint8_t* srow = src_b + r * rb;
            uint8_t* drow       = dst_b + r * rb;
            for (long long d = 0; d < ndw_row; ++d) {
                uint32_t w;
                std::memcpy(&w, srow + d * 4, 4);
                w = w2_transpose4x4(w);
                std::memcpy(drow + d * 4, &w, 4);
            }
        }
    });
    return RAD_OK;
}

/* ================================================================== w8a8 row-major guard */

extern "C" int v10_rad_layout_w8a8_rowmajor(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const RadTensor* pl, int n, RadLayout* out) {
    (void)out;
    if (!pl) return RAD_E_INVAL;
    const long long N = v10_pgeti_or(p, n_p, "N", 0);
    const long long K = v10_pgeti_or(p, n_p, "K", 0);
    if (N <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (v10_pgeti_or(p, n_p, "group", 128) != 128) return RAD_E_SHAPE;
    const long long sk = K / 128;
    if (operand != IL_B && operand != IL_BSCALE) return RAD_E_UNSUPPORTED;
    if (!enc_affine(enc, RAD_I8, RAD_F16, 1, 128, RAD_DT_INVALID, ""))
        return RAD_E_DTYPE;
    if (operand == IL_BSCALE
            ? !enc_selects(enc, sel, n, "scale") || !enc_dims(pl[0], N, sk)
            : !enc_selects(enc, sel, n, "codes") || !enc_dims(pl[0], N, K))
        return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED; /* keep canonical row-major i8 [N, K] + f16 [N, K/128] */
}

/* ================================================================== i8 logits_gemm hooks */

namespace {

enum { LGL_W = 1 };

struct LmI8Geom { long long N, K, sk, stride; };

inline long long lm_i8_row_bytes(long long K) {
    const long long used = K + 2 * (K / 128);
    return (used + 15) & ~15LL;
}

int logits_i8_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                         const int* sel, const RadTensor* pl, int n, RadLayout* out,
                         LmI8Geom* gout) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != LGL_W) return RAD_E_UNSUPPORTED;
    const long long N = v10_pgeti_or(p, n_p, "n_vocab", 0);
    const long long K = v10_pgeti_or(p, n_p, "n_embd", 0);
    if (N <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const long long sk = K / 128;
    if (!enc_affine(enc, RAD_I8, RAD_BF16, 1, 128, RAD_DT_INVALID, "")) return RAD_E_DTYPE;
    if (!enc_selects(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
    if (!enc_dims(pl[0], N, K) || !enc_dims(pl[1], N, sk)) return RAD_E_SHAPE;
    const long long stride = lm_i8_row_bytes(K);
    std::memset(out, 0, sizeof(*out));
    out->tag      = "v20.i8lm.r128";
    out->dtype    = RAD_I8;
    out->rank     = 2;
    out->shape[0] = N;
    out->shape[1] = stride;
    out->align    = 16;
    out->bytes    = N * stride;
    if (gout) *gout = LmI8Geom{ N, K, sk, stride };
    return RAD_OK;
}

}  /* namespace */

extern "C" int v10_rad_layout_logits_i8(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, RadLayout* out) {
    return logits_i8_enc_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr);
}

extern "C" int v10_rad_relayout_logits_i8(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    RadLayout L;
    LmI8Geom g;
    const int rc = logits_i8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !dst || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const uint8_t* codes  = (const uint8_t*)pl[0].data;
    const uint16_t* sc    = (const uint16_t*)pl[1].data;
    uint8_t* d            = (uint8_t*)dst;
    const long long used  = g.K + 2 * g.sk;
    const long long pad   = g.stride - used;
    const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, g.stride));
    par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
        for (long long r = lo; r < hi; ++r) {
            uint8_t* row = d + (size_t)r * (size_t)g.stride;
            std::memcpy(row, codes + (size_t)r * (size_t)g.K, (size_t)g.K);
            std::memcpy(row + g.K, sc + (size_t)r * (size_t)g.sk, (size_t)(2 * g.sk));
            if (pad > 0) std::memset(row + used, 0, (size_t)pad);
        }
    });
    return RAD_OK;
}

extern "C" int v10_rad_unrelayout_logits_i8(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    RadLayout L;
    LmI8Geom g;
    const int rc = logits_i8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !src || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* codes   = (uint8_t*)pl[0].data;
    uint16_t* sc     = (uint16_t*)pl[1].data;
    const long long rows_per_th = std::max(1ll, ((long long)16 << 20) / std::max(1ll, g.stride));
    par_for(g.N, rows_per_th, [&](long long lo, long long hi) {
        for (long long r = lo; r < hi; ++r) {
            const uint8_t* row = s + (size_t)r * (size_t)g.stride;
            std::memcpy(codes + (size_t)r * (size_t)g.K, row, (size_t)g.K);
            std::memcpy(sc + (size_t)r * (size_t)g.sk, row + g.K, (size_t)(2 * g.sk));
        }
    });
    return RAD_OK;
}

/* ================================================================== conv2d_nhwc tap-major layout */

namespace {

int conv2d_tap_geom(const RadParam* p, int n_p, const RadTensor* pl, int n,
                    long long* cout, long long* cin, long long* k) {
    *cout = v10_pgeti_or(p, n_p, "cout", 0);
    *cin  = v10_pgeti_or(p, n_p, "cin", 0);
    *k    = v10_pgeti_or(p, n_p, "k", 0);
    if (n != 1 || !pl || *cout <= 0 || *cin <= 0 || *k <= 0) return RAD_E_SHAPE;
    if (pl[0].dtype != RAD_BF16 || pl[0].rank != 2 ||
        pl[0].shape[0] * pl[0].shape[1] != *cout * *cin * *k * *k)
        return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

extern "C" int v10_rad_layout_conv_tap(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, RadLayout* out) {
    (void)sel;
    if (!out) return RAD_E_INVAL;
    if (operand != 1) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "plain")) return RAD_E_DTYPE;
    long long co = 0, ci = 0, k = 0;
    const int rc = conv2d_tap_geom(p, n_p, pl, n, &co, &ci, &k);
    if (rc != RAD_OK) return rc;
    std::memset(out, 0, sizeof(*out));
    out->tag      = "v10.conv.tap_major";
    out->dtype    = RAD_BF16;
    out->rank     = 2;
    out->shape[0] = co;
    out->shape[1] = k * k * ci;
    out->align    = 256;
    out->bytes    = co * k * k * ci * 2;
    return RAD_OK;
}

extern "C" int v10_rad_relayout_conv_tap(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst,
                                         int64_t dst_bytes) {
    RadLayout L;
    const int rc = v10_rad_layout_conv_tap(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !dst || !pl[0].data) return RAD_E_SHAPE;
    long long co = 0, ci = 0, k = 0;
    conv2d_tap_geom(p, n_p, pl, n, &co, &ci, &k);
    const uint16_t* s = (const uint16_t*)pl[0].data;
    uint16_t* d       = (uint16_t*)dst;
    const long long kk = k * k;
    for (long long o = 0; o < co; ++o)
        for (long long c = 0; c < ci; ++c)
            for (long long t = 0; t < kk; ++t)
                d[(o * kk + t) * ci + c] = s[(o * ci + c) * kk + t];
    return RAD_OK;
}

extern "C" int v10_rad_unrelayout_conv_tap(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = v10_rad_layout_conv_tap(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !src || !pl[0].data) return RAD_E_SHAPE;
    long long co = 0, ci = 0, k = 0;
    conv2d_tap_geom(p, n_p, pl, n, &co, &ci, &k);
    const uint16_t* s = (const uint16_t*)src;
    uint16_t* d       = (uint16_t*)pl[0].data;
    const long long kk = k * k;
    for (long long o = 0; o < co; ++o)
        for (long long c = 0; c < ci; ++c)
            for (long long t = 0; t < kk; ++t)
                d[(o * ci + c) * kk + t] = s[(o * kk + t) * ci + c];
    return RAD_OK;
}
